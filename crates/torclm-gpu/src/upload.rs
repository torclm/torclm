//! A device allocation reused for the small uploads of every step.
//!
//! A step uploads a few short arrays (token ids, positions, slots, block tables). A fresh buffer
//! for each costs a `cuMemAlloc`, and dropping the last step's a `cuMemFree`, which cuda-core
//! retires on a worker thread with a synchronous free: the device finishes its queue before the
//! free returns, and the next step's launches wait behind it (about 0.7 ms a decode step in the
//! M3 speed profile, before the first projection could start). An [`UploadBuffer`] keeps one
//! allocation and copies each upload into its start; what it returns is a `DeviceBuffer` of
//! exactly the values copied that shares the allocation (cuda-core's storage views), so dropping
//! it frees nothing.
//!
//! **It never overwrites values a live buffer shows.** An upload while a buffer from an earlier
//! upload is still alive goes to a fresh allocation, and the old one is freed when its last
//! buffer is dropped. So whoever holds an upload keeps exactly the values it was given, which is
//! what the kernels' checked row types (`RopeRows`, `PagedRows`, ...) rely on: they check values
//! on the host, upload them, and trust the device copy from then on. To reuse the allocation, drop
//! the earlier buffer first, or alternate between two `UploadBuffer`s.

use bytemuck::AnyBitPattern;
use cuda_core::{CudaStream, DeviceBuffer, DeviceCopy};

use crate::GpuError;

/// One device allocation, reused for uploads of up to its capacity while no earlier upload is
/// alive. Starts with no allocation; grows (to at least twice its capacity) when an upload does
/// not fit.
pub struct UploadBuffer<T: DeviceCopy> {
    buffer: Option<DeviceBuffer<T>>,
}

impl<T: DeviceCopy> Default for UploadBuffer<T> {
    fn default() -> Self {
        Self { buffer: None }
    }
}

impl<T: DeviceCopy + AnyBitPattern> UploadBuffer<T> {
    /// No allocation yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Values an upload can hold without a new allocation (0 before the first upload).
    pub fn capacity(&self) -> usize {
        self.buffer.as_ref().map_or(0, DeviceBuffer::len)
    }

    /// True when the next upload of up to [`capacity`](Self::capacity) values reuses the
    /// allocation: there is one, and no buffer from an earlier upload is alive.
    pub fn reusable(&self) -> bool {
        self.buffer
            .as_ref()
            .is_some_and(|b| b.storage().is_unique())
    }

    /// Copies `host` to the device on `stream`, waits for the copy (the GB10 copy rule), and
    /// returns a buffer of exactly `host.len()` values. Reuses the allocation when
    /// [`reusable`](Self::reusable) and `host` fits; otherwise allocates a new one first, of
    /// `max(host.len(), 2 x capacity)` values when `host` did not fit, else of the same capacity.
    /// An empty `host` gives an empty buffer and touches nothing.
    pub fn upload(&mut self, stream: &CudaStream, host: &[T]) -> Result<DeviceBuffer<T>, GpuError> {
        let driver = || GpuError::driver("uploading to a reused buffer");
        if host.is_empty() {
            return DeviceBuffer::from_host(stream, host).map_err(driver());
        }
        if !self.reusable() || host.len() > self.capacity() {
            let capacity = if host.len() > self.capacity() {
                host.len().max(self.capacity().saturating_mul(2))
            } else {
                self.capacity()
            };
            // The old allocation, if any, is freed once its last upload is dropped.
            self.buffer = Some(
                DeviceBuffer::zeroed(stream, capacity)
                    .map_err(GpuError::driver("allocating an upload buffer"))?,
            );
        }
        let whole = self.buffer.as_ref().expect("allocated just above");
        let storage = whole
            .storage()
            .slice_bytes(0, std::mem::size_of_val(host))
            .map_err(driver())?;
        // SAFETY: the contract of `from_storage_copy`, point by point.
        // - Initialization and validity: the allocation was zeroed when made and is written only
        //   by these uploads, all of `T` values; `T: AnyBitPattern` makes every byte pattern a
        //   valid `T` anyway.
        // - Validity across aliases: the only handles on the allocation are `whole` and the
        //   uploads, all typed `T`; none is written through but by the copy below.
        // - `storage` is the first `size_of_val(host)` bytes of an allocation of at least that many
        //   (`slice_bytes` checks it), which is `host.len()` values of `T`, and its address is the
        //   allocation's start, aligned for any `T` (the constructor checks both again).
        // - Raw accesses obey the access-exclusion contract: the copy below takes the allocation's
        //   tracker like any other cuda-core copy, and synchronizes before it returns.
        // Overwriting: `reusable` (no other view alive) was true, or the allocation is new, so no
        // live buffer shows these bytes; the uploads the allocation gave out before are gone.
        let mut upload = unsafe { DeviceBuffer::<T>::from_storage_copy(storage, host.len()) }
            .map_err(driver())?;
        upload.copy_from_host(stream, host).map_err(driver())?;
        Ok(upload)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_buffer_holds_nothing_and_is_not_reusable() {
        let b = UploadBuffer::<u32>::new();
        assert_eq!(b.capacity(), 0);
        assert!(!b.reusable());
    }
}
