//! A step's inputs on the device, at fixed addresses, uploaded without a wait.
//!
//! Every step uploads a few short arrays (token ids, positions, slots, block tables, row sets,
//! logit-row indices). Each goes into a [`FixedInput`]: one device allocation made at load,
//! sized for the largest step, never grown, never replaced, so its address is the same at every
//! step (what the CUDA graphs of a later task bake in). The values reach it through **the one
//! step copy function**, [`FixedInput::stage`], which keeps the GB10 copy rule as 0.5.0 states
//! it: **pinned source, stream-ordered, the staging area not rewritten before an event says its
//! copy ran.**
//!
//! - The host writes the values into a [`StagingArea`]: page-locked memory
//!   ([`PinnedBuffer`]), one of the two areas of a [`Staging`], used in turn.
//! - [`FixedInput::stage`] queues one `cuMemcpyHtoDAsync` from the area into the start of the
//!   allocation, on the step's stream, and returns a view of the copied values. No synchronize:
//!   the kernels queued after it on the same stream read what it copied.
//! - [`StagingArea::close`] records one event behind the area's copies. [`Staging::next`] hands
//!   the area out again only after that event says the copies ran (at once, in practice: the
//!   area was last filled two steps before).
//!
//! **One step's values at a time.** A step's copies are queued after the previous step's
//! kernels on the same stream, so rewriting an allocation never changes what an earlier launch
//! reads. On the host, [`FixedInput::stage`] refuses while a view from an earlier stage is
//! alive, so a checked row type (which checks values on the host, then trusts the device copy)
//! never holds an allocation whose values changed under it: the caller drops the last step's
//! views first.
//!
//! Basalt's stale-read test (several hundred rounds of copy then kernel read, `CREDITS.md`) was
//! reproduced on the GB10 with pinned staging before the engine relied on this (0.5.0 T2,
//! `proof_pinned_copy_fresh`); the GPU check `staging_copies_are_fresh` repeats it through this
//! module with step-shaped inputs.

use std::ops::Range;
use std::sync::Arc;

use bytemuck::Pod;
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, DeviceCopy};

use crate::{GpuError, PinnedBuffer};

/// Two pinned staging areas of `words` 32-bit words each, handed out in turn.
pub struct Staging {
    areas: [PinnedBuffer<u32>; 2],
    next: usize,
}

impl Staging {
    /// Allocates two areas of `words` words of page-locked memory in `context`.
    pub fn new(context: &Arc<CudaContext>, words: usize) -> Result<Staging, GpuError> {
        Ok(Staging {
            areas: [
                PinnedBuffer::new(context, words)?,
                PinnedBuffer::new(context, words)?,
            ],
            next: 0,
        })
    }

    /// Words in each area.
    pub fn words(&self) -> usize {
        self.areas[0].len()
    }

    /// The next area, empty: waits first, on the host, until the event recorded when it was last
    /// closed says its copies ran (or, if it was dropped unclosed, for the whole context).
    // Not `Iterator::next`: the area borrows the staging, which an iterator's items cannot.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Result<StagingArea<'_>, GpuError> {
        let buffer = &mut self.areas[self.next];
        self.next = 1 - self.next;
        // The wait: `as_mut_slice` returns once no copy from the buffer can still run.
        buffer.as_mut_slice()?;
        Ok(StagingArea { buffer, used: 0 })
    }
}

/// One staging area being filled: what [`FixedInput::stage`] writes the host's values into.
/// [`close`](StagingArea::close) it after the step's last stage. Dropped unclosed (an error
/// between two stages), its copies stay queued with no event, and the [`Staging::next`] that
/// hands it out again synchronizes the context first.
pub struct StagingArea<'s> {
    buffer: &'s mut PinnedBuffer<u32>,
    /// Words already written.
    used: usize,
}

impl StagingArea<'_> {
    /// Words still free.
    pub fn words_left(&self) -> usize {
        self.buffer.len() - self.used
    }

    /// Records the event behind the area's copies, all queued on `stream`. (On another stream
    /// than the copies', the area is waited for instead, so the next write is still safe.)
    pub fn close(self, stream: &CudaStream) -> Result<(), GpuError> {
        self.buffer.record_copied(stream)
    }

    /// Writes `host` into the free words, from a word boundary, and returns the byte range it
    /// fills. Refused ([`GpuError::CopyRange`], in words) when it does not fit.
    fn write<T: Pod>(&mut self, host: &[T]) -> Result<Range<usize>, GpuError> {
        let bytes: &[u8] = bytemuck::cast_slice(host);
        let words = bytes.len().div_ceil(4);
        crate::copy::check_prefix(words, self.words_left())?;
        let tail = self.buffer.tail_mut(self.used)?;
        let tail: &mut [u8] = bytemuck::cast_slice_mut(&mut tail[..words]);
        tail[..bytes.len()].copy_from_slice(bytes);
        let start = self.used * 4;
        self.used += words;
        Ok(start..start + bytes.len())
    }
}

/// The values a matrix view of an allocation of `capacity` values holds at a row pitch of `pitch`
/// ([`FixedInput::stage_2d`]): every whole row, whatever the rows staged.
pub fn matrix_len(capacity: usize, pitch: usize) -> usize {
    capacity.checked_div(pitch).unwrap_or(0) * pitch
}

/// A step input's device allocation: `capacity` values, made once, never grown or replaced.
pub struct FixedInput<T: DeviceCopy> {
    whole: DeviceBuffer<T>,
}

impl<T: DeviceCopy + Pod> FixedInput<T> {
    /// Allocates `capacity` zeroed values (counted by [`crate::alloc`]).
    pub fn new(stream: &CudaStream, capacity: usize) -> Result<Self, GpuError> {
        Ok(Self {
            whole: crate::alloc::zeroed(stream, capacity)?,
        })
    }

    /// Values the allocation holds.
    pub fn capacity(&self) -> usize {
        self.whole.len()
    }

    /// The allocation's device address: the same for the input's whole life.
    pub fn device_address(&self) -> u64 {
        self.whole.cu_deviceptr()
    }

    /// **The one step copy function.** Writes `host` into `area`, queues one asynchronous copy
    /// of it into the start of the allocation on `stream`, and returns a view of those
    /// `host.len()` values at the allocation's fixed address. Nothing waits: work queued on
    /// `stream` after this call reads the copied values, and the area is not rewritten before
    /// its event ([`StagingArea::close`]) says the copy ran. Refused ([`GpuError::CopyRange`])
    /// when `host` is longer than the capacity or does not fit the area, and
    /// ([`GpuError::StagedViewAlive`]) while a view from an earlier stage is alive.
    pub fn stage(
        &mut self,
        stream: &CudaStream,
        area: &mut StagingArea<'_>,
        host: &[T],
    ) -> Result<DeviceBuffer<T>, GpuError> {
        crate::copy::check_prefix(host.len(), self.capacity())?;
        self.check_unique()?;
        if std::mem::size_of_val(host) > 0 {
            let bytes = area.write(host)?;
            area.buffer.copy_bytes_to(stream, bytes, &mut self.whole)?;
        }
        self.view(host.len())
    }

    /// [`stage`](Self::stage) for a matrix: `host` is rows of `width` values, copied into rows
    /// of `pitch` values at the start of the allocation with one strided copy
    /// (`cuMemcpy2DAsync`). The `pitch - width` after each row, and the rows past the copied
    /// ones, keep what they held. The view holds **every whole row of `pitch` the allocation
    /// has** ([`matrix_len`]), not only the rows copied: its length is the same at every step,
    /// so a kernel given it (a slice argument carries its length) gets the same argument from a
    /// step of one table and from one of eight, as a captured graph, which bakes the length in,
    /// needs. Refused as `stage`, and ([`GpuError::CopyRange`]) when `width` is zero or above
    /// `pitch`, or `host` is not whole rows of `width`.
    pub fn stage_2d(
        &mut self,
        stream: &CudaStream,
        area: &mut StagingArea<'_>,
        host: &[T],
        width: usize,
        pitch: usize,
    ) -> Result<DeviceBuffer<T>, GpuError> {
        if width == 0 || width > pitch || !host.len().is_multiple_of(width) {
            return Err(GpuError::CopyRange {
                len: width,
                available: pitch,
            });
        }
        let rows = host.len() / width;
        let len = rows.checked_mul(pitch).ok_or(GpuError::CopyRange {
            len: usize::MAX,
            available: self.capacity(),
        })?;
        crate::copy::check_prefix(len, self.capacity())?;
        self.check_unique()?;
        let size = std::mem::size_of::<T>();
        if rows > 0 && size > 0 {
            let bytes = area.write(host)?;
            area.buffer.copy_rows_to(
                stream,
                bytes.start,
                (rows, width * size, pitch * size),
                &mut self.whole,
            )?;
        }
        self.view(matrix_len(self.capacity(), pitch))
    }

    fn check_unique(&self) -> Result<(), GpuError> {
        if self.whole.storage().is_unique() {
            Ok(())
        } else {
            Err(GpuError::StagedViewAlive)
        }
    }

    /// The first `len` values of the allocation, as a buffer sharing it (dropping it frees
    /// nothing).
    fn view(&self, len: usize) -> Result<DeviceBuffer<T>, GpuError> {
        let storage = self
            .whole
            .storage()
            .slice_bytes(0, len * std::mem::size_of::<T>())
            .map_err(GpuError::driver("viewing a fixed input"))?;
        // SAFETY: the contract of `from_storage_copy`, point by point.
        // - Initialization and validity: the allocation was zeroed when made and is written only
        //   by stages of `T` values; `T: Pod`, so every byte pattern is a valid `T` anyway.
        // - Validity across aliases: every handle on the allocation is typed `T`.
        // - `storage` is the first `len` values of the allocation (`slice_bytes` checks the
        //   bounds), at its start, aligned for any `T` (the constructor checks both again).
        // - Raw accesses obey the access-exclusion contract: a stage's copy takes the
        //   allocation's tracker as a write on its stream until it has run, as cuda-core's own
        //   copies do.
        unsafe { DeviceBuffer::<T>::from_storage_copy(storage, len) }
            .map_err(GpuError::driver("viewing a fixed input"))
    }
}

#[cfg(test)]
mod tests {
    use super::matrix_len;

    #[test]
    fn a_matrix_view_holds_every_whole_row_whatever_the_rows_staged() {
        // 8 tables of a stride of 2,560: the view is the 8 tables, for a step of 1 table or 8.
        assert_eq!(matrix_len(8 * 2560, 2560), 8 * 2560);
        assert_eq!(matrix_len(8 * 2560 + 7, 2560), 8 * 2560);
        assert_eq!(matrix_len(100, 0), 0);
    }
}
