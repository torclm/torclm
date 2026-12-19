//! One device allocation carved into typed buffers, and seen whole as 32-bit words.
//!
//! The PDL order checks (0.5.0) need one kernel's step data, of several element types, filled by
//! one launch of a slow writer that writes 32-bit words: a [`Carving`] lays the parts out at
//! 256-byte boundaries in one allocation, hands each out as a `DeviceBuffer<T>` of its own length
//! ([`Carving::part`]) and the whole allocation as a `DeviceBuffer<u32>` ([`Carving::whole`]).
//! Every buffer is a cuda-core storage view of the same allocation (as [`prefix`](crate::prefix)
//! and [`Arena::view_as`](crate::Arena::view_as) make them): no copy, the same access tracker,
//! and the memory freed once, when the last of them is dropped.
//!
//! Made for the checks (the order checks of `torclm-gpu-checks`); nothing on the serving path uses
//! it.
//!
//! The buffers alias: a launch writing the whole changes what the parts read. Every element type
//! is `AnyBitPattern`, so any write through any of them leaves every view's values valid; the
//! order of the writes and reads is the stream's, as for any two buffers.

use bytemuck::AnyBitPattern;
use cuda_core::{DeviceBuffer, DeviceCopy, RawDeviceBuffer};

use crate::{ALIGNMENT, Gpu, GpuError};

/// One device allocation and the byte ranges of its parts.
pub struct Carving {
    storage: RawDeviceBuffer,
    /// Each part's byte offset and length.
    parts: Vec<(usize, usize)>,
}

impl Carving {
    /// A zeroed allocation holding parts of `sizes` bytes, each at the next 256-byte boundary,
    /// the total rounded up to a whole number of 32-bit words. Waits for the zeroing.
    pub fn new(gpu: &Gpu, sizes: &[usize]) -> Result<Carving, GpuError> {
        let (parts, total) = layout(sizes);
        let stream = gpu.stream();
        let buffer = DeviceBuffer::<u8>::zeroed(stream, total)
            .map_err(GpuError::driver("allocating a carving"))?;
        stream
            .synchronize()
            .map_err(GpuError::driver("zeroing a carving"))?;
        Ok(Carving {
            storage: buffer.storage().clone(),
            parts,
        })
    }

    /// The parts' count.
    pub fn len(&self) -> usize {
        self.parts.len()
    }

    /// True for a carving of no part.
    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// Each part's byte offset in the allocation, in order.
    pub fn offsets(&self) -> Vec<usize> {
        self.parts.iter().map(|&(offset, _)| offset).collect()
    }

    /// The whole allocation as 32-bit words (the slow writer's destination).
    pub fn whole(&self) -> Result<DeviceBuffer<u32>, GpuError> {
        view(self.storage.clone(), self.storage.len_bytes() / 4)
    }

    /// Part `i` as a buffer of `T`: refused when there is no such part, or when its bytes are not
    /// a whole number of `T` (every part starts on a 256-byte boundary).
    pub fn part<T: DeviceCopy + AnyBitPattern>(
        &self,
        i: usize,
    ) -> Result<DeviceBuffer<T>, GpuError> {
        let &(offset, bytes) = self.parts.get(i).ok_or(GpuError::NoSuchPart {
            index: i,
            parts: self.parts.len(),
        })?;
        let elem = size_of::<T>();
        if elem == 0 || !bytes.is_multiple_of(elem) {
            return Err(GpuError::RegionNotTyped {
                offset: offset as u64,
                bytes: bytes as u64,
                elem: elem as u64,
            });
        }
        let storage = self
            .storage
            .slice_bytes(offset, bytes)
            .map_err(GpuError::driver("carving a part"))?;
        view(storage, bytes / elem)
    }
}

/// Each part's byte offset and length for parts of `sizes` bytes, each at the next 256-byte
/// boundary, and the allocation's bytes: the end of the last part rounded up to a whole number of
/// 32-bit words, at least one word.
fn layout(sizes: &[usize]) -> (Vec<(usize, usize)>, usize) {
    let mut parts = Vec::with_capacity(sizes.len());
    let mut next = 0usize;
    for &bytes in sizes {
        let offset = next.next_multiple_of(ALIGNMENT as usize);
        parts.push((offset, bytes));
        next = offset + bytes;
    }
    (parts, next.next_multiple_of(4).max(4))
}

/// `len` values of `T` over `storage`.
fn view<T: DeviceCopy + AnyBitPattern>(
    storage: RawDeviceBuffer,
    len: usize,
) -> Result<DeviceBuffer<T>, GpuError> {
    // SAFETY: the contract of `from_storage_copy`, point by point.
    // - Initialization and validity: the allocation was zeroed when made, and `T: AnyBitPattern`
    //   makes every byte pattern a valid `T`, so every read through any view is a valid value.
    // - Validity across aliases: every view of a carving has an `AnyBitPattern` element type, so
    //   a write through one (another type included) leaves the others' values valid.
    // - `storage` holds exactly `len * size_of::<T>()` bytes (the callers size it so) at an
    //   address aligned for `T` (256-byte part offsets in a `cuMemAlloc` allocation, and `T` at
    //   most 16-byte aligned); the constructor checks both again and refuses otherwise.
    // - Raw accesses: none; every access is a tracked copy or launch through a buffer.
    // Ownership: the buffer holds a reference-counted handle to the allocation, freed once, when
    // the last handle is dropped.
    unsafe { DeviceBuffer::<T>::from_storage_copy(storage, len) }
        .map_err(GpuError::driver("viewing a carving"))
}

#[cfg(test)]
mod tests {
    use super::layout;

    #[test]
    fn parts_start_on_256_byte_boundaries_and_the_whole_is_words() {
        assert_eq!(
            layout(&[10, 300, 4]),
            (vec![(0, 10), (256, 300), (768, 4)], 772)
        );
        assert_eq!(layout(&[6]), (vec![(0, 6)], 8));
        assert_eq!(
            layout(&[256, 0, 1]),
            (vec![(0, 256), (256, 0), (256, 1)], 260)
        );
        assert_eq!(layout(&[]), (vec![], 4));
    }
}
