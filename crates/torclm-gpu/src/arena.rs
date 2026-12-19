//! One device allocation, carved into named regions.
//!
//! [`ArenaLayout`] is the bookkeeping (offsets, alignment, refusal when full) and needs no GPU.
//! [`Arena`] owns the single device allocation behind a layout.

use bytemuck::AnyBitPattern;
use cuda_core::{CudaContext, DeviceBuffer, DeviceCopy, memory};
use std::marker::PhantomData;
use std::sync::Arc;

use crate::{Gpu, GpuError};

/// Every region starts at a multiple of this many bytes.
pub const ALIGNMENT: u64 = 256;

/// The arena space needed by regions of these sizes: each size rounded up to [`ALIGNMENT`],
/// summed. `None` if the total does not fit 64 bits.
pub fn padded_size(sizes: impl IntoIterator<Item = u64>) -> Option<u64> {
    sizes.into_iter().try_fold(0u64, |total, bytes| {
        total.checked_add(bytes.checked_next_multiple_of(ALIGNMENT)?)
    })
}

/// How many elements of `elem` bytes a region of `bytes` bytes at arena offset `offset` holds, if
/// it holds a whole number and starts on an element boundary (the arena itself starts on a
/// 256-byte boundary, so an offset multiple of `elem` is an aligned address). `None` otherwise,
/// and for a zero-sized element.
pub fn typed_len(bytes: u64, offset: u64, elem: u64) -> Option<usize> {
    if elem == 0 || !bytes.is_multiple_of(elem) || !offset.is_multiple_of(elem) {
        return None;
    }
    usize::try_from(bytes / elem).ok()
}

/// A byte range of the arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Region {
    /// Offset from the start of the arena.
    pub offset: u64,
    /// Length in bytes.
    pub bytes: u64,
}

/// The arena has no room for a request.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ArenaError {
    /// Not enough bytes left.
    #[error("arena full: region `{name}` needs {requested} bytes, {remaining} left")]
    Full {
        /// The region asked for.
        name: String,
        /// Bytes asked for.
        requested: u64,
        /// Bytes left after alignment.
        remaining: u64,
    },
}

/// Offsets inside an arena of a given capacity; no device memory.
#[derive(Debug, Clone)]
pub struct ArenaLayout {
    capacity: u64,
    next: u64,
    regions: Vec<(String, Region)>,
}

impl ArenaLayout {
    /// An empty layout over `capacity` bytes.
    pub fn new(capacity: u64) -> Self {
        Self {
            capacity,
            next: 0,
            regions: Vec::new(),
        }
    }

    /// Total bytes.
    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Reserves `bytes` at the next 256-byte boundary. A refused request changes nothing.
    pub fn alloc(&mut self, name: &str, bytes: u64) -> Result<Region, ArenaError> {
        let offset = self
            .next
            .checked_next_multiple_of(ALIGNMENT)
            .unwrap_or(u64::MAX);
        // An aligned offset past the end leaves nothing, even for a zero-byte request.
        let remaining = self.capacity.checked_sub(offset);
        if remaining.is_none_or(|left| bytes > left) {
            return Err(ArenaError::Full {
                name: name.to_string(),
                requested: bytes,
                remaining: remaining.unwrap_or(0),
            });
        }
        let region = Region { offset, bytes };
        self.next = offset + bytes;
        self.regions.push((name.to_string(), region));
        Ok(region)
    }

    /// The regions handed out, in order.
    pub fn regions(&self) -> &[(String, Region)] {
        &self.regions
    }
}

/// A region of an [`Arena`] seen as a buffer of `T`, for kernel launches.
///
/// The pinned cuda-oxide's synchronous launchers take only `&DeviceBuffer<T>`, never a borrowed
/// view, so this type holds a `DeviceBuffer<T>` that shares the arena's allocation (cuda-core's
/// `from_storage` over a byte slice of the arena's storage, the same allocation identity and
/// access tracker, no second owner). It borrows the arena (it cannot outlive it) and gives out
/// only `&DeviceBuffer<T>`: the buffer cannot be moved out or written through. Dropping it
/// releases a reference to the allocation and frees nothing. Made by [`Arena::view_as`].
pub struct RegionView<'a, T: DeviceCopy> {
    buffer: DeviceBuffer<T>,
    _arena: PhantomData<&'a Arena>,
}

impl<T: DeviceCopy> RegionView<'_, T> {
    /// The region as a buffer, to pass to a launcher that takes `&DeviceBuffer<T>`.
    pub fn buffer(&self) -> &DeviceBuffer<T> {
        &self.buffer
    }
}

impl<T: DeviceCopy> std::ops::Deref for RegionView<'_, T> {
    type Target = DeviceBuffer<T>;

    fn deref(&self) -> &DeviceBuffer<T> {
        &self.buffer
    }
}

/// One device allocation and the layout over it. Freed when dropped.
pub struct Arena {
    context: Arc<CudaContext>,
    layout: ArenaLayout,
    buffer: DeviceBuffer<u8>,
}

impl Arena {
    /// Allocates `capacity` bytes of device memory in one piece.
    pub fn new(gpu: &Gpu, capacity: u64) -> Result<Arena, GpuError> {
        let refused = |driver_message: String| GpuError::ArenaAllocation {
            bytes: capacity,
            driver_message,
        };
        let len = usize::try_from(capacity).map_err(|e| refused(e.to_string()))?;
        let context: &Arc<CudaContext> = gpu.context();
        context
            .bind_to_thread()
            .map_err(|e| refused(e.to_string()))?;
        // SAFETY: the device context is bound to this thread just above. A request larger than
        // the device can back is refused by the driver with CUDA_ERROR_OUT_OF_MEMORY (cuda-core's
        // contract only says "must not exceed available device memory"); the arena relies on that
        // refusal and reports it as `ArenaAllocation`.
        let ptr = unsafe { memory::malloc_sync(len) }.map_err(|e| refused(e.to_string()))?;
        // SAFETY: `ptr` is a fresh `cuMemAlloc` allocation of `len` bytes in `context`; the
        // buffer takes ownership and frees it with `cuMemFree` on drop.
        let buffer = unsafe { DeviceBuffer::<u8>::from_raw_parts(ptr, len, context.clone()) };
        Ok(Arena {
            context: context.clone(),
            layout: ArenaLayout::new(capacity),
            buffer,
        })
    }

    /// Reserves a named region; see [`ArenaLayout::alloc`].
    pub fn alloc(&mut self, name: &str, bytes: u64) -> Result<Region, ArenaError> {
        self.layout.alloc(name, bytes)
    }

    /// Total bytes.
    pub fn capacity(&self) -> u64 {
        self.layout.capacity()
    }

    /// The regions handed out, in order.
    pub fn regions(&self) -> &[(String, Region)] {
        self.layout.regions()
    }

    /// The arena's one device allocation: its address and its bytes (what a captured graph over
    /// the weights bakes in, `graph::Fingerprint::arena`).
    pub fn allocation(&self) -> (u64, u64) {
        (self.buffer.cu_deviceptr(), self.buffer.num_bytes() as u64)
    }

    /// The device address of the start of `region`.
    ///
    /// Fails if `region` does not lie inside this arena, so the address is always one the arena
    /// owns for `region.bytes` bytes.
    pub fn device_ptr(&self, region: &Region) -> Result<u64, GpuError> {
        self.check_region(region)?;
        Ok(self.buffer.cu_deviceptr() + region.offset)
    }

    /// `region` as a read-only buffer of `T`, for launching kernels over weights or activations
    /// that live in the arena. Refused if the region is not a whole number of `T` starting on a
    /// `T` boundary ([`GpuError::RegionNotTyped`]), lies outside the arena, or the arena belongs
    /// to another GPU handle than `gpu`. `T` must accept any bit pattern (`AnyBitPattern`): the
    /// arena holds bytes, and a region not yet written holds unspecified but valid values.
    ///
    /// The view reads memory the arena owns; the caller keeps copies into the region (which
    /// synchronize before returning) ordered before the launches that read it.
    pub fn view_as<T: DeviceCopy + AnyBitPattern>(
        &self,
        gpu: &Gpu,
        region: &Region,
    ) -> Result<RegionView<'_, T>, GpuError> {
        self.check_gpu(gpu)?;
        let ptr = self.device_ptr(region)?;
        let elem = size_of::<T>() as u64;
        let not_typed = || GpuError::RegionNotTyped {
            offset: region.offset,
            bytes: region.bytes,
            elem,
        };
        let len = typed_len(region.bytes, region.offset, elem).ok_or_else(not_typed)?;
        if !ptr.is_multiple_of(align_of::<T>() as u64) {
            return Err(not_typed());
        }
        let driver = GpuError::driver("viewing an arena region");
        // `device_ptr` showed the region lies inside the arena, so both fit `usize` (the arena's
        // capacity did, in `Arena::new`).
        let storage = self
            .buffer
            .storage()
            .slice_bytes(region.offset as usize, region.bytes as usize)
            .map_err(driver)?;
        // SAFETY: the contract of `from_storage_copy` (that of `from_storage`, plus `T: DeviceCopy`
        // for no interior mutability), point by point.
        // - Initialization and validity: the arena is not zeroed when made, so a region not
        //   written yet holds unspecified bytes, and reading it through a view is accepted on
        //   purpose: the memory is device memory (any bytes can be read), and `T: AnyBitPattern`
        //   makes every byte pattern a valid `T`, so such a read yields an arbitrary but valid
        //   value, never undefined behaviour. Nothing relies on those values.
        // - Validity across aliases: the only other handles are the arena's own `u8` buffer and
        //   byte copies into regions, which write bytes, valid as any `T` for the same reason.
        // - `storage` is a byte slice of this arena's allocation of exactly `region.bytes` bytes
        //   (`slice_bytes` is bounds-checked), `len * size_of::<T>() == region.bytes` by
        //   `typed_len`, and its address is aligned for `T` (checked above; the constructor checks
        //   both again). `from_storage_copy` marks the buffer as one a shared reference cannot
        //   write through (`T: DeviceCopy`), which is what a read-only view is.
        // - Raw accesses obey the access-exclusion contract: the only raw (untracked) accesses
        //   are this crate's host-to-device copies and `copy_to_host`, each of which synchronizes
        //   the one stream before it returns, so none is in flight when a launch through the
        //   view takes the allocation's access tracker.
        // Ownership: the buffer holds a reference-counted handle to the arena's allocation, not
        // the allocation itself, so dropping a view (or leaking one) frees nothing and cannot
        // free an interior pointer; the allocation is freed once, when the last handle is gone.
        // `storage().clone()` on the view gives another such handle, which can outlive the arena
        // and then keeps the memory allocated until it is dropped: that delays the free, it
        // cannot make it early or twice, and it still covers only this region's bytes.
        // `RegionView<'_, T>` borrows `self`, so no view outlives the arena in safe code, and it
        // gives out only `&DeviceBuffer<T>`.
        let buffer = unsafe { DeviceBuffer::<T>::from_storage_copy(storage, len) }
            .map_err(GpuError::driver("viewing an arena region"))?;
        Ok(RegionView {
            buffer,
            _arena: PhantomData,
        })
    }

    /// True while a view made by [`view_as`](Self::view_as) (or a copy of its storage handle)
    /// is alive: the allocation is then shared. False once every view is dropped.
    pub fn has_outstanding_views(&self) -> bool {
        !self.buffer.storage().is_unique()
    }

    /// Checks that this arena was made for `gpu`: device pointers are only valid in the context
    /// that allocated them, so a copy through another `Gpu` is refused (copies call this).
    pub(crate) fn check_gpu(&self, gpu: &Gpu) -> Result<(), GpuError> {
        if Arc::ptr_eq(&self.context, gpu.context()) {
            Ok(())
        } else {
            Err(GpuError::ArenaFromAnotherGpu)
        }
    }

    /// Checks that `region` lies inside this arena (copies and `device_ptr` call this).
    pub(crate) fn check_region(&self, region: &Region) -> Result<(), GpuError> {
        let inside = region
            .offset
            .checked_add(region.bytes)
            .is_some_and(|end| end <= self.capacity());
        if inside {
            Ok(())
        } else {
            Err(GpuError::RegionOutsideArena {
                offset: region.offset,
                bytes: region.bytes,
                capacity: self.capacity(),
            })
        }
    }
}
