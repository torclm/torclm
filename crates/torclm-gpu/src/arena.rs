//! One device allocation, carved into named regions.
//!
//! [`ArenaLayout`] is the bookkeeping (offsets, alignment, refusal when full) and needs no GPU.
//! [`Arena`] owns the single device allocation behind a layout.

use cuda_core::{CudaContext, DeviceBuffer, memory};
use std::sync::Arc;

use crate::{Gpu, GpuError};

/// Every region starts at a multiple of this many bytes.
const ALIGNMENT: u64 = 256;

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
        let remaining = self.capacity.saturating_sub(offset);
        if bytes > remaining {
            return Err(ArenaError::Full {
                name: name.to_string(),
                requested: bytes,
                remaining,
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

/// One device allocation and the layout over it. Freed when dropped.
pub struct Arena {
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
        // SAFETY: the device context is bound to this thread just above.
        let ptr = unsafe { memory::malloc_sync(len) }.map_err(|e| refused(e.to_string()))?;
        // SAFETY: `ptr` is a fresh `cuMemAlloc` allocation of `len` bytes in `context`; the
        // buffer takes ownership and frees it with `cuMemFree` on drop.
        let buffer = unsafe { DeviceBuffer::<u8>::from_raw_parts(ptr, len, context.clone()) };
        Ok(Arena {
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

    /// The device address of the start of `region`.
    pub fn device_ptr(&self, region: &Region) -> u64 {
        self.buffer.cu_deviceptr() + region.offset
    }

    /// Checks that `region` lies inside this arena (copies call this before touching memory).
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
