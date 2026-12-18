//! Page-locked host memory, and the one asynchronous copy from it that keeps the GB10 copy rule.
//!
//! The rule, as 0.5.0 restates it: **pinned source, stream-ordered, the staging area not
//! rewritten before an event says its copy ran.** A [`PinnedBuffer`] is the pinned source. Its
//! [`copy_to_device`](PinnedBuffer::copy_to_device) queues the copy on a stream and records an
//! event behind it, and returns without waiting: the kernels queued after it on the same stream
//! read what it copied. The host may write the buffer again only through
//! [`as_mut_slice`](PinnedBuffer::as_mut_slice), which first waits for that event (at once when
//! the copy has run), and dropping the buffer waits for it too, so the driver never reads memory
//! that changed or was freed under it. Two buffers used in turn let the host fill one while the
//! other's copy is still queued.
//!
//! The allocation is cuda-core's own (`PinnedHostBuffer`, `cuMemAllocHost`), pinned in the
//! context that made it; a copy on a stream of another context is refused.

use std::mem::ManuallyDrop;
use std::sync::Arc;

use cuda_core::{CudaContext, CudaEvent, CudaStream, DeviceBuffer, DeviceCopy, PinnedHostBuffer};

use crate::GpuError;

/// `len` values of page-locked host memory, and the event of its last copy to the device.
pub struct PinnedBuffer<T: DeviceCopy> {
    /// Freed in `Drop` once no copy reads it, or leaked if that cannot be known.
    host: ManuallyDrop<PinnedHostBuffer<T>>,
    /// Recorded after the last copy queued from `host`; `None` before the first.
    copied: Option<CudaEvent>,
}

impl<T: DeviceCopy> PinnedBuffer<T> {
    /// Allocates `len` zeroed values of page-locked memory in `context`.
    pub fn new(context: &Arc<CudaContext>, len: usize) -> Result<Self, GpuError> {
        let host = PinnedHostBuffer::zeroed(context, len)
            .map_err(GpuError::driver("allocating pinned host memory"))?;
        Ok(Self {
            host: ManuallyDrop::new(host),
            copied: None,
        })
    }

    /// The number of values.
    pub fn len(&self) -> usize {
        self.host.len()
    }

    /// True when the buffer holds no values.
    pub fn is_empty(&self) -> bool {
        self.host.is_empty()
    }

    /// The values, to read. A queued copy only reads them, so no wait is needed.
    pub fn as_slice(&self) -> &[T] {
        self.host.as_slice()
    }

    /// The values, to write: waits first until the last copy queued from this buffer has run
    /// (the copy rule), which returns at once when it has.
    pub fn as_mut_slice(&mut self) -> Result<&mut [T], GpuError> {
        self.wait_for_copy()?;
        Ok(self.host.as_mut_slice())
    }

    /// Queues a copy of the whole buffer into the first [`len`](Self::len) values of `dst` on
    /// `stream`, records the event the next write waits for, and returns without waiting. Work
    /// queued on `stream` after this call sees the copied values. Refused
    /// ([`GpuError::CopyRange`]) when `dst` holds fewer values, and ([`GpuError::Driver`]) when
    /// `stream` or `dst` belongs to another context than the buffer.
    pub fn copy_to_device(
        &mut self,
        stream: &CudaStream,
        dst: &mut DeviceBuffer<T>,
    ) -> Result<(), GpuError> {
        crate::copy::check_prefix(self.len(), dst.len())?;
        if stream.context().as_ref() != self.host.context().as_ref() {
            return Err(GpuError::Driver {
                context: "copying pinned memory on a stream of another context",
                source: cuda_core::DriverError(
                    cuda_core::sys::cudaError_enum_CUDA_ERROR_INVALID_CONTEXT,
                ),
            });
        }
        // A copy from this buffer may still be queued. Reading the same bytes twice is harmless,
        // but the event recorded below must come after both copies: on another stream it would
        // not, so that stream first waits for the earlier copy's event.
        if let Some(previous) = &self.copied
            && !previous.query().unwrap_or(false)
        {
            stream.wait(previous).map_err(GpuError::driver(
                "ordering a pinned copy after the previous one",
            ))?;
        }
        // SAFETY: the contract of `copy_from_pinned_host_async`: `host` is not dropped, freed,
        // mutated or aliased until the copy has run. Mutation goes only through `as_mut_slice`,
        // and dropping through `Drop`, and both wait first for the event recorded just below,
        // which completes after the copy (same stream, recorded after it). `check_prefix` showed
        // `dst` holds at least `len` values, so the call does not panic; it refuses another
        // context itself.
        unsafe { dst.copy_from_pinned_host_async(stream, &self.host) }
            .map_err(GpuError::driver("queuing a copy from pinned memory"))?;
        let event = stream
            .record_event(None)
            .map_err(GpuError::driver("recording a pinned copy's event"));
        match event {
            Ok(event) => {
                self.copied = Some(event);
                Ok(())
            }
            Err(e) => {
                // No event marks the copy: wait for the stream, so a later write is safe.
                stream
                    .synchronize()
                    .map_err(GpuError::driver("synchronizing after a pinned copy"))?;
                self.copied = None;
                Err(e)
            }
        }
    }

    /// Waits until the last copy queued from this buffer has run.
    fn wait_for_copy(&mut self) -> Result<(), GpuError> {
        if let Some(event) = &self.copied {
            event
                .synchronize()
                .map_err(GpuError::driver("waiting for a pinned copy"))?;
        }
        self.copied = None;
        Ok(())
    }
}

impl<T: DeviceCopy> Drop for PinnedBuffer<T> {
    fn drop(&mut self) {
        if self.wait_for_copy().is_err() {
            // The driver may still read the memory: leak it rather than free it under the copy.
            return;
        }
        // SAFETY: `host` is dropped once, here, and not used after; no queued copy reads it (the
        // wait above returned, or no copy was ever queued).
        unsafe { ManuallyDrop::drop(&mut self.host) };
    }
}
