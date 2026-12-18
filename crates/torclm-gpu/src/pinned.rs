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
//!
//! Inside the crate, [`Staging`](crate::staging::Staging) queues several ranged copies from one
//! buffer and records one event after the last (`copy_bytes_to` or `copy_rows_to`, then
//! `record_copied`); until that event is recorded, the host writes only past the copied ranges
//! (`tail_mut`), and a wait with no event to wait for synchronizes the context. [`copy_prefix_from_device`] brings device
//! values back into the buffer (the logits of a step) and waits for them.
//!
//! [`copy_prefix_from_device`]: PinnedBuffer::copy_prefix_from_device

use std::mem::ManuallyDrop;
use std::ops::Range;
use std::sync::Arc;

use cuda_core::{
    CudaContext, CudaEvent, CudaStream, DeviceBuffer, DeviceCopy, IntoResult, PinnedHostBuffer,
    memory, sys,
};

use crate::GpuError;

/// `len` values of page-locked host memory, and the event of its last copy to the device.
pub struct PinnedBuffer<T: DeviceCopy> {
    /// Freed in `Drop` once no copy reads it, or leaked if that cannot be known.
    host: ManuallyDrop<PinnedHostBuffer<T>>,
    /// Recorded after the last copy queued from `host`; `None` before the first.
    copied: Option<CudaEvent>,
    /// Copies queued from `host` that no event marks yet (`copy_bytes_to` before
    /// `record_copied`): the stream they were queued on and the end of the furthest range.
    unrecorded: Option<(usize, usize)>,
}

impl<T: DeviceCopy> PinnedBuffer<T> {
    /// Allocates `len` zeroed values of page-locked memory in `context`.
    pub fn new(context: &Arc<CudaContext>, len: usize) -> Result<Self, GpuError> {
        let host = PinnedHostBuffer::zeroed(context, len)
            .map_err(GpuError::driver("allocating pinned host memory"))?;
        Ok(Self {
            host: ManuallyDrop::new(host),
            copied: None,
            unrecorded: None,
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
        // Ranged copies no event marks yet, on another stream: the event below would not cover
        // them, so wait for them first.
        if self
            .unrecorded
            .is_some_and(|(on, _)| on != stream.cu_stream() as usize)
        {
            self.wait_for_copy()?;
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
        // Marked before queuing: until an event follows the copy, a wait synchronizes.
        self.unrecorded = Some((stream.cu_stream() as usize, self.len()));
        // SAFETY: the contract of `copy_from_pinned_host_async`: `host` is not dropped, freed,
        // mutated or aliased until the copy has run. Mutation goes only through `as_mut_slice`,
        // `tail_mut` and `copy_prefix_from_device`, and dropping through `Drop`, and all wait
        // first for the event recorded just below, which completes after the copy (same
        // stream, recorded after it), or synchronize the context when no event could be
        // recorded (`unrecorded`, set above). `check_prefix` showed `dst` holds at least `len`
        // values, so the call does not panic; it refuses another context itself.
        let queued = unsafe { dst.copy_from_pinned_host_async(stream, &self.host) }
            .map_err(GpuError::driver("queuing a copy from pinned memory"));
        // Recorded even when the copy was refused: an earlier ranged copy may be queued.
        let recorded = self.record_copied(stream);
        queued.and(recorded)
    }

    /// Records the event the next write waits for, behind every copy queued from this buffer on
    /// `stream`. When the event cannot be recorded, waits for the stream instead (and, if that
    /// fails too, leaves the copies unmarked: the next wait synchronizes the context).
    pub(crate) fn record_copied(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        if self
            .unrecorded
            .is_some_and(|(on, _)| on != stream.cu_stream() as usize)
        {
            // The copies are on another stream: an event here would not follow them.
            return self.wait_for_copy();
        }
        match stream.record_event(None) {
            Ok(event) => {
                self.copied = Some(event);
                self.unrecorded = None;
                Ok(())
            }
            Err(e) => {
                // No event marks the copies: wait for the stream, so a later write is safe.
                stream
                    .synchronize()
                    .map_err(GpuError::driver("synchronizing after a pinned copy"))?;
                self.copied = None;
                self.unrecorded = None;
                Err(GpuError::driver("recording a pinned copy's event")(e))
            }
        }
    }

    /// Queues a copy of the bytes `src` of this buffer into the first `src.len()` bytes of
    /// `dst` on `stream`, without recording an event: the caller calls
    /// [`record_copied`](Self::record_copied) after its last copy, on the same stream. Until
    /// then the buffer's values up to the furthest copied byte are not written
    /// ([`tail_mut`](Self::tail_mut) refuses them). Refused ([`GpuError::CopyRange`], in bytes)
    /// when `src` is not inside the buffer or `dst` is shorter, and ([`GpuError::Driver`]) for a
    /// stream of another context, or of another stream than earlier unrecorded copies.
    pub(crate) fn copy_bytes_to<U: DeviceCopy>(
        &mut self,
        stream: &CudaStream,
        src: Range<usize>,
        dst: &mut DeviceBuffer<U>,
    ) -> Result<(), GpuError> {
        let bytes = src.len();
        let lease = self.prepare_copy(stream, src.start, (1, bytes, bytes), dst)?;
        let Some(lease) = lease else { return Ok(()) };
        // SAFETY: `prepare_copy` showed `src` lies inside the buffer (`bytes` readable bytes at
        // the source) and `dst` holds at least `bytes` bytes; the stream belongs to the bound
        // context, which pinned `host`. The host bytes stay unchanged and allocated until the
        // copy has run: `unrecorded` now covers them, so `tail_mut` refuses them, and
        // `as_mut_slice`, `copy_prefix_from_device` and `Drop` wait for the copy first (an event
        // once `record_copied` records one, the context otherwise). The lease keeps another
        // stream from `dst`'s allocation until the copy has run.
        let queued = unsafe {
            memory::memcpy_htod_async(
                dst.cu_deviceptr(),
                self.host.as_ptr().cast::<u8>().add(src.start),
                bytes,
                stream.cu_stream(),
            )
        };
        let retained = lease.retain_until_complete(stream);
        queued
            .and(retained)
            .map_err(GpuError::driver("queuing a ranged copy from pinned memory"))
    }

    /// [`copy_bytes_to`](Self::copy_bytes_to) for a matrix: `rows` rows of `row_bytes` bytes,
    /// packed in this buffer from byte `src_start`, into rows `pitch_bytes` apart at the start of
    /// `dst`, with one `cuMemcpy2DAsync`. The same refusals, and a row wider than the pitch.
    pub(crate) fn copy_rows_to<U: DeviceCopy>(
        &mut self,
        stream: &CudaStream,
        src_start: usize,
        (rows, row_bytes, pitch_bytes): (usize, usize, usize),
        dst: &mut DeviceBuffer<U>,
    ) -> Result<(), GpuError> {
        let lease = self.prepare_copy(stream, src_start, (rows, row_bytes, pitch_bytes), dst)?;
        let Some(lease) = lease else { return Ok(()) };
        let copy = sys::CUDA_MEMCPY2D {
            srcXInBytes: 0,
            srcY: 0,
            srcMemoryType: sys::CUmemorytype_enum_CU_MEMORYTYPE_HOST,
            // SAFETY: `prepare_copy` showed `src_start + rows * row_bytes` bytes lie inside the
            // buffer, so the offset stays inside the allocation.
            srcHost: unsafe { self.host.as_ptr().cast::<u8>().add(src_start) }.cast(),
            srcDevice: 0,
            srcArray: std::ptr::null_mut(),
            srcPitch: row_bytes,
            dstXInBytes: 0,
            dstY: 0,
            dstMemoryType: sys::CUmemorytype_enum_CU_MEMORYTYPE_DEVICE,
            dstHost: std::ptr::null_mut(),
            dstDevice: dst.cu_deviceptr(),
            dstArray: std::ptr::null_mut(),
            dstPitch: pitch_bytes,
            WidthInBytes: row_bytes,
            Height: rows,
        };
        // SAFETY: as in `copy_bytes_to`: `prepare_copy` showed the `rows * row_bytes` source
        // bytes lie inside the buffer and the `(rows - 1) * pitch_bytes + row_bytes` destination
        // bytes inside `dst`, with `row_bytes <= pitch_bytes`; the descriptor names exactly
        // those (host source, device destination, no arrays) and lives until the call returns,
        // which reads it before returning; the host bytes stay unchanged until the copy has run
        // (`unrecorded`), and the lease keeps another stream from `dst`.
        let queued = unsafe { sys::cuMemcpy2DAsync_v2(&copy, stream.cu_stream()).result() };
        let retained = lease.retain_until_complete(stream);
        queued.and(retained).map_err(GpuError::driver(
            "queuing a strided copy from pinned memory",
        ))
    }

    /// The checks of a copy of `rows` rows of `row_bytes` bytes, packed in this buffer from
    /// byte `src_start`, into rows `pitch_bytes` apart in `dst`; then, unless it copies nothing,
    /// the bound context, the copy marked unrecorded, and `dst` leased as written on `stream`.
    fn prepare_copy<U: DeviceCopy>(
        &mut self,
        stream: &CudaStream,
        src_start: usize,
        (rows, row_bytes, pitch_bytes): (usize, usize, usize),
        dst: &DeviceBuffer<U>,
    ) -> Result<Option<cuda_core::AllocationLease>, GpuError> {
        let too_big = GpuError::CopyRange {
            len: usize::MAX,
            available: dst.num_bytes(),
        };
        let src_end = rows
            .checked_mul(row_bytes)
            .and_then(|b| b.checked_add(src_start))
            .ok_or(too_big)?;
        crate::copy::check_prefix(src_end, std::mem::size_of_val(self.host.as_slice()))?;
        if row_bytes > pitch_bytes {
            return Err(GpuError::CopyRange {
                len: row_bytes,
                available: pitch_bytes,
            });
        }
        if rows == 0 || row_bytes == 0 {
            return Ok(None);
        }
        let dst_end = (rows - 1)
            .checked_mul(pitch_bytes)
            .and_then(|b| b.checked_add(row_bytes))
            .ok_or(GpuError::CopyRange {
                len: usize::MAX,
                available: dst.num_bytes(),
            })?;
        crate::copy::check_prefix(dst_end, dst.num_bytes())?;
        let on = stream.cu_stream() as usize;
        if stream.context().as_ref() != self.host.context().as_ref()
            || self.unrecorded.is_some_and(|(s, _)| s != on)
        {
            return Err(GpuError::Driver {
                context: "copying pinned memory on another stream or context",
                source: cuda_core::DriverError(
                    cuda_core::sys::cudaError_enum_CUDA_ERROR_INVALID_CONTEXT,
                ),
            });
        }
        let lease = dst
            .storage()
            .acquire(stream, true, false)
            .map_err(GpuError::driver("leasing a buffer for a pinned copy"))?;
        stream
            .context()
            .bind_to_thread()
            .map_err(GpuError::driver("binding the context"))?;
        // Marked before queuing: from here on a wait must assume the copy may run.
        let end = src_end.div_ceil(std::mem::size_of::<T>().max(1));
        let end = self.unrecorded.map_or(end, |(_, e)| e.max(end));
        self.unrecorded = Some((on, end));
        Ok(Some(lease))
    }

    /// The values from `from` to the end, to write: waits first for the last recorded copy, and
    /// refuses ([`GpuError::CopyRange`]) a start below a range an unrecorded copy still reads.
    pub(crate) fn tail_mut(&mut self, from: usize) -> Result<&mut [T], GpuError> {
        if let Some((_, end)) = self.unrecorded
            && from < end
        {
            return Err(GpuError::CopyRange {
                len: end,
                available: from,
            });
        }
        if let Some(event) = &self.copied {
            event
                .synchronize()
                .map_err(GpuError::driver("waiting for a pinned copy"))?;
            self.copied = None;
        }
        crate::copy::check_prefix(from, self.len())?;
        Ok(&mut self.host.as_mut_slice()[from..])
    }

    /// Copies the first `len` values of `src` into the start of this buffer on `stream`, waits
    /// for the stream, and returns them. Waits first for every copy queued from the buffer (the
    /// values are about to change). Refused ([`GpuError::CopyRange`]) when `len` is past the end
    /// of either, and ([`GpuError::Driver`]) for a stream of another context.
    pub fn copy_prefix_from_device(
        &mut self,
        stream: &CudaStream,
        src: &DeviceBuffer<T>,
        len: usize,
    ) -> Result<&[T], GpuError> {
        crate::copy::check_prefix(len, self.len())?;
        crate::copy::check_prefix(len, src.len())?;
        if stream.context().as_ref() != self.host.context().as_ref() {
            return Err(GpuError::Driver {
                context: "copying into pinned memory on a stream of another context",
                source: cuda_core::DriverError(
                    cuda_core::sys::cudaError_enum_CUDA_ERROR_INVALID_CONTEXT,
                ),
            });
        }
        self.wait_for_copy()?;
        if len == 0 || std::mem::size_of::<T>() == 0 {
            return Ok(&self.host.as_slice()[..len]);
        }
        let lease = src
            .storage()
            .acquire(stream, false, false)
            .map_err(GpuError::driver(
                "leasing a buffer for a copy to pinned memory",
            ))?;
        stream
            .context()
            .bind_to_thread()
            .map_err(GpuError::driver("binding the context"))?;
        // SAFETY: `check_prefix` showed both hold at least `len` values, so `len * size_of::<T>()`
        // bytes are readable at `src`'s start and writable at `host`'s; no copy from `host` is
        // queued (waited for above) and nothing reads or writes `host` until the synchronize
        // below returns (this method holds it mutably); the stream belongs to the bound context,
        // which pinned `host`. The lease marks `src` as read on this stream meanwhile.
        let queued = unsafe {
            memory::memcpy_dtoh_async(
                self.host.as_mut_ptr(),
                src.cu_deviceptr(),
                len * std::mem::size_of::<T>(),
                stream.cu_stream(),
            )
        };
        if let Err(e) = stream.synchronize() {
            // The driver may still be writing `host` and reading `src`: keep the lease, and mark
            // the buffer so the next wait (or its drop) synchronizes the context first.
            std::mem::forget(lease);
            self.unrecorded = Some((stream.cu_stream() as usize, self.len()));
            return Err(GpuError::driver(
                "synchronizing after a copy to pinned memory",
            )(e));
        }
        drop(lease);
        queued.map_err(GpuError::driver("copying device values to pinned memory"))?;
        Ok(&self.host.as_slice()[..len])
    }

    /// Waits until every copy queued from this buffer has run: its event, or, for copies no event
    /// marks, the whole context.
    fn wait_for_copy(&mut self) -> Result<(), GpuError> {
        if self.unrecorded.is_some() {
            self.host
                .context()
                .synchronize()
                .map_err(GpuError::driver("waiting for unmarked pinned copies"))?;
            self.unrecorded = None;
        }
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
