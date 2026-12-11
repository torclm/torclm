//! Copies between a file, pinned host memory and the arena.
//!
//! GB10 rule: every host-to-device copy synchronizes before the data is used, so each chunk is
//! followed by a stream synchronize (which also makes the staging buffer safe to refill).

use std::fs::File;

use cuda_core::{DeviceBuffer, DeviceCopy, memory};

use crate::{Arena, Gpu, GpuError, Region, Segment, Stager};

/// Bytes read and copied at a time, and the size of the pinned staging buffer: 256 MiB.
pub(crate) const CHUNK_BYTES: u64 = 256 << 20;

/// What a copy moved and how long it took.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CopyStats {
    /// Bytes copied.
    pub bytes: u64,
    /// Wall-clock seconds of the copy loop: reading the file included, the staging allocation not.
    pub seconds: f64,
    /// Of `seconds`, the time spent in `read` (file to pinned memory): from the page cache when
    /// the file is cached, from the disk when it is not.
    pub read_seconds: f64,
    /// Of `seconds`, the time spent in the host-to-device copy and its synchronize.
    pub copy_seconds: f64,
}

/// Billions of bytes per second for `bytes` moved in `seconds`; zero if no time passed.
pub fn gb_per_s(bytes: u64, seconds: f64) -> f64 {
    if seconds > 0.0 {
        bytes as f64 / 1e9 / seconds
    } else {
        0.0
    }
}

/// Reads `region.bytes` bytes of `file` starting at `offset` into `region`, in 256 MiB chunks
/// through one pinned staging buffer (allocated once per call). After each chunk the stream is
/// synchronized and the chunk's file pages are dropped from the page cache, so the weights are
/// not held in memory twice. A file shorter than the range is an error.
///
/// This is [`Stager::copy_segments`] with one segment: there is one copy loop.
pub fn copy_file_to_device(
    gpu: &Gpu,
    arena: &Arena,
    region: &Region,
    file: &File,
    offset: u64,
) -> Result<CopyStats, GpuError> {
    arena.check_region(region)?;
    let mut stager = Stager::new(gpu, region.bytes)?;
    stager.copy_segments(
        gpu,
        arena,
        file,
        &[Segment {
            file_offset: offset,
            region: *region,
        }],
    )
}

/// A failed read: a short file gets an error that says how long the file is.
pub(crate) fn read_error(
    file: &File,
    e: std::io::Error,
    at: u64,
    offset: u64,
    end: u64,
) -> GpuError {
    if e.kind() == std::io::ErrorKind::UnexpectedEof
        && let Ok(meta) = file.metadata()
    {
        return GpuError::FileTooShort {
            offset,
            requested: end - offset,
            file_len: meta.len(),
        };
    }
    GpuError::FileRead {
        offset: at,
        source: e,
    }
}

/// Copies `region` back to host memory and returns once the bytes are there. For checks.
pub fn copy_to_host(gpu: &Gpu, arena: &Arena, region: &Region) -> Result<Vec<u8>, GpuError> {
    arena.check_gpu(gpu)?;
    let device_start = arena.device_ptr(region)?;
    // `device_ptr` showed the region lies inside the arena, whose size fits `usize`.
    let len = usize::try_from(region.bytes).map_err(|_| GpuError::RegionOutsideArena {
        offset: region.offset,
        bytes: region.bytes,
        capacity: arena.capacity(),
    })?;
    let mut host = vec![0u8; len];
    if host.is_empty() {
        return Ok(host);
    }
    gpu.context()
        .bind_to_thread()
        .map_err(GpuError::driver("binding the context"))?;
    // SAFETY: `device_ptr` showed `region.bytes` device bytes are allocated at the source;
    // `host` has exactly that many writable bytes and is not touched until the synchronize
    // below returns; the stream belongs to the bound context.
    unsafe {
        memory::memcpy_dtoh_async(
            host.as_mut_ptr(),
            device_start,
            host.len(),
            gpu.stream().cu_stream(),
        )
    }
    .map_err(GpuError::driver("copying a region to the host"))?;
    gpu.stream()
        .synchronize()
        .map_err(GpuError::driver("synchronizing after the copy to the host"))?;
    Ok(host)
}

/// Copies the first `region.bytes` bytes of `src` into `region` and returns once they are there.
/// For checks that build weights on the device (a dequantized copy of an FP8 checkpoint): the
/// stream is synchronized before the copy (work queued on `src` is done) and after it.
/// `src` shorter than the region is [`GpuError::CopyRange`] (in bytes).
pub fn copy_buffer_to_region<T: DeviceCopy>(
    gpu: &Gpu,
    arena: &Arena,
    region: &Region,
    src: &DeviceBuffer<T>,
) -> Result<(), GpuError> {
    arena.check_gpu(gpu)?;
    let dst = arena.device_ptr(region)?;
    // `device_ptr` showed the region lies inside the arena, whose size fits `usize`.
    let len = usize::try_from(region.bytes).map_err(|_| GpuError::RegionOutsideArena {
        offset: region.offset,
        bytes: region.bytes,
        capacity: arena.capacity(),
    })?;
    check_prefix(len, src.num_bytes())?;
    if len == 0 {
        return Ok(());
    }
    gpu.context()
        .bind_to_thread()
        .map_err(GpuError::driver("binding the context"))?;
    gpu.stream().synchronize().map_err(GpuError::driver(
        "synchronizing before a copy into a region",
    ))?;
    // SAFETY: `device_ptr` showed `region.bytes` device bytes are allocated at `dst`, and `src`
    // holds at least that many (`check_prefix`); the two are different allocations (`src` is a
    // buffer, not a view of this arena: a view's storage would alias, and the driver copies
    // identical ranges harmlessly, overlapping ones are not made here). The stream is idle
    // (synchronized above), so no launch through a tracked handle is in flight on either side,
    // and the synchronize below returns before any is queued: the raw copy obeys the arena's
    // access-exclusion contract (`Arena::view_as`), like the host-to-device copies. The bytes
    // written are valid as any `T` a view may later read (`AnyBitPattern`).
    unsafe { memory::memcpy_dtod_async(dst, src.cu_deviceptr(), len, gpu.stream().cu_stream()) }
        .map_err(GpuError::driver("copying a buffer into a region"))?;
    gpu.stream()
        .synchronize()
        .map_err(GpuError::driver("synchronizing after a copy into a region"))
}

/// Refuses a prefix of `len` elements of a buffer that holds `available`.
pub(crate) fn check_prefix(len: usize, available: usize) -> Result<(), GpuError> {
    if len > available {
        return Err(GpuError::CopyRange { len, available });
    }
    Ok(())
}

/// Copies the first `len` elements of `buffer` to host memory and returns once they are there
/// (the stream is synchronized). Only those elements cross the bus: a ranged read of a buffer
/// of which a step filled a part. `len` past the end of the buffer is [`GpuError::CopyRange`].
pub fn buffer_prefix_to_host<T: DeviceCopy>(
    gpu: &Gpu,
    buffer: &DeviceBuffer<T>,
    len: usize,
) -> Result<Vec<T>, GpuError> {
    check_prefix(len, buffer.len())?;
    let mut host = Vec::<T>::with_capacity(len);
    if len == 0 || std::mem::size_of::<T>() == 0 {
        // SAFETY: nothing is written; zero elements, or zero-sized values with no bytes.
        unsafe { host.set_len(len) };
        return Ok(host);
    }
    // The lease marks the buffer as read on this stream until the copy is done, as
    // `DeviceBuffer::to_host_vec` does.
    let lease = buffer
        .storage()
        .acquire(gpu.stream(), false, false)
        .map_err(GpuError::driver(
            "leasing the buffer for a copy to the host",
        ))?;
    gpu.context()
        .bind_to_thread()
        .map_err(GpuError::driver("binding the context"))?;
    // SAFETY: `check_prefix` showed the buffer holds at least `len` elements, so
    // `len * size_of::<T>()` device bytes are readable at its start; `host` has capacity for
    // exactly that many bytes and is not read until the synchronize below returns; the stream
    // belongs to the context the buffer was allocated in.
    let submitted = unsafe {
        memory::memcpy_dtoh_async(
            host.as_mut_ptr(),
            buffer.cu_deviceptr(),
            len * std::mem::size_of::<T>(),
            gpu.stream().cu_stream(),
        )
    };
    if let Err(e) = gpu.stream().synchronize() {
        // The driver may still be writing into `host` and reading the buffer: leak both rather
        // than free them under the copy.
        std::mem::forget((host, lease));
        return Err(GpuError::driver("synchronizing after the copy to the host")(e));
    }
    drop(lease);
    submitted.map_err(GpuError::driver("copying a buffer prefix to the host"))?;
    // SAFETY: the copy completed and wrote `len` elements of a `DeviceCopy` type (plain bytes).
    unsafe { host.set_len(len) };
    Ok(host)
}

/// Tells the kernel the page cache may drop `len` bytes of `file` from `offset`. A hint: if the
/// file system ignores or refuses it, the copy is still correct, so the result is not an error.
pub(crate) fn drop_cached_pages(file: &File, offset: u64, len: u64) {
    let _ = rustix::fs::fadvise(
        file,
        offset,
        std::num::NonZeroU64::new(len),
        rustix::fs::Advice::DontNeed,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_copy_refuses_past_the_end() {
        assert!(matches!(
            check_prefix(10, 9),
            Err(GpuError::CopyRange {
                len: 10,
                available: 9
            })
        ));
        assert!(check_prefix(9, 9).is_ok());
        assert!(check_prefix(0, 0).is_ok());
    }
}
