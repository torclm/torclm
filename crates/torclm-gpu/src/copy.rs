//! Copies between a file, pinned host memory and the arena.
//!
//! GB10 rule: every host-to-device copy synchronizes before the data is used, so each chunk is
//! followed by a stream synchronize (which also makes the staging buffer safe to refill).

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::time::{Duration, Instant};

use cuda_core::{PinnedHostBuffer, memory};

use crate::{Arena, Gpu, GpuError, Region};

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

/// Reads `region.bytes` bytes of `file` starting at `offset` into `region`, in 256 MiB chunks
/// through one pinned staging buffer (allocated once per call). After each chunk the stream is
/// synchronized and the chunk's file pages are dropped from the page cache, so the weights are
/// not held in memory twice. A file shorter than the range is an error.
pub fn copy_file_to_device(
    gpu: &Gpu,
    arena: &Arena,
    region: &Region,
    file: &File,
    offset: u64,
) -> Result<CopyStats, GpuError> {
    arena.check_region(region)?;
    // Checked once: every `offset + done` below is at most `end`, so none can overflow.
    let end = offset
        .checked_add(region.bytes)
        .ok_or(GpuError::FileRangeOverflow {
            offset,
            bytes: region.bytes,
        })?;
    if region.bytes == 0 {
        return Ok(CopyStats {
            bytes: 0,
            seconds: 0.0,
            read_seconds: 0.0,
            copy_seconds: 0.0,
        });
    }
    let context = gpu.context();
    let stream = gpu.stream();
    let device_start = arena.device_ptr(region)?;
    let chunk = region.bytes.min(CHUNK_BYTES);
    let mut staging = PinnedHostBuffer::<u8>::zeroed(context, chunk as usize)
        .map_err(GpuError::driver("allocating the pinned staging buffer"))?;
    context
        .bind_to_thread()
        .map_err(GpuError::driver("binding the context"))?;

    // The timer starts after the staging buffer is allocated and zero-filled: it measures the copy.
    let started = Instant::now();
    let (mut read_time, mut copy_time) = (Duration::ZERO, Duration::ZERO);
    let mut done = 0u64;
    while done < region.bytes {
        let n = (region.bytes - done).min(chunk);
        let at = offset + done;
        let read_started = Instant::now();
        file.read_exact_at(&mut staging.as_mut_slice()[..n as usize], at)
            .map_err(|e| read_error(file, e, at, offset, end))?;
        read_time += read_started.elapsed();
        let copy_started = Instant::now();
        // SAFETY: `check_region` showed `region` lies inside the arena, so `done + n <=
        // region.bytes` bytes at `device_start + done` are allocated; `staging` holds `n`
        // readable bytes and is neither dropped nor written until the synchronize below
        // returns; `stream` belongs to the context bound above.
        unsafe {
            memory::memcpy_htod_async(
                device_start + done,
                staging.as_ptr(),
                n as usize,
                stream.cu_stream(),
            )
        }
        .map_err(GpuError::driver("copying a chunk to the device"))?;
        stream
            .synchronize()
            .map_err(GpuError::driver("synchronizing after a chunk"))?;
        copy_time += copy_started.elapsed();
        drop_cached_pages(file, at, n);
        done += n;
    }
    Ok(CopyStats {
        bytes: region.bytes,
        seconds: started.elapsed().as_secs_f64(),
        read_seconds: read_time.as_secs_f64(),
        copy_seconds: copy_time.as_secs_f64(),
    })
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
