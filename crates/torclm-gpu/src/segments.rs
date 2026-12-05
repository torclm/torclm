//! Scattering one file into many regions with one read stream.
//!
//! A checkpoint file holds many tensors back to back, but each must start at its own aligned
//! device region. [`Stager::copy_segments`] reads the file once, in chunks, through one pinned
//! staging buffer, and copies each chunk's bytes to the regions they belong to. Same GB10 rule as
//! [`crate::copy_file_to_device`] (which is this with one segment): the stream is synchronized after every chunk, before the
//! staging buffer is refilled.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use cuda_core::{CudaContext, PinnedHostBuffer, memory};

use crate::copy::{CHUNK_BYTES, CopyStats, drop_cached_pages, read_error};
use crate::{Arena, Gpu, GpuError, Region};

/// `region.bytes` bytes of a file, starting at `file_offset`, destined for `region`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    /// Where the bytes start in the file.
    pub file_offset: u64,
    /// Where they go. Its `bytes` is the length of the segment.
    pub region: Region,
}

/// The part of one chunk that belongs to one segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Piece {
    /// Index into the segment list.
    segment: usize,
    /// Where the piece starts in the staging buffer.
    staging_at: u64,
    /// Where the piece starts inside the segment's region.
    region_at: u64,
    len: u64,
}

/// Checks the segments (non-empty ones kept) are in file order without overlap and returns them
/// with the file span they cover, `start..end`. Offsets are checked 64-bit sums.
fn validate(segments: &[Segment]) -> Result<(Vec<Segment>, u64, u64), GpuError> {
    let mut kept = Vec::with_capacity(segments.len());
    let mut previous_end = 0u64;
    for segment in segments.iter().filter(|s| s.region.bytes > 0) {
        let end = segment
            .file_offset
            .checked_add(segment.region.bytes)
            .ok_or(GpuError::FileRangeOverflow {
                offset: segment.file_offset,
                bytes: segment.region.bytes,
            })?;
        if segment.file_offset < previous_end {
            return Err(GpuError::InvalidSegments {
                detail: format!(
                    "the segment at file offset {} starts before the previous one ends ({previous_end})",
                    segment.file_offset
                ),
            });
        }
        previous_end = end;
        kept.push(*segment);
    }
    let start = kept.first().map_or(0, |s| s.file_offset);
    Ok((kept, start, previous_end))
}

/// The pieces of the file chunk `chunk_start..chunk_end` and the segments they go to. `first` is
/// the index of the first segment that may still overlap; it moves forward as chunks pass.
fn pieces(segments: &[Segment], first: &mut usize, chunk_start: u64, chunk_end: u64) -> Vec<Piece> {
    // Segments are validated, so their ends do not overflow.
    while *first < segments.len()
        && segments[*first].file_offset + segments[*first].region.bytes <= chunk_start
    {
        *first += 1;
    }
    let mut out = Vec::new();
    for (i, segment) in segments.iter().enumerate().skip(*first) {
        if segment.file_offset >= chunk_end {
            break;
        }
        let from = segment.file_offset.max(chunk_start);
        let to = (segment.file_offset + segment.region.bytes).min(chunk_end);
        out.push(Piece {
            segment: i,
            staging_at: from - chunk_start,
            region_at: from - segment.file_offset,
            len: to - from,
        });
    }
    out
}

/// Issues the copies of one chunk, then synchronizes. If an issue fails, the copies already
/// issued may still be reading the staging buffer, so the stream is synchronized (best effort;
/// the issue error is the one reported) before the error is returned.
fn issue_then_synchronize<E>(
    pieces: &[Piece],
    mut issue: impl FnMut(&Piece) -> Result<(), E>,
    mut synchronize: impl FnMut() -> Result<(), E>,
) -> Result<(), E> {
    for piece in pieces {
        if let Err(e) = issue(piece) {
            let _ = synchronize();
            return Err(e);
        }
    }
    synchronize()
}

/// One pinned staging buffer, reused for every file of a load.
pub struct Stager {
    /// The context the pinned buffer was allocated in: copies are refused for any other.
    context: Arc<CudaContext>,
    staging: PinnedHostBuffer<u8>,
}

impl Stager {
    /// Allocates a staging buffer of `min(bytes, 256 MiB)` bytes (at least one).
    pub fn new(gpu: &Gpu, bytes: u64) -> Result<Stager, GpuError> {
        let len = bytes.clamp(1, CHUNK_BYTES);
        let staging = PinnedHostBuffer::<u8>::zeroed(gpu.context(), len as usize)
            .map_err(GpuError::driver("allocating the pinned staging buffer"))?;
        Ok(Stager {
            context: gpu.context().clone(),
            staging,
        })
    }

    /// Reads the file range covered by `segments` (sorted by `file_offset`, not overlapping) in
    /// chunks and copies each segment's bytes to its region. Bytes between segments are read and
    /// dropped. Every region must lie inside `arena`. Nothing is copied if the segments or
    /// regions are invalid; a short file is reported as [`GpuError::FileTooShort`].
    pub fn copy_segments(
        &mut self,
        gpu: &Gpu,
        arena: &Arena,
        file: &File,
        segments: &[Segment],
    ) -> Result<CopyStats, GpuError> {
        self.copy_segments_with(gpu, arena, file, segments, &mut |_| {})
    }

    /// [`Stager::copy_segments`], telling `progress` after each chunk how many bytes of the
    /// file range that chunk covered (the chunk's size: at most 256 MiB).
    pub fn copy_segments_with(
        &mut self,
        gpu: &Gpu,
        arena: &Arena,
        file: &File,
        segments: &[Segment],
        progress: &mut dyn FnMut(u64),
    ) -> Result<CopyStats, GpuError> {
        if !Arc::ptr_eq(&self.context, gpu.context()) {
            return Err(GpuError::StagerFromAnotherGpu);
        }
        arena.check_gpu(gpu)?;
        let (segments, span_start, span_end) = validate(segments)?;
        for segment in &segments {
            arena.check_region(&segment.region)?;
        }
        let total: u64 = segments.iter().map(|s| s.region.bytes).sum();
        if segments.is_empty() {
            return Ok(CopyStats {
                bytes: 0,
                seconds: 0.0,
                read_seconds: 0.0,
                copy_seconds: 0.0,
            });
        }
        gpu.context()
            .bind_to_thread()
            .map_err(GpuError::driver("binding the context"))?;
        let stream = gpu.stream();
        let capacity = self.staging.len() as u64;

        let started = Instant::now();
        let (mut read_time, mut copy_time) = (Duration::ZERO, Duration::ZERO);
        let (mut at, mut first) = (span_start, 0usize);
        while at < span_end {
            let n = (span_end - at).min(capacity);
            let read_started = Instant::now();
            file.read_exact_at(&mut self.staging.as_mut_slice()[..n as usize], at)
                .map_err(|e| read_error(file, e, at, span_start, span_end))?;
            read_time += read_started.elapsed();
            let copy_started = Instant::now();
            let staging = &self.staging;
            issue_then_synchronize(
                &pieces(&segments, &mut first, at, at + n),
                |piece| {
                    let segment = &segments[piece.segment];
                    let device = arena.device_ptr(&segment.region)? + piece.region_at;
                    let source = &staging.as_slice()[piece.staging_at as usize..];
                    // SAFETY: `check_region` showed the region lies inside the arena, and
                    // `region_at + len <= region.bytes`, so `len` bytes at `device` are allocated;
                    // `source` holds at least `len` bytes (`staging_at + len <= n`). The staging
                    // buffer is borrowed here, so this call cannot drop it, and nothing writes it
                    // until `issue_then_synchronize` has synchronized the stream: it does so
                    // after the last piece and also on any error before returning, so no copy
                    // issued here can still be reading the buffer when the caller regains it.
                    // The stream belongs to the context bound above.
                    unsafe {
                        memory::memcpy_htod_async(
                            device,
                            source.as_ptr(),
                            piece.len as usize,
                            stream.cu_stream(),
                        )
                    }
                    .map_err(GpuError::driver("copying a piece to the device"))
                },
                || {
                    stream
                        .synchronize()
                        .map_err(GpuError::driver("synchronizing after a chunk"))
                },
            )?;
            copy_time += copy_started.elapsed();
            drop_cached_pages(file, at, n);
            at += n;
            progress(n);
        }
        Ok(CopyStats {
            bytes: total,
            seconds: started.elapsed().as_secs_f64(),
            read_seconds: read_time.as_secs_f64(),
            copy_seconds: copy_time.as_secs_f64(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(file_offset: u64, offset: u64, bytes: u64) -> Segment {
        Segment {
            file_offset,
            region: Region { offset, bytes },
        }
    }

    #[test]
    fn a_segment_spanning_chunks_is_split_with_matching_offsets() {
        let segments = [seg(10, 0, 100), seg(110, 256, 5)];
        let mut first = 0;
        let a = pieces(&segments, &mut first, 0, 50);
        assert_eq!(
            a,
            [Piece {
                segment: 0,
                staging_at: 10,
                region_at: 0,
                len: 40
            }]
        );
        let b = pieces(&segments, &mut first, 50, 112);
        assert_eq!(b.len(), 2);
        assert_eq!(
            b[0],
            Piece {
                segment: 0,
                staging_at: 0,
                region_at: 40,
                len: 60
            }
        );
        assert_eq!(
            b[1],
            Piece {
                segment: 1,
                staging_at: 60,
                region_at: 0,
                len: 2
            }
        );
        let c = pieces(&segments, &mut first, 112, 200);
        assert_eq!(
            c,
            [Piece {
                segment: 1,
                staging_at: 0,
                region_at: 2,
                len: 3
            }]
        );
        assert_eq!(first, 1);
    }

    #[test]
    fn a_failed_issue_synchronizes_before_the_error_is_returned() {
        let ps: Vec<Piece> = (0..4)
            .map(|i| Piece {
                segment: i,
                staging_at: 0,
                region_at: 0,
                len: 1,
            })
            .collect();
        let log = std::cell::RefCell::new(Vec::new());
        let result = issue_then_synchronize(
            &ps,
            |p| {
                log.borrow_mut().push(format!("issue {}", p.segment));
                if p.segment == 2 {
                    Err("issue failed")
                } else {
                    Ok(())
                }
            },
            || {
                log.borrow_mut().push("sync".to_string());
                Err("sync failed too")
            },
        );
        // The issue error wins, the later pieces are not issued, and the sync came after the
        // last issued copy.
        assert_eq!(result, Err("issue failed"));
        assert_eq!(*log.borrow(), ["issue 0", "issue 1", "issue 2", "sync"]);
    }

    #[test]
    fn success_synchronizes_once_after_every_piece() {
        let ps = [Piece {
            segment: 0,
            staging_at: 0,
            region_at: 0,
            len: 1,
        }; 3];
        let log = std::cell::RefCell::new(Vec::new());
        let result: Result<(), ()> = issue_then_synchronize(
            &ps,
            |_| {
                log.borrow_mut().push("issue");
                Ok(())
            },
            || {
                log.borrow_mut().push("sync");
                Ok(())
            },
        );
        assert!(result.is_ok());
        assert_eq!(*log.borrow(), ["issue", "issue", "issue", "sync"]);
    }

    #[test]
    fn bytes_between_segments_belong_to_no_piece() {
        let segments = [seg(0, 0, 3), seg(8, 256, 1)];
        let mut first = 0;
        let p = pieces(&segments, &mut first, 0, 16);
        assert_eq!(p.iter().map(|p| p.len).sum::<u64>(), 4);
    }

    #[test]
    fn overlapping_or_unsorted_segments_are_refused() {
        assert!(matches!(
            validate(&[seg(0, 0, 10), seg(5, 256, 10)]),
            Err(GpuError::InvalidSegments { .. })
        ));
        assert!(matches!(
            validate(&[seg(10, 0, 1), seg(0, 256, 1)]),
            Err(GpuError::InvalidSegments { .. })
        ));
    }

    #[test]
    fn offset_overflow_is_refused_and_empty_segments_are_dropped() {
        assert!(matches!(
            validate(&[seg(u64::MAX, 0, 2)]),
            Err(GpuError::FileRangeOverflow { .. })
        ));
        let (kept, start, end) = validate(&[seg(7, 0, 0), seg(9, 0, 4)]).unwrap();
        assert_eq!((kept.len(), start, end), (1, 9, 13));
    }

    #[test]
    fn offsets_past_4_gib_survive() {
        let big = 5u64 << 30;
        let (_, start, end) = validate(&[seg(big, 0, 3), seg(big + 3, 256, 1)]).unwrap();
        assert_eq!((start, end), (big, big + 4));
        let mut first = 0;
        let p = pieces(&[seg(big, 0, 3)], &mut first, big - 1, big + 10);
        assert_eq!(
            p[0],
            Piece {
                segment: 0,
                staging_at: 1,
                region_at: 0,
                len: 3
            }
        );
    }
}
