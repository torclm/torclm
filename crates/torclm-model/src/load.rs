//! Loading a checkpoint's weights into an arena of device memory.
//!
//! Every tensor gets its own region of the arena, named after the tensor and starting at a
//! multiple of 256 bytes, whatever the tensor's offset in its file. Each file is read once, front
//! to back, in chunks through one pinned staging buffer shared by the whole load; every chunk's
//! bytes are copied to the regions they belong to ([`Stager::copy_segments`]). The arena space
//! needed is [`Checkpoint::device_bytes`]: each tensor's size rounded up to 256 bytes, summed.
//!
//! Files are validated by [`Checkpoint::open`] and opened again here. A file that changed in
//! between is caught by the copy's short-read check, but only after the arena has been allocated
//! for it: the caller drops the arena on error.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use torclm_gpu::{Arena, ArenaError, Gpu, Region, Segment, Stager};

use crate::checkpoint::open_regular;
use crate::{Checkpoint, LoadError, TensorInfo};

/// Where each tensor of a loaded checkpoint lives in the arena.
#[derive(Debug, Clone)]
pub struct WeightMap {
    /// Every tensor by name, with its device region and its description. Each region starts at a
    /// multiple of 256 bytes.
    pub entries: BTreeMap<String, (Region, TensorInfo)>,
}

/// What a load moved and how long it took.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoadStats {
    /// Bytes copied to the device.
    pub bytes: u64,
    /// Wall-clock seconds of the whole load: opening files, staging allocation, reads, copies.
    pub seconds: f64,
    /// Of the copy loops, seconds spent reading files into pinned memory.
    pub read_seconds: f64,
    /// Of the copy loops, seconds spent copying pinned memory to the device (with synchronize).
    pub copy_seconds: f64,
}

/// What to copy out of one file.
#[derive(Debug, PartialEq, Eq)]
struct FileJob {
    file: PathBuf,
    segments: Vec<Segment>,
}

/// Where every tensor goes, and what to copy out of each file.
type Placement = (BTreeMap<String, (Region, TensorInfo)>, Vec<FileJob>);

/// Gives every tensor a region through `alloc` (files in path order, tensors in file order) and
/// returns the placements and, per file, the segments to copy. Touches no GPU.
fn place(
    ckpt: &Checkpoint,
    mut alloc: impl FnMut(&str, u64) -> Result<Region, ArenaError>,
) -> Result<Placement, ArenaError> {
    let mut all: Vec<&TensorInfo> = ckpt.tensors.values().collect();
    all.sort_by(|a, b| (&a.file, a.offset).cmp(&(&b.file, b.offset)));
    let mut entries = BTreeMap::new();
    let mut jobs: Vec<FileJob> = Vec::new();
    for tensor in all {
        let region = alloc(&tensor.name, tensor.bytes)?;
        if jobs.last().is_none_or(|job| job.file != tensor.file) {
            jobs.push(FileJob {
                file: tensor.file.clone(),
                segments: Vec::new(),
            });
        }
        if let Some(job) = jobs.last_mut() {
            job.segments.push(Segment {
                file_offset: tensor.offset,
                region,
            });
        }
        entries.insert(tensor.name.clone(), (region, tensor.clone()));
    }
    Ok((entries, jobs))
}

/// Copies every tensor of `ckpt` into `arena`, one 256-aligned region each, reading each file
/// once. Returns where each tensor ended up.
pub fn load(
    ckpt: &Checkpoint,
    gpu: &Gpu,
    arena: &mut Arena,
) -> Result<(WeightMap, LoadStats), LoadError> {
    load_with_progress(ckpt, gpu, arena, &mut |_, _| {})
}

/// [`load`], calling `progress(done, total)` after each chunk copied (at most 256 MiB), with the
/// bytes copied so far and the checkpoint's total, so a caller can show how far a long load is.
/// `done` never exceeds `total` and reaches it when the load ends.
pub fn load_with_progress(
    ckpt: &Checkpoint,
    gpu: &Gpu,
    arena: &mut Arena,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<(WeightMap, LoadStats), LoadError> {
    let started = Instant::now();
    let (entries, jobs) = place(ckpt, |name, bytes| arena.alloc(name, bytes))?;
    let mut stats = LoadStats {
        bytes: 0,
        seconds: 0.0,
        read_seconds: 0.0,
        copy_seconds: 0.0,
    };
    if !jobs.is_empty() {
        // One staging buffer for the whole load, as large as the largest chunk it will need.
        let total = ckpt.total_bytes();
        let mut stager = Stager::new(gpu, total)?;
        let mut done = 0u64;
        for job in &jobs {
            let file = open_regular(&job.file)?;
            let copied =
                stager.copy_segments_with(gpu, arena, &file, &job.segments, &mut |chunk| {
                    done = done.saturating_add(chunk).min(total);
                    progress(done, total);
                })?;
            stats.bytes += copied.bytes;
            stats.read_seconds += copied.read_seconds;
            stats.copy_seconds += copied.copy_seconds;
        }
        if done < total {
            // Bytes between tensors are read but not copied: the last report is the whole.
            progress(total, total);
        }
    }
    stats.seconds = started.elapsed().as_secs_f64();
    Ok((WeightMap { entries }, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Dtype;
    use torclm_gpu::{ArenaLayout, padded_size};

    fn tensor(name: &str, file: &str, offset: u64, bytes: u64) -> TensorInfo {
        TensorInfo {
            name: name.to_string(),
            dtype: Dtype::U8,
            shape: vec![bytes],
            file: PathBuf::from(file),
            offset,
            bytes,
        }
    }

    fn checkpoint(tensors: Vec<TensorInfo>) -> Checkpoint {
        Checkpoint {
            dir: PathBuf::from("."),
            tensors: tensors.into_iter().map(|t| (t.name.clone(), t)).collect(),
        }
    }

    fn odd_checkpoint() -> Checkpoint {
        // Odd sizes back to back in one file, names not in file order, plus a second file.
        checkpoint(vec![
            tensor("z", "a.st", 100, 3),
            tensor("a", "a.st", 103, 1),
            tensor("m", "a.st", 104, 1000),
            tensor("q", "b.st", 50, 5),
        ])
    }

    #[test]
    fn every_region_is_256_aligned_and_sized_by_its_tensor() {
        let ckpt = odd_checkpoint();
        let mut layout = ArenaLayout::new(ckpt.device_bytes());
        let (entries, _) = place(&ckpt, |n, b| layout.alloc(n, b)).unwrap();
        assert_eq!(entries.len(), 4);
        for (name, (region, info)) in &entries {
            assert_eq!(region.offset % 256, 0, "{name}");
            assert_eq!(region.bytes, info.bytes, "{name}");
        }
        // No two regions overlap, and the planned size is exactly enough.
        let mut spans: Vec<_> = entries.values().map(|(r, _)| (r.offset, r.bytes)).collect();
        spans.sort();
        assert!(spans.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0));
    }

    #[test]
    fn device_bytes_is_the_padded_sum() {
        let ckpt = odd_checkpoint();
        assert_eq!(ckpt.device_bytes(), 256 + 256 + 1024 + 256);
        assert_eq!(ckpt.device_bytes(), padded_size([3, 1, 1000, 5]).unwrap());
        // The padded sum is an upper bound; the real need is the end of the last region.
        let mut layout = ArenaLayout::new(1541);
        assert!(place(&ckpt, |n, b| layout.alloc(n, b)).is_ok());
        let mut layout = ArenaLayout::new(1540);
        assert!(place(&ckpt, |n, b| layout.alloc(n, b)).is_err());
    }

    #[test]
    fn segments_are_per_file_in_file_order() {
        let ckpt = odd_checkpoint();
        let mut layout = ArenaLayout::new(ckpt.device_bytes());
        let (_, jobs) = place(&ckpt, |n, b| layout.alloc(n, b)).unwrap();
        assert_eq!(jobs.len(), 2);
        let offsets: Vec<u64> = jobs[0].segments.iter().map(|s| s.file_offset).collect();
        assert_eq!(offsets, [100, 103, 104]);
        assert_eq!(jobs[1].segments.len(), 1);
    }

    #[test]
    fn offsets_past_4_gib_are_not_truncated() {
        let big = 5u64 << 30;
        let ckpt = checkpoint(vec![
            tensor("a", "a.st", 64, big),
            tensor("b", "a.st", 64 + big, 8),
        ]);
        let mut layout = ArenaLayout::new(ckpt.device_bytes());
        let (entries, jobs) = place(&ckpt, |n, b| layout.alloc(n, b)).unwrap();
        assert_eq!(jobs[0].segments[1].file_offset, 64 + big);
        assert_eq!(entries["b"].0.offset, big);
    }
}
