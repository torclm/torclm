//! Loading a checkpoint's weights into an arena of device memory.
//!
//! Every tensor gets its own region of the arena, named after the tensor and starting at a
//! multiple of 256 bytes, whatever the tensor's offset in its file; except the members of a
//! fused weight ([`crate::FusedWeight`]), which share one such region, back to back in the order
//! the fused weight names them. Each file is read once, front to back, in chunks through one
//! pinned staging buffer shared by the whole load; every chunk's bytes are copied to the regions
//! they belong to ([`Stager::copy_segments`]). The arena space needed is at most
//! [`Checkpoint::device_bytes`]: each tensor's size rounded up to 256 bytes, summed.
//!
//! Files are validated by [`Checkpoint::open`] and opened again here. A file that changed in
//! between is caught by the copy's short-read check, but only after the arena has been allocated
//! for it: the caller drops the arena on error.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use torclm_gpu::{Arena, ArenaError, Gpu, Region, Segment, Stager};

use crate::checkpoint::{check_host, open_regular};
use crate::fused::check_fused;
use crate::{Checkpoint, LoadError, TensorInfo};

/// Where each tensor of a loaded checkpoint lives in the arena.
#[derive(Debug, Clone)]
pub struct WeightMap {
    /// Every tensor by name, with its device region and its description. Each region starts at a
    /// multiple of 256 bytes, except a fused weight's members after its first, which start where
    /// the previous member ends.
    pub entries: BTreeMap<String, (Region, TensorInfo)>,
    /// Every fused weight by name: one region holding its members back to back, starting at a
    /// multiple of 256 bytes.
    pub fused: BTreeMap<String, Region>,
    /// The host tensors ([`Checkpoint::host`]) by name: not on the device; the family reads them
    /// when it binds ([`TensorInfo::read_bytes`]).
    pub host: BTreeMap<String, TensorInfo>,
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

/// Where every tensor goes, where every fused weight is, and what to copy out of each file.
struct Placement {
    entries: BTreeMap<String, (Region, TensorInfo)>,
    fused: BTreeMap<String, Region>,
    host: BTreeMap<String, TensorInfo>,
    jobs: Vec<FileJob>,
}

/// Gives every tensor a region through `alloc` (files in path order, tensors in file order) and
/// returns the placements and, per file, the segments to copy. A fused weight's region is
/// allocated when its first member in file order is reached, sized for all its members; each
/// member is placed at the sum of the sizes of the members named before it. Host tensors get no
/// region and nothing is copied for them. Touches no GPU.
fn place(
    ckpt: &Checkpoint,
    mut alloc: impl FnMut(&str, u64) -> Result<Region, ArenaError>,
) -> Result<Placement, LoadError> {
    check_fused(ckpt, &ckpt.fused)?;
    check_host(ckpt)?;
    // Each member's fused weight and byte offset inside it, and each fused weight's size.
    let mut member_of: BTreeMap<&str, (usize, u64)> = BTreeMap::new();
    let mut sizes = Vec::with_capacity(ckpt.fused.len());
    for (index, weight) in ckpt.fused.iter().enumerate() {
        let mut at = 0u64;
        for member in &weight.members {
            member_of.insert(member, (index, at));
            // check_fused found every member in the checkpoint.
            let bytes = ckpt.tensors.get(member).map_or(0, |t| t.bytes);
            at = at
                .checked_add(bytes)
                .ok_or_else(|| LoadError::FusedWeight {
                    name: weight.name.clone(),
                    detail: "its size overflows".to_string(),
                })?;
        }
        sizes.push(at);
    }
    let mut regions: Vec<Option<Region>> = vec![None; ckpt.fused.len()];
    let mut all: Vec<&TensorInfo> = ckpt.loaded().collect();
    all.sort_by(|a, b| (&a.file, a.offset).cmp(&(&b.file, b.offset)));
    let mut entries = BTreeMap::new();
    let mut jobs: Vec<FileJob> = Vec::new();
    for tensor in all {
        if tensor.inverted {
            return Err(LoadError::CompressedTensors {
                tensor: tensor.name.clone(),
                detail: "an inverted global scale is read on the host, never loaded".to_string(),
            });
        }
        let region = match member_of.get(tensor.name.as_str()) {
            None => alloc(&tensor.name, tensor.bytes)?,
            Some(&(index, at)) => {
                let base = match regions[index] {
                    Some(base) => base,
                    None => *regions[index].insert(alloc(&ckpt.fused[index].name, sizes[index])?),
                };
                Region {
                    offset: base.offset + at,
                    bytes: tensor.bytes,
                }
            }
        };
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
    let fused = ckpt
        .fused
        .iter()
        .zip(regions)
        .filter_map(|(weight, region)| Some((weight.name.clone(), region?)))
        .collect();
    let host = ckpt
        .host
        .iter()
        .filter_map(|name| Some((name.clone(), ckpt.tensors.get(name)?.clone())))
        .collect();
    Ok(Placement {
        entries,
        fused,
        host,
        jobs,
    })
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
    let Placement {
        entries,
        fused,
        host,
        jobs,
    } = place(ckpt, |name, bytes| arena.alloc(name, bytes))?;
    let mut stats = LoadStats {
        bytes: 0,
        seconds: 0.0,
        read_seconds: 0.0,
        copy_seconds: 0.0,
    };
    if !jobs.is_empty() {
        // One staging buffer for the whole load, as large as the largest chunk it will need.
        let total = ckpt
            .loaded()
            .fold(0u64, |sum, t| sum.saturating_add(t.bytes));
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
    Ok((
        WeightMap {
            entries,
            fused,
            host,
        },
        stats,
    ))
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
            inverted: false,
        }
    }

    fn checkpoint(tensors: Vec<TensorInfo>) -> Checkpoint {
        Checkpoint {
            dir: PathBuf::from("."),
            tensors: tensors.into_iter().map(|t| (t.name.clone(), t)).collect(),
            fused: Vec::new(),
            host: Default::default(),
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
        let entries = place(&ckpt, |n, b| layout.alloc(n, b)).unwrap().entries;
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
    fn an_inverted_scalar_is_never_placed() {
        // compressed-tensors' global scales are read inverted on the host: placed as stored, the
        // kernels would read the reciprocal of the value. Refused unless it is a host tensor.
        let mut scalar = tensor("s.weight_scale_2", "a.st", 0, 4);
        scalar.inverted = true;
        let ckpt = checkpoint(vec![scalar, tensor("w", "a.st", 4, 8)]);
        let mut layout = ArenaLayout::new(ckpt.device_bytes());
        let refused = place(&ckpt, |n, b| layout.alloc(n, b)).err().unwrap();
        assert!(
            refused.to_string().contains("s.weight_scale_2"),
            "{refused}"
        );
        let ckpt = ckpt
            .with_host(vec!["s.weight_scale_2".to_string()])
            .unwrap();
        let mut layout = ArenaLayout::new(ckpt.device_bytes());
        let placed = place(&ckpt, |n, b| layout.alloc(n, b)).unwrap();
        assert!(placed.host["s.weight_scale_2"].inverted && placed.entries.len() == 1);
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
        let jobs = place(&ckpt, |n, b| layout.alloc(n, b)).unwrap().jobs;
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
        let Placement { entries, jobs, .. } = place(&ckpt, |n, b| layout.alloc(n, b)).unwrap();
        assert_eq!(jobs[0].segments[1].file_offset, 64 + big);
        assert_eq!(entries["b"].0.offset, big);
    }

    #[test]
    fn fused_members_are_back_to_back_in_the_order_named() {
        // Members out of file order, one in another file, sizes not multiples of 256.
        let mut ckpt = checkpoint(vec![
            tensor("k", "a.st", 0, 300),
            tensor("norm", "a.st", 300, 10),
            tensor("q", "a.st", 310, 600),
            tensor("v", "b.st", 0, 300),
        ]);
        ckpt = ckpt
            .with_fused(vec![crate::FusedWeight {
                name: "qkv".to_string(),
                members: vec!["q".to_string(), "k".to_string(), "v".to_string()],
            }])
            .unwrap();
        let mut layout = ArenaLayout::new(ckpt.device_bytes());
        let Placement {
            entries,
            fused,
            jobs,
            ..
        } = place(&ckpt, |n, b| layout.alloc(n, b)).unwrap();
        let qkv = fused["qkv"];
        assert_eq!(qkv.offset % 256, 0);
        assert_eq!(qkv.bytes, 1200);
        assert_eq!(
            entries["q"].0,
            Region {
                offset: qkv.offset,
                bytes: 600
            }
        );
        assert_eq!(
            entries["k"].0,
            Region {
                offset: qkv.offset + 600,
                bytes: 300
            }
        );
        assert_eq!(
            entries["v"].0,
            Region {
                offset: qkv.offset + 900,
                bytes: 300
            }
        );
        // The norm has a region of its own, outside the fused one.
        let norm = entries["norm"].0;
        assert!(norm.offset >= qkv.offset + qkv.bytes || norm.offset + norm.bytes <= qkv.offset);
        // One region for the three (named after the fused weight), one for the norm.
        let names: Vec<&str> = layout.regions().iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["qkv", "norm"]);
        // Segments stay in file order, each file once.
        let offsets: Vec<u64> = jobs[0].segments.iter().map(|s| s.file_offset).collect();
        assert_eq!(offsets, [0, 300, 310]);
        assert_eq!(jobs[1].segments[0].region, entries["v"].0);
        // Less arena than the unfused plan (one padding instead of three).
        assert!(
            layout
                .regions()
                .last()
                .map(|(_, r)| r.offset + r.bytes)
                .unwrap()
                < 1792
        );
    }

    #[test]
    fn host_tensors_get_no_region_and_are_listed_apart() {
        let ckpt = odd_checkpoint()
            .with_host(vec!["m".to_string(), "q".to_string()])
            .unwrap();
        assert_eq!(ckpt.device_bytes(), 2 * 256);
        let mut layout = ArenaLayout::new(ckpt.device_bytes());
        let Placement {
            entries,
            host,
            jobs,
            ..
        } = place(&ckpt, |n, b| layout.alloc(n, b)).unwrap();
        assert_eq!(entries.keys().collect::<Vec<_>>(), ["a", "z"]);
        assert_eq!(host.keys().collect::<Vec<_>>(), ["m", "q"]);
        assert_eq!(host["m"], ckpt.tensors["m"]);
        // Nothing is copied for them: the second file holds only a host tensor.
        assert_eq!(jobs.len(), 1);
        let offsets: Vec<u64> = jobs[0].segments.iter().map(|s| s.file_offset).collect();
        assert_eq!(offsets, [100, 103]);
        let names: Vec<&str> = layout.regions().iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["z", "a"]);
    }

    #[test]
    fn a_fused_weight_missing_a_member_is_refused_before_any_allocation() {
        let ckpt = checkpoint(vec![tensor("q", "a.st", 0, 4), tensor("k", "a.st", 4, 4)]);
        let fused = ckpt
            .with_fused(vec![crate::FusedWeight {
                name: "qk".to_string(),
                members: vec!["q".to_string(), "k".to_string()],
            }])
            .unwrap();
        let without = fused.without(&["k".to_string()]);
        let mut allocated = 0;
        let result = place(&without, |n, b| {
            allocated += 1;
            ArenaLayout::new(1 << 20).alloc(n, b)
        });
        assert!(matches!(result, Err(LoadError::UnknownTensor { tensor }) if tensor == "k"));
        assert_eq!(allocated, 0);
    }
}
