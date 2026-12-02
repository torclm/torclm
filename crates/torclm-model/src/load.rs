//! Loading a checkpoint's weights into an arena of device memory.
//!
//! Tensors are taken in file order. Tensors that follow each other in a file are one run: the run
//! gets one region of the arena and one [`copy_file_to_device`] call, and each tensor in it is a
//! sub-region at its distance from the start of the run. A tensor therefore sits on the device
//! where it sat in the file relative to its run (safetensors only guarantees the alignment of its
//! dtype), and a run starts at the arena's 256-byte alignment. The arena must have room for
//! the run sizes plus up to 255 bytes of alignment each.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::PathBuf;
use std::time::Instant;

use torclm_gpu::{Arena, Gpu, Region, copy_file_to_device};

use crate::{Checkpoint, LoadError, TensorInfo};

/// Where each tensor of a loaded checkpoint lives in the arena.
#[derive(Debug, Clone)]
pub struct WeightMap {
    /// Every tensor by name, with its device region and its description.
    pub entries: BTreeMap<String, (Region, TensorInfo)>,
}

/// What a load moved and how long it took.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoadStats {
    /// Bytes copied to the device.
    pub bytes: u64,
    /// Wall-clock seconds of the whole load: opening files, staging allocations, reads, copies.
    pub seconds: f64,
    /// Of the copy loops, seconds spent reading files into pinned memory.
    pub read_seconds: f64,
    /// Of the copy loops, seconds spent copying pinned memory to the device (with synchronize).
    pub copy_seconds: f64,
}

/// Tensors that are consecutive in one file: one region, one copy.
#[derive(Debug, PartialEq, Eq)]
struct Run<'a> {
    file: &'a PathBuf,
    /// File offset of the run's first byte.
    offset: u64,
    bytes: u64,
    tensors: Vec<&'a TensorInfo>,
}

/// Groups the checkpoint's tensors into runs, files in path order and tensors in file order.
fn runs(ckpt: &Checkpoint) -> Vec<Run<'_>> {
    let mut all: Vec<&TensorInfo> = ckpt.tensors.values().collect();
    all.sort_by(|a, b| (&a.file, a.offset).cmp(&(&b.file, b.offset)));
    let mut runs: Vec<Run<'_>> = Vec::new();
    for tensor in all {
        // `open` checked offset + bytes against the file length, so the sums cannot overflow.
        if let Some(run) = runs.last_mut()
            && run.file == &tensor.file
            && run.offset + run.bytes == tensor.offset
        {
            run.bytes += tensor.bytes;
            run.tensors.push(tensor);
            continue;
        }
        runs.push(Run {
            file: &tensor.file,
            offset: tensor.offset,
            bytes: tensor.bytes,
            tensors: vec![tensor],
        });
    }
    runs
}

/// Copies every tensor of `ckpt` into `arena`: one region per run of consecutive tensors, copied
/// with one synchronized, chunked `copy_file_to_device`. Returns where each tensor ended up.
pub fn load(
    ckpt: &Checkpoint,
    gpu: &Gpu,
    arena: &mut Arena,
) -> Result<(WeightMap, LoadStats), LoadError> {
    let started = Instant::now();
    let mut entries = BTreeMap::new();
    let mut stats = LoadStats {
        bytes: 0,
        seconds: 0.0,
        read_seconds: 0.0,
        copy_seconds: 0.0,
    };
    for run in runs(ckpt) {
        let region = arena.alloc(&run.file.display().to_string(), run.bytes)?;
        let file = File::open(run.file).map_err(|source| match source.kind() {
            std::io::ErrorKind::NotFound => LoadError::MissingFile {
                path: run.file.clone(),
            },
            _ => LoadError::Io {
                path: run.file.clone(),
                source,
            },
        })?;
        let copied = copy_file_to_device(gpu, arena, &region, &file, run.offset)?;
        stats.bytes += copied.bytes;
        stats.read_seconds += copied.read_seconds;
        stats.copy_seconds += copied.copy_seconds;
        for tensor in run.tensors {
            // Inside the run, so inside the region the arena checked.
            let at = region.offset + (tensor.offset - run.offset);
            let placed = Region {
                offset: at,
                bytes: tensor.bytes,
            };
            entries.insert(tensor.name.clone(), (placed, tensor.clone()));
        }
    }
    stats.seconds = started.elapsed().as_secs_f64();
    Ok((WeightMap { entries }, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Dtype;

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

    #[test]
    fn consecutive_tensors_of_a_file_are_one_run_in_file_order() {
        // Names sort differently from the file order.
        let ckpt = checkpoint(vec![
            tensor("z", "a.st", 100, 10),
            tensor("a", "a.st", 110, 20),
            tensor("m", "b.st", 50, 5),
        ]);
        let runs = runs(&ckpt);
        assert_eq!(runs.len(), 2);
        assert_eq!((runs[0].offset, runs[0].bytes), (100, 30));
        let names: Vec<_> = runs[0].tensors.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["z", "a"]);
        assert_eq!((runs[1].offset, runs[1].bytes), (50, 5));
    }

    #[test]
    fn a_gap_splits_a_run() {
        let ckpt = checkpoint(vec![
            tensor("a", "a.st", 100, 10),
            tensor("b", "a.st", 111, 10),
        ]);
        assert_eq!(runs(&ckpt).len(), 2);
    }

    #[test]
    fn offsets_past_4_gib_are_not_truncated() {
        let big = 5 << 30;
        let ckpt = checkpoint(vec![
            tensor("a", "a.st", 64, big),
            tensor("b", "a.st", 64 + big, 8),
        ]);
        let runs = runs(&ckpt);
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].bytes, big + 8);
    }
}
