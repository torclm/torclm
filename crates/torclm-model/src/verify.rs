//! Reading a loaded tensor back and comparing it with its file: the check that a load put the
//! right bytes in the right place.

use std::os::unix::fs::FileExt;

use torclm_gpu::{Arena, Gpu, copy_to_host};

use crate::checkpoint::open_regular;
use crate::{LoadError, WeightMap};

impl WeightMap {
    /// The names of the first, middle and last tensor in name order: a cheap, spread-out sample.
    /// Empty if there are no tensors.
    pub fn sample_names(&self) -> Vec<&str> {
        let names: Vec<&str> = self.entries.keys().map(String::as_str).collect();
        match names.as_slice() {
            [] => Vec::new(),
            [only] => vec![*only],
            all => {
                let mut picks = vec![all[0], all[all.len() / 2], all[all.len() - 1]];
                picks.dedup();
                picks
            }
        }
    }
}

/// Copies tensor `name` back from the device and compares it with the bytes in its file.
/// Returns the number of bytes compared.
pub fn verify_tensor(
    gpu: &Gpu,
    arena: &Arena,
    weights: &WeightMap,
    name: &str,
) -> Result<u64, LoadError> {
    let (region, info) = weights
        .entries
        .get(name)
        .ok_or_else(|| LoadError::UnknownTensor {
            tensor: name.to_string(),
        })?;
    if region.bytes != info.bytes {
        return Err(LoadError::TensorSizeMismatch {
            tensor: name.to_string(),
            region_bytes: region.bytes,
            file_bytes: info.bytes,
        });
    }
    let on_device = copy_to_host(gpu, arena, region)?;
    let io = |source| LoadError::Io {
        path: info.file.clone(),
        source,
    };
    let file = open_regular(&info.file)?;
    let mut in_file = vec![0u8; on_device.len()];
    file.read_exact_at(&mut in_file, info.offset).map_err(io)?;
    if let Some(at) = on_device.iter().zip(&in_file).position(|(a, b)| a != b) {
        return Err(LoadError::TensorMismatch {
            tensor: name.to_string(),
            at: at as u64,
            len: on_device.len() as u64,
        });
    }
    Ok(on_device.len() as u64)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    use torclm_gpu::Region;

    use super::*;
    use crate::{Dtype, TensorInfo};

    fn map(names: &[&str]) -> WeightMap {
        let entries = names
            .iter()
            .map(|n| {
                let info = TensorInfo {
                    name: n.to_string(),
                    dtype: Dtype::U8,
                    shape: vec![1],
                    file: PathBuf::from("f"),
                    offset: 0,
                    bytes: 1,
                    inverted: false,
                };
                (
                    n.to_string(),
                    (
                        Region {
                            offset: 0,
                            bytes: 1,
                        },
                        info,
                    ),
                )
            })
            .collect::<BTreeMap<_, _>>();
        WeightMap {
            entries,
            fused: BTreeMap::new(),
            host: BTreeMap::new(),
        }
    }

    #[test]
    fn samples_are_first_middle_last_without_repeats() {
        assert_eq!(map(&[]).sample_names(), Vec::<&str>::new());
        assert_eq!(map(&["a"]).sample_names(), ["a"]);
        assert_eq!(map(&["a", "b"]).sample_names(), ["a", "b"]);
        assert_eq!(
            map(&["a", "b", "c", "d", "e"]).sample_names(),
            ["a", "c", "e"]
        );
    }
}
