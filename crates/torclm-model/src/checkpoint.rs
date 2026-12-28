//! Reading a checkpoint's headers: a single `model.safetensors`, or
//! `model.safetensors.index.json` and its shards.
//!
//! The format is eight bytes (a little-endian `u64`, the header length), a JSON header, then the
//! tensor data; each tensor's `data_offsets` are relative to the end of the header. Headers are
//! parsed by the `safetensors` crate (`Metadata`, which checks that offsets are contiguous and
//! that shape times dtype size equals the data length, with checked arithmetic). Only the header
//! bytes are read: `SafeTensors::read_metadata` needs the whole file in memory, so this reads the
//! length, then the header, and deserializes `Metadata` from those bytes.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::ErrorKind;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};

use safetensors::tensor::Metadata;
use serde::Deserialize;
use torclm_gpu::{MemoryRequest, padded_size};

use crate::LoadError;
use crate::fused::FusedWeight;

const SINGLE_FILE: &str = "model.safetensors";
const INDEX_FILE: &str = "model.safetensors.index.json";

/// The largest header accepted: the `safetensors` crate's own limit (100 MB). A corrupt length
/// field cannot make the reader allocate more.
const MAX_HEADER_BYTES: u64 = 100_000_000;
/// The largest index file accepted. Real ones are a few hundred kilobytes.
const MAX_INDEX_BYTES: u64 = 64 << 20;
/// Bytes of the header-length field at the start of a safetensors file.
const LENGTH_FIELD_BYTES: u64 = 8;

/// The element types the engine loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    /// bfloat16.
    BF16,
    /// IEEE half precision.
    F16,
    /// IEEE single precision.
    F32,
    /// 8-bit float, 4 exponent bits, 3 mantissa bits.
    F8E4M3,
    /// Unsigned byte.
    U8,
    /// Signed byte.
    I8,
    /// 32-bit signed integer.
    I32,
    /// 64-bit signed integer.
    I64,
    /// Boolean, one byte (an EAGLE-3 drafter's `t2d` mask, never loaded).
    Bool,
}

impl Dtype {
    /// Bytes per element.
    pub fn size_bytes(self) -> u64 {
        match self {
            Dtype::U8 | Dtype::I8 | Dtype::F8E4M3 | Dtype::Bool => 1,
            Dtype::BF16 | Dtype::F16 => 2,
            Dtype::F32 | Dtype::I32 => 4,
            Dtype::I64 => 8,
        }
    }

    fn from_safetensors(dtype: safetensors::Dtype) -> Option<Dtype> {
        use safetensors::Dtype as S;
        Some(match dtype {
            S::BF16 => Dtype::BF16,
            S::F16 => Dtype::F16,
            S::F32 => Dtype::F32,
            S::F8_E4M3 => Dtype::F8E4M3,
            S::U8 => Dtype::U8,
            S::I8 => Dtype::I8,
            S::I32 => Dtype::I32,
            S::I64 => Dtype::I64,
            S::BOOL => Dtype::Bool,
            _ => return None,
        })
    }
}

/// One tensor: where its bytes are, counted from the start of its file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    /// The tensor's name.
    pub name: String,
    /// Element type.
    pub dtype: Dtype,
    /// Dimensions, outermost first.
    pub shape: Vec<u64>,
    /// The file holding the data.
    pub file: PathBuf,
    /// Byte offset of the data from the start of `file` (8 + header length + the tensor's
    /// begin offset).
    pub offset: u64,
    /// Length of the data in bytes.
    pub bytes: u64,
    /// The file stores the reciprocal of this FP32 scalar (compressed-tensors' NVFP4 global
    /// scales, opened under ModelOpt's names: [`crate::quant::compressed_tensors`]):
    /// [`TensorInfo::read_bytes`] gives `1 / x`, rounded once in FP32. Such a tensor is read on
    /// the host only; the loader refuses to place it in the arena.
    pub inverted: bool,
}

/// A checkpoint's tensors, validated against their files, ready to load.
#[derive(Debug, Clone)]
pub struct Checkpoint {
    /// The model directory.
    pub dir: PathBuf,
    /// Every tensor by name.
    pub tensors: BTreeMap<String, TensorInfo>,
    /// Tensors loaded back to back into one region each (none when the checkpoint is opened;
    /// [`Checkpoint::with_fused`] sets them, through `Family::loadable`).
    pub fused: Vec<FusedWeight>,
    /// Tensors read on the host when the family binds (FP8 scales), never placed in the arena
    /// nor counted in [`Checkpoint::device_bytes`] (none when the checkpoint is opened;
    /// [`Checkpoint::with_host`] sets them, through `Family::loadable`).
    pub host: BTreeSet<String>,
}

impl TensorInfo {
    /// The tensor's bytes, read from its file on the CPU (scales at bind time, references and
    /// checks; the engine loads weights with [`load`](crate::load)).
    /// An [`TensorInfo::inverted`] scalar's bytes are those of `1 / x`, `x` the stored value.
    pub fn read_bytes(&self) -> Result<Vec<u8>, LoadError> {
        let file = open_regular(&self.file)?;
        let mut bytes = vec![0u8; usize_of(self.bytes, &self.file)?];
        file.read_exact_at(&mut bytes, self.offset)
            .map_err(|e| io(&self.file, e))?;
        if self.inverted {
            return crate::quant::compressed_tensors::invert_scalar(&self.name, &bytes);
        }
        Ok(bytes)
    }
}

impl Checkpoint {
    /// Reads and validates the checkpoint in `dir`: `model.safetensors.index.json` and its shards
    /// if the index exists, otherwise `model.safetensors`. Reads headers only (and `config.json`,
    /// when present, for its `quantization_config`: a compressed-tensors NVFP4 checkpoint is
    /// opened under ModelOpt's tensor names, [`crate::quant::compressed_tensors`]).
    pub fn open(dir: &Path) -> Result<Checkpoint, LoadError> {
        let index = dir.join(INDEX_FILE);
        let single = dir.join(SINGLE_FILE);
        let tensors = if exists(&index)? {
            read_sharded(&index, dir)?
        } else if exists(&single)? {
            read_header(&single)?
                .into_iter()
                .map(|t| (t.name.clone(), t))
                .collect()
        } else {
            return Err(LoadError::NoCheckpoint {
                dir: dir.to_path_buf(),
            });
        };
        // compressed-tensors' NVFP4 files are opened under ModelOpt's names, their global scales
        // inverted on read: everything past this point sees one NVFP4 layout.
        let tensors = if crate::quant::compressed_tensors::declared_in(dir) {
            crate::quant::compressed_tensors::modelopt_view(tensors)?
        } else {
            tensors
        };
        Ok(Checkpoint {
            dir: dir.to_path_buf(),
            tensors,
            fused: Vec::new(),
            host: BTreeSet::new(),
        })
    }

    /// The checkpoint of the one safetensors file `path`: its header only, never an index, so
    /// every tensor's file is `path` (an EAGLE-3 drafter, whose file is hashed before it is
    /// read). Its folder is the file's.
    pub fn open_single(path: &Path) -> Result<Checkpoint, LoadError> {
        let tensors = read_header(path)?
            .into_iter()
            .map(|t| (t.name.clone(), t))
            .collect();
        Ok(Checkpoint {
            dir: path.parent().unwrap_or(Path::new(".")).to_path_buf(),
            tensors,
            fused: Vec::new(),
            host: BTreeSet::new(),
        })
    }

    /// This checkpoint without the tensors in `names` (those absent are ignored): what a family
    /// loads when the checkpoint carries tensors it does not use. Its fused weights and host
    /// tensors are kept as they are (the loader refuses one whose member was removed).
    pub fn without(&self, names: &[String]) -> Checkpoint {
        Checkpoint {
            fused: self.fused.clone(),
            host: self.host.clone(),
            dir: self.dir.clone(),
            tensors: self
                .tensors
                .iter()
                .filter(|(name, _)| !names.contains(name))
                .map(|(name, info)| (name.clone(), info.clone()))
                .collect(),
        }
    }

    /// This checkpoint with `names` as its host tensors (replacing any it had): read on the host
    /// when the family binds, not loaded into the arena. Refused ([`LoadError::UnknownTensor`])
    /// when a name is not in the checkpoint, and ([`LoadError::FusedWeight`]) when it is a member
    /// of a fused weight.
    pub fn with_host(&self, names: Vec<String>) -> Result<Checkpoint, LoadError> {
        let mut ckpt = self.clone();
        ckpt.host = names.into_iter().collect();
        check_host(&ckpt)?;
        Ok(ckpt)
    }

    /// Arena space the weights need once loaded: each tensor's size rounded up to the arena's
    /// 256-byte alignment, summed (`u64::MAX` if that overflows, which no arena can satisfy).
    /// Host tensors are not loaded and not counted.
    pub fn device_bytes(&self) -> u64 {
        padded_size(self.loaded().map(|t| t.bytes)).unwrap_or(u64::MAX)
    }

    /// The tensors the arena holds once loaded: every tensor but the host ones.
    pub(crate) fn loaded(&self) -> impl Iterator<Item = &TensorInfo> {
        self.tensors
            .values()
            .filter(|t| !self.host.contains(&t.name))
    }

    /// What loading the weights asks of memory: the padded weights ([`Checkpoint::device_bytes`]),
    /// and nothing else, because this milestone's runtime keeps no cache and no activations. The
    /// one place that says so: `torclm load`, `torclm inspect` and the GPU checks all use it.
    pub fn memory_request(&self) -> MemoryRequest {
        MemoryRequest {
            weights: self.device_bytes(),
            state: 0,
            workspace: 0,
            graphs: 0,
        }
    }

    /// The sum of every tensor's bytes. Each is at most its file's length, so the sum does not
    /// overflow for any real checkpoint; it saturates rather than wraps.
    pub fn total_bytes(&self) -> u64 {
        self.tensors
            .values()
            .fold(0u64, |sum, t| sum.saturating_add(t.bytes))
    }

    /// The bytes of tensor `name`, read from its file on the CPU (for references and checks;
    /// the engine itself loads with [`load`](crate::load)).
    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, LoadError> {
        self.tensors
            .get(name)
            .ok_or_else(|| LoadError::UnknownTensor {
                tensor: name.to_string(),
            })?
            .read_bytes()
    }
}

/// The checks of [`Checkpoint::with_host`], also run by the loader before it places anything:
/// every host tensor is in the checkpoint and in no fused weight.
pub(crate) fn check_host(ckpt: &Checkpoint) -> Result<(), LoadError> {
    for name in &ckpt.host {
        if !ckpt.tensors.contains_key(name) {
            return Err(LoadError::UnknownTensor {
                tensor: name.clone(),
            });
        }
        if let Some(weight) = ckpt.fused.iter().find(|w| w.members.contains(name)) {
            return Err(LoadError::FusedWeight {
                name: weight.name.clone(),
                detail: format!("tensor `{name}` is read on the host, not loaded"),
            });
        }
    }
    Ok(())
}

fn exists(path: &Path) -> Result<bool, LoadError> {
    path.try_exists().map_err(|source| LoadError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// The part of `model.safetensors.index.json` that is read.
#[derive(Deserialize)]
struct IndexFile {
    weight_map: BTreeMap<String, String>,
}

fn read_sharded(index: &Path, dir: &Path) -> Result<BTreeMap<String, TensorInfo>, LoadError> {
    let bad_index = |detail: String| LoadError::BadIndex {
        path: index.to_path_buf(),
        detail,
    };
    let file = open_regular(index)?;
    let len = file.metadata().map_err(|e| io(index, e))?.len();
    if len > MAX_INDEX_BYTES {
        return Err(bad_index(format!(
            "the file has {len} bytes, over the limit of {MAX_INDEX_BYTES}"
        )));
    }
    let mut bytes = vec![0u8; usize_of(len, index)?];
    file.read_exact_at(&mut bytes, 0)
        .map_err(|e| io(index, e))?;
    let parsed: IndexFile = serde_json::from_slice(&bytes).map_err(|e| bad_index(e.to_string()))?;
    if parsed.weight_map.is_empty() {
        return Err(bad_index("weight_map is empty".to_string()));
    }

    // Tensors the index expects in each shard.
    let mut expected: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for (tensor, shard) in &parsed.weight_map {
        if !is_plain_relative(shard) {
            return Err(LoadError::ShardOutsideDir {
                index: index.to_path_buf(),
                shard: shard.clone(),
            });
        }
        expected.entry(shard).or_default().insert(tensor);
    }

    let mut tensors = BTreeMap::new();
    for (shard, listed) in expected {
        let path = dir.join(shard);
        let found = read_header(&path)?;
        let present: BTreeSet<&str> = found.iter().map(|t| t.name.as_str()).collect();
        if let Some(missing) = listed.iter().find(|name| !present.contains(*name)) {
            return Err(LoadError::TensorMissingFromShard {
                shard: path,
                tensor: (*missing).to_string(),
            });
        }
        if let Some(extra) = found.iter().find(|t| !listed.contains(t.name.as_str())) {
            return Err(LoadError::TensorNotInIndex {
                shard: path,
                tensor: extra.name.clone(),
                mapped_to: parsed.weight_map.get(&extra.name).cloned(),
            });
        }
        tensors.extend(found.into_iter().map(|t| (t.name.clone(), t)));
    }
    Ok(tensors)
}

/// A shard name is accepted only if it is made of plain names: no root, no `..`, nothing empty.
fn is_plain_relative(name: &str) -> bool {
    let mut parts = 0;
    for part in Path::new(name).components() {
        if !matches!(part, Component::Normal(_)) {
            return false;
        }
        parts += 1;
    }
    parts > 0
}

/// Reads one file's header and returns its tensors in file order, after checking each against
/// the file's length. Reads nothing but the length field and the header.
fn read_header(path: &Path) -> Result<Vec<TensorInfo>, LoadError> {
    let bad = |detail: String| LoadError::BadHeader {
        path: path.to_path_buf(),
        detail,
    };
    let file = open_regular(path)?;
    let file_len = file.metadata().map_err(|e| io(path, e))?.len();
    if file_len < LENGTH_FIELD_BYTES {
        return Err(bad(format!(
            "the file has {file_len} bytes, too short for the {LENGTH_FIELD_BYTES}-byte header length"
        )));
    }
    let mut length_field = [0u8; LENGTH_FIELD_BYTES as usize];
    file.read_exact_at(&mut length_field, 0)
        .map_err(|e| io(path, e))?;
    let header_len = u64::from_le_bytes(length_field);
    if header_len > MAX_HEADER_BYTES {
        return Err(bad(format!(
            "the header claims {header_len} bytes, over the limit of {MAX_HEADER_BYTES}"
        )));
    }
    // At most 100 MB + 8: no overflow.
    let data_start = LENGTH_FIELD_BYTES + header_len;
    if data_start > file_len {
        return Err(bad(format!(
            "the header claims {header_len} bytes but the file has only {file_len} \
             (truncated header)"
        )));
    }
    let mut header = vec![0u8; usize_of(header_len, path)?];
    file.read_exact_at(&mut header, LENGTH_FIELD_BYTES)
        .map_err(|e| io(path, e))?;

    if let Some(key) = duplicate_key(&header) {
        return Err(bad(format!(
            "the header lists `{key}` twice (a JSON parser would silently keep the last)"
        )));
    }
    let metadata: Metadata =
        serde_json::from_slice(&header).map_err(|e| header_error(path, &header, e.to_string()))?;
    let mut declared: Vec<(String, safetensors::tensor::TensorInfo)> = metadata
        .tensors()
        .into_iter()
        .map(|(name, info)| (name, info.clone()))
        .collect();
    declared.sort_by_key(|(_, info)| info.data_offsets);

    let mut tensors = Vec::with_capacity(declared.len());
    let mut data_end_max = 0u64;
    for (name, info) in declared {
        let dtype = Dtype::from_safetensors(info.dtype).ok_or_else(|| LoadError::UnknownDtype {
            path: path.to_path_buf(),
            tensor: name.clone(),
            dtype: info.dtype.to_string(),
        })?;
        let begin = u64_of(info.data_offsets.0, path, &name)?;
        let end = u64_of(info.data_offsets.1, path, &name)?;
        let shape = info
            .shape
            .iter()
            .map(|&d| u64_of(d, path, &name))
            .collect::<Result<Vec<u64>, _>>()?;
        let bytes = end
            .checked_sub(begin)
            .ok_or_else(|| bad(format!("tensor `{name}` ends before it begins")))?;
        // `Metadata` already checked this; the load below trusts it, so it is checked here too.
        let expected = shape
            .iter()
            .try_fold(dtype.size_bytes(), |acc, &d| acc.checked_mul(d));
        if expected != Some(bytes) {
            return Err(bad(format!(
                "tensor `{name}` has shape {shape:?} of {dtype:?} but {bytes} bytes of data"
            )));
        }
        let offset = data_start
            .checked_add(begin)
            .ok_or_else(|| bad(format!("tensor `{name}` begins past the 64-bit range")))?;
        let data_end = data_start
            .checked_add(end)
            .ok_or_else(|| bad(format!("tensor `{name}` ends past the 64-bit range")))?;
        if data_end > file_len {
            return Err(LoadError::TensorOutOfBounds {
                path: path.to_path_buf(),
                tensor: name,
                end: data_end,
                file_len,
            });
        }
        data_end_max = data_end_max.max(data_end);
        tensors.push(TensorInfo {
            name,
            dtype,
            shape,
            file: path.to_path_buf(),
            offset,
            bytes,
            inverted: false,
        });
    }
    // The data section must end where the file does: trailing bytes mean a wrong or damaged file.
    if data_end_max.max(data_start) != file_len {
        return Err(bad(format!(
            "the tensors end at byte {} but the file has {file_len} bytes (trailing data)",
            data_end_max.max(data_start)
        )));
    }
    Ok(tensors)
}

/// The first top-level key that appears twice in the JSON object `header`, if any. The JSON
/// parser behind `Metadata` keeps the last of two equal keys without a word.
fn duplicate_key(header: &[u8]) -> Option<String> {
    use serde::de::{Deserializer, IgnoredAny, MapAccess, Visitor};
    struct Keys(Option<String>);
    impl<'de> Visitor<'de> for &mut Keys {
        type Value = ();
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a JSON object")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
            let mut seen = BTreeSet::new();
            while let Some(key) = map.next_key::<String>()? {
                map.next_value::<IgnoredAny>()?;
                if !seen.insert(key.clone()) && self.0.is_none() {
                    self.0 = Some(key);
                }
            }
            Ok(())
        }
    }
    let mut keys = Keys(None);
    // A header that does not parse is reported by the caller's own parse; only duplicates here.
    serde_json::Deserializer::from_slice(header)
        .deserialize_map(&mut keys)
        .ok()?;
    keys.0
}

/// Turns a failed header parse into the most useful error: an unknown dtype names its tensor,
/// anything else is a bad header with the parser's message.
fn header_error(path: &Path, header: &[u8], detail: String) -> LoadError {
    let unknown = serde_json::from_slice::<serde_json::Map<String, serde_json::Value>>(header)
        .ok()
        .and_then(|entries| {
            entries.into_iter().find_map(|(tensor, entry)| {
                let dtype = entry.get("dtype")?.as_str()?.to_string();
                let known = serde_json::from_value::<safetensors::Dtype>(dtype.clone().into());
                known.is_err().then_some((tensor, dtype))
            })
        });
    match unknown {
        Some((tensor, dtype)) => LoadError::UnknownDtype {
            path: path.to_path_buf(),
            tensor,
            dtype,
        },
        None => LoadError::BadHeader {
            path: path.to_path_buf(),
            detail,
        },
    }
}

/// Opens a regular file (after symbolic links). The file is opened with `O_NONBLOCK`, so a FIFO
/// (or anything swapped in for the file at that moment) does not block the open, and then the open
/// handle itself is checked: there is no gap between checking and opening.
pub(crate) fn open_regular(path: &Path) -> Result<File, LoadError> {
    let non_blocking = i32::try_from(rustix::fs::OFlags::NONBLOCK.bits()).unwrap_or(0);
    let file = File::options()
        .read(true)
        .custom_flags(non_blocking)
        .open(path)
        .map_err(|source| not_found_or_io(path, source))?;
    let meta = file.metadata().map_err(|source| io(path, source))?;
    if !meta.is_file() {
        return Err(io(
            path,
            std::io::Error::new(ErrorKind::InvalidInput, "not a regular file"),
        ));
    }
    Ok(file)
}

fn not_found_or_io(path: &Path, source: std::io::Error) -> LoadError {
    {
        if source.kind() == ErrorKind::NotFound {
            LoadError::MissingFile {
                path: path.to_path_buf(),
            }
        } else {
            io(path, source)
        }
    }
}

fn io(path: &Path, source: std::io::Error) -> LoadError {
    LoadError::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn usize_of(n: u64, path: &Path) -> Result<usize, LoadError> {
    usize::try_from(n).map_err(|_| LoadError::BadHeader {
        path: path.to_path_buf(),
        detail: format!("{n} bytes do not fit in memory on this machine"),
    })
}

fn u64_of(n: usize, path: &Path, tensor: &str) -> Result<u64, LoadError> {
    u64::try_from(n).map_err(|_| LoadError::BadHeader {
        path: path.to_path_buf(),
        detail: format!("tensor `{tensor}` has a size outside the 64-bit range"),
    })
}
