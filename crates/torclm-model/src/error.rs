//! Errors from reading checkpoints and loading weights. Each names the file and, where one is
//! involved, the tensor.

use std::path::PathBuf;

use torclm_gpu::{ArenaError, GpuError};

/// What can go wrong reading a checkpoint or loading its weights.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    /// The directory holds neither `model.safetensors` nor `model.safetensors.index.json`.
    #[error(
        "no checkpoint in {dir}: expected `model.safetensors` or `model.safetensors.index.json`"
    )]
    NoCheckpoint {
        /// The model directory.
        dir: PathBuf,
    },

    /// A file the checkpoint needs does not exist (an index naming a shard that is not there).
    #[error("checkpoint file {path} is missing")]
    MissingFile {
        /// The missing file.
        path: PathBuf,
    },

    /// A compressed-tensors NVFP4 tensor that cannot be read under ModelOpt's names (a name
    /// clash, a global scale that is not one FP32 value), or an inverted scale the loader was
    /// asked to place in the arena.
    #[error("compressed-tensors tensor `{tensor}`: {detail}")]
    CompressedTensors {
        /// The tensor, by its checkpoint name.
        tensor: String,
        /// What is wrong.
        detail: String,
    },

    /// A safetensors header cannot be trusted: too short, too large, not JSON, offsets that do
    /// not add up.
    #[error("{path}: bad safetensors header: {detail}")]
    BadHeader {
        /// The file.
        path: PathBuf,
        /// What is wrong.
        detail: String,
    },

    /// A tensor's data would end after the end of its file (a truncated download, usually).
    #[error("{path}: tensor `{tensor}` ends at byte {end} but the file has only {file_len} bytes")]
    TensorOutOfBounds {
        /// The file.
        path: PathBuf,
        /// The tensor.
        tensor: String,
        /// The byte just after the tensor's data, counted from the start of the file.
        end: u64,
        /// The file's length in bytes.
        file_len: u64,
    },

    /// A tensor has a dtype this engine does not load (or one safetensors does not define).
    #[error("{path}: tensor `{tensor}` has dtype `{dtype}`, which TorcLM does not load")]
    UnknownDtype {
        /// The file.
        path: PathBuf,
        /// The tensor.
        tensor: String,
        /// The dtype as the header spells it.
        dtype: String,
    },

    /// `model.safetensors.index.json` cannot be read or has the wrong shape.
    #[error("{path}: bad checkpoint index: {detail}")]
    BadIndex {
        /// The index file.
        path: PathBuf,
        /// What is wrong.
        detail: String,
    },

    /// The index names a shard outside the model directory (absolute path, `..`, empty).
    #[error("{index}: shard name `{shard}` is not a plain path inside the model directory")]
    ShardOutsideDir {
        /// The index file.
        index: PathBuf,
        /// The shard name as written.
        shard: String,
    },

    /// The index lists a tensor that its shard does not contain.
    #[error("{shard}: the index lists tensor `{tensor}` here but the shard does not contain it")]
    TensorMissingFromShard {
        /// The shard file.
        shard: PathBuf,
        /// The tensor.
        tensor: String,
    },

    /// A shard contains a tensor that the index does not list for it.
    #[error("{shard}: tensor `{tensor}` is in this shard but {}", match .mapped_to {
        Some(other) => format!("the index maps it to `{other}`"),
        None => "the index does not list it".to_string(),
    })]
    TensorNotInIndex {
        /// The shard file.
        shard: PathBuf,
        /// The tensor.
        tensor: String,
        /// The shard the index names for the tensor, if it lists it at all.
        mapped_to: Option<String>,
    },

    /// A file could not be read.
    #[error("{path}: {source}")]
    Io {
        /// The file.
        path: PathBuf,
        /// The operating system's error.
        #[source]
        source: std::io::Error,
    },

    /// A tensor on the device differs from the bytes in its file.
    #[error("tensor `{tensor}` on the device differs from its file at byte {at} of {len}")]
    TensorMismatch {
        /// The tensor.
        tensor: String,
        /// The first byte that differs.
        at: u64,
        /// The tensor's length in bytes.
        len: u64,
    },

    /// A tensor's device region and its file description disagree on its size: the load map is
    /// not trustworthy.
    #[error(
        "tensor `{tensor}` has {region_bytes} bytes on the device but {file_bytes} in its file"
    )]
    TensorSizeMismatch {
        /// The tensor.
        tensor: String,
        /// Bytes of its device region.
        region_bytes: u64,
        /// Bytes the file says it has.
        file_bytes: u64,
    },

    /// A tensor asked for is not in the weight map.
    #[error("no tensor named `{tensor}` in the loaded weights")]
    UnknownTensor {
        /// The name asked for.
        tensor: String,
    },

    /// A fused weight a family asked for cannot be placed (no member, a name already taken, a
    /// tensor named twice).
    #[error("fused weight `{name}`: {detail}")]
    FusedWeight {
        /// The fused weight.
        name: String,
        /// What is wrong.
        detail: String,
    },

    /// The arena has no room for the weights (the memory plan should have refused first).
    #[error(transparent)]
    Arena(#[from] ArenaError),

    /// The GPU runtime failed while copying.
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// What can go wrong building or running a model step: a checkpoint problem, a refused batch, a
/// shape that does not fit a block, or the GPU runtime failing.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    /// The checkpoint could not be read or loaded.
    #[error(transparent)]
    Load(#[from] LoadError),

    /// The GPU runtime failed (or refused a launch).
    #[error(transparent)]
    Gpu(#[from] GpuError),

    /// The step batch is not valid.
    #[error(transparent)]
    Batch(#[from] crate::BatchError),

    /// A block was given buffers or sizes that do not fit each other.
    #[error("{block}: {detail}")]
    Shape {
        /// The block (`linear`, `rope_and_store`, ...), or `workspace` / `kv_cache`.
        block: &'static str,
        /// What does not fit, with the numbers.
        detail: String,
    },

    /// The precision options ask for something that cannot be served (`--exact` with an FP8
    /// choice, FP8 activations on BF16 weights): refused before anything is allocated.
    #[error("precision: {0}")]
    Precision(String),

    /// The model's `config.json` asks for something this engine does not implement, or cannot
    /// be read: refused before anything is loaded, naming the field.
    #[error("config.json: `{field}`: {detail}")]
    Config {
        /// The field (`rope_scaling`, `num_attention_heads`, ...), or `config.json` itself.
        field: String,
        /// What is wrong, with the value found.
        detail: String,
    },

    /// No family handles the `architectures` of the model's `config.json`.
    #[error(
        "config.json: architectures {found:?} are not supported; this engine runs {supported:?}"
    )]
    UnsupportedArchitecture {
        /// The `architectures` the file lists.
        found: Vec<String>,
        /// Every architecture a family handles.
        supported: Vec<String>,
    },

    /// The configuration expects a tensor the checkpoint does not have.
    #[error("tensor `{name}` is missing from the checkpoint")]
    MissingTensor {
        /// The tensor.
        name: String,
    },

    /// The checkpoint has a tensor the configuration does not expect.
    #[error("tensor `{name}` is in the checkpoint but the configuration does not use it")]
    UnexpectedTensor {
        /// The tensor.
        name: String,
    },

    /// A tensor's shape is not the one the configuration gives.
    #[error("tensor `{name}` has shape {found:?}; the configuration needs {expected:?}")]
    TensorShape {
        /// The tensor.
        name: String,
        /// The shape the configuration gives.
        expected: Vec<u64>,
        /// The shape in the checkpoint.
        found: Vec<u64>,
    },

    /// A tensor's element type is not one the family computes with.
    #[error("tensor `{name}` is {found:?}; this family reads {expected:?}")]
    TensorDtype {
        /// The tensor.
        name: String,
        /// The type the family reads.
        expected: crate::Dtype,
        /// The type in the checkpoint.
        found: crate::Dtype,
    },

    /// An FP8 scale tensor cannot be used: a value that is not finite and positive, or bytes
    /// that do not match its shape.
    #[error("tensor `{name}`: {detail}")]
    Scale {
        /// The scale tensor.
        name: String,
        /// What is wrong, with the value found.
        detail: String,
    },

    /// An EAGLE-3 drafter refused before anything is allocated: its file, its configuration or
    /// its layout, with the reason.
    #[error("eagle3 drafter: {0}")]
    Drafter(String),

    /// A generation setting could not be read (the stop tokens).
    #[error("{path}: {detail}")]
    Generation {
        /// The file.
        path: PathBuf,
        /// What is wrong.
        detail: String,
    },
}
