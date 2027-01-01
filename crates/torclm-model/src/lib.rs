//! TorcLM model layer: safetensors checkpoints and loading their weights into device memory.
//!
//! [`Checkpoint::open`] reads and validates every header (never the weights) and returns a
//! description of the tensors with 64-bit file offsets. It touches no GPU, so a missing shard, a
//! corrupt header or a tensor running past its file end is an error before anything is
//! allocated. [`load`] then copies the weights into an arena.
//!
//! Above loading sits the minimal interface a model family implements ([`Family`], [`Forward`],
//! the per-layer [`StateSpec`]), the [`StepBatch`] a step computes, the [`KvCache`] and
//! [`Workspace`] it writes, the shared [`blocks`] (thin, shape-checked calls into the kernels)
//! and the [`plan`] that counts all of it before anything is allocated.
//!
//! This crate holds no `unsafe`: the only unsafe code is in the GPU runtime it calls.

mod batch;
pub mod blocks;
mod checkpoint;
mod device_batch;
pub mod draft;
pub mod eagle3;
mod error;
mod family;
pub mod fp8;
mod fused;
pub mod generation;
pub mod graphs;
mod load;
pub mod nvfp4;
mod overrides;
pub mod plan;
mod precision;
pub mod quant;
pub mod rope;
mod state;
mod verify;
mod workspace;

pub use batch::{
    BatchError, MAX_LOGIT_ROWS, MAX_REQUEST_LOGIT_ROWS, PADDING_BLOCKS, PADDING_REQUEST,
    PaddingBlocks, ROW_BUCKETS, RequestId, Row, RowKind, SeqBlocks, StepBatch, Tables, VERIFY_ROWS,
    pad_decode_batch, row_bucket, row_buckets, step_bucket, step_buckets,
};
pub use device_batch::{BatchLayout, DeviceBatch, PromptRun, StepInputs};
pub use family::{
    Family, FamilyEntry, Forward, ModelShape, OpenFamily, Run, forward, forward_marked,
    greedy_choice, launch, read_config, stage,
};
pub use precision::{
    AttentionP, AutoDefaults, GemmInput, GemmInputChoice, KvCacheChoice, NVFP4_AUTO_GEMM_A,
    PrecisionConfig, PrecisionRequest, Projection,
};
pub use quant::WeightFormat;
pub use state::{KvCache, KvDtype, KvHost, LayerKv, LayerKvMut, LayerState, PoolSlots, StateSpec};
pub use workspace::{AUX_PLANES, AuxRows, StepGeometry, Workspace};

pub use checkpoint::{Checkpoint, Dtype, TensorInfo};
pub use error::{LoadError, ModelError};
pub use fused::FusedWeight;
pub use load::{LoadStats, WeightMap, load, load_with_progress};
pub use verify::verify_tensor;

pub use overrides::{HfOverrides, MAX_YARN_FACTOR, MAX_YARN_POSITIONS};
pub use torclm_kernels::registry::LinearRoute;
pub use torclm_reference::ops::Yarn;
