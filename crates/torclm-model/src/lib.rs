//! TorcLM model layer: safetensors checkpoints and loading their weights into device memory.
//!
//! [`Checkpoint::open`] reads and validates every header (never the weights) and returns a
//! description of the tensors with 64-bit file offsets. It touches no GPU, so a missing shard, a
//! corrupt header or a tensor running past its file end is an error before anything is
//! allocated. [`load`] then copies the weights into an arena.
//!
//! This crate holds no `unsafe`: the only unsafe code is in the GPU runtime it calls.

mod checkpoint;
mod error;
mod load;
mod verify;

pub use checkpoint::{Checkpoint, Dtype, TensorInfo};
pub use error::LoadError;
pub use load::{LoadStats, WeightMap, load};
pub use verify::verify_tensor;
