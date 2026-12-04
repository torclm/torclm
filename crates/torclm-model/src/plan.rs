//! The memory request of a run: weights, KV cache and workspace, counted before anything is
//! allocated. [`torclm_gpu::plan`] judges it and refuses with the needed, usable and reserved
//! bytes.

use torclm_gpu::MemoryRequest;

use crate::rope::rope_table_bytes;
use crate::{MAX_LOGIT_ROWS, ModelError, ModelShape, StateSpec, Workspace};

/// What a run of `context` tokens needs beside the `weights` bytes: the state the family
/// declares for every token of the context, and a workspace of `context` rows (in M2 a prompt
/// is prefilled in one step; M3's chunked prefill shrinks it) and [`MAX_LOGIT_ROWS`] of logits.
/// An overflow saturates to `u64::MAX`, which no plan accepts. The KV cache and the workspace
/// are their own device buffers, not part of the weight arena, but they are counted here all
/// the same, and so is the RoPE table the family uploads at bind time, for all the model's
/// `max_positions` whatever the context (10 MiB at 40,960 positions of 128), counted with the
/// workspace. Not counted, because they live on the host and only while it runs: at bind time,
/// the RoPE table built on the host before its upload (an `f64` table of `max_positions` x
/// `head_dim` values, about 42 MB at 40,960 positions of 128, and its 10 MiB BF16 copy, both
/// freed once the upload is waited for), and at each step the few KB of index buffers (token
/// ids, positions). The host reserve absorbs them.
pub fn run_request(
    weights: u64,
    spec: &StateSpec,
    shape: &ModelShape,
    context: usize,
) -> MemoryRequest {
    MemoryRequest {
        weights,
        state: spec.bytes_per_token().saturating_mul(context as u64),
        workspace: Workspace::bytes(shape, context, MAX_LOGIT_ROWS)
            .saturating_add(rope_table_bytes(shape.head_dim, shape.max_positions)),
    }
}

/// Refuses a context of zero tokens or one longer than the model's `max_positions`.
pub fn check_context(shape: &ModelShape, context: usize) -> Result<(), ModelError> {
    if context == 0 || context > shape.max_positions {
        return Err(ModelError::Shape {
            block: "context",
            detail: format!(
                "a context of {context} tokens; the model supports 1 to {}",
                shape.max_positions
            ),
        });
    }
    Ok(())
}
