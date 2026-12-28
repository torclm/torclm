//! The memory request of a run: weights, KV cache and workspace, counted before anything is
//! allocated. [`torclm_gpu::plan`] (or `plan_with_device`) judges it and refuses with the needed, usable and reserved
//! bytes.

use torclm_cache::{BLOCK_SIZE, blocks_for};
use torclm_gpu::MemoryRequest;

use crate::eagle3::Eagle3Checkpoint;
use crate::rope::rope_table_bytes;
use crate::{
    MAX_LOGIT_ROWS, ModelError, ModelShape, PADDING_BLOCKS, StateSpec, StepGeometry, Workspace,
};

/// What a run of `context` tokens needs beside the `weights` bytes: [`serve_request`] with a
/// pool of `context` tokens, the workspace [`Workspace::new`] allocates for `context` rows (a
/// prompt is prefilled in one step; [`StepGeometry::rows`]) and no W8A8 scratch (a run with
/// `gemm_a=fp8` adds [`Workspace::a8_bytes`] itself).
pub fn run_request(
    weights: u64,
    spec: &StateSpec,
    shape: &ModelShape,
    context: usize,
) -> MemoryRequest {
    serve_request(
        weights,
        spec,
        shape,
        context,
        StepGeometry::rows(context, shape),
        0,
    )
}

/// What a run needs beside the `weights` bytes: a KV pool of `kv_tokens` token slots, rounded up
/// to whole blocks of [`BLOCK_SIZE`], and the [`PADDING_BLOCKS`] beside it (the pool allocates
/// whole blocks and its padding blocks, so the plan counts what is allocated; with no pool, the
/// padding blocks alone), and a workspace for steps of `steps` ([`StepGeometry`]) and
/// [`MAX_LOGIT_ROWS`] of logits per step, with `a8_bytes` more under `gemm_a=fp8` (the W8A8
/// scratch, [`Workspace::a8_bytes`] of the step's rows; 0 otherwise).
/// An overflow saturates to `u64::MAX`, which no plan accepts. The KV cache and the workspace
/// are their own device buffers, not part of the weight arena, but they are counted here all
/// the same, and so is the RoPE table the family uploads at bind time, for all the model's
/// `max_positions` whatever the pool (10 MiB at 40,960 positions of 128), counted with the
/// workspace. Not counted, because they live on the host and only while it runs: at bind time,
/// the RoPE table built on the host before its upload (`max_positions` x `head_dim` values as
/// FP32, then as `f64`, then as BF16: about 21 + 42 + 10 MB at 40,960 positions of 128, and
/// 67 + 134 + 34 MB at 131,072 with YaRN, all freed once the upload is waited for). The host
/// reserve absorbs them. (The step's fixed inputs, their pinned staging areas and the logits'
/// pinned copy are allocated once and counted in the workspace.)
pub fn serve_request(
    weights: u64,
    spec: &StateSpec,
    shape: &ModelShape,
    kv_tokens: usize,
    steps: StepGeometry,
    a8_bytes: u64,
) -> MemoryRequest {
    let pool_tokens = blocks_for(kv_tokens)
        .saturating_add(PADDING_BLOCKS)
        .saturating_mul(BLOCK_SIZE);
    MemoryRequest {
        weights,
        state: spec.bytes_per_token().saturating_mul(pool_tokens as u64),
        workspace: Workspace::bytes(shape, steps, MAX_LOGIT_ROWS)
            .saturating_add(rope_table_bytes(shape.head_dim, shape.max_positions))
            .saturating_add(a8_bytes),
        graphs: 0,
    }
}

/// The target's weights and state with an EAGLE-3 drafter beside them: `weights` plus the
/// drafter's arena ([`Eagle3Checkpoint::device_bytes`], its embedding table only when it is not
/// shared), and `spec` with the draft layer set appended (BF16 whatever the pool's type)
/// ([`StateSpec::with_draft_layer`]). [`serve_request`] over the result counts the drafter's
/// weights as weights and its KV cache in the pool, at every token slot of it.
pub fn count_drafter(
    weights: u64,
    spec: &StateSpec,
    drafter: &Eagle3Checkpoint,
) -> (u64, StateSpec) {
    (
        weights.saturating_add(drafter.device_bytes()),
        spec.clone().with_draft_layer(&drafter.layout),
    )
}

/// The bytes the memory plan reserves for one captured decode graph (0.5.0): the reserve of a
/// session with graphs is [`graph_bytes`]. From the measured size of the 8B's graphs (each about
/// 365 kernels), times two, rounded up. The measurement is `MemAvailable` before and after the
/// capture and a first replay of each graph, a figure of the whole machine: for 32 graphs it read
/// 36.7 to 114.2 MiB in four sessions, and later 0.0 to 108.6 (it also rose), so a graph takes
/// at most a few MiB, below what the figure can resolve. The session turns graphs off only when
/// the measurement passes the reserve by more than its noise (`MEASUREMENT_SLACK` in the engine).
pub const GRAPH_BYTES_EACH: u64 = 8 << 20;

/// The bytes reserved for `graphs` captured decode graphs: `graphs · GRAPH_BYTES_EACH`,
/// saturating (an overflow is a size no plan accepts).
pub fn graph_bytes(graphs: usize) -> u64 {
    (graphs as u64).saturating_mul(GRAPH_BYTES_EACH)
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
