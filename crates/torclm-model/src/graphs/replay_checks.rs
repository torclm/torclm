//! The launch contract on a replay: a graph launches no launcher, so the checks each launcher
//! runs before it launches (and the kernels' `SAFETY` comments rely on) run here, on the staged
//! batch's layout, before the graph is launched (design 0.5.0 §3.2).

use torclm_cache::BLOCK_SIZE;
use torclm_kernels::attention_decode::check_decode_grid;
use torclm_kernels::paged::{check_paged_rows, check_row_set};
use torclm_kernels::rope::check_rope_rows;

use super::GraphKey;
use crate::blocks::check_gather_logit_rows;
use crate::{BatchLayout, MAX_LOGIT_ROWS, ModelError};

/// What a session's replays are checked against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayLimits {
    /// Positions a request may use (the context cap): every position is below it.
    pub max_model_len: usize,
    /// Slots the KV buffers hold, the padding blocks included: every slot is below it.
    pub kernel_capacity: usize,
    /// Splits the decode scratch holds a row.
    pub max_splits: usize,
    /// The vocabulary: the width of a row of logits.
    pub vocab: usize,
    /// Rows the workspace holds (the session's `step_rows`).
    pub step_rows: usize,
}

/// Refuses a staged batch (`layout`, its `logit_rows`) that the graph of `key` must not launch
/// over, naming the first problem: not the key's rows, rows past the workspace's, a prompt row,
/// a position at or past `max_model_len`, a slot at or past `kernel_capacity` or a slot twice
/// (the RoPE store's checks), a table entry outside the pool or a row past its table (the paged
/// attention's), a decode row twice or outside the batch (the row set's), a longest context the
/// key's grid does not cover or a grid wider than the scratch (the decode attention's), a logit
/// row outside the batch or too many (the head's gather). Pure.
pub fn check_replay(
    layout: &BatchLayout,
    logit_rows: &[usize],
    key: GraphKey,
    limits: &ReplayLimits,
) -> Result<(), ModelError> {
    let refused = |detail: String| {
        Err(ModelError::Shape {
            block: "graph replay",
            detail: format!("{key:?}: {detail}"),
        })
    };
    let rows = layout.positions.len();
    if rows != key.rows {
        return refused(format!("the batch has {rows} rows"));
    }
    if rows > limits.step_rows {
        return refused(format!(
            "{rows} rows; the workspace holds {}",
            limits.step_rows
        ));
    }
    if let Some(row) = layout.prompt_rows.first() {
        return refused(format!("row {row} is a prompt row"));
    }
    let kernel_blocks = limits.kernel_capacity / BLOCK_SIZE;
    let end = layout.positions.iter().map(|&p| p as usize + 1).max();
    let checks = [
        check_rope_rows(
            &layout.positions,
            &layout.slots,
            limits.max_model_len,
            limits.kernel_capacity,
        ),
        check_paged_rows(
            &layout.positions,
            &layout.seq,
            &layout.tables,
            layout.table_width,
            kernel_blocks,
        ),
        check_row_set(&layout.decode_rows, rows),
        check_decode_grid(end.unwrap_or(0), key.splits, limits.max_splits),
    ];
    if let Some(detail) = checks.into_iter().find_map(Result::err) {
        return refused(detail);
    }
    let logits = MAX_LOGIT_ROWS * limits.vocab;
    check_gather_logit_rows(rows, limits.vocab, logit_rows, rows * limits.vocab, logits)
        .or_else(|e| refused(e.to_string()))
}
