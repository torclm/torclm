//! Row buckets and padding rows: how a decode step of any row count runs one of a few fixed
//! shapes, which CUDA graphs need (design 0.5.0 §3.1).
//!
//! A decode step of `r` rows runs the shape of the smallest bucket of [`ROW_BUCKETS`] that holds
//! it ([`row_bucket`]); [`pad_decode_batch`] fills the bucket with **padding rows**: decode rows
//! of a request of their own ([`PADDING_REQUEST`]) at positions `0, 1, ...` of a table of the two
//! **padding blocks**, which the KV cache allocates beside its planned pool
//! ([`KvCache::padding`](crate::KvCache::padding)). A padding row is an ordinary row: it writes
//! its key and value into a padding block, attends there, and its logits are computed and never
//! read. The allocator, the prefix cache and the printed pool never see the padding blocks, so
//! the pool and every preemption point are what they were without them.
//!
//! **Padding never moves a row's route.** A bucket runs the projections on the kernel its real
//! row count would have run (`blocks::linear_kernel`: 1 row on the GEMV, 2 to 16 on the batched
//! GEMV, more on the tensor-core GEMM), so a real row's bits are the same padded or not: the
//! bucket of 1 is 1, the buckets of 2 to 16 stay at or under 16, and 17 to 32 go to 32. The
//! bucket of 16 is tied to `gemv::MAX_ROWS` at compile time.

use torclm_cache::BLOCK_SIZE;

use super::{RequestId, Row, RowKind, SeqBlocks, StepBatch, Tables};
use crate::ModelError;

/// The row counts a decode step's shape takes: a step of `r` rows runs the smallest bucket at
/// least `r` ([`row_bucket`]).
pub const ROW_BUCKETS: [usize; 6] = [1, 2, 4, 8, 16, 32];

// The bucket of 16 is the batched GEMV's largest launch: buckets 2 to 16 stay on it, as their
// real row counts do, and 32 is past it, on the GEMM, as 17 to 31 rows are.
const _: () = assert!(ROW_BUCKETS[4] == torclm_kernels::gemv::MAX_ROWS);
const _: () = assert!(ROW_BUCKETS[0] == 1 && ROW_BUCKETS[5] == 2 * ROW_BUCKETS[4]);

/// KV blocks allocated beside the planned pool for padding rows: 32 slots, as many as the
/// largest bucket's padding rows (31) need, each at its own position.
pub const PADDING_BLOCKS: usize = 2;

const _: () = assert!(PADDING_BLOCKS * BLOCK_SIZE >= ROW_BUCKETS[5] - 1);

/// The request every padding row belongs to: never a request of the engine (its numbers count
/// up from 0).
pub const PADDING_REQUEST: RequestId = RequestId(u64::MAX);

/// Where the padding blocks are: blocks `first_block` and `first_block + 1`, just past the
/// planned pool ([`KvCache::padding`](crate::KvCache::padding)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PaddingBlocks {
    /// The first padding block: the planned pool's block count.
    pub first_block: u32,
}

impl PaddingBlocks {
    /// The padding blocks, in order: the padding request's table.
    pub fn table(self) -> Vec<u32> {
        (0..PADDING_BLOCKS as u32)
            .map(|i| self.first_block + i)
            .collect()
    }
}

/// The bucket a decode step of `rows` rows runs under a limit of `max_running` requests: the
/// smallest bucket at least `rows`, if it is no larger than `max_running`'s own bucket (the
/// smallest at least `max_running`, or 32 above it). `None` for no rows or past that bucket: a
/// step the captured shapes do not hold runs eager. (A resumed request can bring more decode
/// rows than `max_running`; up to the top bucket they still fit.)
pub fn row_bucket(rows: usize, max_running: usize) -> Option<usize> {
    let top = ROW_BUCKETS
        .into_iter()
        .find(|&b| b >= max_running)
        .unwrap_or(ROW_BUCKETS[ROW_BUCKETS.len() - 1]);
    ROW_BUCKETS
        .into_iter()
        .find(|&b| b >= rows)
        .filter(|&b| rows > 0 && b <= top)
}

/// `batch` filled to `bucket` rows with padding rows: `bucket - rows` decode rows of
/// [`PADDING_REQUEST`] at positions `0, 1, ...` (token 0) on the table `padding` names, after the
/// real rows; their logit rows after the real ones, so a step's logits keep their order and the
/// first `batch.logit_rows().len()` are the real ones. A batch already of `bucket` rows comes
/// back as it is. Refused (`ModelError::Shape`) for a batch with prompt rows, more rows than
/// `bucket`, more padding rows than the padding blocks hold, a batch with the identity table
/// (one request over the whole pool, no room for another table), or one that already holds the
/// padding request; and as [`StepBatch::with_tables`] refuses.
pub fn pad_decode_batch(
    batch: &StepBatch,
    bucket: usize,
    padding: PaddingBlocks,
) -> Result<StepBatch, ModelError> {
    let refused = |detail: String| {
        Err(ModelError::Shape {
            block: "padding",
            detail,
        })
    };
    let rows = batch.rows().len();
    if let Some(row) = batch.rows().iter().position(|r| r.kind != RowKind::Decode) {
        return refused(format!(
            "row {row} is a prompt row; only decode steps are padded"
        ));
    }
    if rows > bucket {
        return refused(format!("{rows} rows do not fit a bucket of {bucket}"));
    }
    let pad = bucket - rows;
    if pad == 0 {
        return Ok(batch.clone());
    }
    if pad > PADDING_BLOCKS * BLOCK_SIZE {
        return refused(format!(
            "{pad} padding rows; the padding blocks hold {}",
            PADDING_BLOCKS * BLOCK_SIZE
        ));
    }
    let Tables::Explicit(tables) = batch.tables() else {
        return refused("a batch with the identity table has no room for padding".to_string());
    };
    if tables.iter().any(|t| t.request == PADDING_REQUEST) {
        return refused("the batch already holds the padding request".to_string());
    }
    let mut all = batch.rows().to_vec();
    all.extend((0..pad as u32).map(|position| Row {
        request: PADDING_REQUEST,
        position,
        token: 0,
        kind: RowKind::Decode,
    }));
    let mut logit_rows = batch.logit_rows().to_vec();
    logit_rows.extend(rows..bucket);
    let mut tables = tables.clone();
    tables.push(SeqBlocks {
        request: PADDING_REQUEST,
        blocks: padding.table(),
    });
    Ok(StepBatch::with_tables(all, logit_rows, tables)?)
}
