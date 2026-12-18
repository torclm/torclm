//! The step's fixed inputs: one set of device buffers, sized for the session's `step_rows` and
//! the model's longest context, that every step stages its batch into.

use torclm_cache::BLOCK_SIZE;
use torclm_gpu::{FixedInput, Gpu, Staging};

use crate::{BatchLayout, MAX_LOGIT_ROWS, ModelError};

/// The step's inputs, at fixed device addresses: token ids, the RoPE rows (positions, slots),
/// the paged rows (positions, sequences, block tables), the decode rows, the prompt rows and
/// their tiles, and the logit-row indices; with the two pinned staging areas they are copied
/// from. Allocated once, for `step_rows` rows and tables of up to
/// [`table_stride`](StepInputs::table_stride) entries, one per sequence of a step (at most one
/// sequence per row); never grown, never replaced, never alternated: a step's copies are queued
/// after the last step's kernels on the same stream, so one set serves every step.
pub struct StepInputs {
    pub(super) staging: Staging,
    pub(super) ids: FixedInput<u32>,
    /// Positions, slots.
    pub(super) rope: [FixedInput<u32>; 2],
    /// Positions, sequences, tables.
    pub(super) paged: [FixedInput<u32>; 3],
    pub(super) decode_rows: FixedInput<u32>,
    /// Rows, tiles.
    pub(super) prompt_rows: [FixedInput<u32>; 2],
    pub(super) logit_rows: FixedInput<u32>,
    step_rows: usize,
    max_model_len: usize,
}

/// The capacities, in 32-bit words, of the inputs of a set for `rows` rows and tables of
/// `stride` entries, in the order of [`StepInputs`]' fields: ids; RoPE positions and slots;
/// paged positions, sequences and tables; decode rows; prompt rows and tiles (two words a
/// tile, at most one tile a row); logit rows.
fn capacities(rows: usize, stride: usize) -> Option<[usize; 10]> {
    Some([
        rows,
        rows,
        rows,
        rows,
        rows,
        rows.checked_mul(stride)?,
        rows,
        rows,
        rows.checked_mul(2)?,
        MAX_LOGIT_ROWS,
    ])
}

impl StepInputs {
    /// Entries of a block table: `ceil(max_model_len / 16)`, enough for a request at the
    /// longest context.
    pub fn table_stride(max_model_len: usize) -> usize {
        max_model_len.div_ceil(BLOCK_SIZE)
    }

    /// The 32-bit words of a set for `step_rows` rows and contexts of up to `max_model_len`
    /// positions: `step_rows · (9 + table_stride) + MAX_LOGIT_ROWS` (each staging area holds as
    /// many); `None` when it overflows.
    pub fn words(step_rows: usize, max_model_len: usize) -> Option<usize> {
        capacities(step_rows, Self::table_stride(max_model_len))?
            .iter()
            .try_fold(0usize, |sum, &c| sum.checked_add(c))
    }

    /// The bytes a set takes: its device buffers and its two pinned staging areas of the same
    /// size (pinned host memory comes out of the same memory on a unified-memory machine), so
    /// three times [`words`](StepInputs::words) · 4; `u64::MAX` when it overflows, which no
    /// plan accepts.
    pub fn bytes(step_rows: usize, max_model_len: usize) -> u64 {
        Self::words(step_rows, max_model_len)
            .and_then(|w| (w as u64).checked_mul(3 * 4))
            .unwrap_or(u64::MAX)
    }

    /// Allocates the set for steps of up to `step_rows` rows and contexts of up to
    /// `max_model_len` positions.
    pub fn new(
        gpu: &Gpu,
        step_rows: usize,
        max_model_len: usize,
    ) -> Result<StepInputs, ModelError> {
        let stride = Self::table_stride(max_model_len);
        let (Some(caps), Some(words)) = (
            capacities(step_rows, stride),
            Self::words(step_rows, max_model_len),
        ) else {
            return Err(ModelError::Shape {
                block: "workspace",
                detail: format!("step inputs for {step_rows} rows and tables of {stride} overflow"),
            });
        };
        let s = gpu.stream();
        let fixed = |i: usize| FixedInput::<u32>::new(s, caps[i]).map_err(ModelError::from);
        Ok(StepInputs {
            staging: Staging::new(gpu.context(), words)?,
            ids: fixed(0)?,
            rope: [fixed(1)?, fixed(2)?],
            paged: [fixed(3)?, fixed(4)?, fixed(5)?],
            decode_rows: fixed(6)?,
            prompt_rows: [fixed(7)?, fixed(8)?],
            logit_rows: fixed(9)?,
            step_rows,
            max_model_len,
        })
    }

    /// Refuses a batch the set cannot hold: more rows than `step_rows`, a table wider than the
    /// stride of `max_model_len` positions, more tables than rows, or more logit rows than
    /// [`MAX_LOGIT_ROWS`]. Pure: the checks [`DeviceBatch`](crate::DeviceBatch) runs before it
    /// stages anything.
    pub fn check(
        step_rows: usize,
        max_model_len: usize,
        layout: &BatchLayout,
        logit_rows: usize,
    ) -> Result<(), ModelError> {
        let refused = |detail: String| {
            Err(ModelError::Shape {
                block: "workspace",
                detail,
            })
        };
        let rows = layout.positions.len();
        let stride = Self::table_stride(max_model_len);
        if rows > step_rows {
            return refused(format!(
                "the batch has {rows} rows; the step inputs hold {step_rows}"
            ));
        }
        if layout.table_width > stride {
            return refused(format!(
                "a block table of {} entries; the step inputs hold {stride} ({max_model_len} \
                 positions)",
                layout.table_width
            ));
        }
        if layout.tables.len() > step_rows.saturating_mul(stride) {
            return refused(format!(
                "{} tables; the step inputs hold {step_rows}",
                layout.tables.len() / layout.table_width.max(1)
            ));
        }
        if logit_rows > MAX_LOGIT_ROWS {
            return refused(format!(
                "{logit_rows} logit rows; the step inputs hold {MAX_LOGIT_ROWS}"
            ));
        }
        Ok(())
    }

    /// [`check`](StepInputs::check) against this set.
    pub fn check_fits(&self, layout: &BatchLayout, logit_rows: usize) -> Result<(), ModelError> {
        Self::check(self.step_rows, self.max_model_len, layout, logit_rows)
    }

    /// The rows the set holds.
    pub fn step_rows(&self) -> usize {
        self.step_rows
    }

    /// Entries of a table the set holds.
    pub fn stride(&self) -> usize {
        Self::table_stride(self.max_model_len)
    }
}
