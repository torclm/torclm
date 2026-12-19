//! The step's fixed inputs: one set of device buffers, sized for the session's steps (its
//! `step_rows`, its `max_running` requests and its context cap), that every step stages its
//! batch into.

use torclm_cache::BLOCK_SIZE;
use torclm_gpu::{Fingerprint, FixedInput, Gpu, Staging};

use crate::{BatchLayout, MAX_LOGIT_ROWS, ModelError, StepGeometry};

/// The step's inputs, at fixed device addresses: token ids, the RoPE rows (positions, slots),
/// the paged rows (positions, sequences, block tables), the decode rows, the prompt rows and
/// their tiles, and the logit-row indices; with the two pinned staging areas they are copied
/// from. Allocated once for a [`StepGeometry`]: `rows` rows, and a table matrix of `sequences`
/// tables at the fixed stride of [`table_stride`](StepInputs::table_stride) entries (a step holds
/// one table a request, and at most `max_running` requests run); never grown, never replaced,
/// never alternated: a step's copies are queued after the last step's kernels on the same
/// stream, so one set serves every step.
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
    geometry: StepGeometry,
}

/// The capacities, in 32-bit words, of the inputs of a set for `geometry`, in the order of
/// [`StepInputs`]' fields: ids; RoPE positions and slots; paged positions, sequences and tables
/// (`sequences` tables of the stride); decode rows; prompt rows and tiles (two words a tile, at
/// most one tile a row); logit rows.
fn capacities(geometry: StepGeometry) -> Option<[usize; 10]> {
    let StepGeometry {
        rows, sequences, ..
    } = geometry;
    let stride = StepInputs::table_stride(geometry.max_model_len);
    Some([
        rows,
        rows,
        rows,
        rows,
        rows,
        sequences.checked_mul(stride)?,
        rows,
        rows,
        rows.checked_mul(2)?,
        MAX_LOGIT_ROWS,
    ])
}

impl StepInputs {
    /// Entries of a block table: `ceil(max_model_len / 16)`, enough for a request at the
    /// longest context. The table matrix's stride, for the server's life: the kernels are given
    /// this width whatever the step, so their arguments do not change between steps.
    pub fn table_stride(max_model_len: usize) -> usize {
        max_model_len.div_ceil(BLOCK_SIZE)
    }

    /// The 32-bit words of a set for `geometry`: `rows · 9 + sequences · table_stride +
    /// MAX_LOGIT_ROWS` (each staging area holds as many); `None` when it overflows.
    pub fn words(geometry: StepGeometry) -> Option<usize> {
        capacities(geometry)?
            .iter()
            .try_fold(0usize, |sum, &c| sum.checked_add(c))
    }

    /// The bytes a set takes: its device buffers and its two pinned staging areas of the same
    /// size (pinned host memory comes out of the same memory on a unified-memory machine), so
    /// three times [`words`](StepInputs::words) · 4; `u64::MAX` when it overflows, which no
    /// plan accepts.
    pub fn bytes(geometry: StepGeometry) -> u64 {
        Self::words(geometry)
            .and_then(|w| (w as u64).checked_mul(3 * 4))
            .unwrap_or(u64::MAX)
    }

    /// Allocates the set for `geometry`.
    pub fn new(gpu: &Gpu, geometry: StepGeometry) -> Result<StepInputs, ModelError> {
        let (Some(caps), Some(words)) = (capacities(geometry), Self::words(geometry)) else {
            return Err(ModelError::Shape {
                block: "workspace",
                detail: format!("step inputs for {geometry:?} overflow"),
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
            geometry,
        })
    }

    /// Refuses a batch a set for `geometry` cannot hold: more rows than `rows`, a layout at
    /// another stride, a table wider than the stride, more tables than `sequences`, or more
    /// logit rows than [`MAX_LOGIT_ROWS`]. Pure: the checks [`DeviceBatch`](crate::DeviceBatch)
    /// runs before it stages anything.
    pub fn check(
        geometry: StepGeometry,
        layout: &BatchLayout,
        logit_rows: usize,
    ) -> Result<(), ModelError> {
        let refused = |detail: String| {
            Err(ModelError::Shape {
                block: "workspace",
                detail,
            })
        };
        let StepGeometry {
            rows: step_rows,
            sequences,
            max_model_len,
        } = geometry;
        let rows = layout.positions.len();
        let stride = Self::table_stride(max_model_len);
        if rows > step_rows {
            return refused(format!(
                "the batch has {rows} rows; the step inputs hold {step_rows}"
            ));
        }
        if layout.table_width > stride || layout.table_stride != stride {
            return refused(format!(
                "a block table of {} entries at a stride of {}; the step inputs hold {stride} \
                 ({max_model_len} positions)",
                layout.table_width, layout.table_stride
            ));
        }
        let tables = layout.tables.len() / layout.table_width.max(1);
        if tables > sequences {
            return refused(format!("{tables} tables; the step inputs hold {sequences}"));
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
        Self::check(self.geometry, layout, logit_rows)
    }

    /// Lists every input's allocation, in the order of the fields (what a captured decode graph
    /// bakes in; the staging areas are host memory the graph never reads).
    pub(crate) fn fingerprint<'a>(&'a self, fp: &mut Fingerprint<'a>) {
        let [rope_positions, rope_slots] = &self.rope;
        let [paged_positions, paged_seq, paged_tables] = &self.paged;
        let [prompt_set, prompt_tiles] = &self.prompt_rows;
        fp.fixed(&self.ids)
            .fixed(rope_positions)
            .fixed(rope_slots)
            .fixed(paged_positions)
            .fixed(paged_seq)
            .fixed(paged_tables)
            .fixed(&self.decode_rows)
            .fixed(prompt_set)
            .fixed(prompt_tiles)
            .fixed(&self.logit_rows);
    }

    /// What the set is sized for.
    pub fn geometry(&self) -> StepGeometry {
        self.geometry
    }

    /// The rows the set holds.
    pub fn step_rows(&self) -> usize {
        self.geometry.rows
    }

    /// Entries of a table the set holds: the table matrix's stride.
    pub fn stride(&self) -> usize {
        Self::table_stride(self.geometry.max_model_len)
    }
}
