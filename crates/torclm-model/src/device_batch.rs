//! The step's batch on the device: what [`Workspace::upload_batch`](crate::Workspace::upload_batch)
//! uploads and the blocks read.
//!
//! A batch's rows find their keys and values in the paged pool through their requests' block
//! tables. [`BatchLayout::of`] works that out on the CPU (a pure function, tested without a GPU):
//! each row's sequence (its request's row in the table matrix) and slot, the padded table
//! matrix and the fixed stride it is staged at, and the rows by kind. [`DeviceBatch`] is that
//! layout staged on the device, as the checked kernel inputs ([`RopeRows`], [`PagedRows`], the
//! decode rows as a [`RowSet`] and the prompt rows as [`PrefillRows`]), the token ids and the
//! logit-row indices, with the decode attention's scratch.
//!
//! **Fixed inputs, no wait, no allocation.** Every step stages its batch into one set of
//! buffers allocated at load ([`StepInputs`], sized for the session's steps: its rows, its
//! running requests and its context cap), through two pinned staging areas used in turn (`torclm_gpu::staging`): the copies are queued
//! on the step's stream ahead of its kernels and nothing waits for them, and the step allocates
//! and frees nothing. (0.4.0 waited for every upload, about six synchronizes a step, and kept
//! two sets of growable upload buffers in turn; a fresh allocation per upload had cost a
//! `cuMemAlloc` and a synchronous `cuMemFree` a step.) The addresses never change, and neither
//! does the table matrix's stride, which the CUDA graphs of 0.5.0 rely on.

mod inputs;

use std::cell::{RefCell, RefMut};

use cuda_core::DeviceBuffer;
use torclm_cache::BLOCK_SIZE;
use torclm_gpu::{Fingerprint, Gpu};
use torclm_kernels::attention_prefill::PrefillRows;
use torclm_kernels::paged::{NO_BLOCK, PagedRows, RowSet};
use torclm_kernels::rope::RopeRows;

pub use inputs::StepInputs;

use crate::{ModelError, PoolSlots, RowKind, StepBatch, StepGeometry, Tables};

/// Consecutive prompt rows of one request: where a prefill tile may run without crossing into
/// another request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptRun {
    /// The first row of the run, in the batch.
    pub first_row: u32,
    /// Rows in the run.
    pub rows: u32,
    /// The request's sequence (its row of the table matrix).
    pub seq: u32,
}

/// Where the rows of a batch live in a pool of `capacity` slots, worked out on the CPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchLayout {
    /// Each row's position.
    pub positions: Vec<u32>,
    /// Each row's sequence: the index of its request's table.
    pub seq: Vec<u32>,
    /// Each row's slot in the pool: `table[position / 16] * 16 + position % 16`.
    pub slots: Vec<u32>,
    /// The tables, `[sequence][table_width]`, shorter ones padded with `u32::MAX`: the entries
    /// copied to the device.
    pub tables: Vec<u32>,
    /// Entries per table: the longest table's length.
    pub table_width: usize,
    /// The device matrix's entries a sequence: the fixed stride the tables are staged at and the
    /// width the kernels are given, at least `table_width`.
    pub table_stride: usize,
    /// The indices of the decode rows, in order.
    pub decode_rows: Vec<u32>,
    /// The indices of the prompt rows, in order.
    pub prompt_rows: Vec<u32>,
    /// The prompt rows as runs of consecutive rows of one request, in order.
    pub prompt_runs: Vec<PromptRun>,
}

impl BatchLayout {
    /// The layout of `batch` in a pool of `capacity` slots (`capacity / 16` blocks), its tables
    /// at a stride of `table_stride` entries. [`Tables::Identity`] is one request whose table is
    /// the pool in order (position `p` is slot `p`), as far as its rows reach. Refused when a
    /// row is not inside its table, a table is wider than the stride, or an index does not fit
    /// 32 bits; the batch's own checks (`check_fits`, `with_tables`) refuse the first ones first,
    /// with their names.
    pub fn of(
        batch: &StepBatch,
        capacity: usize,
        table_stride: usize,
    ) -> Result<BatchLayout, ModelError> {
        let refused = |detail: String| ModelError::Shape {
            block: "workspace",
            detail,
        };
        let identity: Vec<u32>;
        let tables: Vec<(crate::RequestId, &[u32])> = match batch.tables() {
            Tables::Identity => {
                // The blocks up to the furthest row's, never past the pool.
                let reach = batch
                    .rows()
                    .iter()
                    .map(|r| r.position as usize / BLOCK_SIZE + 1)
                    .max()
                    .unwrap_or(0)
                    .min(capacity / BLOCK_SIZE);
                let blocks = u32::try_from(reach)
                    .map_err(|_| refused(format!("a pool of {capacity} slots")))?;
                identity = (0..blocks).collect();
                let request = batch.rows().first().map(|r| r.request);
                request
                    .map(|r| vec![(r, identity.as_slice())])
                    .unwrap_or_default()
            }
            Tables::Explicit(tables) => tables
                .iter()
                .map(|t| (t.request, t.blocks.as_slice()))
                .collect(),
        };
        let table_width = tables.iter().map(|(_, b)| b.len()).max().unwrap_or(0);
        if table_width > table_stride {
            return Err(refused(format!(
                "a block table of {table_width} entries is wider than the stride of \
                 {table_stride}"
            )));
        }
        let mut layout = BatchLayout {
            positions: Vec::with_capacity(batch.rows().len()),
            seq: Vec::with_capacity(batch.rows().len()),
            slots: Vec::with_capacity(batch.rows().len()),
            tables: Vec::with_capacity(tables.len() * table_width),
            table_width: table_width.max(1),
            table_stride,
            decode_rows: Vec::new(),
            prompt_rows: Vec::new(),
            prompt_runs: Vec::new(),
        };
        for (_, blocks) in &tables {
            layout.tables.extend_from_slice(blocks);
            let padding = layout.table_width - blocks.len();
            layout.tables.extend(std::iter::repeat_n(NO_BLOCK, padding));
        }
        for (index, row) in batch.rows().iter().enumerate() {
            let (seq, blocks) = tables
                .iter()
                .enumerate()
                .find_map(|(s, (r, b))| (*r == row.request).then_some((s, *b)))
                .ok_or_else(|| refused(format!("row {index} has no block table")))?;
            let p = row.position as usize;
            let block = blocks.get(p / BLOCK_SIZE).ok_or_else(|| {
                refused(format!(
                    "row {index} is at position {p}, past its table of {} blocks",
                    blocks.len()
                ))
            })?;
            let slot = u32::try_from(*block as usize * BLOCK_SIZE + p % BLOCK_SIZE)
                .map_err(|_| refused(format!("row {index}: block {block} has no 32-bit slot")))?;
            let (index, seq) = (index as u32, seq as u32);
            layout.positions.push(row.position);
            layout.seq.push(seq);
            layout.slots.push(slot);
            match row.kind {
                RowKind::Decode => layout.decode_rows.push(index),
                RowKind::Prompt => {
                    layout.prompt_rows.push(index);
                    match layout.prompt_runs.last_mut() {
                        Some(run) if run.seq == seq && run.first_row + run.rows == index => {
                            run.rows += 1;
                        }
                        _ => layout.prompt_runs.push(PromptRun {
                            first_row: index,
                            rows: 1,
                            seq,
                        }),
                    }
                }
            }
        }
        Ok(layout)
    }
}

/// The step's batch on the device: token ids, and for the kernels the checked [`RopeRows`]
/// (positions and slots) and [`PagedRows`] (positions, sequences, block tables), plus the rows
/// by kind and the logit-row indices. Made only by
/// [`Workspace::upload_batch`](crate::Workspace::upload_batch), so all of it always describes the
/// same rows. It keeps the fixed inputs ([`StepInputs`]) and the decode attention's scratch,
/// allocated once by [`Workspace::new`](crate::Workspace::new).
pub struct DeviceBatch {
    inputs: StepInputs,
    staged: Option<Staged>,
    /// An empty buffer: the ids and logit rows before the first upload.
    nothing: DeviceBuffer<u32>,
    /// The decode attention's FP32 partial results. In a `RefCell` because the families call
    /// `blocks::attention` with `&ws.batch` (a shared borrow, so they can borrow the activation
    /// buffers mutably beside it), and that signature is frozen (`models/` is not changed); the
    /// one mutable borrow is inside that call, for the decode launch.
    decode_scratch: RefCell<DeviceBuffer<f32>>,
}

/// The staged parts of a batch: views of the fixed inputs, built together before any is kept.
struct Staged {
    ids: DeviceBuffer<u32>,
    rope: RopeRows,
    paged: PagedRows,
    decode_rows: RowSet,
    prompt_rows: PrefillRows,
    logit_rows: DeviceBuffer<u32>,
    prompt_runs: Vec<PromptRun>,
    rows: usize,
    splits: Option<usize>,
}

impl DeviceBatch {
    /// No rows: what a workspace holds before its first upload, with the fixed inputs for
    /// `geometry`, and a decode scratch of `scratch_len` FP32 values. A step cannot pass the
    /// blocks' row checks with it.
    pub(crate) fn new(
        gpu: &Gpu,
        scratch_len: usize,
        geometry: StepGeometry,
    ) -> Result<DeviceBatch, ModelError> {
        Ok(DeviceBatch {
            inputs: StepInputs::new(gpu, geometry)?,
            staged: None,
            nothing: torclm_gpu::alloc::zeroed(gpu.stream(), 0)?,
            decode_scratch: RefCell::new(torclm_gpu::alloc::zeroed(gpu.stream(), scratch_len)?),
        })
    }

    /// Replaces the staged rows with `batch`, already checked against the planned pool of `pool`
    /// and the vocabulary, for a RoPE table of `table_positions` positions. The kernels are bound
    /// by `pool.kernel`, the pool and its padding blocks (a padding row's slot is there). Every check runs before anything is dropped: the
    /// layout, the fixed inputs' limits, and the checks of the kernels' row types ([`RopeRows`]
    /// refuses a slot twice, the last guard before cache writes; [`PagedRows`] a table entry
    /// outside the pool; [`RowSet`] a row twice), so a refused batch leaves the previous batch
    /// whole. Then the previous batch is dropped and `batch` staged (only a driver error there
    /// leaves no batch, and every launch refuses until the next upload). The copies are queued
    /// on the GPU's stream and **not waited for**: the kernels queued after them read the staged
    /// values. The decode scratch is kept. `splits`, when given, is the decode grid the step's
    /// attention launches ([`forced_splits`](Self::forced_splits)), checked by the caller.
    pub(crate) fn replace(
        &mut self,
        gpu: &Gpu,
        batch: &StepBatch,
        pool: PoolSlots,
        (table_positions, splits): (usize, Option<usize>),
    ) -> Result<(), ModelError> {
        if pool.kernel < pool.planned {
            return Err(ModelError::Shape {
                block: "workspace",
                detail: format!("{pool:?}: the buffers hold fewer slots than the planned pool"),
            });
        }
        let layout = BatchLayout::of(batch, pool.planned, self.inputs.stride())?;
        self.inputs.check_fits(&layout, batch.logit_rows().len())?;
        let kernel_capacity = pool.kernel;
        let kernel_blocks = kernel_capacity / BLOCK_SIZE;
        let ids: Vec<u32> = batch.rows().iter().map(|r| r.token).collect();
        // Each logit row is a row of the batch (`StepBatch` checks it), fewer than `step_rows`,
        // so it fits 32 bits.
        let logit_rows: Vec<u32> = batch.logit_rows().iter().map(|&r| r as u32).collect();
        let rows = (&layout.positions[..], &layout.slots[..]);
        RopeRows::check(rows, table_positions, kernel_capacity)?;
        let paged_rows = (&layout.positions[..], &layout.seq[..], &layout.tables[..]);
        PagedRows::check(paged_rows, layout.table_width, kernel_blocks)?;
        RowSet::check(&layout.decode_rows, ids.len())?;
        RowSet::check(&layout.prompt_rows, ids.len())?;
        // The views of the last batch go now: a fixed input refuses to be staged while one is
        // alive, so no checked row type ever sees its values change.
        self.staged = None;
        let stream = gpu.stream();
        let StepInputs {
            staging,
            ids: ids_in,
            rope: [rope_positions, rope_slots],
            paged: [paged_positions, paged_seq, paged_tables],
            decode_rows,
            prompt_rows: [prompt_set, prompt_tiles],
            logit_rows: logit_in,
            ..
        } = &mut self.inputs;
        let mut area = staging.next()?;
        let rope = RopeRows::staged(
            stream,
            (rope_positions, rope_slots),
            &mut area,
            rows,
            table_positions,
            kernel_capacity,
        )?;
        let paged = PagedRows::staged(
            stream,
            (paged_positions, paged_seq, paged_tables),
            &mut area,
            paged_rows,
            (layout.table_width, layout.table_stride),
            kernel_blocks,
        )?;
        let staged = Staged {
            ids: ids_in.stage(stream, &mut area, &ids)?,
            rope,
            paged,
            decode_rows: RowSet::staged(
                stream,
                decode_rows,
                &mut area,
                &layout.decode_rows,
                ids.len(),
            )?,
            prompt_rows: PrefillRows::staged(
                stream,
                (prompt_set, prompt_tiles),
                &mut area,
                &layout.prompt_rows,
                &layout.seq,
            )?,
            logit_rows: logit_in.stage(stream, &mut area, &logit_rows)?,
            prompt_runs: layout.prompt_runs,
            rows: ids.len(),
            splits,
        };
        area.close(stream)?;
        self.staged = Some(staged);
        Ok(())
    }

    /// Lists the fixed inputs and the decode scratch (what a captured decode graph bakes in).
    pub(crate) fn fingerprint<'a>(&'a self, fp: &mut Fingerprint<'a>) {
        self.inputs.fingerprint(fp);
        fp.cell(&self.decode_scratch);
    }

    /// The fixed inputs the batches are staged into.
    pub fn inputs(&self) -> &StepInputs {
        &self.inputs
    }

    fn staged(&self) -> Result<&Staged, ModelError> {
        self.staged.as_ref().ok_or_else(not_uploaded)
    }

    /// The token ids, one per row.
    pub fn ids(&self) -> &DeviceBuffer<u32> {
        self.staged.as_ref().map_or(&self.nothing, |s| &s.ids)
    }

    /// The indices of the rows whose logits are wanted (`StepBatch::logit_rows`), staged with
    /// the batch: what the head's gather reads.
    pub fn logit_rows(&self) -> &DeviceBuffer<u32> {
        self.staged
            .as_ref()
            .map_or(&self.nothing, |s| &s.logit_rows)
    }

    /// Rows of the uploaded batch (zero before the first upload, or after a refused one).
    pub fn rows(&self) -> usize {
        self.staged.as_ref().map_or(0, |s| s.rows)
    }

    /// The checked positions and slots, for the RoPE launch.
    pub fn rope_rows(&self) -> Result<&RopeRows, ModelError> {
        Ok(&self.staged()?.rope)
    }

    /// The checked positions, sequences and block tables, for the attention launch.
    pub fn paged_rows(&self) -> Result<&PagedRows, ModelError> {
        Ok(&self.staged()?.paged)
    }

    /// The decode rows, for the decode attention.
    pub fn decode_rows(&self) -> Result<&RowSet, ModelError> {
        Ok(&self.staged()?.decode_rows)
    }

    /// The prompt rows and their tiles, for the prefill attention.
    pub fn prompt_rows(&self) -> Result<&PrefillRows, ModelError> {
        Ok(&self.staged()?.prompt_rows)
    }

    /// The decode attention's scratch, borrowed for one launch. Refused if it is already
    /// borrowed (it never is: only `blocks::attention` borrows it, for the length of a call).
    pub fn decode_scratch(&self) -> Result<RefMut<'_, DeviceBuffer<f32>>, ModelError> {
        self.decode_scratch
            .try_borrow_mut()
            .map_err(|_| ModelError::Shape {
                block: "attention",
                detail: "the decode scratch is already in use".to_string(),
            })
    }

    /// The decode grid the staged batch's attention must launch, when it was staged for a graph
    /// capture (`torclm_model::stage`); `None` for every other step, whose grid is the split
    /// bucket of its longest context.
    pub fn forced_splits(&self) -> Option<usize> {
        self.staged.as_ref().and_then(|s| s.splits)
    }

    /// The prompt rows as runs of consecutive rows of one request.
    pub fn prompt_runs(&self) -> &[PromptRun] {
        self.staged.as_ref().map_or(&[], |s| &s.prompt_runs)
    }
}

fn not_uploaded() -> ModelError {
    ModelError::Shape {
        block: "workspace",
        detail: "no batch has been uploaded".to_string(),
    }
}
