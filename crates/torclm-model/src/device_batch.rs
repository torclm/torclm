//! The step's batch on the device: what [`Workspace::upload_batch`](crate::Workspace::upload_batch)
//! uploads and the blocks read.
//!
//! A batch's rows find their keys and values in the paged pool through their requests' block
//! tables. [`BatchLayout::of`] works that out on the CPU (a pure function, tested without a GPU):
//! each row's sequence (its request's row in the table matrix) and slot, the padded table
//! matrix, and the rows by kind. [`DeviceBatch`] is that layout uploaded, as the checked kernel
//! inputs ([`RopeRows`], [`PagedRows`], the decode rows as a [`RowSet`] and the prompt rows as
//! [`PrefillRows`]), with the decode attention's scratch.
//!
//! **No allocation per step.** The uploads go into two sets of [`UploadBuffer`]s, used in turn:
//! a step writes the set the batch before last used, whose buffers were dropped when the last
//! batch replaced it, so the allocations are reused and nothing is freed. (A fresh allocation per
//! upload cost a `cuMemAlloc`, and the free of the step before's a synchronous `cuMemFree` on
//! cuda-core's retirement thread, which held back the next step's first launches: about 0.7 ms
//! of a 71 ms decode step.) The batch in use is never written: an upload that fails leaves it
//! whole.

use std::cell::{RefCell, RefMut};

use cuda_core::DeviceBuffer;
use torclm_cache::BLOCK_SIZE;
use torclm_gpu::{Gpu, GpuError, UploadBuffer};
use torclm_kernels::attention_prefill::PrefillRows;
use torclm_kernels::paged::{NO_BLOCK, PagedRows, RowSet};
use torclm_kernels::rope::RopeRows;

use crate::{ModelError, RowKind, StepBatch, Tables};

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
    /// The tables, `[sequence][table_width]`, shorter ones padded with `u32::MAX`.
    pub tables: Vec<u32>,
    /// Entries per table: the longest table's length.
    pub table_width: usize,
    /// The indices of the decode rows, in order.
    pub decode_rows: Vec<u32>,
    /// The indices of the prompt rows, in order.
    pub prompt_rows: Vec<u32>,
    /// The prompt rows as runs of consecutive rows of one request, in order.
    pub prompt_runs: Vec<PromptRun>,
}

impl BatchLayout {
    /// The layout of `batch` in a pool of `capacity` slots (`capacity / 16` blocks).
    /// [`Tables::Identity`] is one request whose table is the whole pool in order, so position
    /// `p` is slot `p`. Refused when a row is not inside its table, or an index does not fit 32
    /// bits; the batch's own checks (`check_fits`, `with_tables`) refuse these first, with
    /// their names.
    pub fn of(batch: &StepBatch, capacity: usize) -> Result<BatchLayout, ModelError> {
        let refused = |detail: String| ModelError::Shape {
            block: "workspace",
            detail,
        };
        let identity: Vec<u32>;
        let tables: Vec<(crate::RequestId, &[u32])> = match batch.tables() {
            Tables::Identity => {
                let blocks = u32::try_from(capacity / BLOCK_SIZE)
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
        let mut layout = BatchLayout {
            positions: Vec::with_capacity(batch.rows().len()),
            seq: Vec::with_capacity(batch.rows().len()),
            slots: Vec::with_capacity(batch.rows().len()),
            tables: Vec::with_capacity(tables.len() * table_width),
            table_width: table_width.max(1),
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
/// by kind. Made only by [`Workspace::upload_batch`](crate::Workspace::upload_batch), so all of
/// it always describes the same rows. It also keeps the decode attention's scratch, allocated
/// once by [`Workspace::new`](crate::Workspace::new) and kept across uploads.
pub struct DeviceBatch {
    ids: DeviceBuffer<u32>,
    rope: Option<RopeRows>,
    paged: Option<PagedRows>,
    decode_rows: Option<RowSet>,
    prompt_rows: Option<PrefillRows>,
    prompt_runs: Vec<PromptRun>,
    rows: usize,
    /// The decode attention's FP32 partial results. In a `RefCell` because the families call
    /// `blocks::attention` with `&ws.batch` (a shared borrow, so they can borrow the activation
    /// buffers mutably beside it), and that signature is frozen (`models/` is not changed); the
    /// one mutable borrow is inside that call, for the decode launch.
    decode_scratch: RefCell<DeviceBuffer<f32>>,
    /// The two sets of upload buffers, and the one the next upload writes.
    uploads: [Uploads; 2],
    next: usize,
}

/// The buffers one batch is uploaded into.
#[derive(Default)]
struct Uploads {
    ids: UploadBuffer<u32>,
    rope: [UploadBuffer<u32>; 2],
    paged: [UploadBuffer<u32>; 3],
    decode_rows: UploadBuffer<u32>,
    prompt_rows: [UploadBuffer<u32>; 2],
}

/// The uploaded parts of a batch, built together before any is assigned.
struct Uploaded {
    ids: DeviceBuffer<u32>,
    rope: RopeRows,
    paged: PagedRows,
    decode_rows: RowSet,
    prompt_rows: PrefillRows,
    prompt_runs: Vec<PromptRun>,
    rows: usize,
}

impl DeviceBatch {
    /// No rows: what a workspace holds before its first upload, with a decode scratch of
    /// `scratch_len` FP32 values. A step cannot pass the blocks' row checks with it.
    pub(crate) fn empty(gpu: &Gpu, scratch_len: usize) -> Result<DeviceBatch, ModelError> {
        let alloc = GpuError::driver("allocating the workspace");
        Ok(DeviceBatch {
            ids: DeviceBuffer::<u32>::zeroed(gpu.stream(), 0).map_err(alloc)?,
            rope: None,
            paged: None,
            decode_rows: None,
            prompt_rows: None,
            prompt_runs: Vec::new(),
            rows: 0,
            decode_scratch: RefCell::new(
                DeviceBuffer::<f32>::zeroed(gpu.stream(), scratch_len)
                    .map_err(GpuError::driver("allocating the decode scratch"))?,
            ),
            uploads: Default::default(),
            next: 0,
        })
    }

    /// Replaces the uploaded rows with `batch`, already checked against the pool's `capacity`
    /// slots and the vocabulary, for a RoPE table of `table_positions` positions. [`RopeRows`]
    /// refuses a slot twice, the last guard before cache writes; [`PagedRows`] refuses a table
    /// entry outside the pool. Every copy is waited for (the GB10 copy rule). Everything is
    /// built first, in the set of upload buffers the batch in use does not hold, and assigned
    /// together: an error leaves the previous batch whole. The decode scratch is kept.
    pub(crate) fn replace(
        &mut self,
        gpu: &Gpu,
        batch: &StepBatch,
        capacity: usize,
        table_positions: usize,
    ) -> Result<(), ModelError> {
        let up = Self::upload(
            gpu,
            &mut self.uploads[self.next],
            batch,
            capacity,
            table_positions,
        )?;
        self.next = 1 - self.next;
        self.ids = up.ids;
        self.rope = Some(up.rope);
        self.paged = Some(up.paged);
        self.decode_rows = Some(up.decode_rows);
        self.prompt_rows = Some(up.prompt_rows);
        self.prompt_runs = up.prompt_runs;
        self.rows = up.rows;
        Ok(())
    }

    fn upload(
        gpu: &Gpu,
        into: &mut Uploads,
        batch: &StepBatch,
        capacity: usize,
        table_positions: usize,
    ) -> Result<Uploaded, ModelError> {
        let layout = BatchLayout::of(batch, capacity)?;
        let stream = gpu.stream();
        let rope = RopeRows::new_in(
            stream,
            &mut into.rope,
            &layout.positions,
            &layout.slots,
            table_positions,
            capacity,
        )?;
        let paged = PagedRows::new_in(
            stream,
            &mut into.paged,
            (&layout.positions, &layout.seq, &layout.tables),
            layout.table_width,
            capacity / BLOCK_SIZE,
        )?;
        let ids: Vec<u32> = batch.rows().iter().map(|r| r.token).collect();
        let batch = Uploaded {
            ids: into.ids.upload(stream, &ids)?,
            rope,
            paged,
            decode_rows: RowSet::new_in(
                stream,
                &mut into.decode_rows,
                &layout.decode_rows,
                ids.len(),
            )?,
            prompt_rows: PrefillRows::new_in(
                stream,
                &mut into.prompt_rows,
                &layout.prompt_rows,
                &layout.seq,
            )?,
            prompt_runs: layout.prompt_runs,
            rows: ids.len(),
        };
        stream
            .synchronize()
            .map_err(GpuError::driver("waiting for the batch"))?;
        Ok(batch)
    }

    /// The token ids, one per row.
    pub fn ids(&self) -> &DeviceBuffer<u32> {
        &self.ids
    }

    /// Rows of the uploaded batch (zero before the first upload).
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The checked positions and slots, for the RoPE launch.
    pub fn rope_rows(&self) -> Result<&RopeRows, ModelError> {
        self.rope.as_ref().ok_or_else(not_uploaded)
    }

    /// The checked positions, sequences and block tables, for the attention launch.
    pub fn paged_rows(&self) -> Result<&PagedRows, ModelError> {
        self.paged.as_ref().ok_or_else(not_uploaded)
    }

    /// The decode rows, for the decode attention.
    pub fn decode_rows(&self) -> Result<&RowSet, ModelError> {
        self.decode_rows.as_ref().ok_or_else(not_uploaded)
    }

    /// The prompt rows and their tiles, for the prefill attention.
    pub fn prompt_rows(&self) -> Result<&PrefillRows, ModelError> {
        self.prompt_rows.as_ref().ok_or_else(not_uploaded)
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

    /// The prompt rows as runs of consecutive rows of one request.
    pub fn prompt_runs(&self) -> &[PromptRun] {
        &self.prompt_runs
    }
}

fn not_uploaded() -> ModelError {
    ModelError::Shape {
        block: "workspace",
        detail: "no batch has been uploaded".to_string(),
    }
}
