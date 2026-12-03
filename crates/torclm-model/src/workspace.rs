//! The activation workspace: every buffer one forward step reads and writes between kernels.
//!
//! One set of buffers for the whole model, sized for `R` rows (the most rows a step may hold)
//! and [`MAX_LOGIT_ROWS`] rows of logits, allocated once and reused by every layer. In M2 a
//! prompt is prefilled in one step, so `R` is the context; M3's chunked prefill shrinks it.
//! Activations are BF16 between kernels (design note, section 3); ids and positions are `u32`.
//!
//! The residual stream alternates between `stream_a` and `stream_b`: a residual add reads
//! [`hidden`](Workspace::hidden) and writes the other one, then [`swap_streams`](Workspace::swap_streams)
//! makes the result the hidden state.

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::Bf16;
use torclm_kernels::rope::RopePositions;

use crate::{MAX_LOGIT_ROWS, ModelError, ModelShape, StepBatch};

/// The buffers of a step. The activation buffers are `rows` rows long (more than a step uses is
/// fine: kernels take the row count of the step); the uploaded [`batch`](Workspace::batch) is
/// replaced by [`upload_batch`](Workspace::upload_batch) with exactly the rows of the batch,
/// because the launchers take its length as the row count.
pub struct Workspace {
    /// The residual stream, `rows x hidden` (one of the two; see [`hidden`](Workspace::hidden)).
    pub stream_a: DeviceBuffer<Bf16>,
    /// The other residual buffer.
    pub stream_b: DeviceBuffer<Bf16>,
    /// A normalized copy of the stream, `rows x hidden`.
    pub normed: DeviceBuffer<Bf16>,
    /// Queries, `rows x (heads * head_dim)`.
    pub q: DeviceBuffer<Bf16>,
    /// Queries after the per-head norm and RoPE, `rows x (heads * head_dim)`.
    pub q_normed: DeviceBuffer<Bf16>,
    /// The attention output, `rows x (heads * head_dim)`.
    pub attn: DeviceBuffer<Bf16>,
    /// Keys, `rows x (kv_heads * head_dim)`.
    pub k: DeviceBuffer<Bf16>,
    /// Keys after the per-head norm, `rows x (kv_heads * head_dim)`.
    pub k_normed: DeviceBuffer<Bf16>,
    /// Values, `rows x (kv_heads * head_dim)`.
    pub v: DeviceBuffer<Bf16>,
    /// The gate projection, `rows x intermediate`.
    pub gate: DeviceBuffer<Bf16>,
    /// The up projection, `rows x intermediate`.
    pub up: DeviceBuffer<Bf16>,
    /// The activation `silu(gate) * up`, `rows x intermediate`.
    pub act: DeviceBuffer<Bf16>,
    /// The rows that go to `lm_head`, `MAX_LOGIT_ROWS x hidden`.
    pub logit_in: DeviceBuffer<Bf16>,
    /// The logits, `MAX_LOGIT_ROWS x vocab`.
    pub logits: DeviceBuffer<Bf16>,
    /// The batch on the device. Its own field, so a layer reads the positions while it writes
    /// the activation buffers. Validated by [`upload_batch`](Workspace::upload_batch).
    pub batch: DeviceBatch,
    shape: ModelShape,
    rows: usize,
}

/// The step's batch on the device: token ids and positions, one per row, uploaded together.
/// Validated by [`Workspace::upload_batch`] (the only way to make one), so the ids, the positions and the validated RoPE
/// positions always describe the same rows.
pub struct DeviceBatch {
    ids: DeviceBuffer<u32>,
    positions: DeviceBuffer<u32>,
    rope_positions: Option<RopePositions>,
    rows: usize,
}

impl DeviceBatch {
    /// The token ids, one per row.
    pub fn ids(&self) -> &DeviceBuffer<u32> {
        &self.ids
    }

    /// The positions, one per row (the ones `rope_positions` validated).
    pub fn positions(&self) -> &DeviceBuffer<u32> {
        &self.positions
    }

    /// Rows of the uploaded batch (zero before the first upload).
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The validated positions, for the RoPE launch.
    pub fn rope_positions(&self) -> Result<&RopePositions, ModelError> {
        self.rope_positions.as_ref().ok_or(ModelError::Shape {
            block: "workspace",
            detail: "no batch has been uploaded".to_string(),
        })
    }
}

impl Workspace {
    /// The bytes the workspace takes for `rows` rows and `logit_rows` rows of logits: what
    /// [`Workspace::new`] allocates, and what the memory plan counts. At most, plus a few KB per
    /// step (the batch's index buffers and `RopePositions` are replaced at every step, with
    /// exactly the rows of the batch). An overflow gives `u64::MAX`, which no plan accepts.
    pub fn bytes(shape: &ModelShape, rows: usize, logit_rows: usize) -> u64 {
        Self::checked_bytes(shape, rows, logit_rows).unwrap_or(u64::MAX)
    }

    fn checked_bytes(shape: &ModelShape, rows: usize, logit_rows: usize) -> Option<u64> {
        let sizes = Sizes::new(shape, rows, logit_rows)?;
        let bf16_values = sizes
            .hidden
            .checked_mul(3)?
            .checked_add(sizes.heads.checked_mul(3)?)?
            .checked_add(sizes.kv.checked_mul(3)?)?
            .checked_add(sizes.inter.checked_mul(3)?)?
            .checked_add(sizes.logit_in)?
            .checked_add(sizes.logits)?;
        bf16_values
            .checked_mul(2)?
            .checked_add((rows as u64).checked_mul(8)?)
    }

    /// Allocates the workspace for steps of up to `rows` rows. Refused when `rows` is zero or
    /// a size overflows.
    pub fn new(gpu: &Gpu, shape: &ModelShape, rows: usize) -> Result<Workspace, ModelError> {
        let sizes = (rows > 0)
            .then_some(())
            .and_then(|()| Sizes::new(shape, rows, MAX_LOGIT_ROWS))
            .ok_or_else(|| ModelError::Shape {
                block: "workspace",
                detail: format!("{rows} rows do not make a workspace"),
            })?;
        let bf16 = |len: u64| {
            // A count that does not fit the address space cannot be allocated: refused.
            let len = usize::try_from(len).map_err(|_| ModelError::Shape {
                block: "workspace",
                detail: format!("{len} values do not fit the address space"),
            })?;
            DeviceBuffer::<Bf16>::zeroed(gpu.stream(), len)
                .map_err(GpuError::driver("allocating the workspace"))
                .map_err(ModelError::from)
        };
        // Empty until `upload_batch`: a step cannot pass the blocks' row checks without one.
        let words = || {
            DeviceBuffer::<u32>::zeroed(gpu.stream(), 0)
                .map_err(GpuError::driver("allocating the workspace"))
        };
        Ok(Workspace {
            stream_a: bf16(sizes.hidden)?,
            stream_b: bf16(sizes.hidden)?,
            normed: bf16(sizes.hidden)?,
            q: bf16(sizes.heads)?,
            q_normed: bf16(sizes.heads)?,
            attn: bf16(sizes.heads)?,
            k: bf16(sizes.kv)?,
            k_normed: bf16(sizes.kv)?,
            v: bf16(sizes.kv)?,
            gate: bf16(sizes.inter)?,
            up: bf16(sizes.inter)?,
            act: bf16(sizes.inter)?,
            logit_in: bf16(sizes.logit_in)?,
            logits: bf16(sizes.logits)?,
            batch: DeviceBatch {
                ids: words()?,
                positions: words()?,
                rope_positions: None,
                rows: 0,
            },
            shape: *shape,
            rows,
        })
    }

    /// Checks `batch` (positions below `capacity`, the KV cache's size; ids below the
    /// vocabulary; no more rows than the workspace holds) and uploads its ids and positions,
    /// waiting for the copies (the GB10 copy rule). Nothing is launched before this succeeds,
    /// so a damaged id or position is an error here, never an out-of-bounds access later.
    pub fn upload_batch(
        &mut self,
        gpu: &Gpu,
        batch: &StepBatch,
        capacity: usize,
    ) -> Result<(), ModelError> {
        batch.check_fits(capacity)?;
        batch.check_tokens(self.shape.vocab)?;
        let rows = batch.rows();
        if rows.len() > self.rows {
            return Err(ModelError::Shape {
                block: "workspace",
                detail: format!(
                    "the batch has {} rows, the workspace holds {}",
                    rows.len(),
                    self.rows
                ),
            });
        }
        let ids: Vec<u32> = rows.iter().map(|r| r.token).collect();
        let positions: Vec<u32> = rows.iter().map(|r| r.position).collect();
        let upload = |host: &[u32]| {
            DeviceBuffer::from_host(gpu.stream(), host)
                .map_err(GpuError::driver("uploading the batch"))
        };
        // Everything is built first and assigned together: an error leaves the previous batch
        // whole. RopePositions refuses a position twice, the last guard before cache writes.
        let rope_positions = RopePositions::new(gpu.stream(), &positions, capacity)?;
        let (ids, positions) = (upload(&ids)?, upload(&positions)?);
        gpu.stream()
            .synchronize()
            .map_err(GpuError::driver("waiting for the batch"))?;
        self.batch = DeviceBatch {
            ids,
            positions,
            rope_positions: Some(rope_positions),
            rows: rows.len(),
        };
        Ok(())
    }

    /// The residual stream as it is now.
    pub fn hidden(&self) -> &DeviceBuffer<Bf16> {
        &self.stream_a
    }

    /// Makes the other buffer the residual stream (after a residual add wrote into it).
    pub fn swap_streams(&mut self) {
        std::mem::swap(&mut self.stream_a, &mut self.stream_b);
    }

    /// The first `rows` rows of the residual stream, as `f64` (for checks).
    pub fn hidden_to_host(&self, gpu: &Gpu, rows: usize) -> Result<Vec<f64>, ModelError> {
        let wanted = self.check_rows("hidden_to_host", rows, self.rows)? * self.shape.hidden;
        let host = self
            .stream_a
            .to_host_vec(gpu.stream())
            .map_err(GpuError::driver("reading the hidden state"))?;
        Ok(host[..wanted]
            .iter()
            .map(|v| f64::from(v.to_f32()))
            .collect())
    }

    /// The first `rows` rows of the logits, as `f32` rows of `vocab` values: row `i` is the
    /// logits of `batch.logit_rows()[i]`. Waits for the work queued before it. It copies all
    /// `MAX_LOGIT_ROWS` rows of the buffer every time (fine for M2; a ranged read comes later).
    pub fn logits_to_host(&self, gpu: &Gpu, rows: usize) -> Result<Vec<Vec<f32>>, ModelError> {
        let wanted = self.check_rows("logits_to_host", rows, MAX_LOGIT_ROWS)? * self.shape.vocab;
        gpu.stream()
            .synchronize()
            .map_err(GpuError::driver("waiting for the logits"))?;
        let host = self
            .logits
            .to_host_vec(gpu.stream())
            .map_err(GpuError::driver("reading the logits"))?;
        Ok(host[..wanted]
            .chunks(self.shape.vocab)
            .map(|row| row.iter().map(|v| v.to_f32()).collect())
            .collect())
    }

    fn check_rows(
        &self,
        what: &'static str,
        rows: usize,
        limit: usize,
    ) -> Result<usize, ModelError> {
        if rows > limit {
            return Err(ModelError::Shape {
                block: "workspace",
                detail: format!("{what}: {rows} rows asked for, the buffer holds {limit}"),
            });
        }
        Ok(rows)
    }
}

/// Value counts of the activation buffers for `rows` rows.
struct Sizes {
    /// `rows x hidden`.
    hidden: u64,
    /// `rows x (heads * head_dim)`.
    heads: u64,
    /// `rows x (kv_heads * head_dim)`.
    kv: u64,
    /// `rows x intermediate`.
    inter: u64,
    /// `logit_rows x hidden`.
    logit_in: u64,
    /// `logit_rows x vocab`.
    logits: u64,
}

impl Sizes {
    fn new(shape: &ModelShape, rows: usize, logit_rows: usize) -> Option<Sizes> {
        let (rows, logit_rows) = (rows as u64, logit_rows as u64);
        let per_row = |a: usize, b: usize| rows.checked_mul((a as u64).checked_mul(b as u64)?);
        Some(Sizes {
            hidden: per_row(shape.hidden, 1)?,
            heads: per_row(shape.heads, shape.head_dim)?,
            kv: per_row(shape.kv_heads, shape.head_dim)?,
            inter: per_row(shape.intermediate, 1)?,
            logit_in: logit_rows.checked_mul(shape.hidden as u64)?,
            logits: logit_rows.checked_mul(shape.vocab as u64)?,
        })
    }
}
