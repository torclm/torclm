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
/// fine: kernels take the row count of the step); `ids` and `positions` are replaced by
/// [`upload_batch`](Workspace::upload_batch) with exactly the rows of the batch, because the
/// launchers take their length as the row count.
pub struct Workspace {
    /// The residual stream, `rows x hidden` (one of the two; see [`hidden`](Workspace::hidden)).
    pub stream_a: DeviceBuffer<Bf16>,
    /// The other residual buffer.
    pub stream_b: DeviceBuffer<Bf16>,
    /// A normalized copy of the stream, `rows x hidden`.
    pub normed: DeviceBuffer<Bf16>,
    /// Queries, `rows x hidden`.
    pub q: DeviceBuffer<Bf16>,
    /// Queries after the per-head norm and RoPE, `rows x hidden`.
    pub q_normed: DeviceBuffer<Bf16>,
    /// The attention output, `rows x hidden`.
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
    /// The token ids of the uploaded batch, one per row.
    pub ids: DeviceBuffer<u32>,
    /// The positions of the uploaded batch, one per row.
    pub positions: DeviceBuffer<u32>,
    /// The rows that go to `lm_head`, `MAX_LOGIT_ROWS x hidden`.
    pub logit_in: DeviceBuffer<Bf16>,
    /// The logits, `MAX_LOGIT_ROWS x vocab`.
    pub logits: DeviceBuffer<Bf16>,
    shape: ModelShape,
    rows: usize,
    rope_positions: Option<RopePositions>,
}

impl Workspace {
    /// Bytes the workspace takes for `rows` rows and `logit_rows` rows of logits: what
    /// [`Workspace::new`] allocates, and what the memory plan counts.
    pub fn bytes(shape: &ModelShape, rows: usize, logit_rows: usize) -> u64 {
        let (rows, logit_rows) = (rows as u64, logit_rows as u64);
        let kv = (shape.kv_heads * shape.head_dim) as u64;
        let (hidden, inter, vocab) = (
            shape.hidden as u64,
            shape.intermediate as u64,
            shape.vocab as u64,
        );
        let bf16_values =
            rows * (6 * hidden + 3 * kv + 3 * inter) + logit_rows * hidden + logit_rows * vocab;
        let u32_values = 2 * rows;
        2 * bf16_values + 4 * u32_values
    }

    /// Allocates the workspace for steps of up to `rows` rows.
    pub fn new(gpu: &Gpu, shape: &ModelShape, rows: usize) -> Result<Workspace, GpuError> {
        let bf16 = |len: usize| {
            DeviceBuffer::<Bf16>::zeroed(gpu.stream(), len)
                .map_err(GpuError::driver("allocating the workspace"))
        };
        let words = |len: usize| {
            DeviceBuffer::<u32>::zeroed(gpu.stream(), len)
                .map_err(GpuError::driver("allocating the workspace"))
        };
        let hidden = rows * shape.hidden;
        let kv = rows * shape.kv_heads * shape.head_dim;
        let inter = rows * shape.intermediate;
        Ok(Workspace {
            stream_a: bf16(hidden)?,
            stream_b: bf16(hidden)?,
            normed: bf16(hidden)?,
            q: bf16(hidden)?,
            q_normed: bf16(hidden)?,
            attn: bf16(hidden)?,
            k: bf16(kv)?,
            k_normed: bf16(kv)?,
            v: bf16(kv)?,
            gate: bf16(inter)?,
            up: bf16(inter)?,
            act: bf16(inter)?,
            ids: words(rows)?,
            positions: words(rows)?,
            logit_in: bf16(MAX_LOGIT_ROWS * shape.hidden)?,
            logits: bf16(MAX_LOGIT_ROWS * shape.vocab)?,
            shape: *shape,
            rows,
            rope_positions: None,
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
        // RopePositions refuses a position twice: the last guard before the cache writes.
        self.rope_positions = Some(RopePositions::new(gpu.stream(), &positions, capacity)?);
        self.ids = upload(&ids)?;
        self.positions = upload(&positions)?;
        gpu.stream()
            .synchronize()
            .map_err(GpuError::driver("waiting for the batch"))?;
        Ok(())
    }

    /// The validated positions of the uploaded batch, for the RoPE launch.
    pub fn rope_positions(&self) -> Result<&RopePositions, ModelError> {
        self.rope_positions.as_ref().ok_or(ModelError::Shape {
            block: "workspace",
            detail: "no batch has been uploaded".to_string(),
        })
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

    /// The first `rows` rows of the logits, as `f32` rows of `vocab` values. Waits for the
    /// work queued before it.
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
