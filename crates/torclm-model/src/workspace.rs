//! The activation workspace: every buffer one forward step reads and writes between kernels.
//!
//! One set of buffers for the whole model, sized for `R` rows (the most rows a step may hold)
//! and [`MAX_LOGIT_ROWS`] rows of logits, allocated once and reused by every layer. `R` is the
//! session's step rows: the context when a prompt is prefilled in one step (M2's geometry),
//! fewer when a longer prompt is prefilled in chunks. Activations are BF16 between kernels
//! (design note, section 3); ids, positions, slots and tables are `u32`.
//!
//! The residual stream alternates between `stream_a` and `stream_b`: a residual add reads
//! [`hidden`](Workspace::hidden) and writes the other one, then
//! [`swap_streams`](Workspace::swap_streams) makes the result the hidden state.

use crate::blocks::A8Scratch;
use crate::{
    DeviceBatch, MAX_LOGIT_ROWS, ModelError, ModelShape, PoolSlots, StepBatch, StepInputs,
};
use cuda_core::DeviceBuffer;
use torclm_gpu::{Fingerprint, Gpu, GpuError, PinnedBuffer, range_mut};
use torclm_kernels::Bf16;
use torclm_kernels::attention_decode::{check_decode_grid, max_splits, scratch_len};
use torclm_kernels::registry::Kernels;
use torclm_kernels::sample::select::PARAM_WORDS;

mod sampler;

/// What a workspace's step inputs are sized for: steps of up to `rows` rows, of up to
/// `sequences` requests, each request's positions below `max_model_len`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepGeometry {
    /// Rows a step holds at most (the session's `step_rows`).
    pub rows: usize,
    /// Requests a step holds at most: tables of the table matrix (a server's `max_running`).
    pub sequences: usize,
    /// Positions one request may use (the context cap): the table matrix's stride is
    /// `ceil(max_model_len / 16)` entries.
    pub max_model_len: usize,
}

impl StepGeometry {
    /// Steps of `rows` rows with a table for each row and contexts up to `shape.max_positions`:
    /// the most any batch of `rows` rows can ask, what [`Workspace::new`] sizes for (the checks'
    /// workspaces; a session sizes for its own requests and context cap).
    pub fn rows(rows: usize, shape: &ModelShape) -> StepGeometry {
        StepGeometry {
            rows,
            sequences: rows,
            max_model_len: shape.max_positions,
        }
    }
}

/// The buffers of a step. The activation buffers are `rows` rows long (more than a step uses is
/// fine: kernels take the row count of the step); the uploaded [`batch`](Workspace::batch) is
/// replaced by [`upload_batch`](Workspace::upload_batch) with exactly the rows of the batch,
/// because the launchers take its length as the row count.
pub struct Workspace {
    /// The residual stream, `rows x hidden` (one of the two; see [`hidden`](Workspace::hidden)).
    pub stream_a: DeviceBuffer<Bf16>,
    /// The other residual buffer.
    pub stream_b: DeviceBuffer<Bf16>,
    /// A normalized copy of the stream, `rows x hidden`: the input of the projection after it.
    pub normed: DeviceBuffer<Bf16>,
    /// A projection's output before its residual add (`o_proj`, `down_proj`), `rows x hidden`.
    /// Its own buffer, because the add that reads it also writes the norm of its sum to `normed`.
    pub proj: DeviceBuffer<Bf16>,
    /// The fused q/k/v projection's output, `rows x ((heads + 2 kv_heads) * head_dim)`: each row
    /// holds the token's queries, keys and values side by side.
    pub qkv: DeviceBuffer<Bf16>,
    /// Queries after the per-head norm and RoPE (what attention reads), `rows x (heads *
    /// head_dim)`; the keys go straight to the KV cache.
    pub q: DeviceBuffer<Bf16>,
    /// The attention output, `rows x (heads * head_dim)`.
    pub attn: DeviceBuffer<Bf16>,
    /// The fused gate/up projection's output, `rows x (2 * intermediate)`: each row holds the
    /// gate's values, then the up projection's.
    pub gate_up: DeviceBuffer<Bf16>,
    /// The activation `silu(gate) * up`, `rows x intermediate`.
    pub act: DeviceBuffer<Bf16>,
    /// The rows that go to `lm_head`, `MAX_LOGIT_ROWS x hidden`.
    pub logit_in: DeviceBuffer<Bf16>,
    /// The logits, `MAX_LOGIT_ROWS x vocab`.
    pub logits: DeviceBuffer<Bf16>,
    /// The logits on the host, `MAX_LOGIT_ROWS x vocab` of page-locked memory, allocated once:
    /// where [`logits_to_host`](Workspace::logits_to_host) copies a step's logits before it
    /// widens them. Invariant (design §3.1, for later work such as logprobs or a GPU sampler):
    /// nothing reads this buffer after the next step that writes it is launched.
    logits_host: PinnedBuffer<Bf16>,
    /// The greedy choice of each logit row (`argmax::decode`'s words), `MAX_LOGIT_ROWS`, written
    /// by every step after `lm_head` (0.7.0): what a verify step or a greedy step reads back
    /// instead of the logits.
    pub ids: DeviceBuffer<u32>,
    /// The words on the host, `MAX_LOGIT_ROWS` of page-locked memory, as `logits_host`.
    ids_host: PinnedBuffer<u32>,
    /// The device sampler's parameters (0.9.0 W7), `MAX_LOGIT_ROWS x PARAM_WORDS` words
    /// ([`upload_sample_params`](Workspace::upload_sample_params)); it writes its words to `ids`.
    pub sample_params: DeviceBuffer<u32>,
    sample_params_host: PinnedBuffer<u32>,
    /// The batch on the device. Its own field, so a layer reads the positions and tables while
    /// it writes the activation buffers. Validated by [`upload_batch`](Workspace::upload_batch).
    pub batch: DeviceBatch,
    /// The FP8 activations of the W8A8 product (`gemm_a=fp8`): empty until
    /// [`enable_a8`](Workspace::enable_a8), then `rows` rows of the widest projection input.
    pub a8: A8Scratch,
    /// The residual rows an EAGLE-3 drafter reads (0.7.0 V11): `None` until
    /// [`enable_aux`](Workspace::enable_aux), and then nothing else changes in a step but the
    /// copies [`capture_aux`](Workspace::capture_aux) adds.
    pub aux: Option<AuxRows>,
    shape: ModelShape,
    rows: usize,
}

/// The target's residual stream entering three layers, for every row of the last step: `[3][rows]
/// [hidden]` BF16, plane `j` written as the step reaches layer `layers[j]` (copy kernels inside
/// the step, so a graphed step captures them too; no host sync).
pub struct AuxRows {
    /// The layers, in the order of the planes.
    pub layers: [usize; AUX_PLANES],
    /// The planes, `AUX_PLANES · rows · hidden` values.
    pub planes: DeviceBuffer<Bf16>,
    /// One zero: the copy is a gather of one row as wide as the rows copied.
    zero: DeviceBuffer<u32>,
}

/// The planes of [`AuxRows`]: EAGLE-3 reads three layers.
pub const AUX_PLANES: usize = 3;

impl Workspace {
    /// The bytes the workspace takes for steps of `geometry` and `logit_rows` rows of logits:
    /// what [`Workspace::with_geometry`] allocates, and what the memory plan counts: the
    /// activation buffers of `geometry.rows` rows; the step's fixed inputs for `geometry`, with
    /// their two pinned staging areas ([`StepInputs::bytes`]); the pinned copy of the logits (`logit_rows
    /// x vocab` BF16 values, host memory, but the same memory on a unified-memory machine); and
    /// the decode attention's scratch, FP32, sized for the model's longest context
    /// (`attention_decode::scratch_len(heads, head_dim, max_positions)`, whatever `rows`). An
    /// overflow gives `u64::MAX`, which no plan accepts.
    pub fn bytes(shape: &ModelShape, geometry: StepGeometry, logit_rows: usize) -> u64 {
        Self::checked_bytes(shape, geometry, logit_rows).unwrap_or(u64::MAX)
    }

    fn checked_bytes(shape: &ModelShape, geometry: StepGeometry, logit_rows: usize) -> Option<u64> {
        let sizes = Sizes::new(shape, geometry.rows, logit_rows)?;
        // 4 of hidden (two streams, normed, proj); 3 of the queries' width (q, attn, and in qkv)
        // and 2 of the keys' (the keys and values in qkv); 3 of intermediate (gate_up, act).
        let bf16_values = sizes
            .hidden
            .checked_mul(4)?
            .checked_add(sizes.heads.checked_mul(3)?)?
            .checked_add(sizes.kv.checked_mul(2)?)?
            .checked_add(sizes.inter.checked_mul(3)?)?
            .checked_add(sizes.logit_in)?
            .checked_add(sizes.logits.checked_mul(2)?)?;
        // The greedy words on the device and their pinned copy: two u32, the size of four BF16;
        // the sampler's parameters and their pinned copy likewise.
        let bf16_values = bf16_values
            .checked_add(sizes.ids.checked_mul(4)?)?
            .checked_add(sizes.params.checked_mul(4)?)?;
        let scratch = scratch_len(shape.heads, shape.head_dim, shape.max_positions)? as u64;
        let inputs = StepInputs::bytes(geometry);
        (inputs != u64::MAX).then_some(())?;
        bf16_values
            .checked_mul(2)?
            .checked_add(inputs)?
            .checked_add(scratch.checked_mul(4)?)
    }

    /// Allocates the workspace for steps of up to `rows` rows of any requests
    /// ([`StepGeometry::rows`]). Refused when `rows` is zero or a size overflows.
    pub fn new(gpu: &Gpu, shape: &ModelShape, rows: usize) -> Result<Workspace, ModelError> {
        Self::with_geometry(gpu, shape, StepGeometry::rows(rows, shape))
    }

    /// Allocates the workspace for steps of `geometry`: what a session allocates, its step
    /// inputs sized for its own running requests and context cap. Refused when `geometry` has
    /// no rows or no sequences, or a size overflows.
    pub fn with_geometry(
        gpu: &Gpu,
        shape: &ModelShape,
        geometry: StepGeometry,
    ) -> Result<Workspace, ModelError> {
        let rows = geometry.rows;
        if geometry.sequences == 0 {
            return Err(ModelError::Shape {
                block: "workspace",
                detail: format!("step inputs for 0 requests ({geometry:?})"),
            });
        }
        let sizes = (rows > 0)
            .then_some(())
            .and_then(|()| Sizes::new(shape, rows, MAX_LOGIT_ROWS))
            .ok_or_else(|| ModelError::Shape {
                block: "workspace",
                detail: format!("{rows} rows do not make a workspace"),
            })?;
        let scratch =
            scratch_len(shape.heads, shape.head_dim, shape.max_positions).ok_or_else(|| {
                ModelError::Shape {
                    block: "workspace",
                    detail: format!(
                        "a decode scratch for {} heads over {} positions overflows",
                        shape.heads, shape.max_positions
                    ),
                }
            })?;
        let overflow = || ModelError::Shape {
            block: "workspace",
            detail: format!("{rows} rows of the fused projections overflow"),
        };
        let bf16 = |len: u64| {
            // A count that does not fit the address space cannot be allocated: refused.
            let len = usize::try_from(len).map_err(|_| ModelError::Shape {
                block: "workspace",
                detail: format!("{len} values do not fit the address space"),
            })?;
            torclm_gpu::alloc::zeroed::<Bf16>(gpu.stream(), len).map_err(ModelError::from)
        };
        Ok(Workspace {
            stream_a: bf16(sizes.hidden)?,
            stream_b: bf16(sizes.hidden)?,
            normed: bf16(sizes.hidden)?,
            proj: bf16(sizes.hidden)?,
            qkv: bf16(
                sizes
                    .heads
                    .checked_add(sizes.kv.checked_mul(2).ok_or_else(overflow)?)
                    .ok_or_else(overflow)?,
            )?,
            q: bf16(sizes.heads)?,
            attn: bf16(sizes.heads)?,
            gate_up: bf16(sizes.inter.checked_mul(2).ok_or_else(overflow)?)?,
            act: bf16(sizes.inter)?,
            logit_in: bf16(sizes.logit_in)?,
            logits: bf16(sizes.logits)?,
            logits_host: PinnedBuffer::new(
                gpu.context(),
                usize::try_from(sizes.logits).map_err(|_| overflow())?,
            )?,
            ids: torclm_gpu::alloc::zeroed::<u32>(
                gpu.stream(),
                usize::try_from(sizes.ids).map_err(|_| overflow())?,
            )?,
            ids_host: PinnedBuffer::new(
                gpu.context(),
                usize::try_from(sizes.ids).map_err(|_| overflow())?,
            )?,
            sample_params: torclm_gpu::alloc::zeroed::<u32>(
                gpu.stream(),
                usize::try_from(sizes.params).map_err(|_| overflow())?,
            )?,
            sample_params_host: PinnedBuffer::new(
                gpu.context(),
                usize::try_from(sizes.params).map_err(|_| overflow())?,
            )?,
            batch: DeviceBatch::new(gpu, scratch, geometry)?,
            a8: A8Scratch::empty(gpu)?,
            aux: None,
            shape: *shape,
            rows,
        })
    }

    /// The widest input of a layer's projections, `max(hidden, heads · head_dim, intermediate)`:
    /// what the W8A8 scratch holds a row of.
    pub fn a8_width(shape: &ModelShape) -> usize {
        shape
            .hidden
            .max(shape.heads * shape.head_dim)
            .max(shape.intermediate)
    }

    /// The bytes [`enable_a8`](Workspace::enable_a8) allocates for `rows` rows of `shape`: the
    /// codes and scales of `rows` rows of [`a8_width`](Workspace::a8_width) values
    /// ([`A8Scratch::bytes`]); `u64::MAX` when it overflows, which no plan accepts. The memory
    /// plan counts them under `gemm_a=fp8` (`plan::serve_request`'s `a8_bytes`).
    pub fn a8_bytes(shape: &ModelShape, rows: usize) -> u64 {
        A8Scratch::bytes(rows, Self::a8_width(shape)).unwrap_or(u64::MAX)
    }

    /// The bytes [`enable_a4`](Workspace::enable_a4) allocates for `rows` rows of `shape`
    /// ([`A8Scratch::bytes_a4`]); `u64::MAX` when it overflows. The memory plan counts them under
    /// `gemm_a=fp4`.
    pub fn a4_bytes(shape: &ModelShape, rows: usize) -> u64 {
        A8Scratch::bytes_a4(rows, Self::a8_width(shape)).unwrap_or(u64::MAX)
    }

    /// Makes room for FP4 activations (W4A4, `gemm_a=fp4`): the scratch of
    /// [`A8Scratch::new_a4`] for the workspace's rows of up to `max_k` values, allocated once.
    pub fn enable_a4(&mut self, gpu: &Gpu, max_k: usize) -> Result<(), ModelError> {
        self.a8 = A8Scratch::new_a4(gpu, self.rows, max_k)?;
        Ok(())
    }

    /// Makes room for FP8 activations (W8A8, `gemm_a=fp8`): a scratch of the workspace's rows of
    /// up to `max_k` values (a multiple of 128, normally [`a8_width`](Workspace::a8_width)),
    /// allocated once. Called at bind when the precision configuration's `gemm_a` is FP8.
    pub fn enable_a8(&mut self, gpu: &Gpu, max_k: usize) -> Result<(), ModelError> {
        self.a8 = A8Scratch::new(gpu, self.rows, max_k)?;
        Ok(())
    }

    /// The bytes [`enable_aux`](Workspace::enable_aux) allocates for steps of `rows` rows.
    pub fn aux_bytes(shape: &ModelShape, rows: usize) -> u64 {
        (AUX_PLANES as u64)
            .saturating_mul(rows as u64)
            .saturating_mul(shape.hidden as u64)
            .saturating_mul(2)
            .saturating_add(4)
    }

    /// Captures the residual stream entering each of `layers` from now on
    /// ([`capture_aux`](Workspace::capture_aux)), for an EAGLE-3 drafter. Refused for a layer
    /// past the model's.
    pub fn enable_aux(&mut self, gpu: &Gpu, layers: [usize; AUX_PLANES]) -> Result<(), ModelError> {
        if let Some(l) = layers.iter().find(|&&l| l >= self.shape.layers) {
            return Err(ModelError::Shape {
                block: "workspace",
                detail: format!("aux rows of layer {l} in a model of {}", self.shape.layers),
            });
        }
        let len = AUX_PLANES
            .checked_mul(self.rows)
            .and_then(|n| n.checked_mul(self.shape.hidden))
            .ok_or_else(|| ModelError::Shape {
                block: "workspace",
                detail: format!("aux rows of {} rows overflow", self.rows),
            })?;
        self.aux = Some(AuxRows {
            layers,
            planes: torclm_gpu::alloc::zeroed::<Bf16>(gpu.stream(), len)?,
            zero: torclm_gpu::alloc::zeroed::<u32>(gpu.stream(), 1)?,
        });
        Ok(())
    }

    /// Copies the first `rows` rows of the residual stream (the stream entering `layer`) into
    /// the aux plane of `layer`, when the workspace captures it; nothing otherwise (no launch). A
    /// copy of the values, bit for bit: one launch of the gather kernel over a single row of
    /// `rows · hidden` values.
    pub fn capture_aux(
        &mut self,
        gpu: &Gpu,
        kernels: &Kernels,
        layer: usize,
        rows: usize,
    ) -> Result<(), ModelError> {
        let Some(aux) = &mut self.aux else {
            return Ok(());
        };
        let Some(plane) = aux.layers.iter().position(|&l| l == layer) else {
            return Ok(());
        };
        let width = rows * self.shape.hidden;
        if rows == 0 {
            return Ok(());
        }
        if rows > self.rows {
            return Err(ModelError::Shape {
                block: "capture_aux",
                detail: format!("{rows} rows; the workspace holds {}", self.rows),
            });
        }
        let mut out = range_mut(
            &mut aux.planes,
            plane * self.rows * self.shape.hidden,
            width,
        )?;
        Ok(kernels.embed.gather_rows(
            gpu.stream(),
            &self.stream_a,
            width,
            1,
            &aux.zero,
            &mut out,
        )?)
    }

    /// Checks only (it copies the three whole planes): the first `rows` rows of each aux plane on
    /// the host, as `f64` (`[plane][row][hidden]`),
    /// for the checks; `None` when the workspace does not capture them.
    pub fn aux_to_host(&self, gpu: &Gpu, rows: usize) -> Result<Option<Vec<f64>>, ModelError> {
        let Some(aux) = &self.aux else {
            return Ok(None);
        };
        let width = self.check_rows("aux_to_host", rows, self.rows)? * self.shape.hidden;
        let host = aux
            .planes
            .to_host_vec(gpu.stream())
            .map_err(GpuError::driver("reading the aux rows"))?;
        let plane = self.rows * self.shape.hidden;
        Ok(Some(
            (0..AUX_PLANES)
                .flat_map(|j| host[j * plane..j * plane + width].iter())
                .map(|v| f64::from(v.to_f32()))
                .collect(),
        ))
    }

    /// Rows the activation buffers hold (the session's step rows).
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Checks `batch` (positions below `pool.planned`, the slots of the planned KV pool, and
    /// blocks inside it, a padding request's on the padding blocks just past it; ids below the
    /// vocabulary; positions inside the model's RoPE table; no more rows than
    /// the workspace holds) and uploads it: ids, slots, block tables ([`Tables::Identity`]
    /// resolved to the whole pool in order, blocks `0..capacity / 16`), the rows by kind and the
    /// logit rows, staged into the fixed inputs: the copies are queued ahead of the step's
    /// kernels on the GPU's stream, not waited for (`DeviceBatch`). A slot twice is refused.
    /// Nothing is launched before this succeeds, so a damaged id, position or table is an error
    /// here, never an out-of-bounds access later.
    ///
    /// [`Tables::Identity`]: crate::Tables::Identity
    pub fn upload_batch(
        &mut self,
        gpu: &Gpu,
        batch: &StepBatch,
        pool: PoolSlots,
    ) -> Result<(), ModelError> {
        self.upload_batch_with_splits(gpu, batch, pool, None)
    }

    /// [`upload_batch`](Workspace::upload_batch), the decode attention's grid forced to `splits`
    /// when given (a graph capture stages a batch of short contexts for a key of wider grids;
    /// `DeviceBatch::forced_splits`): refused, before anything is staged, when that grid does not
    /// cover the batch's longest context or is wider than the decode scratch
    /// (`attention_decode::check_decode_grid`).
    pub fn upload_batch_with_splits(
        &mut self,
        gpu: &Gpu,
        batch: &StepBatch,
        pool: PoolSlots,
        splits: Option<usize>,
    ) -> Result<(), ModelError> {
        if let Some(splits) = splits {
            let end = batch.rows().iter().map(|r| r.position as usize + 1).max();
            let max = max_splits(self.shape.heads, self.batch.decode_scratch()?.len());
            check_decode_grid(end.unwrap_or(0), splits, max).map_err(|detail| {
                ModelError::Shape {
                    block: "workspace",
                    detail: format!("a forced decode grid: {detail}"),
                }
            })?;
        }
        batch.check_fits(pool.planned)?;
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
        // A batch refused by the checks above (or the layout's and the fixed inputs' in
        // `replace`) leaves the previous batch whole; the decode scratch is kept, never
        // reallocated.
        self.batch
            .replace(gpu, batch, pool, (self.shape.max_positions, splits))
    }

    /// Lists every device buffer of the workspace, the two residual streams in their present
    /// order, then the step's fixed inputs, the decode scratch and the W8A8 scratch (what a
    /// captured decode graph bakes in; the logits' pinned copy is read after the graph, never in
    /// it).
    pub(crate) fn fingerprint<'a>(&'a self, fp: &mut Fingerprint<'a>) {
        for buffer in [
            &self.stream_a,
            &self.stream_b,
            &self.normed,
            &self.proj,
            &self.qkv,
            &self.q,
            &self.attn,
            &self.gate_up,
            &self.act,
            &self.logit_in,
            &self.logits,
        ] {
            fp.buffer(buffer);
        }
        fp.buffer(&self.ids);
        self.batch.fingerprint(fp);
        fp.buffer(&self.a8.codes).buffer(&self.a8.scales);
        if let Some(aux) = &self.aux {
            fp.buffer(&aux.planes).buffer(&aux.zero);
        }
    }

    /// The model's numbers the workspace was sized for.
    pub fn shape(&self) -> &ModelShape {
        &self.shape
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
    /// logits of `batch.logit_rows()[i]`. Only the `rows x vocab` values wanted cross to the
    /// host, copied into the pinned `logits_host` and widened from there: one asynchronous copy
    /// and one synchronize, which waits for the step's work queued before it.
    pub fn logits_to_host(&mut self, gpu: &Gpu, rows: usize) -> Result<Vec<Vec<f32>>, ModelError> {
        let wanted = self.check_rows("logits_to_host", rows, MAX_LOGIT_ROWS)? * self.shape.vocab;
        let host = self
            .logits_host
            .copy_prefix_from_device(gpu.stream(), &self.logits, wanted)?;
        Ok(host
            .chunks(self.shape.vocab)
            .map(|row| row.iter().map(|v| v.to_f32()).collect())
            .collect())
    }

    /// The greedy words of the first `rows` logit rows (`argmax::decode`'s): one asynchronous
    /// copy of `rows` words into the pinned `ids_host` and one synchronize, which waits for the
    /// step's work queued before it.
    pub fn ids_to_host(&mut self, gpu: &Gpu, rows: usize) -> Result<Vec<u32>, ModelError> {
        let wanted = self.check_rows("ids_to_host", rows, MAX_LOGIT_ROWS)?;
        let host = self
            .ids_host
            .copy_prefix_from_device(gpu.stream(), &self.ids, wanted)?;
        Ok(host.to_vec())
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
    /// `logit_rows`: one greedy word a logit row.
    ids: u64,
    /// `logit_rows x PARAM_WORDS`: the device sampler's parameters.
    params: u64,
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
            ids: logit_rows,
            params: logit_rows.checked_mul(PARAM_WORDS as u64)?,
        })
    }
}
