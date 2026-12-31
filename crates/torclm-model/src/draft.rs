//! The EAGLE-3 draft head's forward pass on the engine's kernels (0.7.0 V11).
//!
//! One pass runs the drafter's one layer over up to [`DRAFT_CHUNK`] rows, each a position of a
//! request with the id that follows it there (the drafter predicts the id after that one):
//!
//! ```text
//! h  = fc([a2 | a18 | a33])          the target's residual rows entering layers 2, 18, 33
//!    | or the drafter's own pre-norm output of the row before (a chained draft)
//! hn = rms_norm(h, hidden_norm)      also the residual (`norm_before_residual`)
//! en = rms_norm(embed(id), input_layernorm)
//! [q | k | v] = [en | hn] . [q_proj; k_proj; v_proj]ᵀ    (2·hidden wide)
//! q, k = rope(q, k, position); store k, v in the draft cache at the row's slot
//! x  = hn + attention(q, draft cache) . o_projᵀ
//! x  = x + down(silu(gate(n)) * up(n)),  n = rms_norm(x, post_attention_layernorm)
//! draft = d2t-mapped argmax(lm_head(rms_norm(x, norm)))   for the rows asked
//! ```
//!
//! The layout is RedHat's speculators `eagle3.py` (read, not run); the chained draft feeding the
//! layer's own pre-norm output is vLLM's EAGLE-3 proposer's (read). Rows of one product are
//! side by side where the weight reads them so (`[a2 | a18 | a33]`, `[en | hn]`, `[gate | up]`):
//! each part is written into its own plane of a buffer, then one gather kernel interleaves the
//! planes row by row, so each product is one launch over the whole weight, as the checkpoint's.
//!
//! The draft KV cache is a pool of its own, BF16 (the drafter's keys take no per-head norm, so
//! the fused FP8 store does not apply), with the target pool's slots: a request's block table
//! names its draft slots too, and a rejected draft's slots are overwritten by the next pass, as
//! the target's are. A pass runs on the GPU's one stream with one host sync, for the draft ids;
//! the chain's passes of a step replay captured graphs instead and sync once, at the end
//! ([`chain`], 0.8.0 W5).

use cuda_core::DeviceBuffer;
use torclm_gpu::{Arena, Gpu, Region};
use torclm_kernels::Bf16;
use torclm_kernels::registry::Kernels;

use crate::blocks::LinearWeight;
use crate::eagle3::{
    DraftWeights, Eagle3Checkpoint, Eagle3Layout, Eagle3Weights, Embedding, Fp8Projection,
};
use crate::rope::{rope_table_bytes, upload_rope_table};
use torclm_kernels::attention_decode::scratch_len;

mod buffers;
mod chain;
mod host;
mod inputs;
mod launch;

pub use chain::{ChainGraphs, ChainKey, ChainRow, PassIds};
pub use host::Stage;
pub use inputs::MAX_CHAIN_PASSES;

use crate::{
    AUX_PLANES, DeviceBatch, KvCache, LoadStats, ModelError, ModelShape, StateSpec, StepBatch,
    StepGeometry, StepInputs, Workspace,
};
use buffers::{Buffers, Dims};
use inputs::DraftInputs;

/// The most rows one draft pass computes: a longer catch-up (a prompt chunk) runs in passes of
/// this many, so the drafter's buffers stay small whatever the step's rows.
pub const DRAFT_CHUNK: usize = 512;

/// The step inputs a pass is staged in: the target workspace's (an eager pass) or the chain's
/// own (a graphed chain pass).
pub(crate) enum PassBatch<'a> {
    /// The target's (or any other) device batch.
    Of(&'a DeviceBatch),
    /// The head's chain batch.
    Chain,
}

/// Where a pass's input rows `h` come from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DraftSource {
    /// The aux rows of the target's last step: row `i` of the pass reads row `rows[i]` of the
    /// step, through `fc`.
    Aux(Vec<u32>),
    /// The drafter's own output kept in slot `slots[i]` (a chained draft).
    Slots(Vec<u32>),
}

fn shape_error(detail: String) -> ModelError {
    ModelError::Shape {
        block: "draft",
        detail,
    }
}

/// A projection of the drafter: BF16 in its arena, or FP8 codes and grid of its own (0.8.0 W6).
enum Proj {
    Bf16(Region),
    Fp8(Fp8Projection),
}

/// `y = x . wᵀ` over a drafter projection: the route `linear` takes for the weight's format
/// with BF16 activations (on FP8, the tc kernel for decode rows, never W8A8).
#[allow(clippy::too_many_arguments)]
fn proj_linear(
    gpu: &Gpu,
    kernels: &Kernels,
    arena: &Arena,
    p: &Proj,
    x: &DeviceBuffer<Bf16>,
    rows: usize,
    n: usize,
    k: usize,
    y: &mut DeviceBuffer<Bf16>,
) -> Result<(), ModelError> {
    if rows == 0 {
        return Ok(());
    }
    let linear = crate::blocks::linear_with;
    match p {
        Proj::Bf16(r) => {
            let w = arena.view_as::<Bf16>(gpu, r)?;
            linear(gpu, kernels, x, LinearWeight::Bf16(&w), None, rows, n, k, y)
        }
        Proj::Fp8(f) => {
            let w = LinearWeight::Fp8 {
                w: &f.w,
                scales: &f.scales,
            };
            linear(gpu, kernels, x, w, None, rows, n, k, y)
        }
    }
}

/// The drafter's weights: norms in its arena, projections as [`Proj`] (the embedding table
/// aside).
struct Regions {
    fc: Proj,
    hidden_norm: Region,
    input_norm: Region,
    post_norm: Region,
    qkv: [Proj; 3],
    o: Proj,
    mlp: [Proj; 3],
    norm: Region,
    head: Proj,
    embed: Option<Region>,
}

/// An EAGLE-3 drafter bound on the device: its weights, its RoPE table, its KV pool and buffers.
pub struct DraftHead {
    layout: Eagle3Layout,
    /// The target's numbers with the drafter's attention heads (what the attention block reads).
    shape: ModelShape,
    eps: f32,
    arena: Arena,
    regions: Regions,
    /// How the projections are held.
    weights: DraftWeights,
    d2t: Vec<i64>,
    rope: DeviceBuffer<Bf16>,
    kv: KvCache,
    dims: Dims,
    buffers: Buffers,
    /// The passes' index inputs and the chain's id tables (0.8.0 W5).
    inputs: DraftInputs,
    /// The graphed chain's own step inputs and decode scratch (0.8.0 W5): its passes are staged
    /// here, never in the target's workspace.
    chain_batch: Option<DeviceBatch>,
    /// The host's seconds in the last graphed chain (staging, all), for the timing check.
    chain_host: (f64, f64),
    load: LoadStats,
    quantize_seconds: f64,
}

impl DraftHead {
    /// The rows of a pass for a session of `step_rows` rows.
    pub fn chunk(step_rows: usize) -> usize {
        step_rows.clamp(1, DRAFT_CHUNK)
    }

    /// The device bytes [`DraftHead::bind`] allocates beside the weights and the draft KV pool
    /// (counted as state), for a target of `target` with steps of `step_rows` rows and `slots`
    /// requests: the target's aux planes ([`Workspace::aux_bytes`]), the pass's buffers, its
    /// index inputs and the chain's id tables, with `chain` (graphed chain passes, 0.8.0 W5) the
    /// chain's step inputs and decode scratch, the RoPE table. Saturates on an overflow (a size
    /// no plan accepts).
    pub fn workspace_bytes(
        layout: &Eagle3Layout,
        target: &ModelShape,
        step_rows: usize,
        slots: usize,
        chain: bool,
    ) -> u64 {
        let chunk = Self::chunk(step_rows);
        let (values, words) = Dims::of(layout, chunk, slots).values();
        let index_words = inputs::words(chunk, slots, layout.head[0] as usize);
        let chain_bytes = if chain {
            scratch_len(target.heads, target.head_dim, target.max_positions)
                .map_or(u64::MAX, |v| (v as u64).saturating_mul(4))
                .saturating_add(StepInputs::bytes(Self::chain_geometry(target, slots)))
        } else {
            0
        };
        Workspace::aux_bytes(target, step_rows)
            .saturating_add((values as u64).saturating_mul(2))
            .saturating_add((words as u64).saturating_mul(4))
            .saturating_add((index_words as u64).saturating_mul(4))
            .saturating_add(chain_bytes)
            .saturating_add(rope_table_bytes(layout.head_dim, target.max_positions))
    }

    /// Loads `drafter`'s weights and binds them for a target of `target` whose KV pool holds
    /// `kv_tokens` slots, steps of `step_rows` rows and `slots` running requests, with the
    /// chain's own step inputs when `chain` (graphed chain passes, 0.8.0 W5). Refused when
    /// the drafter's attention is not the target's shape (the decode attention's scratch is the
    /// target's).
    pub fn bind(
        gpu: &Gpu,
        drafter: &Eagle3Checkpoint,
        target: &ModelShape,
        kv_tokens: usize,
        step_rows: usize,
        slots: usize,
        chain: bool,
    ) -> Result<DraftHead, ModelError> {
        let layout = drafter.layout.clone();
        if (layout.heads, layout.kv_heads, layout.head_dim)
            != (target.heads, target.kv_heads, target.head_dim)
        {
            return Err(ModelError::Drafter(format!(
                "the drafter's attention ({} heads, {} KV heads of {}) is not the target's ({}, \
                 {}, {}); TorcLM runs a drafter of the target's attention shape",
                layout.heads,
                layout.kv_heads,
                layout.head_dim,
                target.heads,
                target.kv_heads,
                target.head_dim
            )));
        }
        let d2t: Vec<i64> = drafter
            .ckpt
            .read_tensor_bytes("d2t")?
            .as_chunks::<8>()
            .0
            .iter()
            .map(|w| i64::from_le_bytes(*w))
            .collect();
        let mut loaded = Eagle3Weights::load(gpu, drafter)?;
        let mut fp8: Vec<(&str, Fp8Projection)> = std::mem::take(&mut loaded.fp8);
        let region = |name: &str| {
            loaded
                .weights
                .entries
                .get(name)
                .map(|(r, _)| *r)
                .ok_or_else(|| ModelError::MissingTensor {
                    name: name.to_string(),
                })
        };
        let layer = |n: &str| region(&format!("layers.0.{n}.weight"));
        let mut proj = |name: &str| -> Result<Proj, ModelError> {
            match fp8.iter().position(|(n, _)| *n == name) {
                Some(i) => Ok(Proj::Fp8(fp8.swap_remove(i).1)),
                None => region(name).map(Proj::Bf16),
            }
        };
        let regions = Regions {
            fc: proj("fc.weight")?,
            qkv: [
                proj("layers.0.self_attn.q_proj.weight")?,
                proj("layers.0.self_attn.k_proj.weight")?,
                proj("layers.0.self_attn.v_proj.weight")?,
            ],
            o: proj("layers.0.self_attn.o_proj.weight")?,
            mlp: [
                proj("layers.0.mlp.gate_proj.weight")?,
                proj("layers.0.mlp.up_proj.weight")?,
                proj("layers.0.mlp.down_proj.weight")?,
            ],
            head: proj("lm_head.weight")?,
            hidden_norm: layer("hidden_norm")?,
            input_norm: layer("input_layernorm")?,
            post_norm: layer("post_attention_layernorm")?,
            norm: region("norm.weight")?,
            embed: match loaded.embedding {
                Embedding::Shared => None,
                Embedding::Own => Some(region("embed_tokens.weight")?),
            },
        };
        let mut shape = *target;
        shape.intermediate = layout.mlp[0][0] as usize;
        let rope = upload_rope_table(
            gpu,
            layout.rope_theta,
            layout.head_dim,
            None,
            target.max_positions,
        )?;
        let kv = KvCache::new(
            gpu,
            &StateSpec {
                layers: vec![layout.draft_layer()],
            },
            kv_tokens,
        )?;
        let dims = Dims::of(&layout, Self::chunk(step_rows), slots.max(1));
        let buffers = Buffers::new(gpu, dims)?;
        let inputs = DraftInputs::new(gpu, dims.chunk, dims.slots, &inputs::target_ids(&d2t))?;
        let chain_batch = if chain {
            let scratch = scratch_len(target.heads, target.head_dim, target.max_positions)
                .ok_or_else(|| shape_error("the chain's decode scratch overflows".to_string()))?;
            Some(DeviceBatch::new(
                gpu,
                scratch,
                Self::chain_geometry(target, dims.slots),
            )?)
        } else {
            None
        };
        Ok(DraftHead {
            eps: layout.rms_norm_eps as f32,
            layout,
            shape,
            arena: loaded.arena,
            regions,
            weights: drafter.weights,
            d2t,
            rope,
            kv,
            dims,
            buffers,
            inputs,
            chain_batch,
            chain_host: (0.0, 0.0),
            load: loaded.stats,
            quantize_seconds: loaded.quantize_seconds,
        })
    }

    /// What the graphed chain's step inputs hold: a pass of up to `slots` rows (one a
    /// speculating request, filled to a row bucket), a table each, contexts up to the model's.
    fn chain_geometry(target: &ModelShape, slots: usize) -> StepGeometry {
        StepGeometry {
            rows: slots.max(1),
            sequences: slots.max(1),
            max_model_len: target.max_positions,
        }
    }

    /// The drafter's layout.
    pub fn layout(&self) -> &Eagle3Layout {
        &self.layout
    }

    /// How its weights were loaded.
    pub fn load_stats(&self) -> &LoadStats {
        &self.load
    }

    /// How its projections are held (0.8.0 W6).
    pub fn weights(&self) -> DraftWeights {
        self.weights
    }

    /// Seconds spent quantizing its projections at load (0 for BF16).
    pub fn quantize_seconds(&self) -> f64 {
        self.quantize_seconds
    }

    /// Whether it reads the target's embedding table ([`Embedding::Shared`]) or its own.
    pub fn embedding(&self) -> Embedding {
        if self.regions.embed.is_some() {
            Embedding::Own
        } else {
            Embedding::Shared
        }
    }

    /// The most rows of a pass ([`DRAFT_CHUNK`] or the step's rows).
    pub fn rows(&self) -> usize {
        self.dims.chunk
    }

    /// The slots that keep a request's last output for a chained draft.
    pub fn slots(&self) -> usize {
        self.dims.slots
    }

    /// The target id of draft id `id`.
    fn target_id(&self, id: u32) -> Option<u32> {
        let offset = *self.d2t.get(id as usize)?;
        u32::try_from(i64::from(id).checked_add(offset)?).ok()
    }

    /// The checks of a pass of `n` rows with `sources` input rows and `outs`, before anything
    /// is staged.
    fn check_pass(
        &self,
        n: usize,
        sources: usize,
        outs: &[(usize, usize)],
    ) -> Result<(), ModelError> {
        let d = self.dims;
        if n == 0 || n > d.chunk || sources != n {
            return Err(shape_error(format!(
                "a pass of {n} rows ({sources} sources); it holds 1 to {}",
                d.chunk
            )));
        }
        if outs.len() > d.slots || outs.iter().any(|&(row, slot)| row >= n || slot >= d.slots) {
            return Err(shape_error(format!(
                "outputs {outs:?} of a pass of {n} rows and {} slots",
                d.slots
            )));
        }
        Ok(())
    }

    /// One pass over `batch` (rows of up to [`rows`](DraftHead::rows), each a position and the
    /// id that follows it, with their requests' tables), its rows `h` from `source`. For each
    /// `(row, slot)` of `outs` (rows of the batch, slots below [`slots`](DraftHead::slots)), the
    /// row's pre-norm output is kept in `slot` and its draft returned: the target id, or `None`
    /// when the row's draft logits are not finite. `ws` is the target's workspace: its device
    /// batch is replaced by `batch`, and its aux rows read for [`DraftSource::Aux`].
    /// `target_embed` is the target's embedding table when the drafter shares it.
    #[allow(clippy::too_many_arguments)]
    pub fn pass(
        &mut self,
        gpu: &Gpu,
        kernels: &Kernels,
        ws: &mut Workspace,
        target_embed: Option<&DeviceBuffer<Bf16>>,
        batch: &StepBatch,
        source: &DraftSource,
        outs: &[(usize, usize)],
    ) -> Result<Vec<Option<u32>>, ModelError> {
        let n = batch.rows().len();
        let sources = match source {
            DraftSource::Aux(r) | DraftSource::Slots(r) => r.len(),
        };
        self.check_pass(n, sources, outs)?;
        let d = self.dims;
        // The source's indices, checked before anything is staged.
        let (aux, indices) = match source {
            DraftSource::Aux(rows) => {
                let step = ws.rows();
                if ws.aux.is_none() {
                    return Err(shape_error("the target captures no aux rows".to_string()));
                }
                if let Some(r) = rows.iter().find(|&&r| r as usize >= step) {
                    return Err(shape_error(format!("aux row {r} of a step of {step} rows")));
                }
                // Row 3i + j of the gather is plane j's row `rows[i]`: `[a2 | a18 | a33]`.
                let idx: Vec<u32> = rows
                    .iter()
                    .flat_map(|&r| (0..AUX_PLANES).map(move |j| (j * step) as u32 + r))
                    .collect();
                (Some(step), idx)
            }
            DraftSource::Slots(slots) => {
                if let Some(x) = slots.iter().find(|&&x| x as usize >= d.slots) {
                    return Err(shape_error(format!("slot {x} of {}", d.slots)));
                }
                (None, slots.clone())
            }
        };
        // The target workspace's device batch is replaced: safe because every target step
        // uploads its own batch before its forward (graphed or not). An optimization that skips
        // an unchanged upload must re-upload after a draft pass.
        ws.upload_batch(gpu, batch, self.kv.slots())?;
        let rows: Vec<u32> = outs.iter().map(|&(row, _)| row as u32).collect();
        self.inputs.stage(
            gpu,
            aux.is_some(),
            &indices,
            &rows,
            &inputs::scatter(outs, d.slots),
        )?;
        let planes = match aux {
            Some(step) => ws.aux.as_ref().map(|a| (&a.planes, step)),
            None => None,
        };
        self.launch(
            gpu,
            kernels,
            PassBatch::Of(&ws.batch),
            planes,
            PassIds::Staged,
            target_embed,
            (n, outs.len()),
        )?;
        if outs.is_empty() {
            return Ok(Vec::new());
        }
        let words = torclm_gpu::copy::buffer_prefix_to_host(gpu, &self.buffers.words, outs.len())?;
        Ok(words.into_iter().map(|w| self.draft_of(w)).collect())
    }

    /// The target id of an argmax word, `None` when its row was not finite.
    pub(crate) fn draft_of(&self, word: u32) -> Option<u32> {
        torclm_kernels::argmax::decode(word)
            .ok()
            .and_then(|id| self.target_id(id))
    }
}
