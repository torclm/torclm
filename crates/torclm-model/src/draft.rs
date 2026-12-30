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
//! the target's are. Everything is eager (no graph), on the GPU's one stream; one host sync a
//! pass, for the draft ids.

use cuda_core::DeviceBuffer;
use torclm_gpu::{Arena, Gpu, Region, range, range_mut};
use torclm_kernels::registry::Kernels;
use torclm_kernels::{Bf16, Strided};

use crate::blocks::{add, attention, embed, linear_bf16, rms_norm, swiglu};
use crate::eagle3::{Eagle3Checkpoint, Eagle3Layout, Eagle3Weights, Embedding};
use crate::rope::{rope_table_bytes, upload_rope_table};

mod buffers;
mod host;

pub use host::Stage;

use crate::{
    AUX_PLANES, KvCache, LoadStats, ModelError, ModelShape, StateSpec, StepBatch, Workspace,
};
use buffers::{Buffers, Dims};

/// The most rows one draft pass computes: a longer catch-up (a prompt chunk) runs in passes of
/// this many, so the drafter's buffers stay small whatever the step's rows.
pub const DRAFT_CHUNK: usize = 512;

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

/// The drafter's weights' regions in its arena (the embedding table aside).
struct Regions {
    fc: Region,
    hidden_norm: Region,
    input_norm: Region,
    post_norm: Region,
    qkv: [Region; 3],
    o: Region,
    mlp: [Region; 3],
    norm: Region,
    head: Region,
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
    d2t: Vec<i64>,
    rope: DeviceBuffer<Bf16>,
    kv: KvCache,
    dims: Dims,
    buffers: Buffers,
    load: LoadStats,
}

impl DraftHead {
    /// The rows of a pass for a session of `step_rows` rows.
    pub fn chunk(step_rows: usize) -> usize {
        step_rows.clamp(1, DRAFT_CHUNK)
    }

    /// The device bytes [`DraftHead::bind`] allocates beside the weights and the draft KV pool
    /// (counted as state), for a target of `target` with steps of `step_rows` rows and `slots`
    /// requests: the target's aux planes ([`Workspace::aux_bytes`]), the pass's buffers, the
    /// RoPE table. Saturates on an overflow (a size no plan accepts).
    pub fn workspace_bytes(
        layout: &Eagle3Layout,
        target: &ModelShape,
        step_rows: usize,
        slots: usize,
    ) -> u64 {
        let (values, words) = Dims::of(layout, Self::chunk(step_rows), slots).values();
        Workspace::aux_bytes(target, step_rows)
            .saturating_add((values as u64).saturating_mul(2))
            .saturating_add((words as u64).saturating_mul(4))
            .saturating_add(rope_table_bytes(layout.head_dim, target.max_positions))
    }

    /// Loads `drafter`'s weights and binds them for a target of `target` whose KV pool holds
    /// `kv_tokens` slots, steps of `step_rows` rows and `slots` running requests. Refused when
    /// the drafter's attention is not the target's shape (the decode attention's scratch is the
    /// target's).
    pub fn bind(
        gpu: &Gpu,
        drafter: &Eagle3Checkpoint,
        target: &ModelShape,
        kv_tokens: usize,
        step_rows: usize,
        slots: usize,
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
        let d2t = drafter
            .ckpt
            .read_tensor_bytes("d2t")?
            .as_chunks::<8>()
            .0
            .iter()
            .map(|w| i64::from_le_bytes(*w))
            .collect();
        let loaded = Eagle3Weights::load(gpu, drafter)?;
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
        let regions = Regions {
            fc: region("fc.weight")?,
            hidden_norm: layer("hidden_norm")?,
            input_norm: layer("input_layernorm")?,
            post_norm: layer("post_attention_layernorm")?,
            qkv: [
                layer("self_attn.q_proj")?,
                layer("self_attn.k_proj")?,
                layer("self_attn.v_proj")?,
            ],
            o: layer("self_attn.o_proj")?,
            mlp: [
                layer("mlp.gate_proj")?,
                layer("mlp.up_proj")?,
                layer("mlp.down_proj")?,
            ],
            norm: region("norm.weight")?,
            head: region("lm_head.weight")?,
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
        Ok(DraftHead {
            eps: layout.rms_norm_eps as f32,
            layout,
            shape,
            arena: loaded.arena,
            regions,
            d2t,
            rope,
            kv,
            dims,
            buffers,
            load: loaded.stats,
        })
    }

    /// The drafter's layout.
    pub fn layout(&self) -> &Eagle3Layout {
        &self.layout
    }

    /// How its weights were loaded.
    pub fn load_stats(&self) -> &LoadStats {
        &self.load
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

    /// The head's logits (draft ids, `vocab` of them, BF16 widened to `f32`) of the outputs
    /// `outs` of the last [`pass`](DraftHead::pass) (indices into its `outs`), read back from
    /// the head's logits buffer (0.8.0 W4: a sampled request's draft distribution). Only the
    /// rows up to the last one asked cross the bus.
    pub fn logits_rows(&self, gpu: &Gpu, outs: &[usize]) -> Result<Vec<Vec<f32>>, ModelError> {
        let Some(&last) = outs.iter().max() else {
            return Ok(Vec::new());
        };
        let v = self.dims.vocab;
        if last >= self.dims.slots {
            return Err(shape_error(format!(
                "logits of output {last}; a pass keeps {}",
                self.dims.slots
            )));
        }
        let host =
            torclm_gpu::copy::buffer_prefix_to_host(gpu, &self.buffers.logits, (last + 1) * v)?;
        Ok(outs
            .iter()
            .map(|&o| {
                host[o * v..(o + 1) * v]
                    .iter()
                    .map(|x| x.to_f32())
                    .collect()
            })
            .collect())
    }

    /// The target id of draft id `id`.
    fn target_id(&self, id: u32) -> Option<u32> {
        let offset = *self.d2t.get(id as usize)?;
        u32::try_from(i64::from(id).checked_add(offset)?).ok()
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
        let d = self.dims;
        let (h, c, eps) = (d.hidden, d.chunk, self.eps);
        let sources = match source {
            DraftSource::Aux(r) | DraftSource::Slots(r) => r.len(),
        };
        if n == 0 || n > c || sources != n {
            return Err(shape_error(format!(
                "a pass of {n} rows ({sources} sources); it holds 1 to {c}"
            )));
        }
        if outs.len() > d.slots || outs.iter().any(|&(row, slot)| row >= n || slot >= d.slots) {
            return Err(shape_error(format!(
                "outputs {outs:?} of a pass of {n} rows and {} slots",
                d.slots
            )));
        }
        // The target workspace's device batch is replaced: safe because every target step
        // uploads its own batch before its forward (graphed or not). An optimization that skips
        // an unchanged upload must re-upload after a draft pass.
        ws.upload_batch(gpu, batch, self.kv.slots())?;
        let s = gpu.stream();
        let up = |v: &[u32]| torclm_gpu::alloc::from_host(s, v).map_err(ModelError::from);
        let view = |r: &Region| self.arena.view_as::<Bf16>(gpu, r);
        let b = &mut self.buffers;
        let own_embed = self.regions.embed.as_ref().map(view).transpose()?;
        let table = match (&own_embed, target_embed) {
            (Some(t), _) => &**t,
            (None, Some(t)) => t,
            (None, None) => {
                return Err(ModelError::Drafter(
                    "the drafter shares the target's embedding table, and none was given".into(),
                ));
            }
        };
        embed(
            gpu,
            kernels,
            table,
            self.shape.vocab,
            h,
            n,
            ws.batch.ids(),
            &mut b.emb,
        )?;
        match source {
            DraftSource::Aux(rows) => {
                let aux = ws
                    .aux
                    .as_ref()
                    .ok_or_else(|| shape_error("the target captures no aux rows".to_string()))?;
                let step = ws.rows();
                if let Some(r) = rows.iter().find(|&&r| r as usize >= step) {
                    return Err(shape_error(format!("aux row {r} of a step of {step} rows")));
                }
                // Row 3i + j of the gather is plane j's row `rows[i]`: `[a2 | a18 | a33]`.
                let idx: Vec<u32> = rows
                    .iter()
                    .flat_map(|&r| (0..AUX_PLANES).map(move |j| (j * step) as u32 + r))
                    .collect();
                let fc = view(&self.regions.fc)?;
                kernels.embed.gather_rows(
                    s,
                    &aux.planes,
                    h,
                    AUX_PLANES * step,
                    &up(&idx)?,
                    &mut b.fc_in,
                )?;
                linear_bf16(gpu, kernels, &b.fc_in, &fc, n, h, AUX_PLANES * h, &mut b.h)?;
            }
            DraftSource::Slots(slots) => {
                if let Some(x) = slots.iter().find(|&&x| x as usize >= d.slots) {
                    return Err(shape_error(format!("slot {x} of {}", d.slots)));
                }
                kernels
                    .embed
                    .gather_rows(s, &b.frontier, h, d.slots, &up(slots)?, &mut b.h)?;
            }
        }
        // [en | hn]: en in plane 0, hn (also the residual) in plane 1, interleaved by rows.
        let interleave: Vec<u32> = (0..n as u32).flat_map(|i| [i, c as u32 + i]).collect();
        let interleave = up(&interleave)?;
        let (input_norm, hidden_norm) = (
            view(&self.regions.input_norm)?,
            view(&self.regions.hidden_norm)?,
        );
        rms_norm(
            gpu,
            kernels,
            &b.emb,
            &input_norm,
            n,
            h,
            eps,
            &mut *range_mut(&mut b.planes, 0, n * h)?,
        )?;
        rms_norm(
            gpu,
            kernels,
            &b.h,
            &hidden_norm,
            n,
            h,
            eps,
            &mut *range_mut(&mut b.planes, c * h, n * h)?,
        )?;
        kernels
            .embed
            .gather_rows(s, &b.planes, h, 2 * c, &interleave, &mut b.cat)?;
        let [wq, wk, wv] = &self.regions.qkv;
        linear_bf16(gpu, kernels, &b.cat, &*view(wq)?, n, d.q, 2 * h, &mut b.q)?;
        linear_bf16(gpu, kernels, &b.cat, &*view(wk)?, n, d.kv, 2 * h, &mut b.k)?;
        linear_bf16(gpu, kernels, &b.cat, &*view(wv)?, n, d.kv, 2 * h, &mut b.v)?;
        {
            let crate::LayerKvMut { view: cache, .. } = self.kv.layer_mut(0);
            let crate::state::KvViewMut::Bf16 { k, v } = cache else {
                return Err(shape_error("the draft cache is not BF16".to_string()));
            };
            let l = &self.layout;
            kernels.rope.apply_and_store(
                s,
                &b.q,
                &b.k,
                (&b.v, Strided::contiguous(d.kv)),
                ws.batch.rope_rows()?,
                &self.rope,
                n,
                l.heads,
                l.kv_heads,
                l.head_dim,
                &mut b.q_rot,
                k,
                v,
            )?;
        }
        attention(
            gpu,
            kernels,
            &self.shape,
            n,
            &b.q_rot,
            self.kv.layer(0),
            &ws.batch,
            &mut b.att,
        )?;
        linear_bf16(
            gpu,
            kernels,
            &b.att,
            &*view(&self.regions.o)?,
            n,
            h,
            d.q,
            &mut b.o,
        )?;
        add(
            gpu,
            kernels,
            &*range(&b.planes, c * h, n * h)?,
            &b.o,
            n * h,
            &mut b.x,
        )?;
        let post_norm = view(&self.regions.post_norm)?;
        rms_norm(gpu, kernels, &b.x, &post_norm, n, h, eps, &mut b.n)?;
        let [wg, wu, wd] = &self.regions.mlp;
        let i = d.inter;
        linear_bf16(
            gpu,
            kernels,
            &b.n,
            &*view(wg)?,
            n,
            i,
            h,
            &mut *range_mut(&mut b.mlp_planes, 0, n * i)?,
        )?;
        linear_bf16(
            gpu,
            kernels,
            &b.n,
            &*view(wu)?,
            n,
            i,
            h,
            &mut *range_mut(&mut b.mlp_planes, c * i, n * i)?,
        )?;
        kernels
            .embed
            .gather_rows(s, &b.mlp_planes, i, 2 * c, &interleave, &mut b.gate_up)?;
        swiglu(gpu, kernels, &b.gate_up, n, i, &mut b.act)?;
        linear_bf16(gpu, kernels, &b.act, &*view(wd)?, n, h, i, &mut b.down)?;
        add(gpu, kernels, &b.x, &b.down, n * h, &mut b.out)?;
        if outs.is_empty() {
            return Ok(Vec::new());
        }
        // The rows asked: kept in their slots, and through the head.
        let m = outs.len();
        let rows: Vec<u32> = outs.iter().map(|&(row, _)| row as u32).collect();
        kernels
            .embed
            .gather_rows(s, &b.out, h, n, &up(&rows)?, &mut b.last)?;
        for (at, &(_, slot)) in outs.iter().enumerate() {
            let one = up(&[at as u32])?;
            let mut dst = range_mut(&mut b.frontier, slot * h, h)?;
            kernels
                .embed
                .gather_rows(s, &b.last, h, m, &one, &mut dst)?;
        }
        let norm = view(&self.regions.norm)?;
        rms_norm(gpu, kernels, &b.last, &norm, m, h, eps, &mut b.last_n)?;
        let head = view(&self.regions.head)?;
        linear_bf16(gpu, kernels, &b.last_n, &head, m, d.vocab, h, &mut b.logits)?;
        kernels
            .argmax
            .argmax_rows(s, &b.logits, m, d.vocab, &mut b.words)?;
        let words = torclm_gpu::copy::buffer_prefix_to_host(gpu, &b.words, m)?;
        Ok(words
            .into_iter()
            .map(|w| {
                torclm_kernels::argmax::decode(w)
                    .ok()
                    .and_then(|id| self.target_id(id))
            })
            .collect())
    }
}
