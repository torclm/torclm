//! The Qwen3 forward pass on the GPU: the layer listing of the design note, one block per line.
//!
//! For each token row `x` (`hidden` BF16 values), each layer computes
//!
//! ```text
//! n = rms_norm(x, input_layernorm)
//! [q | k | v] = n . [q_proj; k_proj; v_proj]ᵀ          (one product over the fused weight)
//! q, k = rms_norm per head(q, q_norm), rms_norm per head(k, k_norm)   <- Qwen3's addition
//! q, k = rope(q, k, position); store k, v in the cache at that position
//! x = x + attention(q, cache) . o_projᵀ           (causal, grouped-query, scale 1/sqrt(128))
//! n = rms_norm(x, post_attention_layernorm)
//! [g | u] = n . [gate_proj; up_proj]ᵀ                 (one product over the fused weight)
//! x = x + down_proj(silu(g) * u)
//! ```
//!
//! The embedding comes before the layers; the head (the final norm and `lm_head`, on the rows
//! whose logits are wanted) after. The buffers are the workspace's: `normed` holds a norm's
//! output, `proj` a projection's output before its residual add.
//!
//! Some lines are one kernel (fused row kernels, each with the bits of the kernels it replaces):
//! the per-head norms, RoPE and the cache write (`qk_norm_rope_and_store`); each residual add and
//! the norm after it (`add_rms_norm`), the feed-forward's add making the next layer's input norm,
//! so only the first layer of a range runs `rms_norm` on its input and only the last a plain
//! `add`.
//!
//! The fused weights (`weights::fused_weights`) are the checkpoint's tensors loaded back to
//! back: one matrix product writes each row's queries, keys and values side by side, and the
//! per-head norms and the cache write read them there (a [`QkvAt`] layout, no copy). Each output
//! value is the one the separate product gave (the same row of the input, the same row of the
//! weight, the same kernel arithmetic: only the width of the product changes).
//!
//! **FP8 weights** (`quantization_config`: 128 × 128 block scales, or ModelOpt's per-tensor
//! scalars, each repeated over its matrix's grid): the four products of a layer read e4m3
//! weights with their scale grids ([`LayerGrids`], uploaded at bind; a fused weight's grid is its
//! members' stacked, so q, k and v scalars make three bands), through `blocks::linear`'s FP8
//! kernels; the embedding, the norms and `lm_head` stay
//! BF16. Each FP8 kernel gives the bits its BF16 kernel gives on the dequantized weights, so the
//! listing above, and every bit of the result, is that of the checkpoint's dequantized BF16 copy
//! (the `fp8_model_equals_dequantized_copy` check).
//!
//! **FP8 activations** (W8A8, `gemm_a=fp8`, 0.4.0): each product names its projection
//! (`Projection::Qkv`, `O`, `GateUp`, `Down`), and `blocks::linear` multiplies FP8 activations on
//! the GEMM route of the projections `gemm_a` names. The kernel that writes a projection's input
//! quantizes it as it writes when that projection takes W8A8 (`blocks::takes_a8`): the residual
//! add and norm before `qkv` (the previous layer's last add) and before `gate_up`
//! (`add_rms_norm` with the scratch), and SwiGLU before `down` (`swiglu_a8`, which writes no BF16
//! activation: `down` multiplies the codes, `linear_from_a8`). The `o` projection's input, the
//! attention output, and the first layer of a range's `qkv` input (`rms_norm`) are quantized by
//! `linear` itself. Either way the codes and scales are `gemm_w8a8_quantize`'s bits on the same
//! BF16 values.

use std::ops::Range;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Arena, Gpu, Region, RegionView};
use torclm_kernels::Bf16;
use torclm_kernels::qk_norm_rope::QkvAt;
use torclm_kernels::registry::Projection::{Down, GateUp, O, Qkv};
use torclm_model::blocks::{
    LinearWeight, add, add_rms_norm, attention, embed, gather_logit_rows, linear, linear_from_a8,
    lm_head, qk_norm_rope_and_store, rms_norm, swiglu, swiglu_a8, takes_a8,
};
use torclm_model::rope::{upload_rope_table, upload_rope_table_from_pos_freqs};
use torclm_model::{Dtype, Forward, ModelError, ModelShape, Run, StepBatch, WeightMap};

use crate::fp8::{LayerGrids, upload_grids};
use crate::weights::projection_names;
use crate::{EMBED, FINAL_NORM, LM_HEAD, LayerTensors, Qwen3Config, fused_names};

/// A layer's two fused weights: q/k/v, then gate/up.
struct Fused {
    qkv: Region,
    gate_up: Region,
}

/// A Qwen3 model bound to its loaded weights: the regions of every tensor and of each layer's
/// fused weights (views are taken from the arena at each call) and the RoPE table on the device.
pub struct Qwen3Forward {
    shape: ModelShape,
    eps: f32,
    embed: Region,
    layers: Vec<LayerTensors<Region>>,
    fused: Vec<Fused>,
    final_norm: Region,
    lm_head: Region,
    rope_table: DeviceBuffer<Bf16>,
    /// Each layer's scale grids when the projections are FP8; `None` for BF16.
    grids: Option<Vec<LayerGrids>>,
}

/// A layer's four product weights (q/k/v fused, `o_proj`, gate/up fused, `down_proj`) as views of
/// the arena: BF16, or FP8 with the layer's grids.
enum Products<'a> {
    Bf16([RegionView<'a, Bf16>; 4]),
    Fp8([RegionView<'a, u8>; 4], &'a LayerGrids),
}

impl Products<'_> {
    /// Product `i` (0 q/k/v, 1 `o_proj`, 2 gate/up, 3 `down_proj`) as `blocks::linear` takes it.
    fn get(&self, i: usize) -> LinearWeight<'_> {
        match self {
            Products::Bf16(w) => LinearWeight::Bf16(&w[i]),
            Products::Fp8(w, g) => LinearWeight::Fp8 {
                w: &w[i],
                scales: [&g.qkv, &g.o, &g.gate_up, &g.down][i],
            },
        }
    }
}

impl Qwen3Forward {
    /// Finds every tensor of the configuration and each layer's fused weights in `weights` and
    /// uploads the RoPE table (with
    /// YaRN when the configuration has it) for all `positions()` positions: 10 MiB at 40,960,
    /// 32 MiB at 131,072.
    ///
    /// With FP8 weights, the scale grids are built from the checkpoint's scale tensors and
    /// uploaded (`fp8::upload_grids`), block scales or per-tensor scalars alike; each projection
    /// must be the format's dtype (e4m3, or BF16 without FP8), refused naming it otherwise.
    pub fn bind(c: &Qwen3Config, gpu: &Gpu, weights: &WeightMap) -> Result<Self, ModelError> {
        let dtype = if c.weight_format.is_fp8() {
            Dtype::F8E4M3
        } else {
            Dtype::BF16
        };
        for name in (0..c.num_hidden_layers).flat_map(projection_names) {
            if let Some((_, info)) = weights.entries.get(&name)
                && info.dtype != dtype
            {
                return Err(ModelError::TensorDtype {
                    name,
                    expected: dtype,
                    found: info.dtype,
                });
            }
        }
        let region = |name: &String| {
            weights
                .entries
                .get(name)
                .map(|(region, _)| *region)
                .ok_or_else(|| ModelError::MissingTensor { name: name.clone() })
        };
        let layers: Vec<LayerTensors<Region>> = (0..c.num_hidden_layers)
            .map(|layer| LayerTensors::names(layer).try_map(region))
            .collect::<Result<_, _>>()?;
        let fused = layers
            .iter()
            .enumerate()
            .map(|(layer, w)| {
                let (qkv, gate_up) = fused_names(layer);
                Ok(Fused {
                    qkv: fused_region(weights, &qkv, &[w.q_proj, w.k_proj, w.v_proj])?,
                    gate_up: fused_region(weights, &gate_up, &[w.gate_proj, w.up_proj])?,
                })
            })
            .collect::<Result<_, ModelError>>()?;
        Ok(Qwen3Forward {
            shape: c.shape(),
            eps: c.rms_norm_eps as f32,
            embed: region(&EMBED.to_string())?,
            layers,
            fused,
            final_norm: region(&FINAL_NORM.to_string())?,
            // Tied embeddings: the head is the embedding table's own region, loaded once.
            lm_head: if c.tie_word_embeddings {
                region(&EMBED.to_string())?
            } else {
                region(&LM_HEAD.to_string())?
            },
            rope_table: match c.given_rope_pos_freqs() {
                None => upload_rope_table(
                    gpu,
                    c.rope_theta,
                    c.head_dim,
                    c.yarn().as_ref(),
                    c.positions(),
                )?,
                Some(pos_freqs) => upload_rope_table_from_pos_freqs(
                    gpu,
                    c.rope_theta,
                    c.head_dim,
                    c.yarn().as_ref(),
                    pos_freqs,
                    c.positions(),
                )?,
            },
            grids: if c.weight_format.is_fp8() {
                Some(upload_grids(c, gpu, weights)?)
            } else {
                None
            },
        })
    }

    /// Each layer's FP8 scale grids as bound (`None` for BF16 weights): read by the fused-bands
    /// check (`checks_bands`).
    pub(crate) fn grids(&self) -> Option<&[LayerGrids]> {
        self.grids.as_deref()
    }

    /// Layer `i`'s four product weights as views of `arena`, in the checkpoint's format.
    fn products<'a>(
        &'a self,
        gpu: &Gpu,
        arena: &'a Arena,
        i: usize,
    ) -> Result<Products<'a>, ModelError> {
        let (fused, w) = (&self.fused[i], &self.layers[i]);
        let regions = [&fused.qkv, &w.o_proj, &fused.gate_up, &w.down_proj];
        Ok(match &self.grids {
            None => Products::Bf16(try_views(regions, |r| arena.view_as::<Bf16>(gpu, r))?),
            Some(grids) => Products::Fp8(
                try_views(regions, |r| arena.view_as::<u8>(gpu, r))?,
                &grids[i],
            ),
        })
    }

    /// Decoder layer `i` over the `rows` rows of the residual stream (`ws.stream_a`), one block
    /// per line like the listing at the top of this file (so `rustfmt` is told to leave it).
    /// `ws.normed` holds the layer's input norm when `normed_in` is true (the previous layer's
    /// last add wrote it); otherwise the layer makes it first. The layer's last residual add also
    /// makes the input norm of layer `next`, when given (`add_rms_norm`), or is a plain add.
    #[rustfmt::skip]
    fn layer(&self, run: &mut Run<'_>, rows: usize, i: usize, normed_in: bool, next: Option<usize>)
        -> Result<(), ModelError> {
        let (gpu, kern, arena): (&Gpu, _, &Arena) = (run.gpu, run.kernels, run.arena);
        let (ws, kv) = (&mut *run.ws, &mut *run.kv);
        let s = &self.shape;
        let (hidden, inter, hd, eps) = (s.hidden, s.intermediate, s.head_dim, self.eps);
        let (q_width, kv_width) = (s.heads * hd, s.kv_heads * hd);
        let (qkv_width, gate_up_width) = (q_width + 2 * kv_width, 2 * inter);
        let l = &self.layers[i];
        let norm = |region: &Region| arena.view_as::<Bf16>(gpu, region);
        let (input_norm, post_norm) = (norm(&l.input_norm)?, norm(&l.post_norm)?);
        let (q_norm, k_norm) = (norm(&l.q_norm)?, norm(&l.k_norm)?);
        // The four products' weights: q/k/v, o_proj, gate/up, down_proj.
        let p = self.products(gpu, arena, i)?;
        // Where the queries, keys and values are in each row of `ws.qkv`.
        let at = QkvAt::fused(q_width, kv_width);
        // Whether a projection takes W8A8, so its input's producer quantizes as it writes.
        let a8 = |projection| takes_a8(kern, rows, self.grids.is_some(), projection);
        let (a8_gate_up, a8_down, a8_next_qkv) = (a8(GateUp), a8(Down), a8(Qkv));

        // Attention: x + o_proj(attention(rope(q_norm(q)), rope(k_norm(k)), v)).
        if !normed_in {
            rms_norm(gpu, kern, &ws.stream_a, &input_norm, rows, hidden, eps, &mut ws.normed)?;
        }
        linear(gpu, kern, &ws.normed, p.get(0), Qkv, &mut ws.a8, rows, qkv_width, hidden,
            &mut ws.qkv)?;
        qk_norm_rope_and_store(gpu, kern, s, rows, (&ws.qkv, at), (&q_norm, &k_norm), eps,
            &ws.batch, &self.rope_table, &mut ws.q, kv.layer_mut(i))?;
        attention(gpu, kern, s, rows, &ws.q, kv.layer(i), &ws.batch, &mut ws.attn)?;
        linear(gpu, kern, &ws.attn, p.get(1), O, &mut ws.a8, rows, hidden, q_width, &mut ws.proj)?;
        add_rms_norm(gpu, kern, (&ws.stream_a, &ws.proj), &post_norm, rows, hidden, eps,
            &mut ws.stream_b, &mut ws.normed, a8_gate_up.then_some(&mut ws.a8))?;
        ws.swap_streams();

        // Feed-forward: x + down_proj(silu(gate_proj(n)) * up_proj(n)), n = post_norm(x).
        linear(gpu, kern, &ws.normed, p.get(2), GateUp, &mut ws.a8, rows, gate_up_width, hidden,
            &mut ws.gate_up)?;
        if a8_down {
            // `down`'s input exists only as codes: no BF16 activation is written.
            swiglu_a8(gpu, kern, &ws.gate_up, rows, inter, &mut ws.a8)?;
            linear_from_a8(gpu, kern, p.get(3), Down, &mut ws.a8, rows, hidden, inter,
                &mut ws.proj)?;
        } else {
            swiglu(gpu, kern, &ws.gate_up, rows, inter, &mut ws.act)?;
            linear(gpu, kern, &ws.act, p.get(3), Down, &mut ws.a8, rows, hidden, inter,
                &mut ws.proj)?;
        }
        match next {
            Some(n) => {
                let next_norm = arena.view_as::<Bf16>(gpu, &self.layers[n].input_norm)?;
                add_rms_norm(gpu, kern, (&ws.stream_a, &ws.proj), &next_norm, rows, hidden, eps,
                    &mut ws.stream_b, &mut ws.normed, a8_next_qkv.then_some(&mut ws.a8))?;
            }
            None => add(gpu, kern, &ws.stream_a, &ws.proj, rows * hidden, &mut ws.stream_b)?,
        }
        ws.swap_streams();
        Ok(())
    }
}

/// `view` of each of the four regions, stopping at the first error.
fn try_views<'a, T, E>(
    regions: [&'a Region; 4],
    mut view: impl FnMut(&'a Region) -> Result<T, E>,
) -> Result<[T; 4], E> {
    let [a, b, c, d] = regions;
    Ok([view(a)?, view(b)?, view(c)?, view(d)?])
}

/// The fused weight `name`'s region, checked to hold exactly `members`, back to back in that
/// order (what the loader does with `weights::fused_weights`): refused otherwise
/// ([`ModelError::Shape`] naming it), so a forward pass never reads a fused matrix that is not
/// the stacked weights.
fn fused_region(weights: &WeightMap, name: &str, members: &[Region]) -> Result<Region, ModelError> {
    let refused = |detail: &str| ModelError::Shape {
        block: "fused weights",
        detail: format!("`{name}` {detail}"),
    };
    let fused = *weights
        .fused
        .get(name)
        .ok_or_else(|| refused("was not loaded (the checkpoint was not made loadable?)"))?;
    let mut at = fused.offset;
    for member in members {
        if member.offset != at {
            return Err(refused("does not hold its tensors back to back"));
        }
        at += member.bytes;
    }
    if at != fused.offset + fused.bytes {
        return Err(refused("is not the size of its tensors"));
    }
    Ok(fused)
}

impl Forward for Qwen3Forward {
    #[rustfmt::skip]
    fn embed(&self, run: &mut Run<'_>, batch: &StepBatch) -> Result<(), ModelError> {
        let (gpu, kern, s, ws) = (run.gpu, run.kernels, &self.shape, &mut *run.ws);
        let table = run.arena.view_as::<Bf16>(gpu, &self.embed)?;
        let rows = batch.rows().len();
        embed(gpu, kern, &table, s.vocab, s.hidden, rows, ws.batch.ids(), &mut ws.stream_a)
    }

    fn layers(
        &self,
        run: &mut Run<'_>,
        batch: &StepBatch,
        layers: Range<usize>,
    ) -> Result<(), ModelError> {
        if layers.end > self.layers.len() || layers.start > layers.end {
            return Err(ModelError::Shape {
                block: "layers",
                detail: format!("layers {layers:?} of a model of {}", self.layers.len()),
            });
        }
        // Each layer but the range's last makes the next one's input norm with its last add.
        let rows = batch.rows().len();
        for i in layers.clone() {
            let next = (i + 1 < layers.end).then_some(i + 1);
            self.layer(run, rows, i, i > layers.start, next)?;
        }
        Ok(())
    }

    /// Gathers the logit rows, applies the final norm to them, then `lm_head`.
    #[rustfmt::skip]
    fn head(&self, run: &mut Run<'_>, batch: &StepBatch) -> Result<(), ModelError> {
        let (wanted, rows) = (batch.logit_rows(), batch.rows().len());
        if wanted.is_empty() {
            return Ok(());
        }
        let (gpu, kern, arena): (&Gpu, _, &Arena) = (run.gpu, run.kernels, run.arena);
        let (s, ws, n) = (&self.shape, &mut *run.ws, wanted.len());
        let final_norm = arena.view_as::<Bf16>(gpu, &self.final_norm)?;
        let lm_head_w = arena.view_as::<Bf16>(gpu, &self.lm_head)?;
        let indices = ws.batch.logit_rows();
        gather_logit_rows(gpu, kern, &ws.stream_a, rows, s.hidden, wanted, indices, &mut ws.logit_in)?;
        rms_norm(gpu, kern, &ws.logit_in, &final_norm, n, s.hidden, self.eps, &mut ws.normed)?;
        lm_head(gpu, kern, &ws.normed, &lm_head_w, n, s.hidden, s.vocab, &mut ws.logits)
    }
}
