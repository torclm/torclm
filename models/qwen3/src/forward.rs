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
//! output and, once that is consumed, a projection's output before its residual add.
//!
//! The fused weights (`weights::fused_weights`) are the checkpoint's tensors loaded back to
//! back: one matrix product writes each row's queries, keys and values side by side, and the
//! per-head norms and the cache write read them there ([`Strided`] views, no copy). Each output
//! value is the one the separate product gave (the same row of the input, the same row of the
//! weight, the same kernel arithmetic: only the width of the product changes).

use std::ops::Range;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Arena, Gpu, Region};
use torclm_kernels::{Bf16, Strided};
use torclm_model::blocks::{
    add, attention, embed, gather_logit_rows, linear, lm_head, rms_norm, rms_norm_heads,
    rope_and_store, swiglu,
};
use torclm_model::rope::{upload_rope_table, upload_rope_table_from_pos_freqs};
use torclm_model::{Forward, ModelError, ModelShape, Run, StepBatch, WeightMap};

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
}

impl Qwen3Forward {
    /// Finds every tensor of the configuration and each layer's fused weights in `weights` and
    /// uploads the RoPE table (with
    /// YaRN when the configuration has it) for all `positions()` positions: 10 MiB at 40,960,
    /// 32 MiB at 131,072.
    pub fn bind(c: &Qwen3Config, gpu: &Gpu, weights: &WeightMap) -> Result<Self, ModelError> {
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
        })
    }

    /// Decoder layer `i` over the `rows` rows of the residual stream (`ws.stream_a`), one block
    /// per line like the listing at the top of this file (so `rustfmt` is told to leave it).
    #[rustfmt::skip]
    fn layer(&self, run: &mut Run<'_>, rows: usize, i: usize) -> Result<(), ModelError> {
        let (gpu, kern, arena): (&Gpu, _, &Arena) = (run.gpu, run.kernels, run.arena);
        let (ws, kv) = (&mut *run.ws, &mut *run.kv);
        let s = &self.shape;
        let (hidden, inter, hd, eps) = (s.hidden, s.intermediate, s.head_dim, self.eps);
        let (q_width, kv_width) = (s.heads * hd, s.kv_heads * hd);
        let (qkv_width, gate_up_width) = (q_width + 2 * kv_width, 2 * inter);
        let w = self.layers[i].try_map(|region| arena.view_as::<Bf16>(gpu, region))?;
        let qkv_w = arena.view_as::<Bf16>(gpu, &self.fused[i].qkv)?;
        let gate_up_w = arena.view_as::<Bf16>(gpu, &self.fused[i].gate_up)?;
        // Where the queries, keys and values are in each row of `ws.qkv`.
        let at = |offset| Strided { offset, stride: qkv_width };
        let (q_at, k_at, v_at) = (at(0), at(q_width), at(q_width + kv_width));

        // Attention: x + o_proj(attention(rope(q_norm(q)), rope(k_norm(k)), v)).
        rms_norm(gpu, kern, &ws.stream_a, &w.input_norm, rows, hidden, eps, &mut ws.normed)?;
        linear(gpu, kern, &ws.normed, &qkv_w, rows, qkv_width, hidden, &mut ws.qkv)?;
        rms_norm_heads(gpu, kern, (&ws.qkv, q_at), &w.q_norm, (rows, s.heads), hd, eps, &mut ws.q_normed)?;
        rms_norm_heads(gpu, kern, (&ws.qkv, k_at), &w.k_norm, (rows, s.kv_heads), hd, eps, &mut ws.k_normed)?;
        rope_and_store(gpu, kern, s, rows, &ws.q_normed, &ws.k_normed, (&ws.qkv, v_at),
            &ws.batch, &self.rope_table, &mut ws.q, kv.layer_mut(i))?;
        attention(gpu, kern, s, rows, &ws.q, kv.layer(i), &ws.batch, &mut ws.attn)?;
        linear(gpu, kern, &ws.attn, &w.o_proj, rows, hidden, q_width, &mut ws.normed)?;
        add(gpu, kern, &ws.stream_a, &ws.normed, rows * hidden, &mut ws.stream_b)?;
        ws.swap_streams();

        // Feed-forward: x + down_proj(silu(gate_proj(n)) * up_proj(n)), n = post_norm(x).
        rms_norm(gpu, kern, &ws.stream_a, &w.post_norm, rows, hidden, eps, &mut ws.normed)?;
        linear(gpu, kern, &ws.normed, &gate_up_w, rows, gate_up_width, hidden, &mut ws.gate_up)?;
        swiglu(gpu, kern, &ws.gate_up, rows, inter, &mut ws.act)?;
        linear(gpu, kern, &ws.act, &w.down_proj, rows, hidden, inter, &mut ws.normed)?;
        add(gpu, kern, &ws.stream_a, &ws.normed, rows * hidden, &mut ws.stream_b)?;
        ws.swap_streams();
        Ok(())
    }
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
        for i in layers {
            self.layer(run, batch.rows().len(), i)?;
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
        gather_logit_rows(gpu, kern, &ws.stream_a, rows, s.hidden, wanted, &mut ws.logit_in)?;
        rms_norm(gpu, kern, &ws.logit_in, &final_norm, n, s.hidden, self.eps, &mut ws.normed)?;
        lm_head(gpu, kern, &ws.normed, &lm_head_w, n, s.hidden, s.vocab, &mut ws.logits)
    }
}
