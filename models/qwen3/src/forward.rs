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

use std::ops::Range;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Arena, Gpu, Region};
use torclm_kernels::Bf16;
use torclm_kernels::qk_norm_rope::QkvAt;
use torclm_model::blocks::{
    LinearWeight, add, add_rms_norm, attention, embed, gather_logit_rows, linear, lm_head,
    qk_norm_rope_and_store, rms_norm, swiglu,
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
    ///
    /// FP8 weights are refused first thing: their kernels come in a later change of release
    /// 0.3.0, and nothing runs an FP8 checkpoint half-built.
    pub fn bind(c: &Qwen3Config, gpu: &Gpu, weights: &WeightMap) -> Result<Self, ModelError> {
        if c.weight_format.is_fp8() {
            return Err(ModelError::Config {
                field: "quantization_config".to_string(),
                detail: "FP8 weights are served from release 0.3.0; this build has no FP8 \
                         kernels yet"
                    .to_string(),
            });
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
        let w = self.layers[i].try_map(|region| arena.view_as::<Bf16>(gpu, region))?;
        let qkv_w = arena.view_as::<Bf16>(gpu, &self.fused[i].qkv)?;
        let gate_up_w = arena.view_as::<Bf16>(gpu, &self.fused[i].gate_up)?;
        // Where the queries, keys and values are in each row of `ws.qkv`.
        let at = QkvAt::fused(q_width, kv_width);

        // Attention: x + o_proj(attention(rope(q_norm(q)), rope(k_norm(k)), v)).
        if !normed_in {
            rms_norm(gpu, kern, &ws.stream_a, &w.input_norm, rows, hidden, eps, &mut ws.normed)?;
        }
        linear(gpu, kern, &ws.normed, LinearWeight::Bf16(&qkv_w), rows, qkv_width, hidden, &mut ws.qkv)?;
        qk_norm_rope_and_store(gpu, kern, s, rows, (&ws.qkv, at), (&w.q_norm, &w.k_norm), eps,
            &ws.batch, &self.rope_table, &mut ws.q, kv.layer_mut(i))?;
        attention(gpu, kern, s, rows, &ws.q, kv.layer(i), &ws.batch, &mut ws.attn)?;
        linear(gpu, kern, &ws.attn, LinearWeight::Bf16(&w.o_proj), rows, hidden, q_width, &mut ws.proj)?;
        add_rms_norm(gpu, kern, (&ws.stream_a, &ws.proj), &w.post_norm, rows, hidden, eps,
            &mut ws.stream_b, &mut ws.normed)?;
        ws.swap_streams();

        // Feed-forward: x + down_proj(silu(gate_proj(n)) * up_proj(n)), n = post_norm(x).
        linear(gpu, kern, &ws.normed, LinearWeight::Bf16(&gate_up_w), rows, gate_up_width, hidden, &mut ws.gate_up)?;
        swiglu(gpu, kern, &ws.gate_up, rows, inter, &mut ws.act)?;
        linear(gpu, kern, &ws.act, LinearWeight::Bf16(&w.down_proj), rows, hidden, inter, &mut ws.proj)?;
        match next {
            Some(n) => {
                let next_norm = arena.view_as::<Bf16>(gpu, &self.layers[n].input_norm)?;
                add_rms_norm(gpu, kern, (&ws.stream_a, &ws.proj), &next_norm, rows, hidden, eps,
                    &mut ws.stream_b, &mut ws.normed)?;
            }
            None => add(gpu, kern, &ws.stream_a, &ws.proj, rows * hidden, &mut ws.stream_b)?,
        }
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
        gather_logit_rows(gpu, kern, &ws.stream_a, rows, s.hidden, wanted, &mut ws.logit_in)?;
        rms_norm(gpu, kern, &ws.logit_in, &final_norm, n, s.hidden, self.eps, &mut ws.normed)?;
        lm_head(gpu, kern, &ws.normed, &lm_head_w, n, s.hidden, s.vocab, &mut ws.logits)
    }
}
