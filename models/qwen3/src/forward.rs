//! The Qwen3 forward pass on the GPU: the layer listing of the design note, one block per line.
//!
//! For each token row `x` (`hidden` BF16 values), each layer computes
//!
//! ```text
//! n = rms_norm(x, input_layernorm)
//! q, k, v = n . q_projᵀ, n . k_projᵀ, n . v_projᵀ
//! q, k = rms_norm per head(q, q_norm), rms_norm per head(k, k_norm)   <- Qwen3's addition
//! q, k = rope(q, k, position); store k, v in the cache at that position
//! x = x + attention(q, cache) . o_projᵀ           (causal, grouped-query, scale 1/sqrt(128))
//! n = rms_norm(x, post_attention_layernorm)
//! x = x + down_proj(silu(n . gate_projᵀ) * (n . up_projᵀ))
//! ```
//!
//! The embedding comes before the layers; the head (the final norm and `lm_head`, on the rows
//! whose logits are wanted) after. The buffers are the workspace's: `normed` holds a norm's
//! output and, once that is consumed, a projection's output before its residual add.

use std::ops::Range;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Arena, Gpu, Region};
use torclm_kernels::Bf16;
use torclm_model::blocks::{
    add, attention, embed, gather_logit_rows, linear, lm_head, rms_norm, rope_and_store, swiglu,
};
use torclm_model::rope::{upload_rope_table, upload_rope_table_from_pos_freqs};
use torclm_model::{Forward, ModelError, ModelShape, Run, StepBatch, WeightMap};

use crate::{EMBED, FINAL_NORM, LM_HEAD, LayerTensors, Qwen3Config};

/// A Qwen3 model bound to its loaded weights: the regions of every tensor (views are taken from
/// the arena at each call) and the RoPE table on the device.
pub struct Qwen3Forward {
    shape: ModelShape,
    eps: f32,
    embed: Region,
    layers: Vec<LayerTensors<Region>>,
    final_norm: Region,
    lm_head: Region,
    rope_table: DeviceBuffer<Bf16>,
}

impl Qwen3Forward {
    /// Finds every tensor of the configuration in `weights` and uploads the RoPE table (with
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
        let layers = (0..c.num_hidden_layers)
            .map(|layer| LayerTensors::names(layer).try_map(region))
            .collect::<Result<_, _>>()?;
        Ok(Qwen3Forward {
            shape: c.shape(),
            eps: c.rms_norm_eps as f32,
            embed: region(&EMBED.to_string())?,
            layers,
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
        let w = self.layers[i].try_map(|region| arena.view_as::<Bf16>(gpu, region))?;

        // Attention: x + o_proj(attention(rope(q_norm(q)), rope(k_norm(k)), v)).
        rms_norm(gpu, kern, &ws.stream_a, &w.input_norm, rows, hidden, eps, &mut ws.normed)?;
        linear(gpu, kern, &ws.normed, &w.q_proj, rows, q_width, hidden, &mut ws.q)?;
        linear(gpu, kern, &ws.normed, &w.k_proj, rows, kv_width, hidden, &mut ws.k)?;
        linear(gpu, kern, &ws.normed, &w.v_proj, rows, kv_width, hidden, &mut ws.v)?;
        rms_norm(gpu, kern, &ws.q, &w.q_norm, rows * s.heads, hd, eps, &mut ws.q_normed)?;
        rms_norm(gpu, kern, &ws.k, &w.k_norm, rows * s.kv_heads, hd, eps, &mut ws.k_normed)?;
        rope_and_store(gpu, kern, s, rows, &ws.q_normed, &ws.k_normed, &ws.v,
            &ws.batch, &self.rope_table, &mut ws.q, kv.layer_mut(i))?;
        attention(gpu, kern, s, rows, &ws.q, kv.layer(i), &ws.batch, &mut ws.attn)?;
        linear(gpu, kern, &ws.attn, &w.o_proj, rows, hidden, q_width, &mut ws.normed)?;
        add(gpu, kern, &ws.stream_a, &ws.normed, rows * hidden, &mut ws.stream_b)?;
        ws.swap_streams();

        // Feed-forward: x + down_proj(silu(gate_proj(n)) * up_proj(n)), n = post_norm(x).
        rms_norm(gpu, kern, &ws.stream_a, &w.post_norm, rows, hidden, eps, &mut ws.normed)?;
        linear(gpu, kern, &ws.normed, &w.gate_proj, rows, inter, hidden, &mut ws.gate)?;
        linear(gpu, kern, &ws.normed, &w.up_proj, rows, inter, hidden, &mut ws.up)?;
        swiglu(gpu, kern, &ws.gate, &ws.up, rows * inter, &mut ws.act)?;
        linear(gpu, kern, &ws.act, &w.down_proj, rows, hidden, inter, &mut ws.normed)?;
        add(gpu, kern, &ws.stream_a, &ws.normed, rows * hidden, &mut ws.stream_b)?;
        ws.swap_streams();
        Ok(())
    }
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
