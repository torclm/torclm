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
//! **NVFP4 weights** (`quantization_config` NVFP4, ModelOpt's; W4A16): the four products read
//! the packed E2M1 values and their E4M3 block scales from the arena (a fused weight's members
//! and their scales stacked alike) with the region's FP32 global scale (`weight_scale_2`, one per
//! fused region: the loader refuses partners that differ, and bind checks it again), through
//! `blocks::linear`'s NVFP4 kernels. Each gives the bits its BF16 kernel gives on the matrix
//! ModelOpt's rule dequantizes, so the result is the checkpoint's dequantized BF16 copy's, bit for
//! bit (the `nvfp4_model_equals_dequantized_copy` check). FP8 activations never apply. With FP4
//! activations (W4A4, `gemm_a=fp4`) the products of the GEMM route quantize their input with the
//! region's `input_scale` (one per fused region, read and checked as the global scale). As for
//! W8A8 below, the producer of a projection's input quantizes it as it writes when that projection
//! takes W4A4 (`blocks::takes_a4`, 0.7.0 V4b), with the consumer's input scale: the residual add
//! and norm before `qkv` and `gate_up` (`add_rms_norm_a4`), and SwiGLU before `down`
//! (`swiglu_a4`, codes only, multiplied by `linear_from_a4`); `o` and the first layer's `qkv` are
//! quantized inside `blocks::linear`. The codes are `gemm_w4a4_quantize`'s bits either way. The
//! GEMV route (decode steps of up to 16 rows) stays W4A16, and the result is held to the W4A4
//! references.
//!
//! **SwiGLU fused into `gate_up`** (BF16 weights, 0.7.0 V4b): on the GEMM route the `gate_up`
//! product and SwiGLU are one kernel (`blocks::gate_up_swiglu`, `gemm_mma_large_swiglu`), which
//! writes the activation and never the `gate_up` product; the bits of the two launches.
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
use torclm_kernels::gemv_nvfp4::Nvfp4Weight;
use torclm_kernels::qk_norm_rope::QkvAt;
use torclm_kernels::registry::Projection::{Down, GateUp, O, Qkv};
use torclm_model::blocks::{
    LinearWeight, add, add_rms_norm, add_rms_norm_a4, attention, embed, gate_up_swiglu,
    gather_logit_rows, linear, linear_from_a4, linear_from_a8, lm_head, qk_norm_rope_and_store,
    rms_norm, swiglu, swiglu_a4, swiglu_a8, takes_a4, takes_a8, takes_gate_up_swiglu,
};
use torclm_model::rope::{upload_rope_table, upload_rope_table_from_pos_freqs};
use torclm_model::{Dtype, Forward, ModelError, ModelShape, Run, StepBatch, WeightMap};

use crate::fp8::{LayerGrids, upload_grids};
use crate::weights::{beside, fused_scale_names, projection_names};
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
    /// Each layer's scale grids when the projections are FP8; `None` otherwise.
    grids: Option<Vec<LayerGrids>>,
    /// Each layer's block scales and global scales when the projections are NVFP4; `None`
    /// otherwise.
    nvfp4: Option<Vec<Nvfp4Scales>>,
}

/// One layer's NVFP4 scales, in the products' order (q/k/v fused, `o_proj`, gate/up fused,
/// `down_proj`): the E4M3 block scales' regions (a fused weight's members' stacked) and each
/// product's FP32 global scale and static `input_scale` (W4A4's).
struct Nvfp4Scales {
    blocks: [Region; 4],
    globals: [f32; 4],
    /// `NaN` for a weight-only checkpoint (`-NVFP4A16`), which `--gemm-a fp4` refuses before
    /// any of this is bound, and W4A4's launch refuses again.
    inputs: [f32; 4],
}

/// A layer's four product weights (q/k/v fused, `o_proj`, gate/up fused, `down_proj`) as views of
/// the arena: BF16, or FP8 with the layer's grids.
// Built on the stack once per layer call and dropped with it: no box is worth its allocation.
#[allow(clippy::large_enum_variant)]
enum Products<'a> {
    Bf16([RegionView<'a, Bf16>; 4]),
    Fp8([RegionView<'a, u8>; 4], &'a LayerGrids),
    /// The packed values, the block scales, the global scales and the input scales.
    Nvfp4(
        [RegionView<'a, u8>; 4],
        [RegionView<'a, u8>; 4],
        [f32; 4],
        [f32; 4],
    ),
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
            Products::Nvfp4(packed, scales, globals, inputs) => LinearWeight::Nvfp4 {
                w: Nvfp4Weight {
                    packed: &packed[i],
                    scales: &scales[i],
                    global: globals[i],
                },
                input_scale: inputs[i],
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
        } else if c.weight_format.is_nvfp4() {
            Dtype::U8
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
            nvfp4: if c.weight_format.is_nvfp4() {
                Some(nvfp4_scales(c, weights)?)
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
        Ok(match (&self.grids, &self.nvfp4) {
            (Some(grids), _) => Products::Fp8(
                try_views(regions, |r| arena.view_as::<u8>(gpu, r))?,
                &grids[i],
            ),
            (None, Some(scales)) => {
                let s = &scales[i];
                let [a, b, c, d] = &s.blocks;
                Products::Nvfp4(
                    try_views(regions, |r| arena.view_as::<u8>(gpu, r))?,
                    try_views([a, b, c, d], |r| arena.view_as::<u8>(gpu, r))?,
                    s.globals,
                    s.inputs,
                )
            }
            (None, None) => Products::Bf16(try_views(regions, |r| arena.view_as::<Bf16>(gpu, r))?),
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
        // Likewise W4A4 (NVFP4 weights): the producer quantizes with the consumer's input scale.
        // `at` is the product's index in the layer (0 q/k/v, 2 gate/up, 3 down).
        let a4 = |layer: usize, at: usize, projection, shape| {
            let scale = self.nvfp4.as_ref()?.get(layer)?.inputs[at];
            takes_a4(kern, rows, shape, projection).then_some(scale)
        };
        let a4_gate_up = a4(i, 2, GateUp, (gate_up_width, hidden));
        let a4_down = a4(i, 3, Down, (hidden, inter));
        let a4_next_qkv = next.and_then(|n| a4(n, 0, Qkv, (qkv_width, hidden)));
        // BF16 weights on the GEMM: gate_up and SwiGLU in one launch.
        let fused_swiglu = takes_gate_up_swiglu(kern, rows, p.get(2), inter, hidden);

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
        if let Some(scale) = a4_gate_up {
            add_rms_norm_a4(gpu, kern, (&ws.stream_a, &ws.proj), &post_norm, (rows, hidden, eps),
                &mut ws.stream_b, &mut ws.normed, scale, &mut ws.a8)?;
        } else {
            add_rms_norm(gpu, kern, (&ws.stream_a, &ws.proj), &post_norm, rows, hidden, eps,
                &mut ws.stream_b, &mut ws.normed, a8_gate_up.then_some(&mut ws.a8))?;
        }
        ws.swap_streams();

        // Feed-forward: x + down_proj(silu(gate_proj(n)) * up_proj(n)), n = post_norm(x).
        if fused_swiglu {
            gate_up_swiglu(gpu, kern, &ws.normed, p.get(2), rows, inter, hidden, &mut ws.act)?;
        } else {
            linear(gpu, kern, &ws.normed, p.get(2), GateUp, &mut ws.a8, rows, gate_up_width,
                hidden, &mut ws.gate_up)?;
        }
        if fused_swiglu {
            linear(gpu, kern, &ws.act, p.get(3), Down, &mut ws.a8, rows, hidden, inter,
                &mut ws.proj)?;
        } else if let Some(scale) = a4_down {
            // `down`'s input exists only as NVFP4 codes: no BF16 activation is written.
            swiglu_a4(gpu, kern, &ws.gate_up, rows, inter, scale, &mut ws.a8)?;
            linear_from_a4(gpu, kern, p.get(3), Down, &mut ws.a8, rows, hidden, inter,
                &mut ws.proj)?;
        } else if a8_down {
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
                if let Some(scale) = a4_next_qkv {
                    add_rms_norm_a4(gpu, kern, (&ws.stream_a, &ws.proj), &next_norm,
                        (rows, hidden, eps), &mut ws.stream_b, &mut ws.normed, scale, &mut ws.a8)?;
                } else {
                    add_rms_norm(gpu, kern, (&ws.stream_a, &ws.proj), &next_norm, rows, hidden,
                        eps, &mut ws.stream_b, &mut ws.normed, a8_next_qkv.then_some(&mut ws.a8))?;
                }
            }
            None => add(gpu, kern, &ws.stream_a, &ws.proj, rows * hidden, &mut ws.stream_b)?,
        }
        ws.swap_streams();
        Ok(())
    }
}

/// Every layer's NVFP4 scales: the block scales' regions (the fused ones checked to hold their
/// members' scales back to back, as [`fused_region`]) and the global scales, read from the host
/// tensors `weight_scale_2`. Fused partners must share one global scale (refused naming the
/// region otherwise: `loadable` refuses such a file before the load, this holds it at bind too,
/// for a map that did not come through it); a missing tensor is refused naming it.
fn nvfp4_scales(c: &Qwen3Config, weights: &WeightMap) -> Result<Vec<Nvfp4Scales>, ModelError> {
    let entry = |name: &str| {
        weights
            .entries
            .get(name)
            .map(|(region, _)| *region)
            .ok_or_else(|| ModelError::MissingTensor {
                name: name.to_string(),
            })
    };
    let shared = |what: &str, region: &str, members: &[&String]| {
        let values = members
            .iter()
            .map(|m| {
                let name = beside(m, what);
                let info = weights
                    .host
                    .get(&name)
                    .ok_or_else(|| ModelError::MissingTensor { name: name.clone() })?;
                let bytes = info.read_bytes()?;
                Ok((
                    name.clone(),
                    torclm_model::nvfp4::f32_scalar(&name, &bytes)?,
                ))
            })
            .collect::<Result<Vec<_>, ModelError>>()?;
        torclm_model::nvfp4::one_scale(region, what, &values)
    };
    let global = |region: &str, members: &[&String]| shared("weight_scale_2", region, members);
    let input = |region: &str, members: &[&String]| shared("input_scale", region, members);
    (0..c.num_hidden_layers)
        .map(|layer| {
            let n = LayerTensors::names(layer);
            let scale = |w: &String| entry(&beside(w, "weight_scale"));
            let (qkv, gate_up) = fused_names(layer);
            let (qkv_scales, gate_up_scales) = fused_scale_names(layer);
            let blocks = [
                fused_region(
                    weights,
                    &qkv_scales,
                    &[scale(&n.q_proj)?, scale(&n.k_proj)?, scale(&n.v_proj)?],
                )?,
                scale(&n.o_proj)?,
                fused_region(
                    weights,
                    &gate_up_scales,
                    &[scale(&n.gate_proj)?, scale(&n.up_proj)?],
                )?,
                scale(&n.down_proj)?,
            ];
            let globals = [
                global(&qkv, &[&n.q_proj, &n.k_proj, &n.v_proj])?,
                global(&n.o_proj, &[&n.o_proj])?,
                global(&gate_up, &[&n.gate_proj, &n.up_proj])?,
                global(&n.down_proj, &[&n.down_proj])?,
            ];
            let inputs = if c.input_scales {
                [
                    input(&qkv, &[&n.q_proj, &n.k_proj, &n.v_proj])?,
                    input(&n.o_proj, &[&n.o_proj])?,
                    input(&gate_up, &[&n.gate_proj, &n.up_proj])?,
                    input(&n.down_proj, &[&n.down_proj])?,
                ]
            } else {
                [f32::NAN; 4]
            };
            Ok(Nvfp4Scales {
                blocks,
                globals,
                inputs,
            })
        })
        .collect()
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
            // The stream entering layer `i`, for an EAGLE-3 drafter (a no-op unless it reads it).
            run.ws.capture_aux(run.gpu, run.kernels, i, rows)?;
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
