//! The tiny FP8 model under W8A8 (`gemm_a=fp8`, 0.4.0 K6): `family_qwen3_tiny_a8_*`.
//!
//! The tiny FP8 model of `checks_fp8` (block scales, untied and tied; and NVIDIA's per-tensor
//! layout), loaded as a real checkpoint, with `gemm_a=fp8` and the workspace's W8A8 scratch, run
//! one layer at a time; after each layer the check reads what the layer left in the workspace
//! (its input, the stream after attention `h`, its output, the `qkv`, attention and `gate_up`
//! buffers, the post-attention norm, and the scratch's codes and scales of `down`'s input) and
//! models each projection in float64 **by the W8A8 rule, from the GPU's own input**: the input
//! quantized by `fp8_rows::quantize_activations`' rule, times the weight's codes and scales,
//! exactly. Three runs: a prompt of 24 rows on the default route (every projection on the GEMM, so
//! W8A8, `gemm_w8a8_large`); one decode row after it and a new prompt of 5 rows, both on the
//! reproducible route (W8A8 on `gemm_w8a8_small`: it follows the route, never the row count). The
//! prompt of 24 rows then runs again as one range of both layers, which quantizes the second
//! layer's input in the first layer's last kernel (`add_rmsnorm_rows_a8`): its output must be
//! the layer-by-layer output, bit for bit.
//!
//! **The bounds** (derived before the check first ran, never loosened):
//!
//! - **A product from the GPU's exact input** (`o` from the attention output, `gate_up` from the
//!   post-attention norm, `down` from the scratch's codes and scales): the reference's codes and
//!   scales are the GPU's (one rule on the same BF16 values), so the only difference is the
//!   kernel's FP32 arithmetic: `bounds::dot_w8a8_output(want, k, sum_abs)` (K5b's derivation:
//!   depth `128 + 1 + k / 128`, the step of the BF16 rounding included).
//! - **A residual add after it** (`h = round(x + round(o))`, `out = round(h + round(a))`, with the
//!   GPU's `x` and `h`): that bound, plus one step of the rounded product and one of the sum.
//! - **`qkv`**, whose input (the input norm of the layer, `round(round(x · inv) · g)`) the
//!   reference computes from the GPU's `x`. The GPU's `inv` is an FP32 sum of squares (exact
//!   squares of BF16 values; at most 13 additions deep at the tiny width, `γ(13) < 2^-20`), an
//!   exact division by the width, one rounding for `eps`, a square root and a division: within
//!   `2^-20` of float64's, and `x · inv` one more rounding. So `x · inv` is within `ETA` =
//!   `2^-16` of float64's (16 times that), and the first rounding can land elsewhere only when
//!   that interval holds a BF16 boundary: the reference finds each such value and the other
//!   value it can give (`u · g` is exact in FP32, so the second rounding then follows). From the
//!   possible inputs of each block of 128, the possible largest magnitudes give the range of the
//!   GPU's scale; the code of a value is monotone in the scale, so each activation's largest
//!   change `δ` is at a corner (the value's two candidates, the scale's two ends). The output's
//!   bound is `dot_w8a8_output(|want| + D, k, sum_abs + D) + D`, `D = Σ |w| δ`. Almost every `δ`
//!   is zero: a value moves only next to a boundary, a scale only when the block's largest value
//!   does.
//! - **`down`'s input**, the scratch's codes and scales (`swiglu_apply_a8`), against the
//!   reference's SwiGLU of the GPU's `gate_up` quantized: each activation within its `δ`, derived
//!   as for `qkv`, the FP32 SiLU (`expf`, a division) within `ETA` of float64's.
//! - **The post-attention norm** (BF16, the plain kernel's bits): `bounds::rms_norm`.
//!
//! **Planted** (each must fail, at every layer, in each prompt run): the reference with every
//! row's activations read with the next row's scales, in each of the four products in turn (a
//! decode run of one row has no neighbour row: none there).

mod reference;

use std::path::Path;

use torclm_gpu::Gpu;
use torclm_gpu::copy::buffer_prefix_to_host;
use torclm_kernels::Bf16;
use torclm_kernels::registry::{GemmInput, LinearRoute};
use torclm_model::{Family, HfOverrides, Run, WeightFormat, Workspace};
use torclm_reference::compare::bounds;

use crate::checks::{Loaded, Stream, batch, text, tiny_config};
use crate::checks_fp8::{with_fp8, write_tiny_fp8_model};
use crate::weights::read_f64;
use crate::{LayerTensors, Qwen3Config};
use reference::{
    Acts, Matrix, Product, compare, product, quantize_candidates, read_matrix, residual,
    rms_norm_candidates, swiglu_candidates,
};


/// The tiny FP8 model (block scales) under W8A8 against its float64 model.
pub fn tiny_a8_forward_matches_cpu(gpu: &Gpu, scratch: &Path) -> Result<(), String> {
    tiny_a8(gpu, scratch, false, WeightFormat::Fp8Block128)
}

/// [`tiny_a8_forward_matches_cpu`] with tied embeddings.
pub fn tiny_a8_forward_tied_matches_cpu(gpu: &Gpu, scratch: &Path) -> Result<(), String> {
    tiny_a8(gpu, scratch, true, WeightFormat::Fp8Block128)
}

/// [`tiny_a8_forward_matches_cpu`] with NVIDIA's per-tensor scales (q, k and v three bands).
pub fn tiny_a8_per_tensor_forward_matches_cpu(gpu: &Gpu, scratch: &Path) -> Result<(), String> {
    tiny_a8(gpu, scratch, false, WeightFormat::Fp8PerTensor)
}

const CONTEXT: usize = 32;
const PROMPT: usize = 24;
const SHORT: usize = 5;

/// One layer's weights as the check reads them.
struct Layer {
    input_norm: Vec<f64>,
    post_norm: Vec<f64>,
    qkv: Matrix,
    o: Matrix,
    gate_up: Matrix,
    down: Matrix,
}

fn read_layer(loaded: &Loaded, layer: usize, format: WeightFormat) -> Result<Layer, String> {
    let (ckpt, n) = (&loaded.ckpt, LayerTensors::names(layer));
    let m = |name: &String| read_matrix(ckpt, name, format);
    Ok(Layer {
        input_norm: read_f64(ckpt, &n.input_norm).map_err(text)?,
        post_norm: read_f64(ckpt, &n.post_norm).map_err(text)?,
        qkv: Matrix::stacked(vec![m(&n.q_proj)?, m(&n.k_proj)?, m(&n.v_proj)?]),
        o: m(&n.o_proj)?,
        gate_up: Matrix::stacked(vec![m(&n.gate_proj)?, m(&n.up_proj)?]),
        down: m(&n.down_proj)?,
    })
}

/// What one layer, run alone, left in the workspace (BF16 values widened), and `down`'s input
/// codes and scales from the scratch.
struct LayerRun {
    x: Vec<f64>,
    h: Vec<f64>,
    out: Vec<f64>,
    qkv: Vec<f64>,
    attn: Vec<f64>,
    normed: Vec<f64>,
    gate_up: Vec<f64>,
    codes: Vec<u8>,
    scales: Vec<f32>,
}

fn widened(
    gpu: &Gpu,
    buffer: &cuda_core::DeviceBuffer<Bf16>,
    len: usize,
) -> Result<Vec<f64>, String> {
    let host = buffer_prefix_to_host(gpu, buffer, len).map_err(text)?;
    Ok(host.iter().map(|v| f64::from(v.to_f32())).collect())
}

/// The batch `tokens` at `first..` through each layer alone (`layers(i..i + 1)`), reading the
/// workspace after each.
fn run_layers(
    loaded: &mut Loaded,
    gpu: &Gpu,
    tokens: &[u32],
    first: u32,
) -> Result<Vec<LayerRun>, String> {
    let c = loaded.family.config().clone();
    let (rows, hidden, inter) = (tokens.len(), c.hidden_size, c.intermediate_size);
    let q_width = c.num_attention_heads * c.head_dim;
    let qkv_width = q_width + 2 * c.num_key_value_heads * c.head_dim;
    let step = batch(tokens, first, Vec::new())?;
    let l = loaded;
    let mut run = Run {
        gpu,
        kernels: &l.kernels,
        arena: &l.arena,
        kv: &mut l.kv,
        ws: &mut l.ws,
    };
    run.ws
        .upload_batch(gpu, &step, run.kv.capacity())
        .map_err(text)?;
    l.model.embed(&mut run, &step).map_err(text)?;
    let mut runs = Vec::new();
    for i in 0..c.num_hidden_layers {
        let x = widened(gpu, &run.ws.stream_a, rows * hidden)?;
        l.model.layers(&mut run, &step, i..i + 1).map_err(text)?;
        let ws = &*run.ws;
        runs.push(LayerRun {
            x,
            out: widened(gpu, &ws.stream_a, rows * hidden)?,
            h: widened(gpu, &ws.stream_b, rows * hidden)?,
            qkv: widened(gpu, &ws.qkv, rows * qkv_width)?,
            attn: widened(gpu, &ws.attn, rows * q_width)?,
            normed: widened(gpu, &ws.normed, rows * hidden)?,
            gate_up: widened(gpu, &ws.gate_up, rows * 2 * inter)?,
            codes: buffer_prefix_to_host(gpu, &ws.a8.codes, rows * inter).map_err(text)?,
            scales: buffer_prefix_to_host(gpu, &ws.a8.scales, rows * inter / 128).map_err(text)?,
        });
    }
    Ok(runs)
}

/// The four products of a layer from the GPU's inputs, and what each comparison found.
struct Judged {
    worst: [f64; 6],
    failures: Vec<String>,
    planted_caught: [bool; 4],
}

/// One layer judged (the module documentation): `planted` adds the four planted faults.
fn judge_layer(c: &Qwen3Config, w: &Layer, g: &LayerRun, rows: usize, planted: bool) -> Judged {
    let (hidden, inter) = (c.hidden_size, c.intermediate_size);
    let eps = f64::from(c.rms_norm_eps as f32);
    let mut failures = Vec::new();
    let mut worst = [0.0; 6];
    let mut check = |slot: usize, what: &str, got: &[f64], want: &[f64], bound: &[f64], width| {
        let (ratio, first) = compare(got, want, bound, width);
        worst[slot] = ratio;
        if let Some(first) = first {
            failures.push(format!("{what}, {first}"));
        }
    };
    // qkv, from the reference's input norm of the GPU's `x`.
    let (want, alt) = rms_norm_candidates(&g.x, hidden, &w.input_norm, eps);
    let (qkv_in, qkv_scales) = quantize_candidates(&want, &alt, rows, hidden);
    let qkv = product(&qkv_in, &w.qkv);
    check(0, "qkv", &g.qkv, &qkv.want, &qkv.bound, w.qkv.n);
    // h = x + o, from the GPU's attention output.
    let (o_in, o_scales) = exact_input(&g.attn, rows, w.o.k);
    let o = product(&o_in, &w.o);
    let (h, h_bound) = residual(&g.x, &o);
    check(1, "h = x + o", &g.h, &h, &h_bound, hidden);
    // The post-attention norm (BF16), then gate_up from the GPU's.
    let normed: Vec<f64> = torclm_reference::ops::rms_norm(&g.h, hidden, &w.post_norm, eps);
    let normed_bound: Vec<f64> = normed.iter().map(|&v| bounds::rms_norm(v)).collect();
    check(
        2,
        "post-attention norm",
        &g.normed,
        &normed,
        &normed_bound,
        hidden,
    );
    let (gu_in, gu_scales) = exact_input(&g.normed, rows, hidden);
    let gate_up = product(&gu_in, &w.gate_up);
    check(
        3,
        "gate_up",
        &g.gate_up,
        &gate_up.want,
        &gate_up.bound,
        w.gate_up.n,
    );
    // down's input: the scratch's codes and scales against the reference's SwiGLU, quantized.
    let (want, alt) = swiglu_candidates(&g.gate_up, inter);
    let (act, _) = quantize_candidates(&want, &alt, rows, inter);
    let down_in = Acts::from_codes(&g.codes, &g.scales, rows, inter);
    check(4, "down input", &down_in.a, &act.a, &act.delta, inter);
    // out = h + down, from those codes and scales.
    let down = product(&down_in, &w.down);
    let (out, out_bound) = residual(&g.h, &down);
    check(5, "out = h + down", &g.out, &out, &out_bound, hidden);

    let mut planted_caught = [false; 4];
    if planted {
        let caught = |got: &[f64], p: &Product| compare(got, &p.want, &p.bound, 1).1.is_some();
        let shifted =
            |acts: &Acts, scales: &[f32], m: &Matrix| product(&acts.with_scales_shifted(scales), m);
        planted_caught[0] = caught(&g.qkv, &shifted(&qkv_in, &qkv_scales, &w.qkv));
        let (h, b) = residual(&g.x, &shifted(&o_in, &o_scales, &w.o));
        planted_caught[1] = compare(&g.h, &h, &b, 1).1.is_some();
        planted_caught[2] = caught(&g.gate_up, &shifted(&gu_in, &gu_scales, &w.gate_up));
        let (out, b) = residual(&g.h, &shifted(&down_in, &g.scales, &w.down));
        planted_caught[3] = compare(&g.out, &out, &b, 1).1.is_some();
    }
    Judged {
        worst,
        failures,
        planted_caught,
    }
}

/// The GPU's BF16 `values` (`rows x k`) quantized by the rule: the GPU's own codes and scales.
fn exact_input(values: &[f64], rows: usize, k: usize) -> (Acts, Vec<f32>) {
    let none = vec![None; values.len()];
    quantize_candidates(values, &none, rows, k)
}

const NAMES: [&str; 6] = ["qkv", "h", "norm", "gate_up", "down input", "out"];
const PRODUCTS: [&str; 4] = ["qkv", "o", "gate_up", "down"];

/// One run judged layer by layer; prints each layer's ratios and planted results.
fn judge_run(
    label: &str,
    c: &Qwen3Config,
    weights: &[Layer],
    runs: &[LayerRun],
    rows: usize,
) -> Result<(), String> {
    let planted = rows > 1;
    for (i, (w, g)) in weights.iter().zip(runs).enumerate() {
        let judged = judge_layer(c, w, g, rows, planted);
        let ratios: Vec<String> = NAMES
            .iter()
            .zip(judged.worst)
            .map(|(n, r)| format!("{n} {r:.4}"))
            .collect();
        println!(
            "INFO {label}, layer {i}: max |diff| / bound: {}{}",
            ratios.join(", "),
            if planted {
                format!(
                    "; planted (activation scales of the next row): {}",
                    PRODUCTS
                        .iter()
                        .zip(judged.planted_caught)
                        .map(|(p, c)| format!("{p} {}", if c { "caught" } else { "NOT caught" }))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            } else {
                String::new()
            }
        );
        if let Some(first) = judged.failures.first() {
            return Err(format!("{label}, layer {i}, {first}"));
        }
        if let Some(p) = (0..4).find(|&p| planted && !judged.planted_caught[p]) {
            return Err(format!(
                "{label}, layer {i}: the planted fault ({} read with the next row's scales) \
                 passed the comparison",
                PRODUCTS[p]
            ));
        }
    }
    Ok(())
}

fn tiny_a8(gpu: &Gpu, scratch: &Path, tied: bool, format: WeightFormat) -> Result<(), String> {
    let label = match (tied, format) {
        (false, WeightFormat::Fp8PerTensor) => "tiny per-tensor FP8 model, W8A8",
        (true, _) => "tiny FP8 model (tied), W8A8",
        _ => "tiny FP8 model, W8A8",
    };
    let dir = tempfile::Builder::new()
        .prefix("tiny-a8-")
        .tempdir_in(scratch)
        .map_err(text)?;
    write_tiny_fp8_model(dir.path(), &with_fp8(tiny_config(tied), format), format)?;
    let mut loaded = Loaded::open(gpu, dir.path(), CONTEXT, &HfOverrides::default())?;
    let c = loaded.family.config().clone();
    loaded.kernels.gemm_a = GemmInput::Fp8 { keep_bf16: None };
    let width = Workspace::a8_width(loaded.family.shape());
    loaded.ws.enable_a8(gpu, width).map_err(text)?;
    let weights = (0..c.num_hidden_layers)
        .map(|i| read_layer(&loaded, i, format))
        .collect::<Result<Vec<_>, _>>()?;

    let mut stream = Stream(23);
    let tokens: Vec<u32> = (0..PROMPT + 1)
        .map(|_| ((stream.next(1.0) + 1.0) / 2.0 * (c.vocab_size - 1) as f64) as u32)
        .collect();
    // The prompt on the default route: W8A8 on the GEMM (more than 16 rows).
    loaded.kernels.linear_route = LinearRoute::GemvForSmallBatches;
    let prompt = run_layers(&mut loaded, gpu, &tokens[..PROMPT], 0)?;
    judge_run(
        &format!("{label}, {PROMPT} prompt rows"),
        &c,
        &weights,
        &prompt,
        PROMPT,
    )?;
    // The same prompt as one range of both layers: the second layer's input quantized by the
    // first layer's last kernel. The same output, bit for bit.
    {
        let step = batch(&tokens[..PROMPT], 0, Vec::new())?;
        let l = &mut loaded;
        let mut run = Run {
            gpu,
            kernels: &l.kernels,
            arena: &l.arena,
            kv: &mut l.kv,
            ws: &mut l.ws,
        };
        run.ws
            .upload_batch(gpu, &step, run.kv.capacity())
            .map_err(text)?;
        l.model.embed(&mut run, &step).map_err(text)?;
        l.model
            .layers(&mut run, &step, 0..c.num_hidden_layers)
            .map_err(text)?;
        let whole = widened(gpu, &run.ws.stream_a, PROMPT * c.hidden_size)?;
        let last = &prompt[c.num_hidden_layers - 1].out;
        if let Some(i) = (0..whole.len()).find(|&i| whole[i].to_bits() != last[i].to_bits()) {
            return Err(format!(
                "{label}: both layers in one range give {} at row {}, column {}; layer by layer \
                 {}",
                whole[i],
                i / c.hidden_size,
                i % c.hidden_size,
                last[i]
            ));
        }
        println!(
            "INFO {label}: both layers in one range (the second layer's input quantized by \
             add_rmsnorm_rows_a8) give the layer-by-layer output bit for bit"
        );
    }
    // One decode row after it, then a new short prompt, on the reproducible route: W8A8 on
    // every row the GEMM takes.
    loaded.kernels.linear_route = LinearRoute::MmaAlways;
    let decode = run_layers(&mut loaded, gpu, &tokens[PROMPT..], PROMPT as u32)?;
    judge_run(
        &format!("{label}, 1 decode row (reproducible)"),
        &c,
        &weights,
        &decode,
        1,
    )?;
    let short = run_layers(&mut loaded, gpu, &tokens[..SHORT], 0)?;
    judge_run(
        &format!("{label}, {SHORT} prompt rows (reproducible)"),
        &c,
        &weights,
        &short,
        SHORT,
    )?;
    Ok(())
}
