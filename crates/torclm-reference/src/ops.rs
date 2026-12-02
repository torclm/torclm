//! Float64 versions of the engine's operations. Inputs are BF16-exact float64 values; the work is
//! done in float64 and rounded to BF16 at the points the kernels round (named per function).
//! Layouts are row-major; "tokens" are rows.

use crate::bf16::round;

/// Embedding lookup: row `ids[i]` of `table` (rows of `width`). No rounding (a copy).
///
/// # Panics
/// If an id is outside the table.
pub fn embed(table: &[f64], width: usize, ids: &[u32]) -> Vec<f64> {
    ids.iter()
        .flat_map(|&id| table[id as usize * width..][..width].iter().copied())
        .collect()
}

/// Residual add: `round(a + b)`, the one rounding of the sum.
pub fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| round(x + y)).collect()
}

/// `round(round(silu(gate)) * up)`: SiLU is rounded to BF16 before the multiply, then the product.
pub fn swiglu(gate: &[f64], up: &[f64]) -> Vec<f64> {
    assert_eq!(gate.len(), up.len());
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| round(round(g / (1.0 + (-g).exp())) * u))
        .collect()
}

/// RMSNorm over rows of `width`: `round(round(x * rsqrt(mean(x^2) + eps)) * weight)`; the
/// normalized value is rounded to BF16 before the weight multiply.
pub fn rms_norm(x: &[f64], width: usize, weight: &[f64], eps: f64) -> Vec<f64> {
    assert_eq!(weight.len(), width);
    assert_eq!(x.len() % width, 0);
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(width) {
        let mean = row.iter().map(|v| v * v).sum::<f64>() / width as f64;
        let inv = 1.0 / (mean + eps).sqrt();
        out.extend(
            row.iter()
                .zip(weight)
                .map(|(&v, &w)| round(round(v * inv) * w)),
        );
    }
    out
}

/// The RoPE table entry for one position and frequency index: `(cos, sin)` computed in float64,
/// narrowed to FP32, then rounded to BF16.
fn rope_entry(position: usize, i: usize, head_dim: usize, theta: f64) -> (f64, f64) {
    let freq = theta.powf(-(2.0 * i as f64) / head_dim as f64);
    let angle = position as f64 * freq;
    let narrow = |v: f64| round(f64::from(v as f32));
    (narrow(angle.cos()), narrow(angle.sin()))
}

/// Rotary embedding (rotate-half pairing: element `i` with `i + head_dim / 2`) of `x`, laid out
/// `[token][head][head_dim]`; token `t` sits at `positions[t]`. The cos/sin table is rounded to
/// BF16 (FP32 first), and each output is rounded once.
pub fn rope(x: &[f64], heads: usize, head_dim: usize, positions: &[usize], theta: f64) -> Vec<f64> {
    let half = head_dim / 2;
    assert_eq!(x.len(), positions.len() * heads * head_dim);
    let mut out = x.to_vec();
    for (t, &position) in positions.iter().enumerate() {
        for h in 0..heads {
            let base = (t * heads + h) * head_dim;
            for i in 0..half {
                let (c, s) = rope_entry(position, i, head_dim, theta);
                let (a, b) = (x[base + i], x[base + half + i]);
                out[base + i] = round(a * c - b * s);
                out[base + half + i] = round(b * c + a * s);
            }
        }
    }
    out
}

/// Causal grouped-query attention. `q` is `[token][heads][head_dim]`, `k` and `v` are
/// `[position][kv_heads][head_dim]` for positions `0..first_position + tokens`; token `t` attends
/// to positions `0..=first_position + t`. Scores and probabilities stay in float64 (the kernels
/// keep them in FP32; the bound covers the difference); the output is rounded to BF16 once.
pub fn attention(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    first_position: usize,
) -> Vec<f64> {
    let tokens = q.len() / (heads * head_dim);
    assert_eq!(q.len(), tokens * heads * head_dim);
    assert!(k.len() >= (first_position + tokens) * kv_heads * head_dim);
    assert_eq!(k.len(), v.len());
    let group = heads / kv_heads;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = Vec::with_capacity(q.len());
    for t in 0..tokens {
        let context = first_position + t + 1;
        for h in 0..heads {
            let kv = h / group;
            let qv = &q[(t * heads + h) * head_dim..][..head_dim];
            let key = |p: usize| &k[(p * kv_heads + kv) * head_dim..][..head_dim];
            let val = |p: usize| &v[(p * kv_heads + kv) * head_dim..][..head_dim];
            let scores: Vec<f64> = (0..context)
                .map(|p| qv.iter().zip(key(p)).map(|(a, b)| a * b).sum::<f64>() * scale)
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f64 = exps.iter().sum();
            for d in 0..head_dim {
                let sum: f64 = (0..context).map(|p| exps[p] * val(p)[d]).sum();
                out.push(round(sum / total));
            }
        }
    }
    out
}

/// `y = x . w^T` for `x` of `m x k` and `w` of `n x k`: each output rounded to BF16 once, and the
/// sum of the magnitudes of its products (what [`crate::compare::bounds::dot_output`] needs).
pub fn matmul_t(x: &[f64], w: &[f64], m: usize, k: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    assert_eq!(x.len(), m * k);
    assert_eq!(w.len(), n * k);
    let mut y = Vec::with_capacity(m * n);
    let mut sum_abs = Vec::with_capacity(m * n);
    for row in x.chunks(k) {
        for col in w.chunks(k) {
            let products = row.iter().zip(col).map(|(a, b)| a * b);
            y.push(round(products.clone().sum()));
            sum_abs.push(products.map(f64::abs).sum());
        }
    }
    (y, sum_abs)
}
