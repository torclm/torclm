//! The tiny model check's logits bound, derived from the roundings (owner's decision of 11
//! December 2026, `the tiny check's logits bound is derived`), the way the layer check's bound is.
//!
//! The GPU and the float64 reference ([`logits_f64`](crate::reference::logits_f64)) read the same
//! weights and round to BF16 at the same places. They part only where an FP32 sum and a float64
//! sum land on two sides of a BF16 rounding boundary: that rounding then differs by one BF16 step
//! of its own value. The earlier bound, `2^-5 · rms(row) + step(logit)`, counted only the last
//! rounding; across two layers and the head the others add up (the BF16 tiny check ran at 0.993
//! of it, an FP8 twin with the same arithmetic at 1.07). The derivation, per logit `y_j` of a row
//! whose last residual stream is `x` (`hidden` values):
//!
//! 1. **The residual stream.** Each layer `l` makes `h = round(x + o)` and `out = round(h + a)`
//!    (`o` the `o_proj` output, `a` the down projection's). Each of `o`, `h`, `a`, `out` is one
//!    rounding that may differ by one step of its value, and the stream carries each step on
//!    unchanged, as the layer bound counts them. So value `i` of the last stream is off by at
//!    most `E_i = Σ_l [step(o_i) + step(h_i) + step(a_i) + step(out_i)]`, from the reference's
//!    own values. (What a step does inside a later layer's attention and feed-forward is the
//!    `2^-5 · rms` share's, as in the layer bound.)
//! 2. **The final norm.** `n_i = round(round(x_i · r) · g_i)` with `r = 1 / rms(x)`. A change of
//!    `E` in `x` moves `x_i · r` by at most `r · (E_i + |x_i| · rms(E) · r)` (the second term: `r`
//!    itself moves by at most `rms(E) · r²`, to first order). The two roundings add one step of
//!    `u_i = round(x_i · r)`, times `|g_i|`, and one step of `n_i`. So
//!    `N_i = |g_i| · (r · (E_i + |x_i| · rms(E) · r) + step(u_i)) + step(n_i)`.
//! 3. **The head.** `y_j = round(Σ_i n_i · W_ji)`, summed in FP32 on the GPU: the inputs move it
//!    by at most `Σ_i |W_ji| · N_i`; the FP32 sum by at most `hidden · 2^-24 · Σ_i |n_i · W_ji|`
//!    (each addition one FP32 rounding of a partial sum no larger than that); the last rounding
//!    one step of `y_j`.
//!
//! The bound of `y_j` is `2^-5 · rms(row) + step(y_j) + Σ_i |W_ji| · N_i + hidden · 2^-24 ·
//! Σ_i |n_i · W_ji|`: the earlier two terms, kept, and the steps they did not count. Everything
//! is computed from the reference's own values, so a planted reference gets the bound of its own
//! values. Same model, same seed, same weights as before.

use torclm_reference::bf16::{round, ulp};
use torclm_reference::ops;

use crate::Qwen3Config;
use crate::reference::{ModelWeightsF64, layer_f64_parts};

/// The reference logits of `logit_rows`, as [`logits_f64`](crate::reference::logits_f64) gives
/// them, and for each logit the derived terms of its bound beyond `2^-5 · rms(row) + step(y)`
/// (module documentation): `Σ_i |W_ji| · N_i + hidden · 2^-24 · Σ_i |n_i · W_ji|`.
pub fn logits_with_bound_terms(
    c: &Qwen3Config,
    w: &ModelWeightsF64,
    tokens: &[u32],
    positions: &[u32],
    table: &[f64],
    logit_rows: &[usize],
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let hidden = c.hidden_size;
    let mut x = ops::embed(&w.embed, hidden, tokens);
    // E: the residual stream's possible steps, accumulated over the layers.
    let mut steps = vec![0.0; x.len()];
    for layer in &w.layers {
        let parts = layer_f64_parts(c, layer, &x, positions, table);
        for (i, e) in steps.iter_mut().enumerate() {
            *e +=
                ulp(parts.attn[i]) + ulp(parts.residual[i]) + ulp(parts.mlp[i]) + ulp(parts.out[i]);
        }
        x = parts.out;
    }
    let eps = f64::from(c.rms_norm_eps as f32);
    let (mut logits, mut terms) = (Vec::new(), Vec::new());
    for &row in logit_rows {
        let x = &x[row * hidden..][..hidden];
        let e = &steps[row * hidden..][..hidden];
        let mean = |v: &[f64]| v.iter().map(|a| a * a).sum::<f64>() / hidden as f64;
        let r = 1.0 / (mean(x) + eps).sqrt();
        let rms_e = mean(e).sqrt();
        // The final norm as the reference rounds it, and N_i.
        let (mut n, mut moved) = (Vec::with_capacity(hidden), Vec::with_capacity(hidden));
        for i in 0..hidden {
            let g = w.final_norm[i];
            let u = round(x[i] * r);
            let ni = round(u * g);
            n.push(ni);
            moved.push(g.abs() * (r * (e[i] + x[i].abs() * rms_e * r) + ulp(u)) + ulp(ni));
        }
        let (y, sum_abs) = ops::matmul_t(&n, &w.lm_head, 1, hidden, c.vocab_size);
        let fp32 = hidden as f64 * 2f64.powi(-24);
        let extra = w
            .lm_head
            .chunks(hidden)
            .zip(&sum_abs)
            .map(|(head, s)| {
                head.iter()
                    .zip(&moved)
                    .map(|(wj, m)| wj.abs() * m)
                    .sum::<f64>()
                    + fp32 * s
            })
            .collect();
        logits.push(y);
        terms.push(extra);
    }
    (logits, terms)
}
