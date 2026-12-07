//! `bounds::attention_mma`, the bound of an attention whose weights are rounded to BF16 before
//! the tensor cores multiply them by the values: its formula, and that it holds a CPU model of
//! the kernel's arithmetic on random inputs, where the FP32-weights bound does not.

use torclm_reference::bf16;
use torclm_reference::compare::bounds;
use torclm_reference::ops;

#[test]
fn attention_mma_follows_its_formula() {
    let (u, ub, up) = (2f64.powi(-24), 2f64.powi(-8), 2f64.powi(-23));
    let (want, v, t) = (0.25, 2.0, 3.0);
    let (score_depth, sum_depth, rescales) = (129usize, 4160usize, 64usize);
    let d = bounds::dot_mma(score_depth, t);
    let eps = d + 2.0 * u * (t + d) + 4.0 * u + rescales as f64 * (2.0 * u * (t + d) + 4.0 * u);
    let g = sum_depth as f64 * up / (1.0 - sum_depth as f64 * up);
    let e = 2.0 * v * eps / (1.0 - eps)
        + ub * v
        + 2.0 * (1.0 + ub) * v * g / (1.0 - g)
        + u * (1.0 + ub) * v;
    let got = bounds::attention_mma(want, v, t, score_depth, sum_depth, rescales);
    assert!((got - (bf16::ulp(want + e) + e)).abs() < 1e-18, "{got}");
    // The sign of the result does not matter.
    assert_eq!(
        got,
        bounds::attention_mma(-want, v, t, score_depth, sum_depth, rescales)
    );
}

#[test]
fn bf16_weights_cost_about_one_bf16_step_of_the_largest_value() {
    // At a 4,096-key context with the checks' magnitudes, the new term (2^-8 of the largest
    // |v|) dominates; the FP32 parts stay near the FP32-weights bound's.
    let (want, v, t, context) = (0.1, 2.0, 3.0, 4096usize);
    let rescales = context / 64 - 1;
    let fp32 = bounds::attention_rescaled(want, v, t, 129, context, rescales);
    let mma = bounds::attention_mma(want, v, t, 129, context + rescales, rescales);
    let step = bounds::BF16_UNIT_ROUNDOFF * v;
    assert!(mma > fp32 + 0.9 * step, "{mma} {fp32}");
    assert!(mma < fp32 + 2.0 * step, "{mma} {fp32}");
}

/// One row of attention computed as the tensor-core kernel computes it, on the CPU in FP32
/// (rounding to nearest, which the truncating bound covers): key tiles of 64, scores as FP32 dot
/// products then scaled, an online softmax, each weight rounded to BF16 for the numerator and
/// kept in FP32 for the denominator. With `round_p` false, the weights are not rounded.
fn row_like_the_kernel(q: &[f64], k: &[f64], v: &[f64], scale: f32, round_p: bool) -> Vec<f64> {
    let dim = q.len();
    let keys = k.len() / dim;
    let (mut m, mut l) = (f32::NEG_INFINITY, 0.0f32);
    let mut o = vec![0.0f32; dim];
    for tile in (0..keys).step_by(64) {
        let end = (tile + 64).min(keys);
        let scores: Vec<f32> = (tile..end)
            .map(|j| {
                let mut s = 0.0f32;
                for d in 0..dim {
                    s = (q[d] as f32).mul_add(k[j * dim + d] as f32, s);
                }
                s * scale
            })
            .collect();
        let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let m_new = m.max(top);
        let alpha = if top > m { (m - m_new).exp() } else { 1.0 };
        let mut sum = 0.0f32;
        for x in &mut o {
            *x *= alpha;
        }
        for (i, &s) in scores.iter().enumerate() {
            let p = (s - m_new).exp();
            sum += p;
            let pv = if round_p {
                bf16::round(f64::from(p)) as f32
            } else {
                p
            };
            for d in 0..dim {
                o[d] = pv.mul_add(v[(tile + i) * dim + d] as f32, o[d]);
            }
        }
        l = l.mul_add(alpha, sum);
        m = m_new;
    }
    o.iter().map(|&x| bf16::round(f64::from(x / l))).collect()
}

/// splitmix64 values in [-scale, scale], rounded to BF16.
fn random(seed: u64, n: usize, scale: f64) -> Vec<f64> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let unit = (z >> 11) as f64 / (1u64 << 53) as f64;
            bf16::round((2.0 * unit - 1.0) * scale)
        })
        .collect()
}

#[test]
fn the_bound_holds_a_model_of_the_kernel_and_the_fp32_bound_does_not() {
    let dim = 128usize;
    let scale = (1.0 / (dim as f64).sqrt()) as f32;
    let mut worst_mma = 0.0f64;
    let mut over_fp32 = 0usize;
    for (seed, keys) in [(1u64, 1usize), (2, 65), (3, 300), (4, 1207), (5, 4096)] {
        // Queries sharpened (x4) so a few keys dominate, as in a real model.
        let q = random(seed, dim, 4.0);
        let k = random(seed + 100, keys * dim, 1.0);
        let v = random(seed + 200, keys * dim, 2.0);
        let want = ops::attention(&q, &k, &v, 1, 1, dim, keys - 1, f64::from(scale));
        let (t, vmax) = (want.max_abs_score_terms[0], want.max_abs_v[0]);
        let rescales = keys.div_ceil(64) - 1;
        let depth = keys.div_ceil(64) * 64 + rescales;
        let got = row_like_the_kernel(&q, &k, &v, scale, true);
        let exact_p = row_like_the_kernel(&q, &k, &v, scale, false);
        for d in 0..dim {
            let w = want.out[d];
            let bound = bounds::attention_mma(w, vmax, t, 129, depth, rescales);
            let diff = (got[d] - w).abs();
            assert!(diff <= bound, "keys {keys}, dim {d}: {} vs {w}", got[d]);
            worst_mma = worst_mma.max(diff / bound);
            let fp32 = bounds::attention_rescaled(w, vmax, t, 129, keys, rescales);
            assert!(
                (exact_p[d] - w).abs() <= fp32,
                "keys {keys}, dim {d}, FP32 weights"
            );
            over_fp32 += usize::from(diff > fp32);
        }
    }
    println!(
        "worst |got - want| / bound: {worst_mma:.3}; outputs past the FP32 bound: {over_fp32}"
    );
    // The rounding of the weights is visible: some outputs leave the FP32-weights bound.
    assert!(over_fp32 > 0, "no output left the FP32 bound");
    assert!(worst_mma > 0.0 && worst_mma <= 1.0);
}
