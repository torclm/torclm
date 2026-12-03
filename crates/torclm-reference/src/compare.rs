//! The one comparator: every kernel check goes through [`compare`], with a bound from [`bounds`].

/// The first element outside its bound.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mismatch {
    /// Its index (for a length mismatch, the shorter length).
    pub index: usize,
    /// What was computed.
    pub got: f64,
    /// What the reference says.
    pub want: f64,
    /// The bound that was exceeded.
    pub bound: f64,
}

/// How close a passing comparison came.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stats {
    /// Largest `|got - want|`.
    pub max_abs: f64,
    /// Largest `|got - want| / bound` (1.0 is the edge; a zero bound counts as infinite when the
    /// difference is not zero).
    pub max_ratio: f64,
}

/// Checks `|got[i] - want[i]| <= bound(i)` for every `i` and returns the first violation. A
/// non-finite `got` beside a finite `want` always violates. Unequal lengths violate at the
/// shorter length.
pub fn compare(got: &[f64], want: &[f64], bound: &dyn Fn(usize) -> f64) -> Result<Stats, Mismatch> {
    if got.len() != want.len() {
        let index = got.len().min(want.len());
        return Err(Mismatch {
            index,
            got: got.get(index).copied().unwrap_or(f64::NAN),
            want: want.get(index).copied().unwrap_or(f64::NAN),
            bound: 0.0,
        });
    }
    let mut stats = Stats {
        max_abs: 0.0,
        max_ratio: 0.0,
    };
    for (index, (&g, &w)) in got.iter().zip(want).enumerate() {
        let b = bound(index);
        let fail = Mismatch {
            index,
            got: g,
            want: w,
            bound: b,
        };
        if g.is_finite() != w.is_finite() || (g.is_nan() != w.is_nan()) {
            return Err(fail);
        }
        if !g.is_finite() {
            // Both non-finite: equal only if identical (same infinity, or both NaN).
            if g == w || (g.is_nan() && w.is_nan()) {
                continue;
            }
            return Err(fail);
        }
        let diff = (g - w).abs();
        if diff > b || b.is_nan() {
            return Err(fail);
        }
        stats.max_abs = stats.max_abs.max(diff);
        let ratio = if diff == 0.0 {
            0.0
        } else if b == 0.0 {
            f64::INFINITY
        } else {
            diff / b
        };
        stats.max_ratio = stats.max_ratio.max(ratio);
    }
    Ok(stats)
}

/// The bounds a kernel is held to. Each states the rounding it allows and nothing more, and its
/// doc gives the one-line derivation. None is loosened to make a test pass.
pub mod bounds {
    use crate::bf16::ulp;

    /// The FP32 unit roundoff, `2^-24`.
    pub const UNIT_ROUNDOFF: f64 = 1.0 / 16_777_216.0;

    /// Higham's `gamma_h = h u / (1 - h u)`, `u = 2^-24`: the relative error of `h` rounded
    /// operations in a row.
    pub fn gamma(depth: usize) -> f64 {
        let hu = depth as f64 * UNIT_ROUNDOFF;
        hu / (1.0 - hu)
    }

    /// The error of an FP32 dot product, for any summation order: `gamma_depth * sum_abs`, where
    /// `sum_abs` is the sum of the magnitudes of the products and `depth` is the longest chain of
    /// rounded operations from a product to the result (the multiply, plus the additions along
    /// the kernel's own tree: terms per thread plus the levels of the reduction). Each kernel
    /// states its depth; a serial sum of `k` terms has depth `k`, which is far looser than a
    /// tree and must not be used for a tree (it would hide a dropped term at large `k`).
    pub fn dot(depth: usize, sum_abs: f64) -> f64 {
        gamma(depth) * sum_abs
    }

    /// A dot product rounded to BF16: `d = dot(depth, sum_abs)`, then one step at the largest
    /// value the result can reach, `ulp(|want| + d)` (which closes the case where the error
    /// carries the result into the next binade), plus `d`.
    pub fn dot_output(want: f64, depth: usize, sum_abs: f64) -> f64 {
        let d = dot(depth, sum_abs);
        ulp(want.abs() + d) + d
    }

    /// An operation that must not change a value (a gather, a copy): exactly zero.
    pub fn exact() -> f64 {
        0.0
    }

    /// A residual add: the kernel adds in FP32 and rounds to BF16, the reference rounds the exact
    /// sum once. The FP32 rounding can only flip the BF16 rounding of a near-tie: one step.
    pub fn add(want: f64) -> f64 {
        ulp(want)
    }

    /// SwiGLU, `round(round(silu(g)) * u)`: an FP32 SiLU (`expf`, a divide) can sit on the other
    /// side of a BF16 rounding boundary than the float64 one, so the intermediate is off by one
    /// BF16 step (a relative `2^-7`, at most two steps of the product), and the final rounding
    /// can flip once more: 3 steps, counted at the largest value the result can reach,
    /// `ulp(|want| + 3 ulp(want))`, so a result just under a power of two is not held to the
    /// smaller steps of its own binade. Assumes an `expf` within a few FP32 ulps.
    pub fn swiglu(want: f64) -> f64 {
        three_steps(want)
    }

    /// RMSNorm, `round(round(x * inv) * w)`: the FP32 sum of squares and `rsqrt` move `inv` by a
    /// few FP32 ulps, enough to flip the intermediate BF16 rounding (up to two steps of the
    /// product) and then the final one: 3 steps, counted as for [`swiglu`].
    pub fn rms_norm(want: f64) -> f64 {
        three_steps(want)
    }

    /// Three BF16 steps at `ulp(|want| + 3 ulp(want))`.
    fn three_steps(want: f64) -> f64 {
        3.0 * ulp(want.abs() + 3.0 * ulp(want))
    }

    /// RoPE, `round(round(a c) + round(rot s))` (two products rounded to BF16, then their sum, as
    /// the model does): a product of two BF16 values is exact in FP32 (8 + 8 significant bits)
    /// and so is the sum of two BF16 values whose exponents differ by at most 16 (past that the
    /// smaller one cannot move the BF16 result, whatever the FP32 sum rounds to), so the kernel
    /// reproduces the reference bit for bit: zero.
    pub fn rope() -> f64 {
        0.0
    }

    /// The most ulps the kernel's FP32 `expf` is assumed to be off the correctly rounded value
    /// (the CUDA math library documents 2 ulp for `expf`; the claim is the library's, not
    /// measured here).
    pub const EXPF_MAX_ULP: f64 = 2.0;

    /// An attention output over `context` keys: one BF16 step at the result plus the error of the
    /// FP32 weights and sums, times the largest `|v|`.
    ///
    /// A weight is `w_p = expf(fl(s_p - max))` over the computed scores. Its relative error,
    /// beyond the common factor the maximum contributes (which cancels in the division by the
    /// sum), is at most `eps = d + 2 u (t + d) + 2 u EXPF_MAX_ULP`, where `u = 2^-24`:
    /// - `d = dot(score_depth, t)`, the error of the score `s_p`, `t = max_abs_score_terms` (the
    ///   magnitudes of the scaled score products, scale included, as [`crate::ops::Attention`]
    ///   reports it); the score depth is the kernel's longest chain of rounded operations (the
    ///   multiply, the tree of the reduction, the scale), not a serial worst case. The weight
    ///   follows `exp`, whose relative sensitivity to its argument is the argument's absolute
    ///   error.
    /// - `2 u (t + d)`: the subtraction `s_p - max` is rounded once, to relative `u` of a value
    ///   of at most `|s_p| + |max| <= 2 (t + d)`.
    /// - `2 u EXPF_MAX_ULP`: an `n`-ulp `expf` is off by at most `n 2^-23 = 2 n u` relative.
    ///
    /// The output is `sum w_p v_p / sum w_p`, which moves by at most `eps` times the spread of
    /// the values, `|v_p - out| <= 2 max|v|`, so `2 max_abs_v eps`. The probabilities and the
    /// weighted values are also summed serially over the context, whence `(context + 2)`
    /// roundings, `(context + 2) u`, in the same bracket.
    pub fn attention(
        want: f64,
        max_abs_v: f64,
        max_abs_score_terms: f64,
        score_depth: usize,
        context: usize,
    ) -> f64 {
        let score = dot(score_depth, max_abs_score_terms);
        let subtraction = 2.0 * UNIT_ROUNDOFF * (max_abs_score_terms + score);
        let expf = 2.0 * UNIT_ROUNDOFF * EXPF_MAX_ULP;
        ulp(want)
            + 2.0
                * max_abs_v
                * (score + subtraction + expf + (context as f64 + 2.0) * UNIT_ROUNDOFF)
    }
}
