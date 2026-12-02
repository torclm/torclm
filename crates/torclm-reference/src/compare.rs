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

/// The bounds a kernel is held to. Each states the rounding it allows and nothing more.
pub mod bounds {
    use crate::bf16::ulp;

    /// `n` BF16 steps at the size of `want`.
    pub fn ulps(n: u32, want: f64) -> f64 {
        f64::from(n) * ulp(want)
    }

    /// A length-`k` dot product accumulated in FP32 in any order: `k * 2^-24 * sum_abs`, where
    /// `sum_abs` is the sum of the magnitudes of the products.
    pub fn dot(k: usize, sum_abs: f64) -> f64 {
        k as f64 * 2f64.powi(-24) * sum_abs
    }

    /// A dot product rounded to BF16: one step at the result plus the accumulation error.
    pub fn dot_output(want: f64, k: usize, sum_abs: f64) -> f64 {
        ulp(want) + dot(k, sum_abs)
    }

    /// An attention output over `context` keys: one step at the result plus the weighted error of
    /// the scores (a `head_dim`-long dot product each, through the softmax, which can double it)
    /// and of the probability sum, times the largest `|v|`.
    pub fn attention(want: f64, max_abs_v: f64, max_abs_score_terms: f64, context: usize) -> f64 {
        ulp(want)
            + 2.0
                * max_abs_v
                * (dot(128, max_abs_score_terms) + (context as f64 + 2.0) * 2f64.powi(-24))
    }
}
