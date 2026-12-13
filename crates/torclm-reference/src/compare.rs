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

    /// One full FP32 ulp relative to the value, `2^-23`: the most a truncation (rounding toward
    /// zero) can lose.
    pub const TRUNCATION_UNIT: f64 = 1.0 / 8_388_608.0;

    /// `gamma'_h = h u' / (1 - h u')` with `u' = 2^-23`: [`gamma`] with one full FP32 ulp per
    /// rounded operation instead of half of one, so it holds whether an operation truncates or
    /// rounds to nearest.
    pub fn gamma_truncating(depth: usize) -> f64 {
        let hu = depth as f64 * TRUNCATION_UNIT;
        hu / (1.0 - hu)
    }

    /// The error of a dot product of `k` BF16 pairs accumulated in FP32 by tensor-core MMAs
    /// (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) into one accumulator:
    /// `gamma_truncating(k) · sum_abs`, `sum_abs` the sum of the magnitudes of the products.
    ///
    /// Why not [`dot`]: it assumes every FP32 addition rounds to nearest, and tensor cores are
    /// documented not to. On V100, T4 and A100 an MMA computes the products exactly, aligns every
    /// term (the accumulator included) to the largest exponent among them, drops the bits below
    /// what it keeps, adds, and truncates the normalised sum to FP32 (Fasi, Higham, Mikaitis,
    /// Pranesh, "Numerical behavior of NVIDIA tensor cores", PeerJ Computer Science, 2021). The
    /// GB10's behaviour is not on record, so the bound assumes only that model, with at least
    /// FP32's 24 bits kept at the alignment.
    ///
    /// Derivation, with `u' = 2^-23`. Take one block of the hardware that adds `b` exact products
    /// to the accumulator (`b = 16` for the whole instruction, fewer if it splits it; 4 on V100
    /// and 8 on A100 in the paper, so `b >= 2`). Let `M` be
    /// the largest magnitude among those `b + 1` terms, `2^e <= M < 2^(e+1)`, and `P` the sum of
    /// the magnitudes of every product so far, this block's included, so that `M <= P` to first
    /// order. The alignment keeps every term down to `2^(e-23) <= u' M`: each of the `b` terms
    /// that is not the largest loses less than `u' M`. The aligned sum `S` is a multiple of
    /// `2^(e-23)`, so without extra alignment bits it is an FP32 value unless `|S| >= 2^(e+1)`;
    /// then the normalisation loses less than `u' |S|`, but `2^(e-23) <= u' |S| / 2` halves the
    /// alignment losses. Extra alignment bits halve them at least as much and may add the
    /// normalisation loss. Either way a block loses at most `max(b, b / 2 + 1) u' P`, which is
    /// `b u' P` for `b >= 2`. Over the `k / b` blocks, `P <= sum_abs`, so
    /// the error is at most `k u' sum_abs` to first order, and the `1 / (1 - k u')` covers the
    /// second-order terms (the accumulated error carried in `P`), as Higham's `gamma` does. `b`
    /// cancels: the bound is the serial depth `k`, the loosest order, whatever tree the hardware
    /// uses inside an MMA and whether it truncates or rounds.
    ///
    /// Not covered: products or sums below the FP32 normal range (a tensor core may flush them);
    /// the checks use values far from it.
    pub fn dot_mma(k: usize, sum_abs: f64) -> f64 {
        gamma_truncating(k) * sum_abs
    }

    /// A tensor-core dot product rounded to BF16, the shape of [`dot_output`]: `d = dot_mma(k,
    /// sum_abs)`, then one BF16 step at the largest value the result can reach, `ulp(|want| +
    /// d)`, plus `d`.
    pub fn dot_mma_output(want: f64, k: usize, sum_abs: f64) -> f64 {
        let d = dot_mma(k, sum_abs);
        ulp(want.abs() + d) + d
    }

    /// The values of `k` one W8A8 block partial sums, and that share one pair of scales.
    pub const W8A8_BLOCK: usize = 128;

    /// The depth of a W8A8 output of `k` terms (0.4.0 K5b): `128 + 1 + k / 128`.
    pub fn w8a8_depth(k: usize) -> usize {
        W8A8_BLOCK + 1 + k / W8A8_BLOCK
    }

    /// A W8A8 output (FP8 activations times FP8 weights, `gemm_w8a8`) rounded to BF16:
    /// [`dot_mma_output`] at depth [`w8a8_depth`]`(k)`, `sum_abs` the sum of the magnitudes of
    /// the products of the dequantized operands (`a · a_scale` times `w · grid`, exactly), `want`
    /// the exact output.
    ///
    /// Derivation, with `u' = 2^-23` and `gamma'` = [`gamma_truncating`]. Each block `kb` of 128
    /// values has the exact partial `P` of its code products and `S` = the sum of their
    /// magnitudes; `s = a_scale · grid`, so the output is `sum s P` and `sum_abs = sum s S`.
    /// 1. The partial `p` is four FP8 MMAs chained through `C` from zero: 128 exact products added
    ///    by the tensor core, which truncates at least 24 bits below its alignment (the GB10 keeps
    ///    26 below the largest operand-exponent sum, which is at most the largest term's leading
    ///    bit): [`dot_mma`]'s argument at `k = 128` gives `|p - P| <= gamma'(128) S`.
    /// 2. `t = fl(p · a_scale)`, one rounding: `|t - P a_scale| <= a_scale ((1 + u') |p - P| +
    ///    u' |P|)`, so `|t grid - s P| <= s S ((1 + gamma'(128)) (1 + u') - 1)`.
    /// 3. `acc` is the `k / 128` terms `t grid` added by FMAs, one rounding each, the first
    ///    included: recursive summation, at most `gamma'(k / 128)` times the sum of the terms'
    ///    magnitudes, each at most `s S (1 + gamma'(128)) (1 + u')`.
    ///
    /// Together, with `(1 + gamma'(a)) (1 + gamma'(b)) <= 1 + gamma'(a + b)`:
    /// `|acc - sum s P| <= gamma'(128 + 1 + k / 128) sum_abs`, which is [`dot_mma`] at that depth;
    /// the BF16 rounding of the result adds the step of [`dot_mma_output`]. Not covered (as for
    /// [`dot_mma`]): a partial, `t` or `acc` below the FP32 normal range (a subnormal activation
    /// scale); the checks keep their scales far above it.
    pub fn dot_w8a8_output(want: f64, k: usize, sum_abs: f64) -> f64 {
        dot_mma_output(want, w8a8_depth(k), sum_abs)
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

    /// RoPE of RMSNorm outputs, the two in one kernel (`qk_norm_rope_store`): the rotation of an
    /// output pair is exact on its inputs ([`rope`]), but its inputs are norm outputs, each off
    /// the reference's by at most [`rms_norm`] of it. For an output `round(round(a c) + round(b
    /// s))` (`b` the pair's other member, negated for the first half) whose reference inputs `a`
    /// and `b` the kernel holds off by at most `ea` and `eb`: a product is off by at most
    /// `|c| ea` before its rounding, and its rounding and the reference's add at most a BF16 step
    /// at the larger magnitude, `|a c| + |c| ea` (each rounding at most half a step, steps grow
    /// with the magnitude): `dp = |c| ea + ulp(|a c| + |c| ea)`, and `dq` the same for `b` and
    /// `s`. The sum is then off by `d = dp + dq` before the last rounding, and the two last
    /// roundings add a step at the larger magnitude, at most `|want| + ulp(want) + d` (the
    /// reference's unrounded sum is within half a step of `want`).
    pub fn rope_of_norm(
        want: f64,
        (a, ea): (f64, f64),
        (b, eb): (f64, f64),
        c: f64,
        s: f64,
    ) -> f64 {
        let (c, s) = (c.abs(), s.abs());
        let dp = c * ea + ulp(a.abs() * c + c * ea);
        let dq = s * eb + ulp(b.abs() * s + s * eb);
        let d = dp + dq;
        d + ulp(want.abs() + ulp(want) + d)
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
        attention_rescaled(
            want,
            max_abs_v,
            max_abs_score_terms,
            score_depth,
            context,
            0,
        )
    }

    /// [`attention`] for an online softmax (the tiled prefill and the split-K decode kernels),
    /// whose weights are computed against a running or partial maximum and later multiplied by
    /// `expf(fl(m_old - m_new))`, up to `rescales` times each (the kernel states it).
    ///
    /// Such a factor multiplies the weights of one key tile (or split) and their weighted values
    /// alike, but not those of the other tiles, so its error does not cancel in the division: each
    /// rescale adds to a weight's relative error what the weight's own `exp` costs, the rounding
    /// of a difference of two scores, `2 u (t + d)`, and the `expf` error, `2 u EXPF_MAX_ULP`.
    /// The multiplications by the factor are roundings of the sums; each kernel's sums, these
    /// included, stay within the `(context + 2) u` of [`attention`] (the kernel's docs count
    /// them), so that term is unchanged. With `rescales` zero this is [`attention`].
    pub fn attention_rescaled(
        want: f64,
        max_abs_v: f64,
        max_abs_score_terms: f64,
        score_depth: usize,
        context: usize,
        rescales: usize,
    ) -> f64 {
        let score = dot(score_depth, max_abs_score_terms);
        let subtraction = 2.0 * UNIT_ROUNDOFF * (max_abs_score_terms + score);
        let expf = 2.0 * UNIT_ROUNDOFF * EXPF_MAX_ULP;
        ulp(want)
            + 2.0
                * max_abs_v
                * (score
                    + subtraction
                    + expf
                    + rescales as f64 * (subtraction + expf)
                    + (context as f64 + 2.0) * UNIT_ROUNDOFF)
    }

    /// The BF16 unit roundoff, `2^-8`: the most a round-to-nearest to BF16 moves a normal value,
    /// relative to it.
    pub const BF16_UNIT_ROUNDOFF: f64 = 1.0 / 256.0;

    /// An attention output computed on the tensor cores with the weights rounded to BF16 (the
    /// FlashAttention-2 structure of `attention_prefill_mma`): scores `q . k` accumulated by
    /// MMAs then scaled, an online softmax in FP32, each weight `p` rounded to BF16 before the
    /// MMAs of `p . v`, the sum of the weights kept in FP32 from the unrounded `p`.
    ///
    /// Derivation, to first order in each roundoff, with `u = 2^-24`, `u' = 2^-23`
    /// ([`gamma_truncating`]), `u_b = 2^-8` ([`BF16_UNIT_ROUNDOFF`]), `t =
    /// max_abs_score_terms`, `V = max_abs_v`:
    ///
    /// 1. **The FP32 weights.** A score is an MMA dot product of the head's BF16 pairs
    ///    (truncating accumulation, [`dot_mma`]), then one multiplication by the scale (round to
    ///    nearest, `u <= u'`): its error is `d = dot_mma(score_depth, t)`. The weight `p =
    ///    expf(fl(s - m))` and each rescale `expf(fl(m_old - m_new))` add what they add in
    ///    [`attention_rescaled`]. So each effective weight (the weight times every rescale
    ///    applied to it later) carries a relative error of at most `eps = d + 2 u (t + d) + 2 u
    ///    EXPF_MAX_ULP + rescales (2 u (t + d) + 2 u EXPF_MAX_ULP)` beyond the common factor that
    ///    cancels in the division, and, as there, exact sums of these weights move the output by
    ///    at most `eps / (1 - eps)` times the spread of the values, `2 V`.
    /// 2. **P rounded to BF16.** The numerator takes `p_j (1 + b_j)`, `|b_j| <= u_b`; the
    ///    denominator takes `p_j`. Their ratio moves by `sum w_j b_j v_j / sum w_j`, at most
    ///    `u_b V` (the denominator is not perturbed, so no spread doubles it).
    /// 3. **The sums.** The numerator is accumulated by MMAs (truncating) over the row's key
    ///    tiles, the accumulator multiplied by each rescale (round to nearest) in between. By
    ///    [`dot_mma`]'s argument each product or rescale costs at most `u'` of the magnitudes
    ///    accumulated so far (a rescale is at most 1, so it shrinks the earlier error with the
    ///    terms): `gamma_truncating(sum_depth)` of `sum |p_j (1 + b_j) v_j| <= (1 + u_b) V sum
    ///    p_j`, where `sum_depth` counts the keys of every key tile the accumulator takes
    ///    products from, plus its rescales. The denominator (FP32 additions and fused
    ///    multiply-adds of non-negative terms, round to nearest) is within the same relative
    ///    error when the kernel's chain of those is no longer (the kernel states it). With the
    ///    ratio at most `(1 + u_b) V`, both move the output by at most `2 (1 + u_b) V g / (1 -
    ///    g)`, `g = gamma_truncating(sum_depth)`.
    /// 4. **The division** `o / l`, rounded to nearest: `u (1 + u_b) V`.
    /// 5. **The output** rounded to BF16: one step at the largest value the result can reach,
    ///    `ulp(|want| + e)`, plus `e`, the sum of 1 to 4 (the shape of [`dot_output`]).
    ///
    /// Against [`attention_rescaled`], the new term is step 2, `u_b V`: about one BF16 step of
    /// the largest value, where the FP32 weights cost a few FP32 steps. A masked key, or one
    /// whose weight rounds to zero, adds an exact zero to the MMA's accumulator.
    ///
    /// Not covered: weights below the FP32 normal range (a key more than 87 below the row's
    /// largest score), whose whole contribution is below `2^-126` of `V` a key.
    pub fn attention_mma(
        want: f64,
        max_abs_v: f64,
        max_abs_score_terms: f64,
        score_depth: usize,
        sum_depth: usize,
        rescales: usize,
    ) -> f64 {
        let t = max_abs_score_terms;
        let score = dot_mma(score_depth, t);
        let subtraction = 2.0 * UNIT_ROUNDOFF * (t + score);
        let expf = 2.0 * UNIT_ROUNDOFF * EXPF_MAX_ULP;
        let eps = score + subtraction + expf + rescales as f64 * (subtraction + expf);
        let weights = 2.0 * max_abs_v * eps / (1.0 - eps);
        let p_rounding = BF16_UNIT_ROUNDOFF * max_abs_v;
        let g = gamma_truncating(sum_depth);
        let sums = 2.0 * (1.0 + BF16_UNIT_ROUNDOFF) * max_abs_v * g / (1.0 - g);
        let division = UNIT_ROUNDOFF * (1.0 + BF16_UNIT_ROUNDOFF) * max_abs_v;
        let e = weights + p_rounding + sums + division;
        ulp(want.abs() + e) + e
    }
}
