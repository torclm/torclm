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

/// The RoPE cos/sin table for tokens at `positions`: `head_dim` BF16-exact values per position,
/// `cos` for the `head_dim / 2` frequencies and then `sin` for the same. The one definition of
/// the table: the references use it as is, and the engine's `torclm_model::rope::rope_table`
/// calls it and only converts the (BF16-exact) values to `Bf16`.
///
/// Computed as the Hugging Face model code does it, step by step in FP32:
/// `inv_freq[i] = 1 / theta^(2i / head_dim)` (the exponent and the power in FP32),
/// `angle = position * inv_freq[i]` (one elementwise FP32 product, `position_ids.float() *
/// inv_freq.float()`: no matrix product and no autocast block in this version), `cos` and `sin`
/// of the FP32 angle in FP32, multiplied by `attention_scaling`, which is 1.0 for the default
/// rope type (the served checkpoint has no rope scaling), and only then a rounding to BF16. A float64
/// table differs from this by one BF16 step on a few percent of the entries at large positions
/// (see the test), so the order matters.
///
/// Source: the Hugging Face `transformers` model code for the served model, at a pinned commit,
/// with the lines of `inv_freq` and of the angle, `cos`, `sin` and `.to(x.dtype)`: see "The RoPE
/// table" in `docs/kernels.md` (the rules keep model names out of `.rs` files). It was not run
/// against `torch` here (not installed); the oracle comparison of milestone M2 checks it end to end. The FP32
/// `powf`, `cos` and `sin` here are the platform's, which may differ from torch's by an FP32
/// ulp, rarely enough to change a BF16 value.
pub fn rope_table(head_dim: usize, theta: f64, positions: &[usize]) -> Vec<f64> {
    rope_table_with(head_dim, theta, None, positions)
}

/// YaRN, the RoPE scaling that serves a context `factor` times longer than the one a model was
/// pretrained at (`original_positions`), with the defaults of the reference implementation:
/// `beta_fast` 32, `beta_slow` 1, a truncated correction range, and the attention factor
/// `0.1 ln(factor) + 1`. See [`rope_table_with`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Yarn {
    /// How many times longer the served context is; greater than 1.
    pub factor: f64,
    /// The positions the model was pretrained at (`original_max_position_embeddings`).
    pub original_positions: usize,
}

/// YaRN's `beta_fast`: frequencies that turn more than this many times over the original
/// context keep their value.
pub const YARN_BETA_FAST: f64 = 32.0;
/// YaRN's `beta_slow`: frequencies that turn fewer than this many times over the original
/// context are divided by the factor.
pub const YARN_BETA_SLOW: f64 = 1.0;

impl Yarn {
    /// The attention factor that multiplies every `cos` and `sin`, `0.1 ln(factor) + 1` in
    /// float64 (1.1386 at factor 4): scores grow by its square.
    pub fn attention_factor(&self) -> f64 {
        if self.factor <= 1.0 {
            return 1.0;
        }
        0.1 * self.factor.ln() + 1.0
    }

    /// The correction range `(low, high)` over the `head_dim / 2` frequency pairs, in float64 then
    /// truncated (`floor`, `ceil`) and clamped to `0..=head_dim - 1`: pairs below `low` keep their
    /// frequency, pairs from `high` on are divided by the factor, the ones between are blended.
    /// For a head of 128, `theta` 1,000,000 and 32,768 original positions: `(23, 40)`.
    pub fn correction_range(&self, head_dim: usize, theta: f64) -> (f64, f64) {
        let dim = head_dim as f64;
        let original = self.original_positions as f64;
        let correction_dim = |rotations: f64| {
            (dim * (original / (rotations * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * theta.ln())
        };
        let low = correction_dim(YARN_BETA_FAST).floor();
        let high = correction_dim(YARN_BETA_SLOW).ceil();
        (low.max(0.0), high.min(dim - 1.0))
    }

    /// The `head_dim / 2` YaRN frequencies, in FP32 in the reference implementation's order:
    /// `pos_freqs = theta^(2i / head_dim)`, `extrapolation = 1 / pos_freqs`, `interpolation =
    /// 1 / (factor * pos_freqs)`, the ramp `clamp((i - low) / (high - low), 0, 1)`, `e = 1 -
    /// ramp`, and `interpolation * (1 - e) + extrapolation * e`, each operation rounded to FP32
    /// (no fused multiply-add). Every float64 scalar of the source (`factor`, `low`, `high - low`)
    /// enters the FP32 arithmetic rounded to FP32, as a scalar operand of an FP32 tensor does.
    pub fn inv_freq(&self, head_dim: usize, theta: f64) -> Vec<f32> {
        let pos_freqs = rope_pos_freqs(head_dim, theta);
        (0..head_dim / 2)
            .map(|i| self.inv_freq_of(i, head_dim, theta, pos_freqs[i]))
            .collect()
    }

    /// The YaRN frequency of pair `i` from its `pos_freq` (`theta^(2i / head_dim)`), as
    /// [`Yarn::inv_freq`] computes it: the blend depends on that one value and on constants.
    pub fn inv_freq_of(&self, i: usize, head_dim: usize, theta: f64, pos_freq: f32) -> f32 {
        let (low, high) = self.correction_range(head_dim, theta);
        // The source's guard against a zero-width ramp.
        let high = if low == high { high + 0.001 } else { high };
        let (low32, width32, factor32) = (low as f32, (high - low) as f32, self.factor as f32);
        let extrapolation = 1.0 / pos_freq;
        let interpolation = 1.0 / (factor32 * pos_freq);
        let ramp = ((i as f32 - low32) / width32).clamp(0.0, 1.0);
        let e = 1.0 - ramp;
        interpolation * (1.0 - e) + extrapolation * e
    }
}

/// The `head_dim / 2` values `theta^(2i / head_dim)` of every RoPE table: the exponent in FP32,
/// then the platform's FP32 `powf`, which is correctly rounded here (the owner's decision of 6
/// December 2026: the engine keeps correctly rounded frequencies; transformers' FP32 `pow`, as observed
/// can be one FP32 step away, which the table check accepts and lists).
pub fn rope_pos_freqs(head_dim: usize, theta: f64) -> Vec<f32> {
    (0..head_dim / 2)
        .map(|i| (theta as f32).powf((2 * i) as f32 / head_dim as f32))
        .collect()
}

/// The frequency of pair `i` used for the angles, from its `pos_freq`: `1 / pos_freq`, or with
/// YaRN [`Yarn::inv_freq_of`].
pub fn rope_inv_freq_of(
    i: usize,
    head_dim: usize,
    theta: f64,
    yarn: Option<&Yarn>,
    pos_freq: f32,
) -> f32 {
    match yarn {
        None => 1.0 / pos_freq,
        Some(y) => y.inv_freq_of(i, head_dim, theta, pos_freq),
    }
}

/// [`rope_table`] with an optional YaRN scaling, before the rounding to BF16: the FP32 values
/// `cos(angle) * m` and `sin(angle) * m` (`m` the attention factor rounded to FP32, 1 without
/// YaRN, when the product is skipped). The table's values are these rounded to BF16; a check that
/// compares the table with another implementation's reads them to tell an exact BF16 halfway tie
/// (an FP32 value exactly between two BF16 values, where the last bit of `cos` decides) from a
/// real difference.
pub fn rope_values(
    head_dim: usize,
    theta: f64,
    yarn: Option<&Yarn>,
    positions: &[usize],
) -> Vec<f32> {
    rope_values_from(
        head_dim,
        theta,
        yarn,
        &rope_pos_freqs(head_dim, theta),
        positions,
    )
}

/// [`rope_values`] from given `pos_freqs` (`theta^(2i / head_dim)` for each pair) instead of
/// [`rope_pos_freqs`]: for a check that runs the engine on a reference implementation's own
/// frequencies. Everything after the `pow` is the same arithmetic.
pub fn rope_values_from(
    head_dim: usize,
    theta: f64,
    yarn: Option<&Yarn>,
    pos_freqs: &[f32],
    positions: &[usize],
) -> Vec<f32> {
    assert!(head_dim >= 2 && head_dim.is_multiple_of(2));
    assert_eq!(pos_freqs.len(), head_dim / 2, "one pos_freq per pair");
    let inv_freq: Vec<f32> = pos_freqs
        .iter()
        .enumerate()
        .map(|(i, &pf)| rope_inv_freq_of(i, head_dim, theta, yarn, pf))
        .collect();
    let scale = yarn.map(|y| y.attention_factor() as f32);
    let scaled = |v: f32| scale.map_or(v, |m| v * m);
    let mut values = Vec::with_capacity(positions.len() * head_dim);
    for &position in positions {
        let angles: Vec<f32> = inv_freq.iter().map(|f| position as f32 * f).collect();
        values.extend(angles.iter().map(|a| scaled(a.cos())));
        values.extend(angles.iter().map(|a| scaled(a.sin())));
    }
    values
}

/// [`rope_table`] with an optional YaRN scaling: [`rope_values`] rounded to BF16. Without YaRN it
/// is [`rope_table`], value for value.
///
/// YaRN follows the reference implementation's `_compute_yarn_parameters` (the frequencies,
/// [`Yarn::inv_freq`]) and its rotary module (`cos` and `sin` of the FP32 angle times the
/// attention factor in FP32, then BF16): see "The RoPE table" in `docs/kernels.md` for the pinned
/// source.
pub fn rope_table_with(
    head_dim: usize,
    theta: f64,
    yarn: Option<&Yarn>,
    positions: &[usize],
) -> Vec<f64> {
    rope_values(head_dim, theta, yarn, positions)
        .into_iter()
        .map(|v| round(f64::from(v)))
        .collect()
}

/// [`rope_table_with`] from given `pos_freqs` ([`rope_values_from`]).
pub fn rope_table_from(
    head_dim: usize,
    theta: f64,
    yarn: Option<&Yarn>,
    pos_freqs: &[f32],
    positions: &[usize],
) -> Vec<f64> {
    rope_values_from(head_dim, theta, yarn, pos_freqs, positions)
        .into_iter()
        .map(|v| round(f64::from(v)))
        .collect()
}

/// Rotary embedding (rotate-half pairing: element `i` with `i + head_dim / 2`) of `x`, laid out
/// `[token][head][head_dim]`, with the table of [`rope_table`] for the same tokens.
///
/// It rounds the way the Hugging Face model does, which applies `(x * cos) + (rotate_half(x) *
/// sin)` on BF16 tensors: each of the two products is rounded to BF16, then their sum is rounded
/// to BF16 (three roundings). Per pair `(a, b) = (x[i], x[i + half])` that is
/// `round(round(a c) - round(b s))` and `round(round(b c) + round(a s))`; the minus sign is
/// `rotate_half`'s negation of the second half, exact in any rounding mode.
pub fn rope(x: &[f64], heads: usize, head_dim: usize, table: &[f64]) -> Vec<f64> {
    let half = head_dim / 2;
    let tokens = table.len() / head_dim;
    assert_eq!(table.len(), tokens * head_dim);
    assert_eq!(x.len(), tokens * heads * head_dim);
    let mut out = x.to_vec();
    for t in 0..tokens {
        let (cos, sin) = table[t * head_dim..][..head_dim].split_at(half);
        for h in 0..heads {
            let base = (t * heads + h) * head_dim;
            for i in 0..half {
                let (a, b) = (x[base + i], x[base + half + i]);
                out[base + i] = round(round(a * cos[i]) + round(-b * sin[i]));
                out[base + half + i] = round(round(b * cos[i]) + round(a * sin[i]));
            }
        }
    }
    out
}

/// The result of [`attention`]: the output, and for each `(token, head)` pair (index
/// `token * heads + head`) the two numbers [`crate::compare::bounds::attention`] needs.
#[derive(Debug, Clone, PartialEq)]
pub struct Attention {
    /// `[token][head][head_dim]`, rounded to BF16.
    pub out: Vec<f64>,
    /// Largest `|v|` over the positions attended and the `head_dim` elements.
    pub max_abs_v: Vec<f64>,
    /// Largest, over the positions attended, sum of `|q_d k_d|` over `d` times the softmax scale
    /// (the scale is included: it is the magnitude of the terms of the score the softmax sees).
    pub max_abs_score_terms: Vec<f64>,
}

/// Causal grouped-query attention. `q` is `[token][heads][head_dim]`, `k` and `v` are
/// `[position][kv_heads][head_dim]` for positions `0..first_position + tokens`; token `t` attends
/// to positions `0..=first_position + t`, and head `h` uses key/value head `h / (heads /
/// kv_heads)`. `scale` multiplies each score (`1 / sqrt(head_dim)` for the served model); the
/// kernels take it as an `f32` and a check passes `f64::from` of that same value, so both sides
/// use one number. Scores and probabilities stay in float64 (the kernels keep them in FP32 and
/// compute `exp` with an FP32 `expf` within a few ulps; the bound covers the difference); the
/// output is rounded to BF16 once.
///
/// # Panics
/// If `heads` is not a multiple of `kv_heads`, or the slices do not have the stated sizes.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    first_position: usize,
    scale: f64,
) -> Attention {
    assert!(
        kv_heads > 0 && heads.is_multiple_of(kv_heads),
        "{heads} heads do not divide into {kv_heads} key/value heads"
    );
    let tokens = q.len() / (heads * head_dim);
    assert_eq!(q.len(), tokens * heads * head_dim);
    assert!(k.len() >= (first_position + tokens) * kv_heads * head_dim);
    assert_eq!(k.len(), v.len());
    let group = heads / kv_heads;
    let mut result = Attention {
        out: Vec::with_capacity(q.len()),
        max_abs_v: Vec::new(),
        max_abs_score_terms: Vec::new(),
    };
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
            let terms = (0..context).map(|p| {
                qv.iter()
                    .zip(key(p))
                    .map(|(a, b)| (a * b).abs())
                    .sum::<f64>()
                    * scale
            });
            result.max_abs_score_terms.push(terms.fold(0.0, f64::max));
            result.max_abs_v.push(
                (0..context)
                    .flat_map(|p| val(p).iter().map(|x| x.abs()))
                    .fold(0.0, f64::max),
            );
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f64 = exps.iter().sum();
            for d in 0..head_dim {
                let sum: f64 = (0..context).map(|p| exps[p] * val(p)[d]).sum();
                result.out.push(round(sum / total));
            }
        }
    }
    result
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
