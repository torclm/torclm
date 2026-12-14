//! The float64 side of the W8A8 tiny check: the projections by the W8A8 rule, the inputs that
//! the GPU and the reference may round apart, and the bound of each value (the module
//! documentation of [`checks_a8`](super) derives them).

use torclm_model::fp8::scale_grid;
use torclm_model::{Checkpoint, Dtype, WeightFormat};
use torclm_reference::bf16::{round, ulp};
use torclm_reference::compare::bounds;
use torclm_reference::fp8::e4m3_to_f32;
use torclm_reference::fp8_rows::e4m3_rne_satfinite;

use crate::weights::scale_name;

/// Values that share one activation scale.
pub(super) const BLOCK: usize = 128;

/// How far the GPU's FP32 `1 / rms` and SiLU may be from float64's, relative: far above what
/// either can reach (the derivation in the module documentation gives below `2^-20`).
pub(super) const ETA: f64 = 1.0 / 65_536.0;

/// A projection's weight as the W8A8 product reads it: `w[j][i] = e4m3(code) · grid`, exact in
/// float64 (a 4-bit significand times an FP32 scale), `[n][k]` row-major.
pub(super) struct Matrix {
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) w: Vec<f64>,
}

impl Matrix {
    /// The members' rows stacked, as the fused weight lays them out.
    pub(super) fn stacked(members: Vec<Matrix>) -> Matrix {
        let k = members[0].k;
        Matrix {
            n: members.iter().map(|m| m.n).sum(),
            k,
            w: members.into_iter().flat_map(|m| m.w).collect(),
        }
    }
}

/// The FP8 projection `name` of `ckpt` (scale tensor of `format`) as the W8A8 product reads it.
pub(super) fn read_matrix(
    ckpt: &Checkpoint,
    name: &str,
    format: WeightFormat,
) -> Result<Matrix, String> {
    let info = ckpt
        .tensors
        .get(name)
        .filter(|t| t.dtype == Dtype::F8E4M3)
        .ok_or_else(|| format!("{name}: not an FP8 tensor"))?;
    let [n, k] = info.shape[..] else {
        return Err(format!("{name}: shape {:?}", info.shape));
    };
    let (n, k) = (n as usize, k as usize);
    let scale = scale_name(name, format).ok_or_else(|| format!("{name}: no scale tensor"))?;
    let scale = ckpt
        .tensors
        .get(&scale)
        .ok_or_else(|| format!("{name}: no {scale}"))?;
    let grid = scale_grid(scale, &scale.read_bytes().map_err(text)?, format, n, k).map_err(text)?;
    let codes = info.read_bytes().map_err(text)?;
    let blocks = k / BLOCK;
    let w = codes
        .iter()
        .enumerate()
        .map(|(at, &c)| {
            let (j, i) = (at / k, at % k);
            let value = e4m3_to_f32(c).ok_or_else(|| format!("{name}: a NaN code at {at}"))?;
            Ok(f64::from(value) * f64::from(grid[(j / BLOCK) * blocks + i / BLOCK]))
        })
        .collect::<Result<_, String>>()?;
    Ok(Matrix { n, k, w })
}

/// Any error as text.
fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// The scale of a block whose largest magnitude is `amax`: `amax / 448` in FP32, 1 at zero.
fn scale_of(amax: f32) -> f32 {
    if amax == 0.0 { 1.0 } else { amax / 448.0 }
}

/// `x` (an FP32 value) quantized with scale `s`, dequantized: `e4m3(x / s) · s`, exact.
fn quantized(x: f64, s: f32) -> f64 {
    let code = e4m3_rne_satfinite(x as f32 / s);
    f64::from(e4m3_to_f32(code).unwrap_or(f32::NAN)) * f64::from(s)
}

/// Activations of a projection: `rows x k` values, dequantized from their codes and scales.
pub(super) struct Acts {
    pub(super) rows: usize,
    pub(super) k: usize,
    pub(super) a: Vec<f64>,
    /// The largest change of each value between the reference's quantization and any the GPU can
    /// make ([`quantize_candidates`]); zero when the GPU's input is the reference's.
    pub(super) delta: Vec<f64>,
}

impl Acts {
    /// GPU activations as the GPU quantized them: `codes` and `scales` (`[rows][k / 128]`).
    pub(super) fn from_codes(codes: &[u8], scales: &[f32], rows: usize, k: usize) -> Acts {
        let blocks = k / BLOCK;
        let a = codes
            .iter()
            .enumerate()
            .map(|(at, &c)| {
                let s = scales[(at / k) * blocks + (at % k) / BLOCK];
                f64::from(e4m3_to_f32(c).unwrap_or(f32::NAN)) * f64::from(s)
            })
            .collect();
        Acts {
            rows,
            k,
            a,
            delta: vec![0.0; rows * k],
        }
    }

    /// The planted fault: every row read with the next row's scales (the last with the first's).
    pub(super) fn with_scales_shifted(&self, scales: &[f32]) -> Acts {
        let blocks = self.k / BLOCK;
        let a = (0..self.a.len())
            .map(|at| {
                let (r, b) = (at / self.k, (at % self.k) / BLOCK);
                let (own, next) = (
                    scales[r * blocks + b],
                    scales[((r + 1) % self.rows) * blocks + b],
                );
                self.a[at] / f64::from(own) * f64::from(next)
            })
            .collect();
        Acts {
            a,
            delta: self.delta.clone(),
            ..*self
        }
    }
}

/// The quantization of `rows x k` BF16 values whose GPU copy may differ: `want[i]` the
/// reference's value, `alt[i]` the other value the GPU may hold (`None` when it holds
/// `want[i]`). Returns the reference's activations (`want` quantized by the rule), each with the
/// largest change any of the GPU's possible inputs can make to it, and the reference's scales.
pub(super) fn quantize_candidates(
    want: &[f64],
    alt: &[Option<f64>],
    rows: usize,
    k: usize,
) -> (Acts, Vec<f32>) {
    let mut a = vec![0.0; rows * k];
    let mut delta = vec![0.0; rows * k];
    let mut scales = Vec::with_capacity(rows * k / BLOCK);
    for b in 0..rows * k / BLOCK {
        let at = b * BLOCK..(b + 1) * BLOCK;
        let magnitude = |x: f64| x.abs() as f32;
        let amax = want[at.clone()]
            .iter()
            .fold(0.0f32, |m, &x| m.max(magnitude(x)));
        let (mut low, mut high) = (0.0f32, 0.0f32);
        for i in at.clone() {
            let both = [want[i], alt[i].unwrap_or(want[i])];
            low = low.max(magnitude(both[0]).min(magnitude(both[1])));
            high = high.max(magnitude(both[0]).max(magnitude(both[1])));
        }
        let s = scale_of(amax);
        scales.push(s);
        let (s_low, s_high) = (scale_of(low), scale_of(high));
        let degenerate = low == 0.0 && high > 0.0;
        for i in at {
            a[i] = quantized(want[i], s);
            let candidates = [want[i], alt[i].unwrap_or(want[i])];
            delta[i] = if degenerate {
                // A block that may be all zeros on one side: |e4m3(x / s) s| <= 1.0625 |x|.
                2.2 * candidates.iter().fold(0.0f64, |m, x| m.max(x.abs()))
            } else {
                let mut worst = 0.0f64;
                for x in candidates {
                    // The code is monotone in the scale: its range is the codes at both ends,
                    // and `code · scale` is extreme at a corner.
                    for at_s in [s_low, s_high] {
                        let v = quantized(x, at_s) / f64::from(at_s);
                        for times in [s_low, s_high] {
                            worst = worst.max((v * f64::from(times) - a[i]).abs());
                        }
                    }
                }
                worst
            };
        }
    }
    (Acts { rows, k, a, delta }, scales)
}

/// The reference's RMSNorm of `x` (`rows x width`), and the other value the GPU may hold of each
/// output: `round(round(x · inv) · w)`, with `x · inv` moved by at most [`ETA`] relative.
pub(super) fn rms_norm_candidates(
    x: &[f64],
    width: usize,
    weight: &[f64],
    eps: f64,
) -> (Vec<f64>, Vec<Option<f64>>) {
    let (mut want, mut alt) = (Vec::with_capacity(x.len()), Vec::with_capacity(x.len()));
    for row in x.chunks(width) {
        let mean = row.iter().map(|v| v * v).sum::<f64>() / width as f64;
        let inv = 1.0 / (mean + eps).sqrt();
        for (&v, &w) in row.iter().zip(weight) {
            let exact = v * inv;
            let out = round(round(exact) * w);
            want.push(out);
            alt.push(other(exact, |u| round(u * w), out));
        }
    }
    (want, alt)
}

/// The reference's SwiGLU of `gate_up` (`rows` rows of the gate's `inter` values then the up
/// projection's), and the other value the GPU may hold of each: `round(round(silu(g)) · u)`, with
/// the FP32 SiLU moved by at most [`ETA`] relative.
pub(super) fn swiglu_candidates(gate_up: &[f64], inter: usize) -> (Vec<f64>, Vec<Option<f64>>) {
    let (mut want, mut alt) = (Vec::new(), Vec::new());
    for row in gate_up.chunks(2 * inter) {
        for c in 0..inter {
            let (g, u) = (row[c], row[inter + c]);
            let silu = g / (1.0 + (-g).exp());
            let out = round(round(silu) * u);
            want.push(out);
            alt.push(other(silu, |s| round(s * u), out));
        }
    }
    (want, alt)
}

/// The other output `then(round(y))` can take when `y` moves by [`ETA`] relative: `None` when
/// both ends of the interval round alike.
fn other(exact: f64, then: impl Fn(f64) -> f64, out: f64) -> Option<f64> {
    let ends = [round(exact * (1.0 - ETA)), round(exact * (1.0 + ETA))];
    ends.into_iter()
        .map(then)
        .find(|&v| v.to_bits() != out.to_bits())
}

/// One output of a W8A8 product compared: the exact value from the reference's activations, and
/// its bound against the GPU's BF16 output.
pub(super) struct Product {
    pub(super) want: Vec<f64>,
    pub(super) bound: Vec<f64>,
}

/// `acts · wᵀ` by the W8A8 rule: each output's exact value and its bound,
/// `dot_w8a8_output(|want| + D, k, sum_abs + D) + D`, `D = Σ |w| δ` (the GPU's inputs may differ
/// by `δ` after quantization).
pub(super) fn product(acts: &Acts, w: &Matrix) -> Product {
    let (rows, n, k) = (acts.rows, w.n, w.k);
    let (mut want, mut bound) = (Vec::with_capacity(rows * n), Vec::with_capacity(rows * n));
    for r in 0..rows {
        let (a, delta) = (&acts.a[r * k..][..k], &acts.delta[r * k..][..k]);
        for j in 0..n {
            let wj = &w.w[j * k..][..k];
            let (mut y, mut sum_abs, mut moved) = (0.0, 0.0, 0.0);
            for i in 0..k {
                y += a[i] * wj[i];
                sum_abs += (a[i] * wj[i]).abs();
                moved += wj[i].abs() * delta[i];
            }
            want.push(y);
            bound.push(bounds::dot_w8a8_output(y.abs() + moved, k, sum_abs + moved) + moved);
        }
    }
    Product { want, bound }
}

/// A residual add after a W8A8 product, `round(x + round(y))`, and its bound: the product's
/// bound, its own rounding and the add's rounding.
pub(super) fn residual(x: &[f64], p: &Product) -> (Vec<f64>, Vec<f64>) {
    x.iter()
        .zip(p.want.iter().zip(&p.bound))
        .map(|(&x, (&y, &b))| {
            let y = round(y);
            let sum = round(x + y);
            (sum, b + ulp(y) + ulp(sum.abs() + b + ulp(y)))
        })
        .unzip()
}

/// The first value of `got` outside `want ± bound`, as text, and the largest ratio of the
/// difference to the bound.
pub(super) fn compare(
    got: &[f64],
    want: &[f64],
    bound: &[f64],
    width: usize,
) -> (f64, Option<String>) {
    let mut worst = 0.0f64;
    let mut first = None;
    for (i, ((&g, &w), &b)) in got.iter().zip(want).zip(bound).enumerate() {
        let diff = (g - w).abs();
        worst = worst.max(diff / b);
        if (diff > b || !g.is_finite()) && first.is_none() {
            first = Some(format!(
                "row {}, column {}: got {g}, reference {w}, bound {b:.3e}",
                i / width,
                i % width
            ));
        }
    }
    (worst, first)
}
