//! The drafter's projections quantized to FP8 E4M3 at load (0.8.0 W6, `"draft_weights": "fp8"`).
//!
//! One FP32 scale per 128 × 128 block, the grid the FP8 kernels read (`[n / 128][k / 128]`,
//! row-major, the layout of the block-scale FP8 checkpoints the engine serves): the block's
//! largest magnitude over 448 (an FP32 division of a BF16 value, exact to one rounding). Each
//! weight's code is its exact quotient by the scale (`x / s` in float64, where both are exact)
//! rounded once to nearest e4m3, ties to even, saturated at ±448 (the quotient may pass 448 by
//! the scale's rounding). An all-zero block gets scale 0 and zero codes (no division); a
//! non-finite weight is refused. The kernels then read `bf16(fp32(code) × scale)`, the rule of
//! every FP8 weight (`torclm_reference::fp8::dequantize`).
//!
//! The plan asked for one scale per output row; the FP8 tensor-core kernel takes only block
//! scales (a block's 16 rows share one scale a super-chunk), so the drafter uses its blocks, as
//! the block-scale FP8 checkpoints do (0.8.0 W6 ruling). Absmax scaling with no calibration is the
//! standard weight-only scheme (as in the FP8 checkpoints the engine serves; `CREDITS.md`).

use torclm_kernels::Bf16;

/// An e4m3 byte: sign, 4 exponent bits (bias 7), 3 mantissa bits; `0x7f`/`0xff` are NaN and
/// never produced.
pub type Fp8E4m3 = u8;

/// The side of a block sharing one scale.
pub const BLOCK: usize = 128;

/// The largest e4m3 magnitude.
pub const E4M3_MAX: f32 = 448.0;

/// Why a weight cannot be quantized.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum QuantError {
    /// A weight is NaN or infinite.
    #[error("tensor `{tensor}`: the weight at row {row}, column {col} is not finite")]
    NonFinite {
        /// The tensor (empty until [`QuantError::in_tensor`] names it).
        tensor: String,
        /// Its row.
        row: usize,
        /// Its column.
        col: usize,
    },
    /// A shape that is not whole blocks, or a length that does not match it.
    #[error("tensor `{tensor}`: {detail}")]
    Shape {
        /// The tensor (empty until named).
        tensor: String,
        /// What is wrong.
        detail: String,
    },
}

impl QuantError {
    /// The same error naming `tensor`.
    pub fn in_tensor(self, name: &str) -> QuantError {
        match self {
            QuantError::NonFinite { row, col, .. } => QuantError::NonFinite {
                tensor: name.to_string(),
                row,
                col,
            },
            QuantError::Shape { detail, .. } => QuantError::Shape {
                tensor: name.to_string(),
                detail,
            },
        }
    }
}

/// The e4m3 code of `q` (a float64 value, exact quotient of two FP32 values up to its own
/// rounding): to nearest, ties to even, saturated at ±448.
fn e4m3_code(q: f64) -> Fp8E4m3 {
    let sign = if q.is_sign_negative() { 0x80u8 } else { 0 };
    let a = q.abs();
    if a >= f64::from(E4M3_MAX) {
        return sign | 0x7e;
    }
    if a < 2f64.powi(-6) {
        // Subnormals: steps of 2^-9 (8 steps is the smallest normal's code too).
        return sign | (a * 2f64.powi(9)).round_ties_even() as u8;
    }
    let mut e = ((a.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let mut m = (a * 2f64.powi(3 - e)).round_ties_even() as u8;
    if m == 16 {
        e += 1;
        m = 8;
    }
    // a < 448: e <= 8 and m <= 14 at e = 8 after rounding (448 itself returned above, and the
    // values that round up to it give e = 8, m = 14), never the NaN code.
    sign | (((e + 7) as u8) << 3) | (m - 8)
}

/// The `[rows][cols]` BF16 matrix `w` (row-major) as e4m3 codes (row-major) and an FP32 grid of
/// one scale per 128 × 128 block (`[rows / 128][cols / 128]`, row-major), by the module's rule.
/// Refused when `rows` or `cols` is zero or not a multiple of 128, when `w` is not `rows · cols`
/// long, or at the first non-finite weight ([`QuantError::NonFinite`], tensor unnamed).
pub fn quantize_fp8_block128(
    w: &[Bf16],
    rows: usize,
    cols: usize,
) -> Result<(Vec<Fp8E4m3>, Vec<f32>), QuantError> {
    let shape = |detail: String| QuantError::Shape {
        tensor: String::new(),
        detail,
    };
    if rows == 0 || cols == 0 || !rows.is_multiple_of(BLOCK) || !cols.is_multiple_of(BLOCK) {
        return Err(shape(format!(
            "a [{rows}][{cols}] matrix is not made of whole {BLOCK} x {BLOCK} blocks"
        )));
    }
    if rows.checked_mul(cols) != Some(w.len()) {
        return Err(shape(format!(
            "a [{rows}][{cols}] matrix given {} values",
            w.len()
        )));
    }
    if let Some(i) = w.iter().position(|v| !v.to_f32().is_finite()) {
        return Err(QuantError::NonFinite {
            tensor: String::new(),
            row: i / cols,
            col: i % cols,
        });
    }
    let width = cols / BLOCK;
    let mut grid = vec![0.0f32; (rows / BLOCK) * width];
    for (r, row) in w.chunks_exact(cols).enumerate() {
        let cells = &mut grid[(r / BLOCK) * width..][..width];
        for (c, cell) in cells.iter_mut().enumerate() {
            let amax = row[c * BLOCK..][..BLOCK]
                .iter()
                .fold(0.0f32, |m, v| m.max(v.to_f32().abs()));
            *cell = cell.max(amax);
        }
    }
    for s in &mut grid {
        *s /= E4M3_MAX;
    }
    let codes = w
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let s = grid[(i / cols / BLOCK) * width + (i % cols) / BLOCK];
            if s == 0.0 {
                0
            } else {
                e4m3_code(f64::from(v.to_f32()) / f64::from(s))
            }
        })
        .collect();
    Ok((codes, grid))
}

#[cfg(test)]
mod tests {
    use super::*;
    use torclm_reference::fp8::e4m3_to_f32;

    /// A deterministic matrix of BF16 values across many magnitudes (xorshift).
    fn matrix(rows: usize, cols: usize, seed: u64) -> Vec<Bf16> {
        let mut x = seed | 1;
        (0..rows * cols)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let mant = (x >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
                // Blocks of very different ranges, so per-block scales matter.
                let block = (i / cols / BLOCK) * (cols / BLOCK) + (i % cols) / BLOCK;
                let range = 2f64.powi((block as i32 % 9) - 6);
                Bf16::from_f32((mant * range) as f32)
            })
            .collect()
    }

    /// The float64 quantizer the check compares against: the scale from the block's absmax
    /// (FP32 division, correctly rounded), each code the e4m3 value nearest to `x / s` among all
    /// finite codes, a tie to the even mantissa, saturated.
    fn reference(w: &[Bf16], rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
        let width = cols / BLOCK;
        let mut grid = vec![0.0f64; (rows / BLOCK) * width];
        for (i, v) in w.iter().enumerate() {
            let cell = &mut grid[(i / cols / BLOCK) * width + (i % cols) / BLOCK];
            *cell = cell.max(f64::from(v.to_f32()).abs());
        }
        let grid: Vec<f32> = grid.iter().map(|&a| (a / 448.0) as f32).collect();
        let values: Vec<(u8, f64)> = (0u8..=0xff)
            .filter_map(|b| e4m3_to_f32(b).map(|v| (b, f64::from(v))))
            .collect();
        let codes = w
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let s = f64::from(grid[(i / cols / BLOCK) * width + (i % cols) / BLOCK]);
                if s == 0.0 {
                    return 0u8;
                }
                let q = (f64::from(v.to_f32()) / s).clamp(-448.0, 448.0);
                let mut best = (0u8, f64::INFINITY);
                for &(b, val) in &values {
                    // Same sign as q (a signed zero keeps q's sign).
                    if (b & 0x80 != 0) != q.is_sign_negative() {
                        continue;
                    }
                    let d = (val - q).abs();
                    if d < best.1 || (d == best.1 && b & 1 == 0) {
                        best = (b, d);
                    }
                }
                best.0
            })
            .collect();
        (codes, grid)
    }

    fn check(quantize: impl Fn(&[Bf16], usize, usize) -> (Vec<u8>, Vec<f32>)) -> bool {
        let (rows, cols) = (256, 384);
        (1..4).all(|seed| {
            let w = matrix(rows, cols, seed);
            quantize(&w, rows, cols) == reference(&w, rows, cols)
        })
    }

    fn served(w: &[Bf16], rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
        quantize_fp8_block128(w, rows, cols).unwrap()
    }

    #[test]
    fn fp8_block128_matches_f64_reference() {
        assert!(check(served));
    }

    #[test]
    fn fp8_block128_planted_per_tensor_scale() {
        // One scale for the whole tensor (its absmax): the check must fail.
        let planted = |w: &[Bf16], rows: usize, cols: usize| {
            let (_, grid) = served(w, rows, cols);
            let s = grid.iter().fold(0.0f32, |m, &v| m.max(v));
            let codes = w
                .iter()
                .map(|v| e4m3_code(f64::from(v.to_f32()) / f64::from(s)))
                .collect();
            (codes, vec![s; grid.len()])
        };
        assert!(!check(planted));
    }

    #[test]
    fn fp8_block128_planted_next_block_scale() {
        // Each block's codes made with the next block's scale (along the row of the grid).
        let planted = |w: &[Bf16], rows: usize, cols: usize| {
            let (_, grid) = served(w, rows, cols);
            let width = cols / BLOCK;
            let next: Vec<f32> = (0..grid.len())
                .map(|c| grid[(c / width) * width + (c % width + 1) % width])
                .collect();
            let codes = w
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let s = next[(i / cols / BLOCK) * width + (i % cols) / BLOCK];
                    if s == 0.0 {
                        0
                    } else {
                        e4m3_code(f64::from(v.to_f32()) / f64::from(s))
                    }
                })
                .collect();
            (codes, next)
        };
        assert!(!check(planted));
    }

    #[test]
    fn fp8_block128_planted_truncation() {
        // Codes truncated toward zero instead of rounded to nearest.
        let planted = |w: &[Bf16], rows: usize, cols: usize| {
            let (codes, grid) = served(w, rows, cols);
            let width = cols / BLOCK;
            let codes = codes
                .iter()
                .zip(w)
                .enumerate()
                .map(|(i, (&c, v))| {
                    let s = f64::from(grid[(i / cols / BLOCK) * width + (i % cols) / BLOCK]);
                    let q = f64::from(v.to_f32()) / s;
                    let back = f64::from(e4m3_to_f32(c).unwrap());
                    // Rounded away from zero: step back one code toward zero.
                    if back.abs() > q.abs() && c & 0x7f != 0 {
                        c - 1
                    } else {
                        c
                    }
                })
                .collect();
            (codes, grid)
        };
        assert!(!check(planted));
    }

    #[test]
    fn fp8_block128_zero_block() {
        let (rows, cols) = (128, 256);
        let mut w = matrix(rows, cols, 7);
        for r in 0..rows {
            for c in 0..BLOCK {
                w[r * cols + c] = Bf16::from_bits(if c % 2 == 0 { 0 } else { 0x8000 });
            }
        }
        let (codes, grid) = quantize_fp8_block128(&w, rows, cols).unwrap();
        assert_eq!(grid[0], 0.0);
        assert!(grid[1] > 0.0);
        for r in 0..rows {
            assert!(codes[r * cols..][..BLOCK].iter().all(|&c| c == 0));
        }
        // Dequantized, the zero block reads zeros.
        let out = torclm_reference::fp8::dequantize(&codes, &grid, rows, cols).unwrap();
        assert!((0..rows).all(|r| out[r * cols..][..BLOCK].iter().all(|&b| b == 0)));
    }

    #[test]
    fn fp8_block128_refuses_non_finite() {
        let (rows, cols) = (128, 128);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut w = matrix(rows, cols, 3);
            w[5 * cols + 9] = Bf16::from_f32(bad);
            let e = quantize_fp8_block128(&w, rows, cols)
                .unwrap_err()
                .in_tensor("fc.weight");
            assert_eq!(
                e,
                QuantError::NonFinite {
                    tensor: "fc.weight".to_string(),
                    row: 5,
                    col: 9
                }
            );
            assert!(e.to_string().contains("`fc.weight`"));
        }
        assert!(matches!(
            quantize_fp8_block128(&matrix(128, 128, 1), 128, 64),
            Err(QuantError::Shape { .. })
        ));
        assert!(matches!(
            quantize_fp8_block128(&matrix(128, 128, 1), 100, 128),
            Err(QuantError::Shape { .. })
        ));
    }

    #[test]
    fn fp8_block128_ties_to_even() {
        // Block absmax 448 gives scale 1, so codes are the values themselves. 1.0625 lies half
        // way between 1.0 (mantissa 0) and 1.125 (mantissa 1): even is 1.0. 1.1875 between
        // 1.125 (1) and 1.25 (2): even is 1.25. Same for the negatives and a subnormal tie
        // (2^-10, half way between 0 and 2^-9: even is 0).
        let (rows, cols) = (128, 128);
        let mut w = vec![Bf16::from_f32(0.0); rows * cols];
        w[0] = Bf16::from_f32(448.0);
        let ties = [
            (1.0625f32, 1.0f32),
            (1.1875, 1.25),
            (-1.0625, -1.0),
            (-1.1875, -1.25),
            (2f32.powi(-10), 0.0),
            (3.0 * 2f32.powi(-10), 2f32.powi(-8)),
        ];
        for (i, (x, _)) in ties.iter().enumerate() {
            w[1 + i] = Bf16::from_f32(*x);
            assert_eq!(w[1 + i].to_f32(), *x, "{x} is a BF16 value");
        }
        let (codes, grid) = quantize_fp8_block128(&w, rows, cols).unwrap();
        assert_eq!(grid[0], 1.0);
        for (i, (x, want)) in ties.iter().enumerate() {
            assert_eq!(e4m3_to_f32(codes[1 + i]).unwrap(), *want, "{x}");
        }
    }
}
