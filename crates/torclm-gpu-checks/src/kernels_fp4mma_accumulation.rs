//! `fp4mma_accumulation` (0.6.0 N2): how the NVFP4 tensor-core product adds the 64 scaled
//! products of one `m16n8k64` from zero, measured before the W4A4 references are made, so their
//! third reference (`oracle/w4a4.py`, `mma64`) follows the hardware rather than an assumption.
//!
//! Tiles of random E2M1 codes with random normal UE4M3 block scales spread over the whole range
//! (each term `a · sa · b · sb` spans 2⁻²⁰ to about 2²³, so one output's terms can span 40 bits)
//! run through `fp4mma_probe_tile`; every output is compared with candidate models computed
//! exactly on the CPU (each term is an integer number of 2⁻²⁰, so sums are exact in `i64`):
//!
//! - `wider`: the exact sum rounded once to FP32, to nearest (ties to even);
//! - `rz`: the exact sum truncated toward zero to FP32;
//! - `truncated:<b>`: each term truncated toward zero to a multiple of `2^(E + 1 - b)`, `E` the
//!   largest term's exponent (`floor(log2 |term|)`), the truncated terms summed exactly, the sum
//!   truncated toward zero to FP32 (the model `w8a8.py` found for the FP8 MMA, `b` = 26 there);
//! - `truncated-op:<b>`: the same with each term's exponent the sum of its two operands'
//!   (`floor(log2 |a · sa|) + floor(log2 |b · sb|)`), as the FP8 MMA aligns.
//!
//! It prints the models every output agrees with and one line `FP4_ACCUMULATION=<model>` for the
//! reference tooling: `wider` when it matches, else the first matching `truncated*` model (the
//! smallest `b`), else `undetermined` (the references then keep `wider` and say so). It fails
//! only when the kernel cannot run. Information, not a gate. The accumulator `C` of a chained
//! MMA is not probed (the probe kernel starts from zero).

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::fp4mma::{NVF4_MMA_K, NVF4_ROW_WORDS};
use torclm_kernels::fp4mma_probe::{Fp4mmaProbeKernels, TILE_OUTPUTS};
use torclm_model::nvfp4::e2m1_to_f32;
use torclm_reference::fp8::e4m3_to_f32;

use crate::kernels_rows::text;

const ROWS: usize = 16;
const COLS: usize = 8;
const BLOCKS: usize = NVF4_MMA_K / 16;
/// Tiles measured (each 128 outputs).
const TILES: u64 = 16;
/// `2^20`: every term is an integer number of `2^-20`.
const UNIT: f64 = 1_048_576.0;

/// A small deterministic generator (SplitMix64).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// One tile's operands: codes `[rows][64]` and scale bytes `[rows][4]` for A and B.
pub struct Tile {
    a: Vec<[u8; NVF4_MMA_K]>,
    sa: Vec<[u8; BLOCKS]>,
    b: Vec<[u8; NVF4_MMA_K]>,
    sb: Vec<[u8; BLOCKS]>,
}

/// A random tile: codes uniform over the 16, scale bytes normal (0x08 to 0x7e), in a range
/// chosen per tile (narrow to full) so both close and far exponents occur.
pub fn tile(seed: u64) -> Tile {
    let mut r = Rng(seed);
    let lo = 0x08 + r.below(0x40) as u8;
    let hi = (lo + 8 + r.below(u64::from(0x7f - lo - 8)) as u8).min(0x7e);
    let scale = |r: &mut Rng| lo + r.below(u64::from(hi - lo) + 1) as u8;
    let rows = |n: usize, r: &mut Rng| -> (Vec<[u8; NVF4_MMA_K]>, Vec<[u8; BLOCKS]>) {
        let codes = (0..n)
            .map(|_| std::array::from_fn(|_| r.below(16) as u8))
            .collect();
        let s = (0..n).map(|_| std::array::from_fn(|_| scale(r))).collect();
        (codes, s)
    };
    let (a, sa) = rows(ROWS, &mut r);
    let (b, sb) = rows(COLS, &mut r);
    Tile { a, sa, b, sb }
}

fn pack(codes: &[[u8; NVF4_MMA_K]]) -> Vec<u32> {
    codes
        .iter()
        .flat_map(|row| {
            (0..NVF4_ROW_WORDS).map(move |w| {
                (0..8).fold(0u32, |word, i| word | u32::from(row[8 * w + i]) << (4 * i))
            })
        })
        .collect()
}

fn scale_words(s: &[[u8; BLOCKS]]) -> Vec<u32> {
    s.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

fn operand(code: u8, scale: u8) -> f64 {
    f64::from(e2m1_to_f32(code)) * f64::from(e4m3_to_f32(scale).unwrap_or(f32::NAN))
}

/// `floor(log2 |x|)` of a nonzero finite `x`.
fn exponent(x: f64) -> i32 {
    let bits = x.abs().to_bits();
    ((bits >> 52) as i32) - 1023
}

/// The terms of output `(r, c)` as integers of `2^-20`, with their operand-exponent sums.
fn terms(t: &Tile, r: usize, c: usize) -> Vec<(i64, Option<i32>)> {
    (0..NVF4_MMA_K)
        .map(|k| {
            let (x, y) = (
                operand(t.a[r][k], t.sa[r][k / 16]),
                operand(t.b[c][k], t.sb[c][k / 16]),
            );
            let v = x * y * UNIT;
            debug_assert!(v.fract() == 0.0 && v.abs() < 2f64.powi(52));
            let op = (x != 0.0 && y != 0.0).then(|| exponent(x) + exponent(y) + 20);
            (v as i64, op)
        })
        .collect()
}

/// `n · 2^-20` rounded to FP32 to nearest (`n` exact in f64).
fn rn(n: i64) -> f32 {
    (n as f64 / UNIT) as f32
}

/// `n · 2^-20` truncated toward zero to FP32.
fn rz(n: i64) -> f32 {
    let exact = n as f64 / UNIT;
    let r = exact as f32;
    if f64::from(r).abs() > exact.abs() {
        f32::from_bits(r.to_bits() - 1)
    } else {
        r
    }
}

/// The models' names, in the order they are preferred.
pub fn models() -> Vec<String> {
    let mut m = vec!["wider".to_string(), "rz".to_string()];
    for b in 20..=40 {
        m.push(format!("truncated:{b}"));
    }
    for b in 20..=40 {
        m.push(format!("truncated-op:{b}"));
    }
    m
}

/// Output `(r, c)` of `t` under `model`.
pub fn model_output(t: &Tile, r: usize, c: usize, model: &str) -> f32 {
    let ts = terms(t, r, c);
    let exact: i64 = ts.iter().map(|x| x.0).sum();
    match model {
        "wider" => rn(exact),
        "rz" => rz(exact),
        _ => {
            let (kind, b) = model.split_once(':').expect("a model name");
            let b: i32 = b.parse().expect("bits");
            let exps: Vec<Option<i32>> = ts
                .iter()
                .map(|&(n, op)| {
                    if n == 0 {
                        None
                    } else if kind == "truncated-op" {
                        op
                    } else {
                        Some(63 - n.unsigned_abs().leading_zeros() as i32)
                    }
                })
                .collect();
            let Some(e) = exps.iter().flatten().copied().max() else {
                return 0.0;
            };
            let shift = e + 1 - b;
            let sum: i64 = ts
                .iter()
                .map(|&(n, _)| {
                    if shift <= 0 {
                        n
                    } else {
                        n.signum() * ((n.unsigned_abs() >> shift) << shift) as i64
                    }
                })
                .sum();
            rz(sum)
        }
    }
}

/// The models every output of `tiles` (with the device outputs `got`, row-major per tile)
/// agrees with, in preference order.
pub fn matching(tiles: &[Tile], got: &[Vec<f32>]) -> Vec<String> {
    models()
        .into_iter()
        .filter(|m| {
            tiles.iter().zip(got).all(|(t, d)| {
                (0..ROWS).all(|r| {
                    (0..COLS)
                        .all(|c| model_output(t, r, c, m).to_bits() == d[r * COLS + c].to_bits())
                })
            })
        })
        .collect()
}

/// The line's choice: `wider` if it matches, else the first matching model, else `undetermined`.
pub fn choice(matching: &[String]) -> String {
    matching
        .first()
        .cloned()
        .unwrap_or_else(|| "undetermined".to_string())
}

pub fn fp4mma_accumulation(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = Fp4mmaProbeKernels::load(gpu.context()).map_err(text)?;
    let stream = gpu.stream();
    let up = |v: &[u32]| DeviceBuffer::from_host(stream, v).map_err(text);
    let tiles: Vec<Tile> = (0..TILES).map(|s| tile(0x4e32_0000 + s)).collect();
    let mut got = Vec::new();
    for t in &tiles {
        let (a, b) = (up(&pack(&t.a))?, up(&pack(&t.b))?);
        let (sa, sb) = (up(&scale_words(&t.sa))?, up(&scale_words(&t.sb))?);
        let mut d = DeviceBuffer::<f32>::zeroed(stream, TILE_OUTPUTS).map_err(text)?;
        kernels
            .tile(stream, (&a, &b), (&sa, &sb), &mut d)
            .map_err(text)?;
        got.push(d.to_host_vec(stream).map_err(text)?);
    }
    let m = matching(&tiles, &got);
    let wider_misses: usize = tiles
        .iter()
        .zip(&got)
        .map(|(t, d)| {
            (0..ROWS * COLS)
                .filter(|i| {
                    model_output(t, i / COLS, i % COLS, "wider").to_bits() != d[*i].to_bits()
                })
                .count()
        })
        .sum();
    println!(
        "INFO fp4mma_accumulation: {} outputs; models every output agrees with: [{}]; `wider` \
         differs on {wider_misses}",
        tiles.len() * ROWS * COLS,
        m.join(", ")
    );
    println!("FP4_ACCUMULATION={}", choice(&m));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each model reproduces itself, and the tiles separate `wider` from truncation (so a
    /// measured match means something).
    #[test]
    fn models_separate_on_the_tiles() {
        let tiles: Vec<Tile> = (0..TILES).map(|s| tile(0x4e32_0000 + s)).collect();
        let out = |m: &str| -> Vec<Vec<f32>> {
            tiles
                .iter()
                .map(|t| {
                    (0..ROWS * COLS)
                        .map(|i| model_output(t, i / COLS, i % COLS, m))
                        .collect()
                })
                .collect()
        };
        assert_eq!(choice(&matching(&tiles, &out("wider"))), "wider");
        let t26 = matching(&tiles, &out("truncated:26"));
        assert!(t26.contains(&"truncated:26".to_string()) && !t26.contains(&"wider".to_string()));
        assert_eq!(
            choice(&matching(&tiles, &out("truncated-op:25")))[..13],
            *"truncated-op:"
        );
        assert_eq!(choice(&[]), "undetermined");
    }

    #[test]
    fn exact_sums_round_by_hand() {
        assert_eq!(rn(3), (3.0 / UNIT) as f32);
        // 2^24 + 1 units of 2^-20: 16 + 2^-20 is not an FP32; to nearest 16, toward zero 16.
        let n = (1i64 << 24) + 1;
        assert_eq!(rn(n), 16.0);
        assert_eq!(rz(n), 16.0);
        assert_eq!(rz(-((1i64 << 24) + 1)), -16.0);
        // 16 + 3·2^-20 lies between 16 + 2^-19 and 16 + 2^-18: toward zero the lower.
        assert_eq!(rz((1i64 << 24) + 3), 16.0 + 2f32.powi(-19));
    }
}
