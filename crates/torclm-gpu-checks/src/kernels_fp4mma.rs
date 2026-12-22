//! Checks of the NVFP4 tensor-core probe (`fp4mma_probe`, 0.6.0 N1): `fp4mma`'s two inline-PTX
//! instructions on the device, alone, before a W4A4 GEMM is built on them.
//!
//! - `fp4mma_tile_exact`: one `m16n8k64` tile, every one of the 16 E2M1 codes in `A` and `B` and
//!   a different power-of-two block scale per row, column and block of 16, against the float64
//!   product: every output equal (the products and their sums need at most 18 bits, so FP32
//!   holds them). The same comparator then rejects the CPU product computed with a planted fault
//!   (the nibbles of each byte swapped; each block read with its neighbour's scale), so a layout
//!   error cannot pass.
//! - `fp4mma_cvt_matches_cpu`: `cvt.rn.satfinite.e2m1x2.f32` against `nvfp4::e2m1_round` on the
//!   grid, the ties, their neighbours, large values and infinities, both signs.
//! - `fp4mma_peak`: the NVFP4 MMA's rate at 1, 2, 4 and 8 blocks of four warps a multiprocessor,
//!   beside the BF16 MMA's peak (`mma_probe_peak`). Information for the W4A4 target.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::fp4mma::{FLOP_PER_MMA_K64, NVF4_MMA_K, NVF4_ROW_WORDS};
use torclm_kernels::fp4mma_probe::{self, Fp4mmaProbeKernels, TILE_OUTPUTS};
use torclm_kernels::mma_probe::{self, PEAK_CHAINS, PEAK_RUNS};
use torclm_model::nvfp4::{e2m1_round, e2m1_to_f32};
use torclm_reference::fp8::e4m3_to_f32;

use crate::checks::Check;
use crate::kernels_rows::text;

/// Every check of the probe, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        ("fp4mma_tile_exact", fp4mma_tile_exact),
        ("fp4mma_cvt_matches_cpu", fp4mma_cvt_matches_cpu),
        ("fp4mma_peak", fp4mma_peak),
        (
            "fp4mma_accumulation",
            crate::kernels_fp4mma_accumulation::fp4mma_accumulation,
        ),
    ]
}

/// Rows of `A`.
const ROWS: usize = 16;
/// Columns of `B` (rows as stored).
const COLS: usize = 8;
/// Blocks of 16 values along `k`.
const BLOCKS: usize = NVF4_MMA_K / 16;

/// The E2M1 code at `(row, k)` of a tile seeded by `seed`: a multiplicative hash, so every code
/// appears and no two rows repeat each other.
fn code(seed: usize, row: usize, k: usize) -> u8 {
    let i = (seed * 1024 + row * 64 + k) as u32;
    (i.wrapping_mul(2_654_435_761).wrapping_add(0x9e37) >> 28) as u8
}

/// The UE4M3 byte of the block scale `2^e`, `e` from -1 to 2 (`0x30`, `0x38`, `0x40`, `0x48`).
fn scale_byte(e: i32) -> u8 {
    (0x38 + 8 * e) as u8
}

/// The scale exponent of row (or column) `r`, block `j`, seeded: a different power of two by
/// row, column and block, so a scale read from the wrong place moves the result.
fn exponent(seed: usize, r: usize, j: usize) -> i32 {
    ((r + 2 * j + seed) % 4) as i32 - 1
}

/// `rows x 64` codes packed eight a word, the lowest `k` in the lowest nibble; with `swap`, the
/// two nibbles of each byte exchanged (a planted fault, for the CPU side).
fn pack(seed: usize, rows: usize, swap: bool) -> Vec<u32> {
    (0..rows)
        .flat_map(|r| {
            (0..NVF4_ROW_WORDS).map(move |w| {
                (0..8).fold(0u32, |word, i| {
                    let k = 8 * w + i;
                    let at = if swap { k ^ 1 } else { k };
                    word | u32::from(code(seed, r, at)) << (4 * i)
                })
            })
        })
        .collect()
}

/// The four scale bytes of each of `rows` rows in a word, byte `j` for block `j`.
fn scales(seed: usize, rows: usize) -> Vec<u32> {
    (0..rows)
        .map(|r| u32::from_le_bytes(std::array::from_fn(|j| scale_byte(exponent(seed, r, j)))))
        .collect()
}

/// The float64 product `D[r][c] = Σ_k A[r][k] sa(r, k / 16) B[c][k] sb(c, k / 16)`, with the
/// nibbles of each byte of `A` swapped when `swap` and each block's scale shifted by `shift`
/// blocks (0: as laid out; 1: a planted fault).
fn product(swap: bool, shift: usize) -> Vec<f64> {
    let value = |seed: usize, r: usize, k: usize| {
        let at = if swap && seed == 1 { k ^ 1 } else { k };
        f64::from(e2m1_to_f32(code(seed, r, at)))
    };
    let scale = |seed: usize, r: usize, k: usize| {
        let byte = scale_byte(exponent(seed, r, (k / 16 + shift) % BLOCKS));
        f64::from(e4m3_to_f32(byte).unwrap_or(f32::NAN))
    };
    (0..ROWS)
        .flat_map(|r| {
            (0..COLS).map(move |c| {
                (0..NVF4_MMA_K)
                    .map(|k| value(1, r, k) * scale(1, r, k) * value(2, c, k) * scale(2, c, k))
                    .sum()
            })
        })
        .collect()
}

/// The first outputs where `got` and `want` differ, or `None`.
fn differences(got: &[f64], want: &[f64]) -> Option<String> {
    let wrong: Vec<String> = got
        .iter()
        .zip(want)
        .enumerate()
        .filter(|(_, (g, w))| g.to_bits() != w.to_bits())
        .take(4)
        .map(|(i, (g, w))| format!("[{}][{}] {g} != {w}", i / COLS, i % COLS))
        .collect();
    (!wrong.is_empty()).then(|| wrong.join("; "))
}

fn fp4mma_tile_exact(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = Fp4mmaProbeKernels::load(gpu.context()).map_err(text)?;
    let stream = gpu.stream();
    let up = |v: &[u32]| DeviceBuffer::from_host(stream, v).map_err(text);
    let (a, b) = (up(&pack(1, ROWS, false))?, up(&pack(2, COLS, false))?);
    let (sa, sb) = (up(&scales(1, ROWS))?, up(&scales(2, COLS))?);
    let mut d = DeviceBuffer::<f32>::zeroed(stream, TILE_OUTPUTS).map_err(text)?;
    kernels
        .tile(stream, (&a, &b), (&sa, &sb), &mut d)
        .map_err(text)?;
    let got: Vec<f64> = d
        .to_host_vec(stream)
        .map_err(text)?
        .into_iter()
        .map(f64::from)
        .collect();
    let want = product(false, 0);
    if want.iter().all(|&v| v == 0.0) {
        return Err("the exact case's product is all zero".to_string());
    }
    if let Some(wrong) = differences(&got, &want) {
        return Err(format!(
            "the tile differs from the float64 product: {wrong}"
        ));
    }
    // The comparator rejects the products of the planted faults.
    for (fault, planted) in [
        ("nibbles of A swapped", product(true, 0)),
        ("block scales shifted by one block", product(false, 1)),
    ] {
        if differences(&got, &planted).is_none() {
            return Err(format!("the planted fault ({fault}) was not caught"));
        }
    }
    println!(
        "INFO fp4mma_tile_exact: {TILE_OUTPUTS} outputs equal to the float64 product; planted \
         faults (nibbles swapped, block scales shifted) caught"
    );
    Ok(())
}

/// The values the conversion check runs: the E2M1 grid, each tie and its two FP32 neighbours,
/// values past 6, the infinities, a small value that rounds to zero; both signs.
fn cvt_inputs() -> Vec<f32> {
    let mut v = vec![
        0.0f32,
        0.1,
        5.9,
        6.0,
        6.5,
        7.0,
        1e6,
        f32::INFINITY,
        f32::MAX,
    ];
    for x in [0.5f32, 1.0, 1.5, 2.0, 3.0, 4.0] {
        v.push(x);
    }
    for tie in [0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0] {
        v.extend([
            tie,
            f32::from_bits(tie.to_bits() - 1),
            f32::from_bits(tie.to_bits() + 1),
        ]);
    }
    let negatives: Vec<f32> = v.iter().map(|x| -x).collect();
    v.extend(negatives);
    if v.len() % 2 == 1 {
        v.push(0.0);
    }
    v
}

fn fp4mma_cvt_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = Fp4mmaProbeKernels::load(gpu.context()).map_err(text)?;
    let stream = gpu.stream();
    let x = cvt_inputs();
    let x_dev = DeviceBuffer::from_host(stream, &x).map_err(text)?;
    let mut out = DeviceBuffer::<u32>::zeroed(stream, x.len() / 2).map_err(text)?;
    kernels.cvt(stream, &x_dev, &mut out).map_err(text)?;
    let got = out.to_host_vec(stream).map_err(text)?;
    let mut wrong = Vec::new();
    for (i, &byte) in got.iter().enumerate() {
        let want = u32::from(e2m1_round(x[2 * i])) | u32::from(e2m1_round(x[2 * i + 1])) << 4;
        if byte != want {
            wrong.push(format!(
                "({}, {}) -> 0x{byte:02x}, the CPU rounding gives 0x{want:02x}",
                x[2 * i],
                x[2 * i + 1]
            ));
        }
    }
    if !wrong.is_empty() {
        return Err(format!(
            "{} of {} pairs differ: {}",
            wrong.len(),
            got.len(),
            wrong[..wrong.len().min(6)].join("; ")
        ));
    }
    println!(
        "INFO fp4mma_cvt_matches_cpu: {} values, the CPU rounding's codes, the low nibble first",
        x.len()
    );
    Ok(())
}

fn fp4mma_peak(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let bf16 = mma_probe::measure_peak(gpu).map_err(text)?;
    let (warmups, runs) = PEAK_RUNS;
    println!(
        "INFO bench fp4mma_peak bf16 mma_probe_peak: {:.1} TFLOP/s ({} warps, {:.0} µs a run)",
        bf16.tflop_s, bf16.warps, bf16.micros
    );
    for blocks in [1u32, 2, 4, 8] {
        let peak = fp4mma_probe::measure_peak(gpu, blocks).map_err(text)?;
        println!(
            "INFO bench fp4mma_peak nvf4 m16n8k64 {blocks} blocks/SM: {:.1} TFLOP/s ({:.2}x bf16; \
             {} warps with {PEAK_CHAINS} MMAs in flight each, {FLOP_PER_MMA_K64} FLOP an MMA, \
             {:.0} µs a run, median of {runs} after {warmups} warm-ups)",
            peak.tflop_s,
            peak.tflop_s / bf16.tflop_s,
            peak.warps,
            peak.micros
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_exact_case_uses_every_code_and_fits_fp32() {
        let codes: std::collections::BTreeSet<u8> = (0..ROWS)
            .flat_map(|r| (0..NVF4_MMA_K).map(move |k| code(1, r, k)))
            .collect();
        assert_eq!(codes.len(), 16);
        // Largest |product| 6 · 4 · 6 · 4 = 576, 64 of them: under 2^16; smallest step
        // 0.5 · 0.5 · 0.5 · 0.5 = 2^-4: 20 bits, inside FP32's 24.
        let want = product(false, 0);
        assert!(
            want.iter()
                .all(|v| v.abs() < 65_536.0 && (v * 16.0).fract() == 0.0)
        );
        assert_ne!(product(true, 0), want);
        assert_ne!(product(false, 1), want);
        assert_eq!(scale_byte(0), 0x38);
        assert_eq!(e4m3_to_f32(scale_byte(-1)), Some(0.5));
        assert_eq!(e4m3_to_f32(scale_byte(2)), Some(4.0));
    }

    #[test]
    fn packing_puts_the_lowest_k_in_the_lowest_nibble() {
        let words = pack(1, 1, false);
        assert_eq!(words.len(), NVF4_ROW_WORDS);
        assert_eq!(words[0] & 0xf, u32::from(code(1, 0, 0)));
        assert_eq!((words[0] >> 4) & 0xf, u32::from(code(1, 0, 1)));
        assert_eq!(pack(1, 1, true)[0] & 0xf, u32::from(code(1, 0, 1)));
        assert!(cvt_inputs().len().is_multiple_of(2));
    }
}
