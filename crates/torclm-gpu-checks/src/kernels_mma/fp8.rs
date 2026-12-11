//! Checks of the probe's FP8 forms (M4b F4b): each of the three `m16n8k32` e4m3 instructions
//! computes one tile exactly, then their peaks beside BF16's. The rates are information for a
//! later decision on FP8 arithmetic; no engine path uses them.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::mma_probe::fp8::FP8_MMA_K;
use torclm_kernels::mma_probe::{self, PEAK_CHAINS, PEAK_RUNS, PeakKind, TILE_OUTPUTS};
use torclm_kernels::mma_tile::{MMA_M, MMA_N};
use torclm_reference::fp8::e4m3_to_f32;

use super::load;
use crate::kernels_rows::text;
use crate::kit::{expect_pass, small_integers};

/// The largest magnitude of the exact case's integers: every integer up to 16 is an e4m3 value,
/// and a sum of 32 products of at most 8 · 8 is at most 2^11, far inside FP32's exact integers
/// (and inside any accumulator of 12 bits or more).
const MAX_ABS: u32 = 8;

/// The e4m3 byte of `value`, an integer of magnitude at most 16.
fn e4m3_of(value: f64) -> Result<u8, String> {
    (0..=u8::MAX)
        .find(|&b| e4m3_to_f32(b).map(f64::from) == Some(value))
        .ok_or(format!("{value} is not an e4m3 value"))
}

/// `rows x 32` values as e4m3 words: row-major, four bytes a word, the lowest `k` in the lowest
/// byte.
fn pack(values: &[f64], rows: usize) -> Result<Vec<u32>, String> {
    if values.len() != rows * FP8_MMA_K {
        return Err(format!(
            "{} values for {rows} rows of {FP8_MMA_K}",
            values.len()
        ));
    }
    let bytes = values
        .iter()
        .map(|&v| e4m3_of(v))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect())
}

/// `D[r][c] = sum over j of a[r][j] · b[c][j]` in float64, exact for these inputs.
fn product(a: &[f64], b: &[f64]) -> Vec<f64> {
    (0..MMA_M)
        .flat_map(|r| {
            (0..MMA_N).map(move |c| {
                (0..FP8_MMA_K)
                    .map(|j| a[r * FP8_MMA_K + j] * b[c * FP8_MMA_K + j])
                    .sum()
            })
        })
        .collect()
}

pub(super) fn mma_probe_fp8_fragment_exact(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let a = small_integers(81, MMA_M * FP8_MMA_K, MAX_ABS);
    let b = small_integers(82, MMA_N * FP8_MMA_K, MAX_ABS);
    let want = product(&a, &b);
    let stream = gpu.stream();
    let a_dev = DeviceBuffer::from_host(stream, &pack(&a, MMA_M)?).map_err(text)?;
    let b_dev = DeviceBuffer::from_host(stream, &pack(&b, MMA_N)?).map_err(text)?;
    stream.synchronize().map_err(text)?;
    for kind in PeakKind::FP8 {
        let mut d = DeviceBuffer::<f32>::zeroed(stream, TILE_OUTPUTS).map_err(text)?;
        kernels
            .fp8_fragment(stream, kind, &a_dev, &b_dev, &mut d)
            .map_err(text)?;
        let got: Vec<f64> = d
            .to_host_vec(stream)
            .map_err(text)?
            .into_iter()
            .map(f64::from)
            .collect();
        stream.synchronize().map_err(text)?;
        expect_pass(
            &format!(
                "mma_probe_fp8 fragment {}, integers in [-{MAX_ABS}, {MAX_ABS}]",
                kind.as_str()
            ),
            &got,
            &want,
            &|_| 0.0,
        )?;
    }
    Ok(())
}

pub(super) fn mma_probe_fp8_peak(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let mut rates = Vec::with_capacity(PeakKind::ALL.len());
    for kind in PeakKind::ALL {
        let peak = mma_probe::measure_peak_of(gpu, kind).map_err(text)?;
        println!(
            "INFO bench mma_probe_fp8_peak {}: {:.1} TFLOP/s ({} FLOP an MMA, {:.0} µs a run)",
            kind.as_str(),
            peak.tflop_s,
            kind.flop_per_mma(),
            peak.micros
        );
        rates.push((kind, peak));
    }
    let rate = |k: PeakKind| {
        rates
            .iter()
            .find(|(kind, _)| *kind == k)
            .map_or(f64::NAN, |(_, p)| p.tflop_s)
    };
    let bf16 = rate(PeakKind::Bf16);
    let (warmups, runs) = PEAK_RUNS;
    println!(
        "INFO mma_probe_fp8_peak: e4m3 mma.sync {:.1} TFLOP/s, kind::f8f6f4 {:.1} TFLOP/s, \
         kind::mxf8f6f4 {:.1} TFLOP/s, bf16 {bf16:.1} TFLOP/s (to bf16: {:.2}, {:.2}, {:.2}; \
         {} warps with {PEAK_CHAINS} MMAs in flight each, CUDA events, median of {runs} after \
         {warmups} warm-ups)",
        rate(PeakKind::E4m3),
        rate(PeakKind::F8f6f4),
        rate(PeakKind::Mxf8f6f4),
        rate(PeakKind::E4m3) / bf16,
        rate(PeakKind::F8f6f4) / bf16,
        rate(PeakKind::Mxf8f6f4) / bf16,
        rates[0].1.warps,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use torclm_kernels::mma_probe::fp8::FP8_ROW_WORDS;

    use super::*;

    #[test]
    fn exact_case_integers_are_e4m3_values_and_pack_in_order() {
        for v in -16..=16 {
            let byte = e4m3_of(f64::from(v)).unwrap();
            assert_eq!(e4m3_to_f32(byte), Some(v as f32));
        }
        assert!(e4m3_of(17.0).is_err());
        let row: Vec<f64> = (0..FP8_MMA_K).map(|j| (j % 8) as f64).collect();
        let words = pack(&row, 1).unwrap();
        assert_eq!(words.len(), FP8_ROW_WORDS);
        // k 0 to 3 are 0, 1, 2, 3: 0x00, 0x38, 0x40, 0x44, the lowest k in the lowest byte.
        assert_eq!(words[0], u32::from_le_bytes([0x00, 0x38, 0x40, 0x44]));
        // A sum of 32 products of the case's largest magnitude is far inside FP32's integers.
        assert!(FP8_MMA_K as u32 * MAX_ABS * MAX_ABS <= 1 << 11);
    }

    #[test]
    fn product_is_the_row_by_column_sum() {
        let a: Vec<f64> = (0..MMA_M * FP8_MMA_K)
            .map(|i| (i / FP8_MMA_K) as f64)
            .collect();
        let b = vec![1.0; MMA_N * FP8_MMA_K];
        let d = product(&a, &b);
        assert_eq!(d.len(), TILE_OUTPUTS);
        assert_eq!(d[3 * MMA_N + 5], 3.0 * FP8_MMA_K as f64);
    }
}
