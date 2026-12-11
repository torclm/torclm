//! Checks of the probe's FP8 forms (M4b F4b): each of the three `m16n8k32` e4m3 instructions
//! computes one tile exactly, then their peaks beside BF16's. The rates are information for a
//! later decision on FP8 arithmetic; no engine path uses them.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::mma_probe::ScaleSelectors;
use torclm_kernels::mma_probe::fp8::{FP8_MMA_K, UE8M0_ONE};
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

/// The UE8M0 scale exponent the exact cases put in byte `byte` of the scale register of the lanes
/// `l` with `l % 4 == t`: `4 t + byte - 8`, from -8 to 7, so every (thread, byte) pair has its own
/// power of two and a scale read from the wrong place moves the result. Scaling by a power of two
/// keeps the products exact (at most 2^11 · 2^7 · 2^7).
fn scale_exponent(t: usize, byte: usize) -> i32 {
    (4 * t + byte) as i32 - 8
}

/// The scale register of lane group `t` (`l % 4 == t`): all four bytes 1 (`0x7f`) when `ones`,
/// otherwise [`scale_exponent`]'s powers of two.
fn scale_register(t: usize, ones: bool) -> u32 {
    if ones {
        return UE8M0_ONE;
    }
    u32::from_le_bytes(std::array::from_fn(|byte| {
        (127 + scale_exponent(t, byte)) as u8
    }))
}

/// The scales one row of `A` and one column of `B` get at `scale_vec::1X` (one per row of `A`,
/// one per column of `B`), each from the selected byte. Row `r`'s scale comes from lane
/// `4 (r % 8) + 2 thread_a + r / 8`: `thread-id-a` picks a pair of threads in each group, the
/// first holding row `g`'s scale, the second row `g + 8`'s. This was read off the GB10 (the first
/// run of this check assumed lanes `thread_a` and `thread_a + 2`; it printed rows 0-7 at 2^1 and
/// 8-15 at 2^5 with `thread_a` 1, byte 1, which only lane groups 2 and 3 hold). Column `c`'s scale
/// comes from lane `4 c + thread_b`. Only `l % 4` matters here, since every group holds the same
/// registers.
fn scale_exponents(s: ScaleSelectors, ones_a: bool, ones_b: bool) -> (Vec<i32>, Vec<i32>) {
    let a = (0..MMA_M)
        .map(|r| {
            let t = 2 * usize::from(s.thread_a) + r / 8;
            if ones_a {
                0
            } else {
                scale_exponent(t, usize::from(s.byte_a))
            }
        })
        .collect();
    let b = (0..MMA_N)
        .map(|_| {
            if ones_b {
                0
            } else {
                scale_exponent(usize::from(s.thread_b), usize::from(s.byte_b))
            }
        })
        .collect();
    (a, b)
}

/// `log2(got / plain)` by row (with `B`'s scales 1) or by column (with `A`'s), printed when a
/// scaled case fails so the scale layout the GB10 uses can be read off.
fn print_observed(what: &str, got: &[f64], plain: &[f64]) {
    let ratio = |i: usize| {
        if plain[i] == 0.0 {
            "  -".to_string()
        } else {
            format!("{:+3.0}", (got[i] / plain[i]).log2())
        }
    };
    for r in 0..MMA_M {
        let row: Vec<String> = (0..MMA_N).map(|c| ratio(r * MMA_N + c)).collect();
        println!(
            "INFO {what}: log2(got / unscaled) row {r:2}: {}",
            row.join(" ")
        );
    }
}

pub(super) fn mma_probe_fp8_fragment_exact(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let a = small_integers(81, MMA_M * FP8_MMA_K, MAX_ABS);
    let b = small_integers(82, MMA_N * FP8_MMA_K, MAX_ABS);
    let plain = product(&a, &b);
    let stream = gpu.stream();
    let a_dev = DeviceBuffer::from_host(stream, &pack(&a, MMA_M)?).map_err(text)?;
    let b_dev = DeviceBuffer::from_host(stream, &pack(&b, MMA_N)?).map_err(text)?;
    stream.synchronize().map_err(text)?;
    // (form, A's scales all 1, B's scales all 1, selectors). The block-scaled form runs with
    // scales 1 (what the peak loop times), then with distinct powers of two in every byte and lane
    // group and non-zero selectors: A's scales alone, B's alone, both together.
    let zero = ScaleSelectors::default();
    let s1 = ScaleSelectors {
        byte_a: 1,
        thread_a: 1,
        byte_b: 2,
        thread_b: 3,
    };
    let s2 = ScaleSelectors {
        byte_a: 3,
        thread_a: 0,
        byte_b: 1,
        thread_b: 2,
    };
    let cases = [
        (PeakKind::E4m3, true, true, zero),
        (PeakKind::F8f6f4, true, true, zero),
        (PeakKind::Mxf8f6f4, true, true, zero),
        (PeakKind::Mxf8f6f4, false, true, s1),
        (PeakKind::Mxf8f6f4, true, false, s1),
        (PeakKind::Mxf8f6f4, false, false, s2),
    ];
    for (kind, ones_a, ones_b, sel) in cases {
        let scales: Vec<u32> = (0..4)
            .map(|t| scale_register(t, ones_a))
            .chain((0..4).map(|t| scale_register(t, ones_b)))
            .collect();
        let scales_dev = DeviceBuffer::from_host(stream, &scales).map_err(text)?;
        let mut d = DeviceBuffer::<f32>::zeroed(stream, TILE_OUTPUTS).map_err(text)?;
        stream.synchronize().map_err(text)?;
        kernels
            .fp8_fragment(stream, kind, &a_dev, &b_dev, &scales_dev, sel, &mut d)
            .map_err(text)?;
        let got: Vec<f64> = d
            .to_host_vec(stream)
            .map_err(text)?
            .into_iter()
            .map(f64::from)
            .collect();
        stream.synchronize().map_err(text)?;
        let (ea, eb) = scale_exponents(sel, ones_a, ones_b);
        let want: Vec<f64> = (0..TILE_OUTPUTS)
            .map(|i| plain[i] * 2f64.powi(ea[i / MMA_N] + eb[i % MMA_N]))
            .collect();
        let what = format!(
            "mma_probe_fp8 fragment {}, integers in [-{MAX_ABS}, {MAX_ABS}], scales {}{}",
            kind.as_str(),
            match (ones_a, ones_b) {
                (true, true) => "1",
                (false, true) => "of A",
                (true, false) => "of B",
                (false, false) => "of A and B",
            },
            if sel == zero {
                String::new()
            } else {
                format!(", {sel:?}")
            }
        );
        if let Err(e) = expect_pass(&what, &got, &want, &|_| 0.0) {
            print_observed(&what, &got, &plain);
            return Err(e);
        }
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
    fn scales_are_distinct_powers_of_two_by_group_and_byte() {
        let mut seen = std::collections::BTreeSet::new();
        for t in 0..4 {
            for (byte, code) in scale_register(t, false)
                .to_le_bytes()
                .into_iter()
                .enumerate()
            {
                assert_eq!(i32::from(code) - 127, scale_exponent(t, byte));
                assert!(seen.insert(code));
            }
        }
        assert_eq!(scale_register(2, true), UE8M0_ONE);
        // The largest scaled sum stays an FP32 integer far from overflow: 2^11 · 2^7 · 2^7.
        assert!((FP8_MMA_K as u32 * MAX_ABS * MAX_ABS) << 14 <= 1 << 25);
        let s = ScaleSelectors {
            byte_a: 1,
            thread_a: 1,
            byte_b: 2,
            thread_b: 3,
        };
        let (a, b) = scale_exponents(s, false, false);
        assert_eq!(
            (a[0], a[8], b[5]),
            (
                scale_exponent(2, 1),
                scale_exponent(3, 1),
                scale_exponent(3, 2)
            )
        );
        assert_eq!(
            scale_exponents(s, true, true),
            (vec![0; MMA_M], vec![0; MMA_N])
        );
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
