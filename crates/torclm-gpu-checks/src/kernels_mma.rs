//! Checks of the tensor-core probe (`mma_probe`): the BF16 `mma.sync` path of `mma_tile`
//! (`cp.async`, `ldmatrix`, the MMA, the accumulator store) on the device, alone, before a GEMM is
//! built on it.
//!
//! The probe computes `D[16 x 8] = A[16 x k] · B[8 x k]^T` in FP32. Random inputs are held to the
//! tensor-core bound `bounds::dot_mma_output` against the float64 reference rounded to BF16 (the
//! bound the GEMM will be held to), and the FP32 result to `bounds::dot_mma` against the exact
//! sum; integer inputs whose every partial sum FP32 holds are held to zero; a layout check puts a
//! distinct value at every `(row, k)` of `A` and of `B`. Two faults are planted through the same
//! comparator: the two `B` fragment registers swapped, and the last step of 16 skipped. How the
//! GB10's tensor cores round is printed case by case, with a verdict on the bound's premise
//! (each case within `dot_mma`, and a model of aligned, truncated sums explains them all); the
//! BF16 MMA peak is information only.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::mma_probe::{
    self, MmaProbeKernels, PEAK_BLOCKS_PER_SM, PEAK_CHAINS, PEAK_THREADS, Plant, TILE_OUTPUTS,
};
use torclm_kernels::mma_tile::{MMA_K, MMA_M, MMA_N};
use torclm_reference::compare::bounds;
use torclm_reference::ops::matmul_t;

use crate::checks::Check;
use crate::kernels_rows::text;
use crate::kit::{
    exact_in_fp32, expect_pass, expect_planted, random_bf16, small_integers, time_median, upload,
};

/// Every check of the probe, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        ("mma_fragment_matches_cpu", mma_fragment_matches_cpu),
        (
            "mma_fragment_exact_small_integers",
            mma_fragment_exact_small_integers,
        ),
        ("mma_fragment_layout", mma_fragment_layout),
        ("mma_rounding_mode", mma_rounding_mode),
        ("mma_peak", mma_peak),
    ]
}

fn load(gpu: &Gpu) -> Result<MmaProbeKernels, String> {
    MmaProbeKernels::load(gpu.context()).map_err(text)
}

/// Runs the probe on `a` (`16 x k`) and `b` (`8 x k`), BF16-exact values, and returns `D` (128
/// values, row-major) as float64.
fn run(
    gpu: &Gpu,
    kernels: &MmaProbeKernels,
    a: &[f64],
    b: &[f64],
    k: usize,
    plant: Plant,
) -> Result<Vec<f64>, String> {
    let (a, b) = (upload(gpu, a)?, upload(gpu, b)?);
    let mut d = DeviceBuffer::<f32>::zeroed(gpu.stream(), TILE_OUTPUTS).map_err(text)?;
    kernels
        .fragment(gpu.stream(), &a, &b, k, plant, &mut d)
        .map_err(text)?;
    let host = d.to_host_vec(gpu.stream()).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(host.into_iter().map(f64::from).collect())
}

/// What the probe computes with `plant`, in float64 (exact for these inputs to far below any
/// bound): `D[r][c]` = the sum over the steps run of `a[r][j] · b[c][j']`, `j'` = `j` except that
/// `SwapB` exchanges the halves 0-7 and 8-15 of each step. Also the sum of the magnitudes of the
/// products of the true result.
fn model(a: &[f64], b: &[f64], k: usize, plant: Plant) -> (Vec<f64>, Vec<f64>) {
    let steps = match plant {
        Plant::SkipLastK => k / MMA_K - 1,
        Plant::None | Plant::SwapB => k / MMA_K,
    };
    let mut d = Vec::with_capacity(TILE_OUTPUTS);
    let mut sum_abs = Vec::with_capacity(TILE_OUTPUTS);
    for r in 0..MMA_M {
        for c in 0..MMA_N {
            let (mut sum, mut abs) = (0.0, 0.0);
            for j in 0..k {
                let jb = match plant {
                    Plant::SwapB => j ^ 8,
                    Plant::None | Plant::SkipLastK => j,
                };
                if j / MMA_K < steps {
                    sum += a[r * k + j] * b[c * k + jb];
                }
                abs += (a[r * k + j] * b[c * k + j]).abs();
            }
            d.push(sum);
            sum_abs.push(abs);
        }
    }
    (d, sum_abs)
}

fn mma_fragment_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    for (seed, k) in [(1u64, 16usize), (2, 64), (3, 4096)] {
        let a = random_bf16(seed * 2, MMA_M * k, 1.0);
        let b = random_bf16(seed * 2 + 1, MMA_N * k, 1.0);
        // The reference the GEMM is held to: the float64 sum rounded to BF16 once.
        let (want, sum_abs) = matmul_t(&a, &b, MMA_M, k, MMA_N);
        let output = |i: usize| bounds::dot_mma_output(want[i], k, sum_abs[i]);
        let got = run(gpu, &kernels, &a, &b, k, Plant::None)?;
        expect_pass(&format!("mma fragment k {k}"), &got, &want, &output)?;
        // The FP32 result itself, against the exact sum, within the accumulation bound alone.
        let (exact, _) = model(&a, &b, k, Plant::None);
        expect_pass(
            &format!("mma fragment k {k}, FP32 against the exact sum"),
            &got,
            &exact,
            &|i| bounds::dot_mma(k, sum_abs[i]),
        )?;

        // The planted fault: the B fragment registers swapped. The comparison must fail at the
        // first output the swap moves past its bound.
        let (swapped, _) = model(&a, &b, k, Plant::SwapB);
        let first = (0..TILE_OUTPUTS)
            .find(|&i| (swapped[i] - want[i]).abs() > output(i))
            .ok_or(format!("k {k}: the swap moves no output past its bound"))?;
        let got = run(gpu, &kernels, &a, &b, k, Plant::SwapB)?;
        expect_planted(
            &format!("mma fragment k {k}, B registers swapped"),
            &got,
            &want,
            &output,
            &|i| i == first,
        )?;
    }
    Ok(())
}

fn mma_fragment_exact_small_integers(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let (k, max_abs) = (4096, 63);
    // 4096 · 63^2 = 16,257,024 < 2^24: every partial sum, in any order and whatever the
    // alignment truncates (nothing below 1), is an integer FP32 holds.
    if !exact_in_fp32(k, max_abs) {
        return Err("4096 · 63^2 should be below 2^24".into());
    }
    let kernels = load(gpu)?;
    let a = small_integers(21, MMA_M * k, max_abs);
    let b = small_integers(22, MMA_N * k, max_abs);
    let (exact, _) = model(&a, &b, k, Plant::None);
    let got = run(gpu, &kernels, &a, &b, k, Plant::None)?;
    expect_pass("mma exact integers k 4096", &got, &exact, &|_| 0.0)?;

    // The planted fault: the last step skipped. Output 0 must be the first to fail.
    let (skipped, _) = model(&a, &b, k, Plant::SkipLastK);
    if skipped[0] == exact[0] {
        return Err("the last step adds nothing to output 0 with these inputs".into());
    }
    let got = run(gpu, &kernels, &a, &b, k, Plant::SkipLastK)?;
    expect_planted(
        "mma exact integers k 4096, last step skipped",
        &got,
        &exact,
        &|_| 0.0,
        &|i| i == 0,
    )
}

/// The value at `(row, j)` of a `rows x 16` source in the layout check: `row · 16 + j + 1`, all
/// distinct integers from 1 to 256, all BF16 values.
fn tag(row: usize, j: usize) -> f64 {
    (row * MMA_K + j + 1) as f64
}

/// `rows x 16` with a 1 at `(row, sel(row))` and zeros elsewhere.
fn selector(rows: usize, sel: impl Fn(usize) -> usize) -> Vec<f64> {
    (0..rows * MMA_K)
        .map(|i| f64::from(u8::from(i % MMA_K == sel(i / MMA_K))))
        .collect()
}

/// Where each output came from, for the layout table: `(row, j)` of the tagged source, or `?`.
fn source(value: f64) -> String {
    if (1.0..=256.0).contains(&value) && value.fract() == 0.0 {
        let i = value as usize - 1;
        format!("({:2},{:2})", i / MMA_K, i % MMA_K)
    } else {
        format!("{value:>7}")
    }
}

fn mma_fragment_layout(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let tagged_a: Vec<f64> = (0..MMA_M * MMA_K)
        .map(|i| tag(i / MMA_K, i % MMA_K))
        .collect();
    let tagged_b: Vec<f64> = (0..MMA_N * MMA_K)
        .map(|i| tag(i / MMA_K, i % MMA_K))
        .collect();
    // D[r][c] = A[r][c], then A[r][c + 8]: every (row, k) of A lands at a known place; then
    // D[r][c] = B[c][r]: every (column, k) of B does.
    let cases = [
        ("A, k 0-7", tagged_a.clone(), selector(MMA_N, |c| c)),
        ("A, k 8-15", tagged_a, selector(MMA_N, |c| c + 8)),
        ("B, k 0-15", selector(MMA_M, |r| r), tagged_b),
    ];
    for (what, a, b) in cases {
        let (want, _) = model(&a, &b, MMA_K, Plant::None);
        let got = run(gpu, &kernels, &a, &b, MMA_K, Plant::None)?;
        if let Err(e) = expect_pass(&format!("mma layout {what}"), &got, &want, &|_| 0.0) {
            println!("INFO mma layout {what}: (row, k) of the source of each output, row by row");
            for r in 0..MMA_M {
                let row: Vec<String> = (0..MMA_N).map(|c| source(got[r * MMA_N + c])).collect();
                let expected: Vec<String> =
                    (0..MMA_N).map(|c| source(want[r * MMA_N + c])).collect();
                println!(
                    "INFO   D row {r:2}: got {}  want {}",
                    row.join(" "),
                    expected.join(" ")
                );
            }
            return Err(e);
        }
    }
    Ok(())
}

/// The cases of the rounding probe: the 32 values of `k` of one row of `A` (`B` is all ones, so
/// `D[r][0]` is the sum of row `r`), and what they show.
fn rounding_cases() -> Vec<(&'static str, Vec<f64>)> {
    let t = 2f64.powi(-25);
    let row = |first: &[(usize, f64)]| {
        let mut v = vec![0.0; 2 * MMA_K];
        for &(j, x) in first {
            v[j] = x;
        }
        v
    };
    let tiny = |from: usize, x: f64| (from..from + 15).map(move |j| (j, x));
    vec![
        (
            "1 + 15 · 2^-25",
            row(&[(0, 1.0)].into_iter().chain(tiny(1, t)).collect::<Vec<_>>()),
        ),
        (
            "-1 - 15 · 2^-25",
            row(&[(0, -1.0)]
                .into_iter()
                .chain(tiny(1, -t))
                .collect::<Vec<_>>()),
        ),
        (
            "1 - 15 · 2^-25",
            row(&[(0, 1.0)]
                .into_iter()
                .chain(tiny(1, -t))
                .collect::<Vec<_>>()),
        ),
        (
            "15 · 2^-25 then 1, one step",
            row(&tiny(0, t).chain([(15, 1.0)]).collect::<Vec<_>>()),
        ),
        (
            "1 + 3 · 2^-24",
            row(&[(0, 1.0), (1, 2.0 * t), (2, 2.0 * t), (3, 2.0 * t)]),
        ),
        (
            "1, then 15 · 2^-25 the next step",
            row(&[(0, 1.0)]
                .into_iter()
                .chain(tiny(16, t))
                .collect::<Vec<_>>()),
        ),
        (
            "15 · 2^-25, then 1 the next step",
            row(&tiny(0, t).chain([(16, 1.0)]).collect::<Vec<_>>()),
        ),
        // Terms below 2 extra bits but within 3, which also tell blocks of 4 from larger ones.
        (
            "1 + 15 · 2^-26",
            row(&[(0, 1.0)]
                .into_iter()
                .chain(tiny(1, t / 2.0))
                .collect::<Vec<_>>()),
        ),
    ]
}

/// `x` rounded to FP32 toward zero.
fn f32_toward_zero(x: f64) -> f64 {
    let r = x as f32;
    if f64::from(r).abs() > x.abs() {
        f64::from(f32::from_bits(r.to_bits() - 1))
    } else {
        f64::from(r)
    }
}

/// A model of an MMA chain over one row: each step's 16 products are added `block` at a time to
/// the accumulator; within a block every term is truncated (toward zero) below `2^(e - 23 -
/// extra)`, `e` the exponent of the largest, and the sum is truncated to FP32. `None` for `block`
/// is round to nearest: the exact sum of each step rounded once.
fn mma_model(row: &[f64], block: Option<usize>, extra: i32) -> f64 {
    let mut c = 0.0f64;
    for step in row.chunks(MMA_K) {
        match block {
            None => c = f64::from((c + step.iter().sum::<f64>()) as f32),
            Some(b) => {
                for part in step.chunks(b) {
                    let terms: Vec<f64> = std::iter::once(c).chain(part.iter().copied()).collect();
                    let largest = terms.iter().fold(0.0f64, |m, t| m.max(t.abs()));
                    if largest == 0.0 {
                        continue;
                    }
                    let quantum = 2f64.powi(largest.log2().floor() as i32 - 23 - extra);
                    let sum: f64 = terms.iter().map(|t| (t / quantum).trunc() * quantum).sum();
                    c = f32_toward_zero(sum);
                }
            }
        }
    }
    c
}

fn mma_rounding_mode(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let k = 2 * MMA_K;
    let cases = rounding_cases();
    let mut a = vec![0.0; MMA_M * k];
    for (r, (_, row)) in cases.iter().enumerate() {
        a[r * k..(r + 1) * k].copy_from_slice(row);
    }
    let b = vec![1.0; MMA_N * k];
    let got = run(gpu, &kernels, &a, &b, k, Plant::None)?;
    let mut models: Vec<(String, Option<usize>, i32)> =
        vec![("round to nearest".to_string(), None, 0)];
    for block in [16, 8, 4] {
        for extra in 0..=3 {
            models.push((
                format!("aligned and truncated, {block} products a block, {extra} extra bits"),
                Some(block),
                extra,
            ));
        }
    }
    let ulp = 2f64.powi(-23);
    let mut matching = vec![true; models.len()];
    let mut outside = Vec::new();
    for (r, (what, row)) in cases.iter().enumerate() {
        let observed = got[r * MMA_N];
        if !observed.is_finite() {
            return Err(format!("{what}: the MMA returned {observed}"));
        }
        let exact: f64 = row.iter().sum();
        // The premise of the bound: every case within `dot_mma` of the exact sum (B is all ones,
        // so the products are the row's values).
        let sum_abs: f64 = row.iter().map(|x| x.abs()).sum();
        if (observed - exact).abs() > bounds::dot_mma(k, sum_abs) {
            outside.push(*what);
        }
        println!(
            "INFO mma rounding {what}: got {observed:+.10} ({:+} ulp from the exact sum, FP32 \
             nearest {:+}, toward zero {:+})",
            (observed - exact) / ulp,
            (f64::from(exact as f32) - exact) / ulp,
            (f32_toward_zero(exact) - exact) / ulp,
        );
        for (m, (_, block, extra)) in models.iter().enumerate() {
            matching[m] &= mma_model(row, *block, *extra) == observed;
        }
    }
    let names: Vec<&str> = models
        .iter()
        .zip(&matching)
        .filter(|(_, ok)| **ok)
        .map(|((name, _, _), _)| name.as_str())
        .collect();
    println!(
        "INFO mma rounding: the GB10 matches {}",
        if names.is_empty() {
            "none of the models".to_string()
        } else {
            names.join("; ")
        }
    );
    // The verdict: the bound assumes aligned and truncated (or rounded) sums keeping at least
    // FP32's bits; every case must be within it, and one of those models must explain them all.
    if !outside.is_empty() {
        return Err(format!(
            "outside dot_mma(32, sum_abs): {}",
            outside.join(", ")
        ));
    }
    if names.is_empty() {
        return Err("no model of the bound's premise explains every case".into());
    }
    println!(
        "INFO mma rounding verdict: all {} cases within dot_mma(32, sum_abs), {} of {} models \
         match",
        cases.len(),
        names.len(),
        models.len()
    );
    Ok(())
}

fn mma_peak(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    /// Rounds of 8 MMAs per warp in one run.
    const ITERATIONS: u32 = 1024;
    let kernels = load(gpu)?;
    let threads = gpu.info().sm_count * PEAK_BLOCKS_PER_SM * PEAK_THREADS;
    let stream = gpu.stream();
    let mut out = DeviceBuffer::<f32>::zeroed(stream, threads as usize).map_err(text)?;
    let micros = time_median("mma_peak", &mut || {
        kernels.peak(stream, ITERATIONS, &mut out)?;
        stream
            .synchronize()
            .map_err(torclm_gpu::GpuError::driver("waiting for a benchmark run"))
    })?;
    let sums = out.to_host_vec(stream).map_err(text)?;
    stream.synchronize().map_err(text)?;
    if !sums.iter().all(|s| s.is_finite() && *s > 0.0) {
        return Err("a checksum is not a positive finite value".into());
    }
    let flop = mma_probe::peak_flop(threads, ITERATIONS);
    let tflop_s = flop as f64 / (micros * 1e-6) / 1e12;
    println!(
        "INFO bench mma_peak: {tflop_s:.1} TFLOP/s (dense BF16, FP32 accumulate, mma.sync \
         m16n8k16, 4,096 FLOP an MMA; {} warps with {PEAK_CHAINS} MMAs in flight each, \
         {micros:.0} µs a run, median of 20 after 2 warm-ups)",
        threads / 32
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_swaps_and_skips_as_planted() {
        let k = 32;
        let a = random_bf16(5, MMA_M * k, 1.0);
        let b = random_bf16(6, MMA_N * k, 1.0);
        let (want, sum_abs) = model(&a, &b, k, Plant::None);
        let (reference, ref_abs) = matmul_t(&a, &b, MMA_M, k, MMA_N);
        for i in 0..TILE_OUTPUTS {
            assert_eq!(torclm_reference::bf16::round(want[i]), reference[i]);
            assert!((sum_abs[i] - ref_abs[i]).abs() <= 1e-12 * ref_abs[i]);
        }
        // Skipping the last step leaves exactly the first step's sum.
        let (skipped, _) = model(&a, &b, k, Plant::SkipLastK);
        let first_step: f64 = (0..MMA_K).map(|j| a[j] * b[j]).sum();
        assert_eq!(skipped[0], first_step);
        assert_ne!(skipped[0], want[0]);
        // A swap with B constant within each half changes nothing: B's halves are swapped.
        let b_even = vec![1.0; MMA_N * k];
        assert_eq!(
            model(&a, &b_even, k, Plant::SwapB).0,
            model(&a, &b_even, k, Plant::None).0
        );
    }

    #[test]
    fn rounding_models_tell_the_cases_apart() {
        let cases = rounding_cases();
        let ulp = 2f64.powi(-23);
        // 1 + 15 · 2^-25 = 1 + 3.75 ulp: nearest gives 4 ulp, truncation without extra bits
        // drops every small term, with 2 or more extra bits it keeps them and truncates to 3.
        let row = &cases[0].1;
        assert_eq!(mma_model(row, None, 0), 1.0 + 4.0 * ulp);
        assert_eq!(mma_model(row, Some(16), 0), 1.0);
        assert_eq!(mma_model(row, Some(16), 2), 1.0 + 3.0 * ulp);
        assert_eq!(f32_toward_zero(1.0 + 3.75 * ulp), 1.0 + 3.0 * ulp);
        // 1 + 15 · 2^-26 = 1 + 1.875 ulp: the small terms are kept only with 3 extra bits, and
        // add up to an ulp only in blocks of 8 or more (a block of 4 adds 0.5 ulp, truncated).
        let row = &cases[7].1;
        assert_eq!(mma_model(row, Some(16), 2), 1.0);
        assert_eq!(mma_model(row, Some(16), 3), 1.0 + ulp);
        assert_eq!(mma_model(row, Some(8), 3), 1.0 + ulp);
        assert_eq!(mma_model(row, Some(4), 3), 1.0);
        assert_eq!(f32_toward_zero(-1.0 - 3.75 * ulp), -1.0 - 3.0 * ulp);
        assert!(cases.len() <= MMA_M);
        assert!(cases.iter().all(|(_, r)| r.len() == 2 * MMA_K));
    }

    #[test]
    fn layout_tags_are_distinct_bf16_integers() {
        let mut seen = std::collections::BTreeSet::new();
        for r in 0..MMA_M {
            for j in 0..MMA_K {
                let v = tag(r, j);
                assert!(torclm_reference::bf16::is_exact(v));
                assert!(seen.insert(v as u32));
            }
        }
        assert_eq!(source(tag(3, 9)), "( 3, 9)");
    }
}
