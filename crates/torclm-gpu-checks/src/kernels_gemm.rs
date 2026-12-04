//! Checks of `gemm_reference`: `y = x . w^T`, BF16 in, FP32 accumulation, BF16 out.
//!
//! Run over the five projections of the served model and `lm_head` at the row counts of prefill, plus
//! edge sizes (rows and columns that are not a multiple of the 16 x 16 tile, a `k` that is not a
//! multiple of the 16-value step). Each result is compared with the float64 reference
//! (`ops::matmul_t`) through the kit's comparator and `bounds::dot_output` with the kernel's own
//! accumulation depth (`gemm::accumulation_depth`, the serial chain of `k`).
//!
//! A product of that size has a float64 reference that costs `m * n * k` multiply-adds, so when
//! that is above 2^31 (or the weight alone is above 2^27 values) the check compares sampled
//! outputs instead: rows 0 and `m - 1` and 30 evenly spaced rows, columns 0 and `n - 1` and 126
//! evenly spaced columns (32 x 128 = 4,096 outputs, every one a full float64 dot product over
//! `k`). Only those rows of `x` and columns of `w` (rows of `w`, which is `[out, in]`) are kept
//! in float64, so `lm_head` (151,936 x 4,096, 1.2 GB in BF16) never exists as float64 on the
//! host. Those pieces are in `gemm_inputs`, shared with `kernels_gemm_mma`.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::Bf16;
use torclm_kernels::gemm::{self, GemmKernels, accumulation_depth};
use torclm_reference::bf16;
use torclm_reference::compare::bounds;
use torclm_reference::ops::matmul_t;

use crate::checks::Check;
use crate::gemm_inputs::{
    Keep, LM_HEAD, Mat, Outputs, PROJECTIONS, Plan, SAMPLED_COLUMNS_BETWEEN, gather, sample, weight,
};
use crate::kernels_rows::{ceiling_gb_s, text, zeroed};
use crate::kit::{bench, exact_in_fp32, expect_pass, expect_planted, random_bf16, small_integers};
use crate::kit::{download, upload};

/// Every check of the GEMM, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        ("gemm_matches_cpu", gemm_matches_cpu),
        ("gemm_exact_inputs", gemm_exact_inputs),
        ("gemm_planted_weight", gemm_planted_weight),
        (
            "gemm_refuses_k_not_multiple_of_8",
            gemm_refuses_k_not_multiple_of_8,
        ),
        ("gemm_refuses_bad_shapes", gemm_refuses_bad_shapes),
        ("gemm_bench", gemm_bench),
    ]
}

/// Runs `y = x . w^T` and returns the device output.
fn run(
    gpu: &Gpu,
    kernels: &GemmKernels,
    x: &Mat,
    w: &Mat,
    m: usize,
) -> Result<DeviceBuffer<Bf16>, String> {
    let (n, k) = (w.device.len() / w.cols, w.cols);
    let mut y = zeroed(gpu, m * n)?;
    kernels
        .matmul_t(gpu.stream(), &x.device, &w.device, m, n, k, &mut y)
        .map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(y)
}

/// One shape against the float64 reference.
fn check_shape(
    gpu: &Gpu,
    kernels: &GemmKernels,
    w: &Mat,
    m: usize,
    seed: u64,
) -> Result<(), String> {
    let (n, k) = (w.device.len() / w.cols, w.cols);
    let plan = Plan::new(m, n, k);
    let x = Mat::random(gpu, seed, m, k, 1.0, plan.keep_x(), |_| {})?;
    let y = run(gpu, kernels, &x, w, m)?;
    let Outputs { got, want, sum_abs } = gather(gpu, &plan, (&x, w), &y, n)?;
    let how = if plan.full { "all" } else { "sampled" };
    expect_pass(
        &format!("gemm m {m} n {n} k {k} ({how} {} outputs)", got.len()),
        &got,
        &want,
        &|i| bounds::dot_output(want[i], accumulation_depth(k), sum_abs[i]),
    )
    .map(drop)
}

fn gemm_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = GemmKernels::load(gpu.context()).map_err(text)?;
    let mut seed = 10;
    let mut seeds = || {
        seed += 2;
        seed
    };
    let prefill = [1usize, 17, 1143, 4096];
    for (n, k) in PROJECTIONS {
        let w = weight(gpu, seeds(), n, k, &prefill)?;
        for m in prefill {
            check_shape(gpu, &kernels, &w, m, seeds())?;
        }
    }
    // lm_head at m = 1 is checked in full, every column, with the weight streamed: each chunk of
    // rows of `w` is multiplied by the one row of `x` in float64 as it is generated, then dropped.
    let (n, k) = LM_HEAD;
    let x = Mat::random(gpu, seeds(), 1, k, 1.0, Keep::All, |_| {})?;
    let (mut want, mut sum_abs) = (Vec::with_capacity(n), Vec::with_capacity(n));
    let w = Mat::random(
        gpu,
        seeds(),
        n,
        k,
        1.0,
        Keep::Rows(sample(n, SAMPLED_COLUMNS_BETWEEN)),
        |chunk| {
            let (y, abs) = matmul_t(&x.values, chunk, 1, k, chunk.len() / k);
            want.extend(y);
            sum_abs.extend(abs);
        },
    )?;
    let y = run(gpu, &kernels, &x, &w, 1)?;
    let got = download(gpu, &y)?;
    expect_pass(
        &format!("gemm m 1 n {n} k {k} (all {n} outputs, weight streamed)"),
        &got,
        &want,
        &|i| bounds::dot_output(want[i], accumulation_depth(k), sum_abs[i]),
    )?;
    // The same weight at 17 and 64 rows, sampled.
    for m in [17usize, 64] {
        check_shape(gpu, &kernels, &w, m, seeds())?;
    }
    drop(w);
    // Edges: rows, columns and k off the tile (k 4104 ends on a half step), the smallest k, and
    // one output.
    for (m, n, k) in [
        (17, 33, 4104),
        (5, 7, 8),
        (1, 1, 8),
        (16, 16, 16),
        (31, 15, 24),
    ] {
        let w = weight(gpu, seeds(), n, k, &[m])?;
        check_shape(gpu, &kernels, &w, m, seeds())?;
    }
    Ok(())
}

/// The exact-input case: integers up to 32 with `k` up to 12,288 keep every product and every
/// partial sum below 2^24, so FP32 adds them without a rounding in any order and the output must
/// equal the BF16 rounding of the exact sum, bound zero. A K tile dropped or added twice moves
/// the sum by 16 products, which the random case's bound at this `k` would let pass.
fn gemm_exact_inputs(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    const MAX: u32 = 32;
    let kernels = GemmKernels::load(gpu.context()).map_err(text)?;
    for (m, n, k) in [(40usize, 200usize, 12_288usize), (17, 33, 4104), (3, 5, 8)] {
        if !exact_in_fp32(k, MAX) {
            return Err(format!(
                "k {k} is not exact in FP32 for integers up to {MAX}"
            ));
        }
        let x = small_integers(31, m * k, MAX);
        let w = small_integers(32, n * k, MAX);
        let (want, _) = matmul_t(&x, &w, m, k, n);
        let mut y = zeroed(gpu, m * n)?;
        kernels
            .matmul_t(
                gpu.stream(),
                &upload(gpu, &x)?,
                &upload(gpu, &w)?,
                m,
                n,
                k,
                &mut y,
            )
            .map_err(text)?;
        expect_pass(
            &format!("gemm exact inputs m {m} n {n} k {k}"),
            &download(gpu, &y)?,
            &want,
            &|_| bounds::exact(),
        )?;
    }
    Ok(())
}

/// The planted fault: after the reference was made from the weight, one value of the weight on
/// the device is overwritten. Only the outputs of that weight row (its column of `y`) can change,
/// and the same comparator must stop in that column.
fn gemm_planted_weight(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = GemmKernels::load(gpu.context()).map_err(text)?;
    let (m, n, k) = (17usize, 1024usize, 4096usize);
    // A value in the middle of a tile in both directions: column 777 (tile 48, lane 9), k 2053.
    let (column, j) = (777usize, 2053usize);
    let x = random_bf16(41, m * k, 1.0);
    let mut w = random_bf16(42, n * k, 1.0);
    let (want, sum_abs) = matmul_t(&x, &w, m, k, n);
    let bound = |i: usize| bounds::dot_output(want[i], accumulation_depth(k), sum_abs[i]);

    let x_device = upload(gpu, &x)?;
    let mut w_device = upload(gpu, &w)?;
    let mut y = zeroed(gpu, m * n)?;
    kernels
        .matmul_t(gpu.stream(), &x_device, &w_device, m, n, k, &mut y)
        .map_err(text)?;
    expect_pass(
        "gemm before the planted weight",
        &download(gpu, &y)?,
        &want,
        &bound,
    )?;

    w[column * k + j] = bf16::round(64.0);
    // Re-uploaded through the kit, which waits for the copy (the GB10 copy rule).
    w_device = upload(gpu, &w)?;
    kernels
        .matmul_t(gpu.stream(), &x_device, &w_device, m, n, k, &mut y)
        .map_err(text)?;
    expect_planted(
        "gemm planted weight",
        &download(gpu, &y)?,
        &want,
        &bound,
        &|i| i % n == column,
    )
}

/// `k` that is not a multiple of 8 is refused with `KernelLaunch` and nothing runs: the output
/// keeps the values it had.
fn gemm_refuses_k_not_multiple_of_8(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = GemmKernels::load(gpu.context()).map_err(text)?;
    let (m, n, k) = (17usize, 33usize, 4100usize);
    let x = upload(gpu, &random_bf16(51, m * k, 1.0))?;
    let w = upload(gpu, &random_bf16(52, n * k, 1.0))?;
    let sentinel = random_bf16(53, m * n, 1.0);
    let mut y = upload(gpu, &sentinel)?;
    match kernels.matmul_t(gpu.stream(), &x, &w, m, n, k, &mut y) {
        Err(GpuError::KernelLaunch { .. }) => {}
        other => {
            return Err(format!(
                "k 4100 was not refused with KernelLaunch: {other:?}"
            ));
        }
    }
    expect_pass(
        "gemm output after a refused launch",
        &download(gpu, &y)?,
        &sentinel,
        &|_| 0.0,
    )?;
    // The nearest multiple of 8 is accepted.
    kernels
        .matmul_t(gpu.stream(), &x, &w, m, n, 4096, &mut y)
        .map_err(text)?;
    gpu.stream().synchronize().map_err(text)
}

/// A zero or short size is refused before anything runs; an empty product launches nothing.
fn gemm_refuses_bad_shapes(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = GemmKernels::load(gpu.context()).map_err(text)?;
    let (m, n, k) = (4usize, 6usize, 16usize);
    let x = upload(gpu, &random_bf16(61, m * k, 1.0))?;
    let w = upload(gpu, &random_bf16(62, n * k, 1.0))?;
    let short_x = upload(gpu, &random_bf16(63, m * k - 1, 1.0))?;
    let short_w = upload(gpu, &random_bf16(64, n * k - 1, 1.0))?;
    let mut y = zeroed(gpu, m * n)?;
    let mut short_y = zeroed(gpu, m * n - 1)?;
    let refused = |what: &str, result: Result<(), GpuError>| match result {
        Err(GpuError::KernelLaunch { .. }) => Ok(()),
        other => Err(format!(
            "{what} was not refused with KernelLaunch: {other:?}"
        )),
    };
    let s = gpu.stream();
    refused("k 0", kernels.matmul_t(s, &x, &w, m, n, 0, &mut y))?;
    refused(
        "short x",
        kernels.matmul_t(s, &short_x, &w, m, n, k, &mut y),
    )?;
    refused(
        "short w",
        kernels.matmul_t(s, &x, &short_w, m, n, k, &mut y),
    )?;
    refused(
        "short y",
        kernels.matmul_t(s, &x, &w, m, n, k, &mut short_y),
    )?;
    refused(
        "more than MAX_ROWS rows",
        kernels.matmul_t(s, &x, &w, gemm::MAX_ROWS + 1, n, k, &mut y),
    )?;
    refused(
        "n * k overflows",
        kernels.matmul_t(s, &x, &w, 1, n, usize::MAX & !7, &mut y),
    )?;
    kernels.matmul_t(s, &x, &w, 0, n, k, &mut y).map_err(text)?;
    kernels.matmul_t(s, &x, &w, m, 0, k, &mut y).map_err(text)?;
    // And a valid launch still runs after all those refusals.
    kernels.matmul_t(s, &x, &w, m, n, k, &mut y).map_err(text)?;
    s.synchronize().map_err(text)
}

/// Bytes: `x` and `w` read once, `y` written once (the minimum; the kernel reads tiles several
/// times through the cache). FLOP: `2 m n k`. At prefill's 1,143 rows for each projection, and
/// the 64 rows `lm_head` is given.
fn gemm_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = GemmKernels::load(gpu.context()).map_err(text)?;
    let ceiling = ceiling_gb_s(gpu)?;
    let cases = PROJECTIONS
        .iter()
        .map(|&(n, k)| (1143, n, k))
        .chain([(64, LM_HEAD.0, LM_HEAD.1)]);
    for (m, n, k) in cases {
        let x = Mat::random(gpu, 71, m, k, 1.0, Keep::Rows(vec![]), |_| {})?;
        let w = Mat::random(gpu, 72, n, k, 1.0, Keep::Rows(vec![]), |_| {})?;
        let mut y = zeroed(gpu, m * n)?;
        let bytes = 2 * (m * k + n * k + m * n) as u64;
        bench(
            &format!("gemm_reference m {m} n {n} k {k}"),
            bytes,
            2 * (m * n * k) as u64,
            ceiling,
            &mut || {
                kernels.matmul_t(gpu.stream(), &x.device, &w.device, m, n, k, &mut y)?;
                gpu.stream()
                    .synchronize()
                    .map_err(GpuError::driver("waiting for a benchmark run"))
            },
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_exact_case_is_exact_at_the_largest_k() {
        assert!(exact_in_fp32(12_288, 32));
        assert!(!exact_in_fp32(12_288, 64));
    }

    #[test]
    fn the_depth_is_the_serial_chain() {
        assert_eq!(accumulation_depth(12_288), 12_288);
    }

    /// The exact-input case of `gemm_exact_inputs` at k 12,288 changes a lot when one K tile of
    /// 16 is dropped or counted twice, so it is the check for a wrong tile loop.
    #[test]
    fn the_exact_case_sees_a_dropped_or_doubled_k_tile() {
        let (m, n, k) = (40usize, 200usize, 12_288usize);
        let x = small_integers(31, m * k, 32);
        let w = small_integers(32, n * k, 32);
        let tile_sum = |r: usize, c: usize, t: usize| -> i64 {
            (t * 16..t * 16 + 16)
                .map(|j| (x[r * k + j] * w[c * k + j]) as i64)
                .sum()
        };
        let tiles = [0usize, 383, 767];
        let mut differ = [[0usize; 2]; 3];
        for r in 0..m {
            for c in 0..n {
                let exact: i64 = (0..k).map(|j| (x[r * k + j] * w[c * k + j]) as i64).sum();
                let want = bf16::round(exact as f64);
                for (i, &t) in tiles.iter().enumerate() {
                    let tile = tile_sum(r, c, t);
                    differ[i][0] += (bf16::round((exact - tile) as f64) != want) as usize;
                    differ[i][1] += (bf16::round((exact + tile) as f64) != want) as usize;
                }
            }
        }
        for (i, counts) in differ.iter().enumerate() {
            for (what, count) in ["dropped", "doubled"].iter().zip(counts) {
                assert!(
                    *count * 10 > m * n * 9,
                    "tile {} {what}: only {count} of {} outputs differ",
                    tiles[i],
                    m * n
                );
            }
        }
    }
}
