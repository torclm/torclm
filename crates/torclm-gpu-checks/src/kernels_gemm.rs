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
//! host. `kernels_gemm_mma` uses these pieces.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::Bf16;
use torclm_kernels::gemm::{self, GemmKernels, accumulation_depth};
use torclm_reference::bf16;
use torclm_reference::compare::bounds;
use torclm_reference::ops::matmul_t;

use crate::checks::Check;
use crate::kernels_rows::{ceiling_gb_s, text, zeroed};
use crate::kit::{bench, exact_in_fp32, expect_pass, expect_planted, random_bf16, small_integers};
use crate::kit::{download, upload};

/// Above this many multiply-adds the float64 reference is sampled.
const FULL_REFERENCE_LIMIT: usize = 1 << 31;
/// Above this many weight values the reference is sampled too, whatever `m` is: the whole weight
/// in float64 would be 1 GiB (`lm_head`, with 622 million values, would be 5 GiB), and the
/// machine that runs the checks is shared; `lm_head` at one row is streamed instead (below).
const FULL_WEIGHT_LIMIT: usize = 1 << 27;
/// Rows and columns sampled besides the first and the last.
const SAMPLED_ROWS_BETWEEN: usize = 30;
pub(crate) const SAMPLED_COLUMNS_BETWEEN: usize = 126;
/// Values generated and converted at a time, so no float64 copy of a big matrix exists.
pub(crate) const CHUNK_VALUES: usize = 1 << 22;

/// A layer's projections as `(n, k)`: query/output, key and value, gate and up, down.
pub(crate) const PROJECTIONS: [(usize, usize); 4] =
    [(4096, 4096), (1024, 4096), (12288, 4096), (4096, 12288)];
/// `lm_head`: the vocabulary by the hidden size.
pub(crate) const LM_HEAD: (usize, usize) = (151_936, 4096);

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

/// Values of `0..len` for sampling: 0, `len - 1` and `between` evenly spaced values in
/// between, ascending, without repeats.
pub(crate) fn sample(len: usize, between: usize) -> Vec<usize> {
    let mut picks = vec![0, len - 1];
    picks.extend((1..=between).map(|i| i * (len - 1) / (between + 1)));
    picks.sort_unstable();
    picks.dedup();
    picks
}

/// Which rows of a matrix are kept in float64.
pub(crate) enum Keep {
    All,
    Rows(Vec<usize>),
}

/// A `rows x cols` matrix of BF16-exact values in `[-scale, scale]`, on the device, with some of
/// its rows (all of them, or the sampled ones) in float64 on the host. `on_chunk` sees each
/// generated chunk of whole rows before it is dropped, which is how a matrix too big for float64
/// is still checked in full.
pub(crate) struct Mat {
    pub(crate) cols: usize,
    pub(crate) device: DeviceBuffer<Bf16>,
    /// The kept rows, ascending, and their values one row after the other.
    kept: Vec<usize>,
    pub(crate) values: Vec<f64>,
}

impl Mat {
    pub(crate) fn random(
        gpu: &Gpu,
        seed: u64,
        rows: usize,
        cols: usize,
        scale: f64,
        keep: Keep,
        mut on_chunk: impl FnMut(&[f64]),
    ) -> Result<Self, String> {
        let kept = match keep {
            Keep::All => (0..rows).collect(),
            Keep::Rows(rows) => rows,
        };
        let chunk_rows = (CHUNK_VALUES / cols).max(1);
        let mut host = Vec::with_capacity(rows * cols);
        let mut values = Vec::with_capacity(kept.len() * cols);
        for (chunk, first) in (0..rows).step_by(chunk_rows).enumerate() {
            let last = (first + chunk_rows).min(rows);
            let fresh = random_bf16(
                seed.wrapping_mul(1_000_003).wrapping_add(chunk as u64),
                (last - first) * cols,
                scale,
            );
            // A BF16-exact value converts to FP32 and to BF16 without a change.
            host.extend(fresh.iter().map(|&v| Bf16::from_f32(v as f32)));
            on_chunk(&fresh);
            for row in first..last {
                if kept.binary_search(&row).is_ok() {
                    values.extend_from_slice(&fresh[(row - first) * cols..][..cols]);
                }
            }
        }
        let device = DeviceBuffer::from_host(gpu.stream(), &host).map_err(text)?;
        gpu.stream().synchronize().map_err(text)?;
        Ok(Self {
            cols,
            device,
            kept,
            values,
        })
    }

    /// The float64 values of the given rows, one after the other; they must be kept ones.
    fn rows(&self, rows: &[usize]) -> Vec<f64> {
        rows.iter()
            .flat_map(|r| {
                let at = self.kept.binary_search(r).expect("a row that was kept");
                self.values[at * self.cols..][..self.cols].iter().copied()
            })
            .collect()
    }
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

/// The rows of `x` and columns of `y` (rows of `w`) a comparison covers.
pub(crate) struct Plan {
    pub(crate) full: bool,
    pub(crate) rows: Vec<usize>,
    pub(crate) columns: Vec<usize>,
}

impl Plan {
    pub(crate) fn new(m: usize, n: usize, k: usize) -> Self {
        let full = m * n * k <= FULL_REFERENCE_LIMIT && n * k <= FULL_WEIGHT_LIMIT;
        if full {
            Self {
                full,
                rows: (0..m).collect(),
                columns: (0..n).collect(),
            }
        } else {
            Self {
                full,
                rows: sample(m, SAMPLED_ROWS_BETWEEN),
                columns: sample(n, SAMPLED_COLUMNS_BETWEEN),
            }
        }
    }

    pub(crate) fn keep_x(&self) -> Keep {
        if self.full {
            Keep::All
        } else {
            Keep::Rows(self.rows.clone())
        }
    }
}

/// What a comparison needs, for the outputs of a plan in its order (row, then column).
pub(crate) struct Outputs {
    /// The kernel's outputs.
    pub(crate) got: Vec<f64>,
    /// The float64 reference.
    pub(crate) want: Vec<f64>,
    /// Each output's sum of the magnitudes of its products.
    pub(crate) sum_abs: Vec<f64>,
}

/// The float64 reference over the plan and the kernel's outputs at the same places.
pub(crate) fn gather(
    gpu: &Gpu,
    plan: &Plan,
    (x, w): (&Mat, &Mat),
    y: &DeviceBuffer<Bf16>,
    n: usize,
) -> Result<Outputs, String> {
    let k = x.cols;
    let (want, sum_abs) = matmul_t(
        &x.rows(&plan.rows),
        &w.rows(&plan.columns),
        plan.rows.len(),
        k,
        plan.columns.len(),
    );
    let host = y.to_host_vec(gpu.stream()).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    let got = plan
        .rows
        .iter()
        .flat_map(|&r| {
            let host = &host;
            plan.columns
                .iter()
                .map(move |&c| f64::from(host[r * n + c].to_f32()))
        })
        .collect();
    Ok(Outputs { got, want, sum_abs })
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

/// A weight of `n x k`, kept whole in float64 when any of the `ms` is compared in full, and
/// otherwise only at the sampled columns.
pub(crate) fn weight(
    gpu: &Gpu,
    seed: u64,
    n: usize,
    k: usize,
    ms: &[usize],
) -> Result<Mat, String> {
    let any_full = ms.iter().any(|&m| Plan::new(m, n, k).full);
    let keep = if any_full {
        Keep::All
    } else {
        Keep::Rows(sample(n, SAMPLED_COLUMNS_BETWEEN))
    };
    Mat::random(gpu, seed, n, k, 1.0, keep, |_| {})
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
    fn sampling_takes_the_ends_and_evenly_spaced_values() {
        let rows = sample(1143, SAMPLED_ROWS_BETWEEN);
        assert_eq!((rows[0], *rows.last().unwrap(), rows.len()), (0, 1142, 32));
        let columns = sample(4096, SAMPLED_COLUMNS_BETWEEN);
        assert_eq!(columns.len(), 128);
        assert!(columns.windows(2).all(|p| p[0] < p[1]));
        // A single row is sampled once, and a short one without repeats.
        assert_eq!(sample(1, SAMPLED_ROWS_BETWEEN), vec![0]);
        assert_eq!(sample(5, SAMPLED_ROWS_BETWEEN), vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn the_reference_is_full_up_to_two_to_the_31_and_sampled_beyond() {
        // Largest sampled shapes still cost little: 4,096 outputs of k terms.
        assert!(Plan::new(1, 12_288, 4096).full);
        assert!(Plan::new(17, 12_288, 4096).full);
        assert!(!Plan::new(1143, 4096, 4096).full);
        assert!(!Plan::new(64, LM_HEAD.0, LM_HEAD.1).full);
        // One row of lm_head is under 2^31 multiply-adds but its weight is too big to keep
        // whole in float64: `gemm_matches_cpu` streams that case.
        assert!(!Plan::new(1, LM_HEAD.0, LM_HEAD.1).full);
    }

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
