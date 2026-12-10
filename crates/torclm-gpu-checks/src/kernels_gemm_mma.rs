//! Checks of `gemm_mma`, the tensor-core GEMM: `y = x . w^T`, BF16 in, FP32 accumulation in the
//! tensor cores, BF16 out, `k` ascending in one accumulator, no split-K.
//!
//! - `gemm_mma_matches_cpu`: the four projections of a layer at the row counts of decode
//!   batches and prompts (both configurations: `m <= 16` small, more large), `lm_head`, and edges
//!   (columns and rows off every tile), against the float64 reference with the tensor-core
//!   bound `bounds::dot_mma_output(want, k, sum_abs)` committed before the kernel ran. As in the
//!   reference GEMM's checks, every output is compared when `m · n · k <= 2^31` (and the weight
//!   fits in float64), else 4,096 sampled ones.
//! - `gemm_mma_planted_weight`: one weight value changed after the reference; the same
//!   comparator must stop in that column, in each configuration.
//! - `gemm_mma_exact_small_integers`: integers whose every partial sum FP32 holds, bound zero,
//!   in each configuration; a planted change of `x` in the last 16 columns must fail row 0.
//! - `gemm_mma_rows_are_invariant`: seven fixed rows at the top of batches from 1 to 4,096
//!   rows, at rows 9 and 133 of a batch of 300 and at row 300 of a batch of 2,048, give
//!   bit-identical outputs across the three configurations (`down`, 4,096 x 12,288, runs on
//!   `gemm_mma_large` below 1,024 rows and on `gemm_mma_deep` from 1,024): the invariance M3's
//!   batching is built on.
//! - Refusals: `k` not a multiple of 32, `x` or `w` off a 16-byte boundary.
//! - `gemm_mma_bench` (in `bench`): TFLOP/s for prompts, GB/s for decode batches.

pub(crate) mod bench;

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::copy::buffer_prefix_to_host;
use torclm_gpu::{Arena, Gpu, GpuError, Region};
use torclm_kernels::Bf16;
use torclm_kernels::gemm_mma::GemmMmaKernels;
use torclm_reference::compare::bounds;
use torclm_reference::ops::matmul_t;

use crate::checks::Check;
use crate::gemm_inputs::{
    CHUNK_VALUES, Keep, LM_HEAD, Mat, Outputs, PROJECTIONS, Plan, SAMPLED_COLUMNS_BETWEEN, gather,
    sample, weight,
};
use crate::kernels_rows::{text, zeroed};
use crate::kit::{
    download, exact_in_fp32, expect_pass, expect_planted, random_bf16, small_integers, upload,
};

/// Every check of the tensor-core GEMM, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        ("gemm_mma_matches_cpu", gemm_mma_matches_cpu),
        ("gemm_mma_planted_weight", gemm_mma_planted_weight),
        (
            "gemm_mma_exact_small_integers",
            gemm_mma_exact_small_integers,
        ),
        ("gemm_mma_rows_are_invariant", gemm_mma_rows_are_invariant),
        ("gemm_mma_refuses_bad_k", gemm_mma_refuses_bad_k),
        ("gemm_mma_refuses_misaligned", gemm_mma_refuses_misaligned),
        ("gemm_mma_bench", bench::gemm_mma_bench),
    ]
}

/// Row counts: decode batches (1 to 16, the small configuration) and prompts (17 and up).
const ROWS: [usize; 8] = [1, 2, 7, 16, 17, 128, 1143, 2048];
/// `lm_head`'s row counts: one, a decode batch, and `MAX_LOGIT_ROWS`.
const LM_HEAD_ROWS: [usize; 3] = [1, 8, 64];

fn load(gpu: &Gpu) -> Result<GemmMmaKernels, String> {
    GemmMmaKernels::load(gpu.context()).map_err(text)
}

/// Runs `y = x . w^T` and returns the device output.
fn run(
    gpu: &Gpu,
    kernels: &GemmMmaKernels,
    x: &DeviceBuffer<Bf16>,
    w: &Mat,
    m: usize,
) -> Result<DeviceBuffer<Bf16>, String> {
    let (n, k) = (w.device.len() / w.cols, w.cols);
    let mut y = zeroed(gpu, m * n)?;
    kernels
        .matmul_t(gpu.stream(), x, &w.device, m, n, k, &mut y)
        .map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(y)
}

/// One shape against the float64 reference, with the tensor-core bound.
fn check_shape(
    gpu: &Gpu,
    kernels: &GemmMmaKernels,
    w: &Mat,
    m: usize,
    seed: u64,
) -> Result<(), String> {
    let (n, k) = (w.device.len() / w.cols, w.cols);
    let plan = Plan::new(m, n, k);
    let x = Mat::random(gpu, seed, m, k, 1.0, plan.keep_x(), |_| {})?;
    let y = run(gpu, kernels, &x.device, w, m)?;
    let Outputs { got, want, sum_abs } = gather(gpu, &plan, (&x, w), &y, n)?;
    let how = if plan.full { "all" } else { "sampled" };
    expect_pass(
        &format!("gemm_mma m {m} n {n} k {k} ({how} {} outputs)", got.len()),
        &got,
        &want,
        &|i| bounds::dot_mma_output(want[i], k, sum_abs[i]),
    )
    .map(drop)
}

fn gemm_mma_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let mut seed = 110;
    let mut seeds = || {
        seed += 2;
        seed
    };
    for (n, k) in PROJECTIONS {
        let w = weight(gpu, seeds(), n, k, &ROWS)?;
        for m in ROWS {
            check_shape(gpu, &kernels, &w, m, seeds())?;
        }
    }
    // lm_head at one row in full, every column, the weight streamed: each chunk of its rows is
    // multiplied by the one row of `x` in float64 as it is generated, then dropped.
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
    let y = run(gpu, &kernels, &x.device, &w, 1)?;
    expect_pass(
        &format!("gemm_mma m 1 n {n} k {k} (all {n} outputs, weight streamed)"),
        &download(gpu, &y)?,
        &want,
        &|i| bounds::dot_mma_output(want[i], k, sum_abs[i]),
    )?;
    for m in LM_HEAD_ROWS.into_iter().filter(|&m| m > 1) {
        check_shape(gpu, &kernels, &w, m, seeds())?;
    }
    drop(w);
    // Edges: columns off the 8-column MMA tile and the 32- and 128-column block tiles, one
    // column, rows off the 16- and 128-row tiles, the smallest k, in both configurations.
    for (m, n, k) in [
        (17, 200, 4096),
        (17, 1, 4096),
        (7, 200, 4096),
        (2, 1, 32),
        (16, 33, 32),
        (130, 33, 64),
        (300, 260, 96),
        // gemm_mma_deep (k more than twice n, 1,024 rows or more): rows off the 256-row tile,
        // columns off the 128-column tile.
        (1030, 260, 1024),
        (1024, 1, 64),
    ] {
        let w = weight(gpu, seeds(), n, k, &[m])?;
        check_shape(gpu, &kernels, &w, m, seeds())?;
    }
    Ok(())
}

/// After the reference was made from the weight, one value of the weight on the device is
/// overwritten: only that weight row's column of `y` can change, and the same comparator must
/// stop in that column. At 7 rows (small) and 17 (large).
fn gemm_mma_planted_weight(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let (n, k) = (1024usize, 4096usize);
    // A value inside a tile in both directions: column 777, k 2053.
    let (column, j) = (777usize, 2053usize);
    let w = random_bf16(142, n * k, 1.0);
    let clean = upload(gpu, &w)?;
    let mut changed = w.clone();
    changed[column * k + j] = 64.0;
    let planted = upload(gpu, &changed)?;
    // 7 rows: gemm_mma_small; 17: gemm_mma_large; 1,024 (k four times n): gemm_mma_deep.
    for m in [7usize, 17, 1024] {
        let x = random_bf16(141 + m as u64, m * k, 1.0);
        let (want, sum_abs) = matmul_t(&x, &w, m, k, n);
        let bound = |i: usize| bounds::dot_mma_output(want[i], k, sum_abs[i]);
        let x = upload(gpu, &x)?;
        let mut y = zeroed(gpu, m * n)?;
        let s = gpu.stream();
        kernels
            .matmul_t(s, &x, &clean, m, n, k, &mut y)
            .map_err(text)?;
        expect_pass(
            &format!("gemm_mma m {m} before the planted weight"),
            &download(gpu, &y)?,
            &want,
            &bound,
        )?;
        kernels
            .matmul_t(s, &x, &planted, m, n, k, &mut y)
            .map_err(text)?;
        expect_planted(
            &format!("gemm_mma m {m} planted weight"),
            &download(gpu, &y)?,
            &want,
            &bound,
            &|i| i % n == column,
        )?;
    }
    Ok(())
}

/// Integers up to 36 with `k` 12,288 keep every product and partial sum below 2^24
/// (`12288 · 36² = 15,925,248`), so the tensor cores add them without losing a bit whatever
/// they truncate, and the output must be the BF16 rounding of the exact sum: bound zero. Then
/// one value of row 0 of `x` in the last 16 columns (the last MMA step) is changed on the
/// device after the reference: row 0 must fail, which a loose bound would hide for a dropped
/// last step.
fn gemm_mma_exact_small_integers(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    const MAX: u32 = 36;
    let (n, k) = (200usize, 12_288usize);
    if !exact_in_fp32(k, MAX) {
        return Err(format!(
            "k {k} is not exact in FP32 for integers up to {MAX}"
        ));
    }
    let kernels = load(gpu)?;
    let w = small_integers(152, n * k, MAX);
    let w_device = upload(gpu, &w)?;
    for m in [7usize, 17, 1143] {
        let mut x = small_integers(151 + m as u64, m * k, MAX);
        let (want, _) = matmul_t(&x, &w, m, k, n);
        let mut y = zeroed(gpu, m * n)?;
        let s = gpu.stream();
        kernels
            .matmul_t(s, &upload(gpu, &x)?, &w_device, m, n, k, &mut y)
            .map_err(text)?;
        expect_pass(
            &format!("gemm_mma exact integers m {m} n {n} k {k}"),
            &download(gpu, &y)?,
            &want,
            &|_| bounds::exact(),
        )?;
        // The planted change: the value of row 0 at k - 7 moves to the other end of the range.
        let at = k - 7;
        x[at] = if x[at] > 0.0 {
            -f64::from(MAX)
        } else {
            f64::from(MAX)
        };
        let (moved, _) = matmul_t(&x[..k], &w, 1, k, n);
        if moved[..] == want[..n] {
            return Err(format!(
                "m {m}: the planted change moves no output of row 0"
            ));
        }
        kernels
            .matmul_t(s, &upload(gpu, &x)?, &w_device, m, n, k, &mut y)
            .map_err(text)?;
        expect_planted(
            &format!("gemm_mma exact integers m {m}, x changed in the last step"),
            &download(gpu, &y)?,
            &want,
            &|_| bounds::exact(),
            &|i| i < n,
        )?;
    }
    Ok(())
}

/// Batch sizes the invariance is checked at: around both configurations' tiles, prompt sizes,
/// and the step budget's 2,048 and twice it.
pub(crate) const INVARIANT_ROWS: [usize; 10] = [1, 2, 7, 16, 17, 128, 1023, 1024, 2048, 4096];
/// The fixed rows placed in every batch.
pub(crate) const FIXED_ROWS: usize = 7;
/// Where else the fixed rows are placed, inside one batch of [`OFFSET_BATCH`] rows: at row 9
/// (rows 9 to 15: the second half of a 16-row MMA tile, fragment registers a1 and a3) and at
/// row 133 (the second 128-row tile, another block).
pub(crate) const OFFSETS: [usize; 2] = [9, 133];
pub(crate) const OFFSET_BATCH: usize = 300;
/// And at row 300 of a batch of 2,048 (the second 256-row tile of `gemm_mma_deep`, for the
/// deep product; `gemm_mma_large`'s third 128-row tile otherwise).
pub(crate) const DEEP_OFFSET: (usize, usize) = (2048, 300);

/// `m x k` BF16 values on the device: random rows from `seed`, generated a chunk at a time (no
/// float64 copy of a big batch), with the `fixed` rows written from row `at` (as many as fit).
pub(crate) fn batch(
    gpu: &Gpu,
    fixed: &[Bf16],
    m: usize,
    k: usize,
    seed: u64,
    at: usize,
) -> Result<DeviceBuffer<Bf16>, String> {
    let mut host: Vec<Bf16> = Vec::with_capacity(m * k);
    let mut chunk = 0;
    while host.len() < m * k {
        let len = CHUNK_VALUES.min(m * k - host.len());
        let fresh = random_bf16(seed.wrapping_mul(1_000_003).wrapping_add(chunk), len, 1.0);
        host.extend(fresh.iter().map(|&v| Bf16::from_f32(v as f32)));
        chunk += 1;
    }
    let start = (at * k).min(m * k);
    let len = fixed.len().min(m * k - start);
    host[start..start + len].copy_from_slice(&fixed[..len]);
    let device = DeviceBuffer::from_host(gpu.stream(), &host).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(device)
}

/// Seven fixed rows of `x` at the top of batches of every size, and at rows 9 and 133 of a batch
/// of 300: their outputs must have the same bits in every placement (the first `m` of them when
/// `m < 7`), for every served shape. A result that depended on the tile a row fell in, its place
/// in the tile, the configuration (16 rows against 17), or the rows beside it would differ here.
fn gemm_mma_rows_are_invariant(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let shapes = PROJECTIONS
        .iter()
        .map(|&s| (s, &INVARIANT_ROWS[..]))
        .chain([(LM_HEAD, &[1usize, 2, 7, 16, 17, 64][..])]);
    for (case, ((n, k), rows)) in shapes.enumerate() {
        let w = Mat::random(
            gpu,
            160 + case as u64,
            n,
            k,
            1.0,
            Keep::Rows(vec![]),
            |_| {},
        )?;
        let fixed: Vec<Bf16> = random_bf16(170 + case as u64, FIXED_ROWS * k, 1.0)
            .iter()
            .map(|&v| Bf16::from_f32(v as f32))
            .collect();
        let mut first: Option<Vec<u16>> = None;
        // The seven-row batch first: it holds every fixed row, the baseline of the others.
        let order = std::iter::once((FIXED_ROWS, 0))
            .chain(rows.iter().filter(|&&m| m != FIXED_ROWS).map(|&m| (m, 0)))
            .chain(OFFSETS.map(|at| (OFFSET_BATCH, at)))
            .chain([DEEP_OFFSET]);
        for (m, at) in order {
            let x = batch(gpu, &fixed, m, k, 180 + (m + at) as u64, at)?;
            let y = run(gpu, &kernels, &x, &w, m)?;
            let top = m.min(FIXED_ROWS) * n;
            let bits: Vec<u16> = buffer_prefix_to_host(gpu, &y, at * n + top).map_err(text)?
                [at * n..]
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let base = first.get_or_insert_with(|| bits.clone());
            if let Some(i) = (0..top).find(|&i| bits[i] != base[i]) {
                return Err(format!(
                    "n {n} k {k}: in a batch of {m} rows at row {at}, fixed output ({}, {}) has \
                     bits {:#06x}, in the batch of {FIXED_ROWS} {:#06x}",
                    i / n,
                    i % n,
                    bits[i],
                    base[i]
                ));
            }
        }
        println!(
            "INFO gemm_mma rows invariant n {n} k {k}: the {FIXED_ROWS} fixed rows bit-identical \
             at m {}, and at rows {} of m {OFFSET_BATCH}",
            rows.iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", "),
            OFFSETS.map(|o| o.to_string()).join(" and ")
        );
        println!(
            "INFO gemm_mma rows invariant n {n} k {k}: and at row {} of m {}",
            DEEP_OFFSET.1, DEEP_OFFSET.0
        );
    }
    Ok(())
}

/// The sentinel a refused launch must leave in `y`.
fn sentinel(gpu: &Gpu, len: usize) -> Result<(Vec<f64>, DeviceBuffer<Bf16>), String> {
    let values = random_bf16(191, len, 1.0);
    let device = upload(gpu, &values)?;
    Ok((values, device))
}

/// The launch must be refused with `KernelLaunch`.
fn refused(what: &str, result: Result<(), GpuError>) -> Result<(), String> {
    match result {
        Err(GpuError::KernelLaunch { .. }) => Ok(()),
        other => Err(format!(
            "{what} was not refused with KernelLaunch: {other:?}"
        )),
    }
}

/// `k` 4104 (a multiple of 8, not of 32) is refused in both configurations and nothing runs;
/// `k` 4096 is accepted.
fn gemm_mma_refuses_bad_k(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let n = 33usize;
    for m in [7usize, 17] {
        let k = 4104usize;
        let x = upload(gpu, &random_bf16(193, m * k, 1.0))?;
        let w = upload(gpu, &random_bf16(194, n * k, 1.0))?;
        let (values, mut y) = sentinel(gpu, m * n)?;
        let s = gpu.stream();
        refused(
            &format!("m {m} k {k}"),
            kernels.matmul_t(s, &x, &w, m, n, k, &mut y),
        )?;
        expect_pass(
            &format!("gemm_mma m {m} output after k {k} was refused"),
            &download(gpu, &y)?,
            &values,
            &|_| 0.0,
        )?;
        kernels
            .matmul_t(s, &x, &w, m, n, 4096, &mut y)
            .map_err(text)?;
        s.synchronize().map_err(text)?;
    }
    Ok(())
}

/// A hand-built arena region viewed as BF16 at 2 bytes past a 16-byte boundary, as `x` and as
/// `w`, is refused in both configurations and leaves the output alone; the same regions on a
/// 16-byte boundary are accepted.
fn gemm_mma_refuses_misaligned(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    const MIB: u64 = 1 << 20;
    let kernels = load(gpu)?;
    let (n, k) = (33usize, 64usize);
    let arena = Arena::new(gpu, MIB).map_err(text)?;
    let view = |offset: u64, values: usize| {
        let region = Region {
            offset,
            bytes: 2 * values as u64,
        };
        arena.view_as::<Bf16>(gpu, &region).map_err(text)
    };
    let s = gpu.stream();
    for m in [7usize, 17] {
        let (values, mut y) = sentinel(gpu, m * n)?;
        let (x_ok, w_ok) = (view(4096, m * k)?, view(65_536, n * k)?);
        let (x_bad, w_bad) = (view(4096 + 2, m * k)?, view(65_536 + 2, n * k)?);
        refused(
            &format!("m {m}: x at 2 bytes past a boundary"),
            kernels.matmul_t(s, &x_bad, &w_ok, m, n, k, &mut y),
        )?;
        refused(
            &format!("m {m}: w at 2 bytes past a boundary"),
            kernels.matmul_t(s, &x_ok, &w_bad, m, n, k, &mut y),
        )?;
        expect_pass(
            &format!("gemm_mma m {m} output after the misaligned launches"),
            &download(gpu, &y)?,
            &values,
            &|_| 0.0,
        )?;
        let (x_16, w_16) = (view(4096 + 16, m * k)?, view(65_536 + 16, n * k)?);
        kernels
            .matmul_t(s, &x_16, &w_16, m, n, k, &mut y)
            .map_err(text)?;
        s.synchronize().map_err(text)?;
    }
    Ok(())
}
