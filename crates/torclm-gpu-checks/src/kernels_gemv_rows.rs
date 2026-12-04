//! Checks of `gemv_rows`, the decode GEMV over a small batch: `y = x . w^T` for `m` rows of `x`
//! (1 to 16), BF16 in, FP32 accumulation, BF16 out, each row added in `gemv_reference`'s order.
//!
//! - `gemv_rows_matches_cpu`: the four projections of a layer at `m` 1, 2, 3, 4, 8 and 16,
//!   `lm_head` at 2 and 16, and edges, against the float64 reference with the GEMV's bound,
//!   `bounds::dot_output(want, gemv::accumulation_depth(k), sum_abs)` (the same additions, so the
//!   same depth), every output compared up to `2^31` multiply-adds, sampled beyond.
//! - `gemv_rows_equals_gemv`: every row of a batch of 2, 7 and 16 rows has the bits
//!   `gemv_reference` gives that row alone, bound zero, on every served shape and the edges: what
//!   makes a decode row's result independent of how many rows share its step.
//! - `gemv_rows_exact_inputs`: integers whose every partial sum FP32 holds, bound zero.
//! - `gemv_rows_planted`: a weight value changed after the reference fails that column in every
//!   row, and an `x` value changed fails that row only, through the same comparator.
//! - Refusals: `m` 0 or above 16, a bad `k`, short buffers, an overflow, a misaligned `x` or `w`.
//! - `gemv_rows_bench`: GB/s against the day's ceiling at `m` 2, 4, 8 and 16, weights read from
//!   memory as decode reads them.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Arena, Gpu, GpuError, Region};
use torclm_kernels::Bf16;
use torclm_kernels::gemv::{GemvKernels, MAX_ROWS, accumulation_depth};
use torclm_reference::bf16;
use torclm_reference::compare::bounds;
use torclm_reference::ops::matmul_t;

use crate::checks::Check;
use crate::gemm_inputs::{CHUNK_VALUES, LM_HEAD, Mat, Outputs, PROJECTIONS, Plan, gather, weight};
use crate::kernels_gemv::scattered_bf16;
use crate::kernels_rows::{ceiling_gb_s, text, zeroed};
use crate::kit::{
    bench_line, download, exact_in_fp32, expect_pass, expect_planted, random_bf16, small_integers,
    upload,
};

/// Every check of `gemv_rows`, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        ("gemv_rows_matches_cpu", gemv_rows_matches_cpu),
        ("gemv_rows_equals_gemv", gemv_rows_equals_gemv),
        ("gemv_rows_exact_inputs", gemv_rows_exact_inputs),
        ("gemv_rows_planted", gemv_rows_planted),
        ("gemv_rows_refuses_bad_shapes", gemv_rows_refuses_bad_shapes),
        ("gemv_rows_bench", gemv_rows_bench),
    ]
}

/// Row counts: one (the route sends it to `gemv_reference`, but the kernel takes it), decode
/// batches, and the most the kernel takes.
const ROWS: [usize; 6] = [1, 2, 3, 4, 8, MAX_ROWS];

/// Edges as `(m, n, k)`: weight rows off the 8 rows of a block, one weight row, a `k` whose 513
/// words leave lane 0 one more than the others, the smallest `k` (one word), three words.
const EDGES: [(usize, usize, usize); 5] = [
    (2, 33, 4096),
    (16, 1, 4096),
    (16, 33, 4104),
    (3, 5, 8),
    (7, 7, 24),
];

fn load(gpu: &Gpu) -> Result<GemvKernels, String> {
    GemvKernels::load(gpu.context()).map_err(text)
}

/// Runs `gemv_rows` and returns the device output.
fn run(
    gpu: &Gpu,
    kernels: &GemvKernels,
    x: &DeviceBuffer<Bf16>,
    w: &DeviceBuffer<Bf16>,
    (m, n, k): (usize, usize, usize),
) -> Result<DeviceBuffer<Bf16>, String> {
    let mut y = zeroed(gpu, m * n)?;
    kernels
        .rows(gpu.stream(), x, w, m, n, k, &mut y)
        .map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(y)
}

/// One shape against the float64 reference, with the GEMV's bound.
fn check_shape(
    gpu: &Gpu,
    kernels: &GemvKernels,
    w: &Mat,
    m: usize,
    seed: u64,
) -> Result<(), String> {
    let (n, k) = (w.device.len() / w.cols, w.cols);
    let plan = Plan::new(m, n, k);
    let x = Mat::random(gpu, seed, m, k, 1.0, plan.keep_x(), |_| {})?;
    let y = run(gpu, kernels, &x.device, &w.device, (m, n, k))?;
    let Outputs { got, want, sum_abs } = gather(gpu, &plan, (&x, w), &y, n)?;
    let how = if plan.full { "all" } else { "sampled" };
    expect_pass(
        &format!("gemv_rows m {m} n {n} k {k} ({how} {} outputs)", got.len()),
        &got,
        &want,
        &|i| bounds::dot_output(want[i], accumulation_depth(k), sum_abs[i]),
    )
    .map(drop)
}

fn gemv_rows_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let mut seed = 500;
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
    let (n, k) = LM_HEAD;
    let w = weight(gpu, seeds(), n, k, &[2, MAX_ROWS])?;
    for m in [2, MAX_ROWS] {
        check_shape(gpu, &kernels, &w, m, seeds())?;
    }
    drop(w);
    for (m, n, k) in EDGES {
        let w = weight(gpu, seeds(), n, k, &[m])?;
        check_shape(gpu, &kernels, &w, m, seeds())?;
    }
    Ok(())
}

/// Every row of `gemv_rows` against `gemv_reference` on that row alone, bit for bit, at `m` 1, 2,
/// 7 and 16 on every served shape and edge. The values are spread over a few binades with every
/// mantissa (`scattered_bf16`), so sums in another order would round differently.
fn gemv_rows_equals_gemv(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let shapes: Vec<(usize, usize, Vec<usize>)> = PROJECTIONS
        .into_iter()
        .chain([LM_HEAD])
        .map(|(n, k)| (n, k, vec![1, 2, 7, MAX_ROWS]))
        .chain(EDGES.iter().map(|&(m, n, k)| (n, k, vec![1, m])))
        .collect();
    for (case, (n, k, ms)) in shapes.into_iter().enumerate() {
        let w = DeviceBuffer::from_host(gpu.stream(), &scattered_bf16(700 + case as u64, n * k))
            .map_err(text)?;
        for &m in &ms {
            let x = scattered_bf16(800 + case as u64, m * k);
            let batch = download(
                gpu,
                &run(gpu, &kernels, &upload_bf16(gpu, &x)?, &w, (m, n, k))?,
            )?;
            for r in 0..m {
                let row = upload_bf16(gpu, &x[r * k..(r + 1) * k])?;
                let mut alone = zeroed(gpu, n)?;
                kernels
                    .reference(gpu.stream(), &row, &w, n, k, &mut alone)
                    .map_err(text)?;
                expect_pass_quiet(
                    &format!("gemv_rows row {r} of {m} against gemv_reference n {n} k {k}"),
                    &batch[r * n..(r + 1) * n],
                    &download(gpu, &alone)?,
                )?;
            }
        }
        println!(
            "INFO gemv_rows n {n} k {k}: every row of {ms:?}-row batches has gemv_reference's bits"
        );
    }
    Ok(())
}

/// Bound zero, without an `INFO` line per row (there are hundreds).
fn expect_pass_quiet(what: &str, got: &[f64], want: &[f64]) -> Result<(), String> {
    match got
        .iter()
        .zip(want)
        .position(|(g, w)| g.to_bits() != w.to_bits())
    {
        None if got.len() == want.len() => Ok(()),
        None => Err(format!(
            "{what}: {} values against {}",
            got.len(),
            want.len()
        )),
        Some(i) => Err(format!(
            "{what}: output {i} is {} against {}",
            got[i], want[i]
        )),
    }
}

fn upload_bf16(gpu: &Gpu, values: &[Bf16]) -> Result<DeviceBuffer<Bf16>, String> {
    let device = DeviceBuffer::from_host(gpu.stream(), values).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(device)
}

/// Integers up to 32 with `k` up to 12,288 keep every partial sum below 2^24: FP32 adds them
/// exactly in any order, so each output is the BF16 rounding of the exact sum, bound zero. A
/// dropped or doubled word moves nearly every output (`kernels_gemv`'s CPU test).
fn gemv_rows_exact_inputs(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    const MAX: u32 = 32;
    let kernels = load(gpu)?;
    for (n, k) in [(200usize, 12_288usize), (33, 4104), (3, 8)] {
        if !exact_in_fp32(k, MAX) {
            return Err(format!(
                "k {k} is not exact in FP32 for integers up to {MAX}"
            ));
        }
        let w = small_integers(32, n * k, MAX);
        let w_device = upload(gpu, &w)?;
        for m in [2, MAX_ROWS] {
            let x = small_integers(31 + m as u64, m * k, MAX);
            let (want, _) = matmul_t(&x, &w, m, k, n);
            expect_pass(
                &format!("gemv_rows exact inputs m {m} n {n} k {k}"),
                &download(
                    gpu,
                    &run(gpu, &kernels, &upload(gpu, &x)?, &w_device, (m, n, k))?,
                )?,
                &want,
                &|_| bounds::exact(),
            )?;
        }
    }
    Ok(())
}

/// Planted faults, through the comparator of `gemv_rows_matches_cpu`: one weight value changed
/// after the reference was made (every row's output in that column must fail, and the first
/// failure must be in it), then, weight restored, one value of row 2 of `x` (only row 2 may
/// fail).
fn gemv_rows_planted(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let (m, n, k) = (4usize, 1024usize, 4096usize);
    let (column, x_row) = (777usize, 2usize);
    let mut x = random_bf16(41, m * k, 1.0);
    // A position past 2,000 where every row of `x` is large, so the change moves the outputs well
    // past their bound whatever the seed.
    let j = (2053..k)
        .find(|&j| (0..m).all(|r| x[r * k + j].abs() > 0.25))
        .ok_or("no position where every row of x is large")?;
    let mut w = random_bf16(42, n * k, 1.0);
    let (want, sum_abs) = matmul_t(&x, &w, m, k, n);
    let bound = |i: usize| bounds::dot_output(want[i], accumulation_depth(k), sum_abs[i]);
    let (mut x_device, mut w_device) = (upload(gpu, &x)?, upload(gpu, &w)?);
    let result = |x: &DeviceBuffer<Bf16>, w: &DeviceBuffer<Bf16>| {
        download(gpu, &run(gpu, &kernels, x, w, (m, n, k))?)
    };
    expect_pass(
        "gemv_rows before the planted faults",
        &result(&x_device, &w_device)?,
        &want,
        &bound,
    )?;

    let kept = w[column * k + j];
    w[column * k + j] = bf16::round(64.0);
    w_device = upload(gpu, &w)?;
    let got = result(&x_device, &w_device)?;
    expect_planted("gemv_rows planted weight", &got, &want, &bound, &|i| {
        i % n == column
    })?;
    for r in 0..m {
        let i = r * n + column;
        if (got[i] - want[i]).abs() <= bound(i) {
            return Err(format!(
                "gemv_rows planted weight: row {r} of column {column} missed it"
            ));
        }
    }
    w[column * k + j] = kept;
    w_device = upload(gpu, &w)?;

    x[x_row * k + j] = bf16::round(64.0 * x[x_row * k + j].signum());
    x_device = upload(gpu, &x)?;
    let got = result(&x_device, &w_device)?;
    expect_planted("gemv_rows planted x", &got, &want, &bound, &|i| {
        i / n == x_row
    })?;
    // The other rows are untouched: they still pass.
    for r in (0..m).filter(|&r| r != x_row) {
        expect_pass(
            &format!("gemv_rows row {r} beside the planted x"),
            &got[r * n..(r + 1) * n],
            &want[r * n..(r + 1) * n],
            &|i| bound(r * n + i),
        )?;
    }
    Ok(())
}

/// `m` 0 or 17, `k` 0 or not a multiple of 8, short `x` (`m * k`), `w` or `y` (`m * n`), an
/// overflowing size, and `x` or `w` off a 16-byte boundary are refused with `KernelLaunch` and the
/// output keeps its values; `n` 0 launches nothing; a valid launch still runs after them.
fn gemv_rows_refuses_bad_shapes(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let (m, n, k) = (3usize, 6usize, 16usize);
    let x = upload(gpu, &random_bf16(61, MAX_ROWS * k + 8, 1.0))?;
    let w = upload(gpu, &random_bf16(62, n * k, 1.0))?;
    let short_x = upload(gpu, &random_bf16(63, m * k - 1, 1.0))?;
    let short_w = upload(gpu, &random_bf16(64, n * k - 1, 1.0))?;
    let sentinel = random_bf16(65, MAX_ROWS * n + 8, 1.0);
    let mut y = upload(gpu, &sentinel)?;
    let mut short_y = zeroed(gpu, m * n - 1)?;
    let s = gpu.stream();
    let refused = |what: &str, result: Result<(), GpuError>| match result {
        Err(GpuError::KernelLaunch { .. }) => Ok(()),
        other => Err(format!(
            "gemv_rows: {what} was not refused with KernelLaunch: {other:?}"
        )),
    };
    refused("m 0", kernels.rows(s, &x, &w, 0, n, k, &mut y))?;
    refused("m 17", kernels.rows(s, &x, &w, MAX_ROWS + 1, n, k, &mut y))?;
    refused("k 0", kernels.rows(s, &x, &w, m, n, 0, &mut y))?;
    refused("k 12", kernels.rows(s, &x, &w, m, n, 12, &mut y))?;
    refused("short x", kernels.rows(s, &short_x, &w, m, n, k, &mut y))?;
    refused("short w", kernels.rows(s, &x, &short_w, m, n, k, &mut y))?;
    refused("short y", kernels.rows(s, &x, &w, m, n, k, &mut short_y))?;
    refused(
        "n * k overflows",
        kernels.rows(s, &x, &w, m, usize::MAX, k, &mut y),
    )?;
    s.synchronize().map_err(text)?;
    expect_pass(
        "gemv_rows output after the refused launches",
        &download(gpu, &y)?,
        &sentinel,
        &|_| 0.0,
    )?;
    misaligned_views_are_refused(gpu, &kernels)?;
    kernels.rows(s, &x, &w, m, 0, k, &mut y).map_err(text)?;
    kernels.rows(s, &x, &w, m, n, k, &mut y).map_err(text)?;
    s.synchronize().map_err(text)
}

/// A hand-built arena region at offset 2 or 8 gives the launcher an `x` or `w` off a 16-byte
/// boundary: refused, the output left alone; the same regions at offset 16 are accepted.
fn misaligned_views_are_refused(gpu: &Gpu, kernels: &GemvKernels) -> Result<(), String> {
    const MIB: u64 = 1 << 20;
    let (m, n, k) = (2usize, 6usize, 16usize);
    let arena = Arena::new(gpu, MIB).map_err(text)?;
    let view = |offset: u64, values: usize| {
        let region = Region {
            offset,
            bytes: 2 * values as u64,
        };
        arena.view_as::<Bf16>(gpu, &region).map_err(text)
    };
    let (x_ok, w_ok) = (view(1024, m * k)?, view(2048, n * k)?);
    let sentinel = random_bf16(66, m * n, 1.0);
    let mut y = upload(gpu, &sentinel)?;
    let s = gpu.stream();
    for offset in [2u64, 8] {
        let (x_bad, w_bad) = (view(4096 + offset, m * k)?, view(8192 + offset, n * k)?);
        for (what, result) in [
            ("x", kernels.rows(s, &x_bad, &w_ok, m, n, k, &mut y)),
            ("w", kernels.rows(s, &x_ok, &w_bad, m, n, k, &mut y)),
        ] {
            if !matches!(result, Err(GpuError::KernelLaunch { .. })) {
                return Err(format!(
                    "gemv_rows: {what} at offset {offset} was not refused with KernelLaunch: \
                     {result:?}"
                ));
            }
        }
    }
    s.synchronize().map_err(text)?;
    expect_pass(
        "gemv_rows output after the misaligned launches",
        &download(gpu, &y)?,
        &sentinel,
        &|_| 0.0,
    )?;
    let (x_16, w_16) = (view(4096 + 16, m * k)?, view(8192 + 16, n * k)?);
    kernels
        .rows(s, &x_16, &w_16, m, n, k, &mut y)
        .map_err(text)?;
    s.synchronize().map_err(text)
}

/// Launches in a timed batch; weights the batch rotates through, adding up to more than the L2
/// holds, so each launch reads its weight from memory as decode does.
const BATCH: usize = 8;
const ROTATION_BYTES: usize = 256 << 20;
const MAX_COPIES: usize = 32;
const WARMUP_BATCHES: usize = 2;
const TIMED_BATCHES: usize = 20;
/// Decode batch row counts the bench times.
const BENCH_ROWS: [usize; 4] = [2, 4, 8, MAX_ROWS];

/// `values` BF16 values on the device: one block of random values, repeated (content does not
/// change a streaming kernel's speed).
fn filled(gpu: &Gpu, values: usize, seed: u64) -> Result<DeviceBuffer<Bf16>, String> {
    let block: Vec<Bf16> = random_bf16(seed, CHUNK_VALUES.min(values), 1.0)
        .iter()
        .map(|&v| Bf16::from_f32(v as f32))
        .collect();
    let mut host = Vec::with_capacity(values);
    while host.len() < values {
        host.extend_from_slice(&block[..block.len().min(values - host.len())]);
    }
    upload_bf16(gpu, &host)
}

/// The median over timed batches of the time of one launch at each `m` of [`BENCH_ROWS`], in
/// microseconds: `BATCH` launches queued between two events, so the figure is the device's time.
fn time_shape(
    gpu: &Gpu,
    kernels: &GemvKernels,
    (n, k): (usize, usize),
) -> Result<Vec<f64>, String> {
    let copies = ROTATION_BYTES.div_ceil(2 * n * k).clamp(1, MAX_COPIES);
    let weights = (0..copies)
        .map(|_| filled(gpu, n * k, 211))
        .collect::<Result<Vec<_>, _>>()?;
    let x = filled(gpu, MAX_ROWS * k, 212)?;
    let mut y = zeroed(gpu, MAX_ROWS * n)?;
    let s = gpu.stream();
    let start = gpu.context().new_event().map_err(text)?;
    let stop = gpu.context().new_event().map_err(text)?;
    let mut medians = Vec::with_capacity(BENCH_ROWS.len());
    let mut launches = 0usize;
    for m in BENCH_ROWS {
        let mut times = Vec::with_capacity(TIMED_BATCHES);
        for batch in 0..WARMUP_BATCHES + TIMED_BATCHES {
            start.record(s).map_err(text)?;
            for _ in 0..BATCH {
                let w = &weights[launches % copies];
                launches += 1;
                kernels.rows(s, &x, w, m, n, k, &mut y).map_err(text)?;
            }
            stop.record(s).map_err(text)?;
            let ms = start.elapsed_ms(&stop).map_err(text)?;
            if batch >= WARMUP_BATCHES {
                times.push(f64::from(ms) * 1e3 / BATCH as f64);
            }
        }
        times.sort_by(f64::total_cmp);
        medians.push(times[times.len() / 2]);
    }
    Ok(medians)
}

/// Information, not a verdict: the time of one launch at each served shape and decode batch,
/// with GB/s (bytes: the weight, `x` and `y`) and the share of the day's streaming ceiling.
fn gemv_rows_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let ceiling = ceiling_gb_s(gpu)?;
    for (n, k) in PROJECTIONS.into_iter().chain([LM_HEAD]) {
        let micros = time_shape(gpu, &kernels, (n, k))?;
        for (m, micros) in BENCH_ROWS.into_iter().zip(micros) {
            let bytes = 2 * (n * k + m * k + m * n) as u64;
            println!(
                "{} (weights from memory)",
                bench_line(
                    &format!("gemv_rows m {m} n {n} k {k}"),
                    micros,
                    bytes,
                    0,
                    ceiling
                )
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rows_and_edges_cover_the_kernel() {
        assert_eq!(MAX_ROWS, 16);
        assert!(ROWS.contains(&1) && ROWS.contains(&MAX_ROWS));
        assert!(EDGES.iter().all(|&(m, _, k)| m <= MAX_ROWS && k % 8 == 0));
        // 513 words leave lane 0 one more word than the others; one word leaves 31 lanes none.
        assert!(EDGES.iter().any(|&(_, _, k)| k / 8 == 513));
        assert!(EDGES.iter().any(|&(_, _, k)| k == 8));
        assert!(EDGES.iter().any(|&(_, n, _)| n % 8 != 0));
    }
}
