//! Checks of the BF16 tensor-core decode kernel (0.7.0 V12): `gemv_tc_bf16`, the kit of
//! `gemv_tc_nvfp4` and `gemv_tc_fp8` on BF16 weights (the projections of a BF16 checkpoint and
//! every checkpoint's `lm_head`), plus the checks that it shares their order.
//!
//! **The bound** (written before the kernel first ran in the kit): the weights are BF16 values as
//! stored, the products exact, then the kernel is `gemv_tc_nvfp4`'s arithmetic, so an output
//! against float64 is held to `bounds::dot_mma_output(want, gemv_tc::accumulation_depth(k),
//! sum_abs)`, as there.
//!
//! - `gemv_tc_bf16_matches_cpu`: the served projections, `lm_head` (one and 16 rows) and the
//!   edges, 1 to 16 rows, against float64.
//! - `gemv_tc_bf16_exact_inputs`: integer-valued weights and `x`, bound zero; then the warp-order
//!   case, the split order cases and the rank-order case against the CPU's tc order reference,
//!   bound zero.
//! - `gemv_tc_bf16_rows_invariant`: every row of 1- to 16-row launches has the bits of a one-row
//!   launch of that row, on the served projections, `lm_head` and the edges.
//! - `gemv_tc_bf16_equals_nvfp4_on_dequantized`, `gemv_tc_bf16_equals_fp8_on_dequantized`: an
//!   NVFP4 matrix (an FP8 matrix) and its dequantized BF16 copy give the same bits on the tc
//!   kernels, on the served projections at 1, 5 and 16 rows, bound zero: the shared order, what
//!   keeps a quantized run equal to its dequantized BF16 copy on this route end to end.
//! - `gemv_tc_bf16_planted_*`: warp order swapped, neighbour B fragment, and (at four blocks a
//!   tile) the ranks' sums reversed.
//! - `gemv_tc_bf16_refuses_bad_shapes`, `gemv_tc_bf16_bench` (`lm_head` included).

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Arena, Gpu, GpuError, Region};
use torclm_kernels::gemv::{GemvKernels, MAX_ROWS};
use torclm_kernels::gemv_tc::{GemvTc, Plant, splits};
use torclm_kernels::{Bf16, launches};
use torclm_reference::compare::bounds;
use torclm_reference::ops::matmul_t;

use super::fp8::{CASE_N, CASE_VALUES, RANK_K, rank_case_x, rank_order_want};
use super::order::{
    SPLIT_CASES, WARP_ORDER, WARP_ORDER_SWAPPED, case_x, gemv_tc_order_reference, split_case_x,
};
use super::{EDGES, ROWS, bound, load};
use crate::checks::Check;
use crate::gemm_inputs::{LM_HEAD, PROJECTIONS};
use crate::kernels_gemv::scattered_bf16;
use crate::kernels_gemv_fp8::{Fp8Matrix, bits, same_bits, upload_bf16};
use crate::kernels_gemv_nvfp4::{GLOBALS, Nvfp4Matrix};
use crate::kernels_rows::{ceiling_gb_s, text, zeroed};
use crate::kit::{
    bench_line, download, exact_in_fp32, expect_pass, expect_planted, random_bf16, small_integers,
    upload,
};

/// Every check of the BF16 tensor-core kernel, in the order they run.
pub(super) fn all() -> Vec<Check> {
    vec![
        ("gemv_tc_bf16_matches_cpu", gemv_tc_bf16_matches_cpu),
        ("gemv_tc_bf16_exact_inputs", gemv_tc_bf16_exact_inputs),
        ("gemv_tc_bf16_rows_invariant", gemv_tc_bf16_rows_invariant),
        (
            "gemv_tc_bf16_equals_nvfp4_on_dequantized",
            gemv_tc_bf16_equals_nvfp4_on_dequantized,
        ),
        (
            "gemv_tc_bf16_equals_fp8_on_dequantized",
            gemv_tc_bf16_equals_fp8_on_dequantized,
        ),
        (
            "gemv_tc_bf16_planted_warp_order_swapped",
            gemv_tc_bf16_planted_warp_order_swapped,
        ),
        (
            "gemv_tc_bf16_planted_neighbour_b_fragment",
            gemv_tc_bf16_planted_neighbour_b_fragment,
        ),
        (
            "gemv_tc_bf16_planted_rank_order_reversed",
            gemv_tc_bf16_planted_rank_order_reversed,
        ),
        (
            "gemv_tc_bf16_refuses_bad_shapes",
            gemv_tc_bf16_refuses_bad_shapes,
        ),
        ("gemv_tc_bf16_bench", gemv_tc_bf16_bench),
    ]
}

/// A BF16 `[n][k]` matrix on the host (its values) and the device.
struct Bf16Matrix {
    n: usize,
    k: usize,
    host: Vec<f64>,
    w: DeviceBuffer<Bf16>,
}

impl Bf16Matrix {
    /// Uploads `values` (each a BF16 value) and waits.
    fn new(gpu: &Gpu, (n, k): (usize, usize), host: Vec<f64>) -> Result<Self, String> {
        if host.len() != n * k {
            return Err(format!("a [{n}][{k}] matrix with {} values", host.len()));
        }
        let w = upload(gpu, &host)?;
        gpu.stream().synchronize().map_err(text)?;
        Ok(Self { n, k, host, w })
    }

    /// Random BF16 values of magnitude about `1 / sqrt(k)`, as a projection's.
    fn random(gpu: &Gpu, seed: u64, (n, k): (usize, usize)) -> Result<Self, String> {
        let scale = 1.0 / (k as f64).sqrt();
        Self::new(gpu, (n, k), random_bf16(seed, n * k, scale))
    }

    /// From BF16 values.
    fn of(gpu: &Gpu, (n, k): (usize, usize), values: &[Bf16]) -> Result<Self, String> {
        let host = values.iter().map(|v| f64::from(v.to_f32())).collect();
        Self::new(gpu, (n, k), host)
    }

    /// The float64 reference for the `rows` rows of `x`: the outputs and their sums of
    /// magnitudes.
    fn reference(&self, x: &[f64], rows: usize) -> (Vec<f64>, Vec<f64>) {
        matmul_t(&x[..rows * self.k], &self.host, rows, self.k, self.n)
    }
}

/// `gemv_tc_bf16` on the first `m` rows of `x`, plain or with a planted fault.
fn run(
    gpu: &Gpu,
    tc: &GemvTc,
    x: &DeviceBuffer<Bf16>,
    w: &Bf16Matrix,
    m: usize,
    plant: Plant,
) -> Result<DeviceBuffer<Bf16>, String> {
    let mut y = zeroed(gpu, m * w.n)?;
    let s = gpu.stream();
    match plant {
        Plant::None => tc.bf16(s, x, &w.w, m, w.n, w.k, &mut y),
        _ => tc.bf16_planted(s, x, &w.w, (m, w.n, w.k), &mut y, plant),
    }
    .map_err(text)?;
    Ok(y)
}

/// Every output against float64, with `dot_mma_output`; `lm_head` at one and 16 rows (its
/// float64 reference is the longest of the kit).
fn gemv_tc_bf16_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let tc = load(gpu)?;
    let shapes = PROJECTIONS.into_iter().chain(EDGES).chain([LM_HEAD]);
    for (case, (n, k)) in shapes.enumerate() {
        let seed = 12_100 + 10 * case as u64;
        let w = Bf16Matrix::random(gpu, seed, (n, k))?;
        let x = random_bf16(seed + 1, MAX_ROWS * k, 1.0);
        let (want, sum_abs) = w.reference(&x, MAX_ROWS);
        let bound = bound(&want, &sum_abs, k);
        let x = upload(gpu, &x)?;
        let rows: &[usize] = if (n, k) == LM_HEAD {
            &[1, MAX_ROWS]
        } else {
            &ROWS
        };
        for &m in rows {
            expect_pass(
                &format!("gemv_tc_bf16 m {m} n {n} k {k} (splits {})", splits(n, k)),
                &download(gpu, &run(gpu, &tc, &x, &w, m, Plant::None)?)?,
                &want[..m * n],
                &bound,
            )?;
        }
    }
    Ok(())
}

/// An order case on BF16 weights: row `i` all `[1, 2, 4, -1][i % 4]`, 128 rows (the FP8 case's
/// matrix), `x` given.
fn order_case(
    gpu: &Gpu,
    k: usize,
    x_host: &[f64],
) -> Result<(DeviceBuffer<Bf16>, Bf16Matrix), String> {
    let host = (0..CASE_N)
        .flat_map(|i| std::iter::repeat_n(CASE_VALUES[i % 4], k))
        .collect();
    Ok((
        upload(gpu, x_host)?,
        Bf16Matrix::new(gpu, (CASE_N, k), host)?,
    ))
}

/// The exact-input case, bound zero: weights and `x` integers from -16 to 16, so every product is
/// an integer up to 256 and `k · 256 < 2^24` keeps every partial an FP32 value, the MMAs'
/// included: each output is the BF16 rounding of the exact sum. The shapes run 4 (12,288 and
/// 4,224: 33 super-chunks), 1 (1,024) and 2 (4,112 × 2,176: 17 super-chunks, the last iteration
/// half used) blocks a tile. Then the warp-order case, the split order cases (2 and 4 blocks a
/// tile) and the rank-order case against the tc order reference, bound zero.
fn gemv_tc_bf16_exact_inputs(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    const MAX: u32 = 16;
    let tc = load(gpu)?;
    for (case, (n, k)) in [
        (256usize, 12_288usize),
        (48, 4224),
        (16, 1024),
        (4112, 2176),
    ]
    .into_iter()
    .enumerate()
    {
        if !exact_in_fp32(k, MAX) {
            return Err(format!("k {k} is not exact in FP32 for these inputs"));
        }
        let seed = 12_300 + 10 * case as u64;
        let w = Bf16Matrix::new(gpu, (n, k), small_integers(seed, n * k, MAX))?;
        let x = small_integers(seed + 1, MAX_ROWS * k, MAX);
        let (want, _) = w.reference(&x, MAX_ROWS);
        let x = upload(gpu, &x)?;
        for m in [1, 5, MAX_ROWS] {
            expect_pass(
                &format!(
                    "gemv_tc_bf16 exact inputs m {m} n {n} k {k} (splits {})",
                    splits(n, k)
                ),
                &download(gpu, &run(gpu, &tc, &x, &w, m, Plant::None)?)?,
                &want[..m * n],
                &|_| bounds::exact(),
            )?;
        }
    }
    let xs = case_x();
    let (x, w) = order_case(gpu, 1024, &xs)?;
    expect_pass(
        "gemv_tc_bf16 warp-order case against the tc order reference",
        &download(gpu, &run(gpu, &tc, &x, &w, MAX_ROWS, Plant::None)?)?,
        &gemv_tc_order_reference(&xs, &w.host, (MAX_ROWS, CASE_N, 1024), WARP_ORDER, 1),
        &|_| bounds::exact(),
    )?;
    for k in SPLIT_CASES {
        let sp = splits(CASE_N, k);
        let xs = split_case_x(k, sp);
        let (x, w) = order_case(gpu, k, &xs)?;
        expect_pass(
            &format!(
                "gemv_tc_bf16 split order case {CASE_N} x {k} ({sp} blocks a tile) against the \
                 tc order reference"
            ),
            &download(gpu, &run(gpu, &tc, &x, &w, MAX_ROWS, Plant::None)?)?,
            &gemv_tc_order_reference(&xs, &w.host, (MAX_ROWS, CASE_N, k), WARP_ORDER, sp),
            &|_| bounds::exact(),
        )?;
    }
    let xs = rank_case_x();
    let (x, w) = order_case(gpu, RANK_K, &xs)?;
    expect_pass(
        "gemv_tc_bf16 rank-order case 128 x 4096 (4 blocks a tile) against the tc order reference",
        &download(gpu, &run(gpu, &tc, &x, &w, MAX_ROWS, Plant::None)?)?,
        &rank_order_want(&xs, &w.host, (CASE_N, RANK_K), true),
        &|_| bounds::exact(),
    )?;
    Ok(())
}

/// Every row of 1- to 16-row launches has the bits a one-row launch of that row gives, on the
/// served projections, `lm_head` and the edges.
fn gemv_tc_bf16_rows_invariant(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let tc = load(gpu)?;
    let shapes = PROJECTIONS.into_iter().chain([LM_HEAD]).chain(EDGES);
    for (case, (n, k)) in shapes.enumerate() {
        let values = scattered_bf16(12_700 + case as u64, n * k);
        let w = Bf16Matrix::of(gpu, (n, k), &values)?;
        let x = scattered_bf16(12_800 + case as u64, MAX_ROWS * k);
        let alone = (0..MAX_ROWS)
            .map(|r| {
                let row = upload_bf16(gpu, &x[r * k..(r + 1) * k])?;
                bits(gpu, &run(gpu, &tc, &row, &w, 1, Plant::None)?)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let x = upload_bf16(gpu, &x)?;
        for m in 1..=MAX_ROWS {
            let batch = bits(gpu, &run(gpu, &tc, &x, &w, m, Plant::None)?)?;
            for (r, want) in alone.iter().enumerate().take(m) {
                same_bits(
                    &format!("gemv_tc_bf16 row {r} of {m} n {n} k {k}"),
                    &batch[r * n..(r + 1) * n],
                    want,
                )?;
            }
        }
        println!(
            "INFO gemv_tc_bf16 n {n} k {k}: every row of 1- to 16-row launches has its one-row bits"
        );
    }
    Ok(())
}

/// A quantized tc launch of `m` rows into `y`.
type QuantizedLaunch<'a> = &'a dyn Fn(usize, &mut DeviceBuffer<Bf16>) -> Result<(), GpuError>;

/// One quantized launch against `gemv_tc_bf16` on the dequantized copy, bit for bit, at 1, 5 and
/// 16 rows.
fn equal_on_copy(
    gpu: &Gpu,
    tc: &GemvTc,
    what: &str,
    (n, k): (usize, usize),
    copy: &Bf16Matrix,
    x: &DeviceBuffer<Bf16>,
    quantized: QuantizedLaunch<'_>,
) -> Result<(), String> {
    for m in [1, 5, MAX_ROWS] {
        let mut y = zeroed(gpu, m * n)?;
        quantized(m, &mut y).map_err(text)?;
        let want = bits(gpu, &y)?;
        let got = bits(gpu, &run(gpu, tc, x, copy, m, Plant::None)?)?;
        same_bits(
            &format!(
                "gemv_tc_bf16 against {what} m {m} n {n} k {k} (splits {})",
                splits(n, k)
            ),
            &got,
            &want,
        )?;
    }
    println!(
        "INFO gemv_tc_bf16 n {n} k {k}: the bits of {what} on its dequantized copy at 1, 5 and 16 \
         rows"
    );
    Ok(())
}

/// `gemv_tc_nvfp4` on random NVFP4 matrices (every global of the kit) and `gemv_tc_bf16` on
/// their dequantized BF16 copies (the CPU's rule, which the NVFP4 kits hold the GPU to) give the
/// same bits on the served projections.
fn gemv_tc_bf16_equals_nvfp4_on_dequantized(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let tc = load(gpu)?;
    for (case, (n, k)) in PROJECTIONS.into_iter().enumerate() {
        let seed = 12_900 + 10 * case as u64;
        let nvfp4 = Nvfp4Matrix::random(gpu, seed, (n, k), GLOBALS[case % GLOBALS.len()])?;
        let copy = Bf16Matrix::of(gpu, (n, k), &nvfp4.dequantized()?)?;
        let x = upload_bf16(gpu, &scattered_bf16(seed + 1, MAX_ROWS * k))?;
        equal_on_copy(gpu, &tc, "gemv_tc_nvfp4", (n, k), &copy, &x, &|m, y| {
            tc.nvfp4(gpu.stream(), &x, nvfp4.weight(), m, n, k, y)
        })?;
    }
    Ok(())
}

/// `gemv_tc_fp8` on random FP8 matrices and `gemv_tc_bf16` on their dequantized BF16 copies (the
/// CPU's rule, `fp8_dequantize`'s) give the same bits on the served projections.
fn gemv_tc_bf16_equals_fp8_on_dequantized(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let tc = load(gpu)?;
    for (case, (n, k)) in PROJECTIONS.into_iter().enumerate() {
        let seed = 13_000 + 10 * case as u64;
        let fp8 = Fp8Matrix::random(gpu, seed, (n, k))?;
        let values: Vec<Bf16> = torclm_reference::fp8::dequantize(&fp8.bytes, &fp8.grid, n, k)
            .map_err(text)?
            .into_iter()
            .map(Bf16::from_bits)
            .collect();
        let copy = Bf16Matrix::of(gpu, (n, k), &values)?;
        let x = upload_bf16(gpu, &scattered_bf16(seed + 1, MAX_ROWS * k))?;
        equal_on_copy(gpu, &tc, "gemv_tc_fp8", (n, k), &copy, &x, &|m, y| {
            tc.fp8(gpu.stream(), &x, &fp8.w, &fp8.scales, m, n, k, y)
        })?;
    }
    Ok(())
}

/// The warps' partials added in order 7 to 0: on the warp-order case every output moves by a
/// BF16 step, which only a bit-exact comparison sees; the planted result is the CPU order
/// reference's in order 7 to 0, bit for bit.
fn gemv_tc_bf16_planted_warp_order_swapped(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let tc = load(gpu)?;
    let xs = case_x();
    let (x, w) = order_case(gpu, 1024, &xs)?;
    let shape = (MAX_ROWS, CASE_N, 1024);
    let got = download(
        gpu,
        &run(gpu, &tc, &x, &w, MAX_ROWS, Plant::WarpOrderSwapped)?,
    )?;
    expect_planted(
        "gemv_tc_bf16_planted_warp_order_swapped",
        &got,
        &gemv_tc_order_reference(&xs, &w.host, shape, WARP_ORDER, 1),
        &|_| bounds::exact(),
        &|_| true,
    )?;
    expect_pass(
        "gemv_tc_bf16_planted_warp_order_swapped against the reference in order 7 to 0",
        &got,
        &gemv_tc_order_reference(&xs, &w.host, shape, WARP_ORDER_SWAPPED, 1),
        &|_| bounds::exact(),
    )?;
    println!("INFO gemv_tc_bf16_planted_warp_order_swapped: caught, bit for bit");
    Ok(())
}

/// Batch row `g` reads row `g ^ 1` of `x`: at 4 and 9 rows the outputs leave the bound; at one
/// row there is no neighbour, and the planted launch passes.
fn gemv_tc_bf16_planted_neighbour_b_fragment(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    const N: usize = 1024;
    const K: usize = 4096;
    let tc = load(gpu)?;
    let w = Bf16Matrix::random(gpu, 13_100, (N, K))?;
    let x = random_bf16(13_101, 9 * K, 1.0);
    let (want, sum_abs) = w.reference(&x, 9);
    let bound = bound(&want, &sum_abs, K);
    let x = upload(gpu, &x)?;
    for m in [4, 9] {
        let got = download(gpu, &run(gpu, &tc, &x, &w, m, Plant::NeighbourBFragment)?)?;
        expect_planted(
            &format!("gemv_tc_bf16_planted_neighbour_b_fragment m {m}"),
            &got,
            &want[..m * N],
            &bound,
            &|_| true,
        )?;
    }
    expect_pass(
        "gemv_tc_bf16_planted_neighbour_b_fragment m 1 (no neighbour)",
        &download(gpu, &run(gpu, &tc, &x, &w, 1, Plant::NeighbourBFragment)?)?,
        &want[..N],
        &bound,
    )?;
    println!("INFO gemv_tc_bf16_planted_neighbour_b_fragment: caught at 4 and 9 rows");
    Ok(())
}

/// The ranks' sums added in order 3 to 0 (entry `gemv_tc_bf16_planted_split4`): on the
/// rank-order case every output moves by a BF16 step; the planted result is the reversed
/// reference's, bit for bit. A shape that does not split in 4 is refused for this plant, and so
/// is the next-scale plant (a BF16 weight has no scale).
fn gemv_tc_bf16_planted_rank_order_reversed(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let tc = load(gpu)?;
    let xs = rank_case_x();
    let (x, w) = order_case(gpu, RANK_K, &xs)?;
    let got = download(
        gpu,
        &run(gpu, &tc, &x, &w, MAX_ROWS, Plant::RankOrderReversed)?,
    )?;
    expect_planted(
        "gemv_tc_bf16_planted_rank_order_reversed",
        &got,
        &rank_order_want(&xs, &w.host, (CASE_N, RANK_K), true),
        &|_| bounds::exact(),
        &|_| true,
    )?;
    expect_pass(
        "gemv_tc_bf16_planted_rank_order_reversed against the reference in rank order 3 to 0",
        &got,
        &rank_order_want(&xs, &w.host, (CASE_N, RANK_K), false),
        &|_| bounds::exact(),
    )?;
    let (x2, w2) = order_case(gpu, 2048, &split_case_x(2048, 2))?;
    let before = launches::count();
    if run(gpu, &tc, &x2, &w2, MAX_ROWS, Plant::RankOrderReversed).is_ok()
        || run(gpu, &tc, &x2, &w2, MAX_ROWS, Plant::NextBlockScale).is_ok()
        || launches::count() != before
    {
        return Err(
            "the rank-order plant ran on a shape split in 2, or the next-scale plant ran"
                .to_string(),
        );
    }
    println!("INFO gemv_tc_bf16_planted_rank_order_reversed: caught, bit for bit");
    Ok(())
}

/// One refused call: what it is, and its result.
type Outcome = (String, Result<(), GpuError>);

/// Every outcome is a `KernelLaunch` refusal, and the launch count is still `before`.
fn expect_refused(outcomes: &[Outcome], before: u64) -> Result<(), String> {
    for (what, result) in outcomes {
        if !matches!(result, Err(GpuError::KernelLaunch { .. })) {
            return Err(format!(
                "gemv_tc_bf16: {what} was not refused with KernelLaunch: {result:?}"
            ));
        }
    }
    match launches::count() - before {
        0 => Ok(()),
        made => Err(format!("{made} launches were made by refused calls")),
    }
}

/// Every refusal: `m` 0 and 17; `n` 0, 8 and 4,104 (not multiples of 16); `k` 0, 1,088 (not a
/// multiple of 128) and 896 (below 1,024); a short `w`, `x` or `y`; then (arena views) `x` and
/// `w` at offset 8. Each gives `KernelLaunch`, the launch count does not move, the output keeps
/// its values; the same views on 16 bytes are accepted, and a valid launch still runs after them.
fn gemv_tc_bf16_refuses_bad_shapes(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let tc = load(gpu)?;
    let (m, n, k) = (3usize, 256usize, 1024usize);
    let w = upload_bf16(gpu, &scattered_bf16(13_200, 4104 * 1088))?;
    let short_w = upload_bf16(gpu, &scattered_bf16(13_201, n * k - 1))?;
    let x = upload_bf16(gpu, &scattered_bf16(13_205, MAX_ROWS * 1088))?;
    let short_x = upload_bf16(gpu, &scattered_bf16(13_206, m * k - 8))?;
    let sentinel = scattered_bf16(13_208, MAX_ROWS * 4104);
    let mut y = upload_bf16(gpu, &sentinel)?;
    let mut short_y = zeroed(gpu, m * n - 1)?;
    let s = gpu.stream();
    let before = launches::count();
    let mut outcomes: Vec<Outcome> = Vec::new();
    for (what, (mm, nn, kk)) in [
        ("m 0", (0, n, k)),
        ("m 17", (MAX_ROWS + 1, n, k)),
        ("n 0", (m, 0, k)),
        ("n 8", (m, 8, k)),
        ("n 4104", (m, 4104, k)),
        ("k 0", (m, n, 0)),
        ("k 1088", (m, n, 1088)),
        ("k 896", (m, n, 896)),
    ] {
        outcomes.push((what.to_string(), tc.bf16(s, &x, &w, mm, nn, kk, &mut y)));
    }
    outcomes.push((
        "short w".to_string(),
        tc.bf16(s, &x, &short_w, m, n, k, &mut y),
    ));
    outcomes.push((
        "short x".to_string(),
        tc.bf16(s, &short_x, &w, m, n, k, &mut y),
    ));
    outcomes.push((
        "short y".to_string(),
        tc.bf16(s, &x, &w, m, n, k, &mut short_y),
    ));
    expect_refused(&outcomes, before)?;
    let count = outcomes.len() + misaligned(gpu, &tc, &mut y)?;
    s.synchronize().map_err(text)?;
    let want: Vec<u16> = sentinel.iter().map(|v| v.to_bits()).collect();
    same_bits(
        "the output after the refused launches",
        &bits(gpu, &y)?,
        &want,
    )?;
    println!("INFO gemv_tc_bf16 refusals: {count} calls refused, none launched");
    tc.bf16(s, &x, &w, m, n, k, &mut y).map_err(text)?;
    s.synchronize().map_err(text)
}

/// Arena views give the launcher an `x` at offset 8 and a `w` at offset 8: refused, nothing
/// launched. The same regions at offset 16 are accepted. Returns the number of refused calls.
fn misaligned(gpu: &Gpu, tc: &GemvTc, y: &mut DeviceBuffer<Bf16>) -> Result<usize, String> {
    const MIB: u64 = 1 << 20;
    let (m, n, k) = (2usize, 128usize, 1024usize);
    let arena = Arena::new(gpu, 2 * MIB).map_err(text)?;
    let region = |offset: u64, values: usize| Region {
        offset,
        bytes: 2 * values as u64,
    };
    let view = |offset: u64, values: usize| {
        arena
            .view_as::<Bf16>(gpu, &region(offset, values))
            .map_err(text)
    };
    let (x_ok, w_ok) = (view(4096, m * k)?, view(262_144, n * k)?);
    let s = gpu.stream();
    let before = launches::count();
    let (x_bad, w_bad) = (view(8192 + 8, m * k)?, view(786_432 + 8, n * k)?);
    let outcomes = vec![
        (
            "x at offset 8".to_string(),
            tc.bf16(s, &x_bad, &w_ok, m, n, k, y),
        ),
        (
            "w at offset 8".to_string(),
            tc.bf16(s, &x_ok, &w_bad, m, n, k, y),
        ),
    ];
    expect_refused(&outcomes, before)?;
    let (x_16, w_16) = (view(8192 + 16, m * k)?, view(786_432 + 16, n * k)?);
    let mut out = zeroed(gpu, m * n)?;
    tc.bf16(s, &x_16, &w_16, m, n, k, &mut out).map_err(text)?;
    s.synchronize().map_err(text)?;
    Ok(outcomes.len())
}

/// Launches in a timed batch; weights the batch rotates through, adding up to more than the L2
/// holds, so each launch reads its weight from memory (`gemv_tc_fp8_bench`'s).
const BATCH: usize = 8;
const ROTATION_BYTES: usize = 256 << 20;
const MAX_COPIES: usize = 64;
const WARMUP_BATCHES: usize = 2;
const TIMED_BATCHES: usize = 20;
/// Row counts timed.
const BENCH_ROWS: [usize; 5] = [1, 2, 4, 8, MAX_ROWS];

/// Information, not a verdict: for each projection and `lm_head` and each row count, the median
/// time of a launch (20 batches of 8 after 2 warm-up batches, CUDA events) of the tc kernel and
/// of the BF16 GEMV it replaces (`gemv_reference` for one row, `gemv_rows` for more), timed GEMV,
/// tc, tc, GEMV and averaged per kernel, with GB/s, the share of the day's ceiling and the tc
/// kernel's time over the GEMV's. Bytes: two a weight, plus `x` and `y`.
fn gemv_tc_bf16_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let tc = load(gpu)?;
    let gemv = GemvKernels::load(gpu.context()).map_err(text)?;
    let ceiling = ceiling_gb_s(gpu)?;
    println!("INFO bench gemv_tc_bf16: the day's streaming ceiling is {ceiling:.1} GB/s");
    let s = gpu.stream();
    let start = gpu.context().new_event().map_err(text)?;
    let stop = gpu.context().new_event().map_err(text)?;
    for (n, k) in PROJECTIONS.into_iter().chain([LM_HEAD]) {
        let stored = 2 * n * k;
        let copies = ROTATION_BYTES.div_ceil(stored).clamp(2, MAX_COPIES);
        let host = scattered_bf16(13_300, n * k);
        let weights = (0..copies)
            .map(|_| upload_bf16(gpu, &host))
            .collect::<Result<Vec<_>, String>>()?;
        let x = upload_bf16(gpu, &scattered_bf16(13_301, MAX_ROWS * k))?;
        let mut y = zeroed(gpu, MAX_ROWS * n)?;
        s.synchronize().map_err(text)?;
        let mut launches_made = 0usize;
        let mut time = |use_tc: bool, m: usize| -> Result<f64, String> {
            let mut times = Vec::with_capacity(TIMED_BATCHES);
            for batch in 0..WARMUP_BATCHES + TIMED_BATCHES {
                start.record(s).map_err(text)?;
                for _ in 0..BATCH {
                    let w = &weights[launches_made % copies];
                    launches_made += 1;
                    match (use_tc, m) {
                        (true, _) => tc.bf16(s, &x, w, m, n, k, &mut y),
                        (false, 1) => gemv.reference(s, &x, w, n, k, &mut y),
                        (false, _) => gemv.rows(s, &x, w, m, n, k, &mut y),
                    }
                    .map_err(text)?;
                }
                stop.record(s).map_err(text)?;
                let ms = start.elapsed_ms(&stop).map_err(text)?;
                if batch >= WARMUP_BATCHES {
                    times.push(f64::from(ms) * 1e3 / BATCH as f64);
                }
            }
            times.sort_by(f64::total_cmp);
            Ok(times[times.len() / 2])
        };
        for m in BENCH_ROWS {
            let g1 = time(false, m)?;
            let t1 = time(true, m)?;
            let t2 = time(true, m)?;
            let g2 = time(false, m)?;
            let (tc_us, gemv_us) = ((t1 + t2) / 2.0, (g1 + g2) / 2.0);
            let bytes = (stored + 2 * m * k + 2 * m * n) as u64;
            let gemv_name = if m == 1 {
                "gemv_reference"
            } else {
                "gemv_rows"
            };
            println!(
                "{} (weights from memory; runs {t1:.1}, {t2:.1})",
                bench_line(
                    &format!("gemv_tc_bf16 m {m} n {n} k {k} (splits {})", splits(n, k)),
                    tc_us,
                    bytes,
                    0,
                    ceiling
                )
            );
            println!(
                "{} (weights from memory; runs {g1:.1}, {g2:.1})",
                bench_line(
                    &format!("{gemv_name} m {m} n {n} k {k}"),
                    gemv_us,
                    bytes,
                    0,
                    ceiling
                )
            );
            println!(
                "INFO bench gemv_tc_bf16 m {m} n {n} k {k}: {:.3} of {gemv_name}'s time",
                tc_us / gemv_us
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use torclm_kernels::gemv_tc::accepts;

    #[test]
    fn the_shapes_are_taken_and_exact() {
        for (n, k) in [(256, 12_288), (48, 4224), (16, 1024), (4112, 2176), LM_HEAD] {
            assert!(accepts(n, k), "{n} x {k}");
        }
        assert_eq!(splits(LM_HEAD.0, LM_HEAD.1), 2);
        assert!(exact_in_fp32(12_288, 16));
    }
}
