//! Checks of the tensor-core decode kernel (0.7.0 V2): `gemv_tc_nvfp4`; `gemv_tc_fp8` (V9) in
//! [`fp8`]; `gemv_tc_bf16` (V12) in [`bf16`].
//!
//! **The bound** (written before the kernel first ran in the kit). Every weight is dequantized by
//! ModelOpt's rule, exactly as `gemv_nvfp4` does; then the products are exact (BF16 × BF16 in an
//! MMA), a warp chains `k / 8` of them through its MMAs into an FP32 accumulator (tensor cores
//! align and truncate: `bounds::dot_mma`), and the eight warps' partials are added in FP32,
//! rounding to nearest. So an output against float64 is held to
//! `bounds::dot_mma_output(want, gemv_tc::accumulation_depth(k), sum_abs)`, depth `k / 8 + 8`.
//! The kernel's order is not the GEMV's: its bits are not `gemv_nvfp4`'s (a new reference set).
//!
//! - `gemv_tc_nvfp4_matches_cpu`: the served projections and edges, 1 to 16 rows, against
//!   float64.
//! - `gemv_tc_nvfp4_exact_inputs`: integer-valued inputs, bound zero; and the warp-order case
//!   ([`order`]), whose result depends on the order of the warps' sum, against the CPU's tc order
//!   reference, bound zero.
//! - `gemv_tc_nvfp4_rows_invariant`: every row of 1- to 16-row launches has the bits of a
//!   one-row launch of that row, on the served projections.
//! - `gemv_tc_fused_equals_members_at_fused_splits` (in `fused`, NVFP4 and FP8): a fused q/k/v
//!   weight equals its members bit for bit at the same split-k.
//! - `gemv_tc_planted_*` (in `faults`), `gemv_tc_nvfp4_refuses_bad_shapes` (in `refusals`),
//!   `gemv_tc_nvfp4_bench` (in `bench`).

mod bench;
mod bf16;
mod faults;
mod fp8;
mod fused;
pub(crate) mod order;
mod refusals;

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::gemv::MAX_ROWS;
use torclm_kernels::gemv_tc::{GemvTc, Plant, accumulation_depth};
use torclm_reference::compare::bounds;

use crate::checks::Check;
use crate::gemm_inputs::PROJECTIONS;
use crate::kernels_gemv::scattered_bf16;
use crate::kernels_gemv_fp8::{bits, same_bits, upload_bf16};
use crate::kernels_gemv_nvfp4::{GLOBALS, Nvfp4Matrix, random_packed};
use crate::kernels_rows::{text, zeroed};
use crate::kit::{download, exact_in_fp32, expect_pass, random_bf16, small_integers};

/// Every check of the tensor-core decode kernel, in the order they run.
pub fn all() -> Vec<Check> {
    let nvfp4: Vec<Check> = vec![
        ("gemv_tc_nvfp4_matches_cpu", gemv_tc_nvfp4_matches_cpu),
        ("gemv_tc_nvfp4_exact_inputs", gemv_tc_nvfp4_exact_inputs),
        ("gemv_tc_nvfp4_rows_invariant", gemv_tc_nvfp4_rows_invariant),
        (
            "gemv_tc_fused_equals_members_at_fused_splits",
            fused::gemv_tc_fused_equals_members_at_fused_splits,
        ),
        (
            "gemv_tc_planted_warp_order_swapped",
            faults::gemv_tc_planted_warp_order_swapped,
        ),
        (
            "gemv_tc_planted_next_block_scale",
            faults::gemv_tc_planted_next_block_scale,
        ),
        (
            "gemv_tc_planted_neighbour_b_fragment",
            faults::gemv_tc_planted_neighbour_b_fragment,
        ),
        (
            "gemv_tc_nvfp4_refuses_bad_shapes",
            refusals::gemv_tc_nvfp4_refuses_bad_shapes,
        ),
        ("gemv_tc_nvfp4_bench", bench::gemv_tc_nvfp4_bench),
    ];
    nvfp4
        .into_iter()
        .chain(fp8::all())
        .chain(bf16::all())
        .collect()
}

/// Edges as `(n, k)`: one block at the smallest `k` (one super-chunk a warp); 65 blocks at `k`
/// 1,152 (nine super-chunks: warp 0 takes two, its second iteration adds one of two); 2 blocks
/// at `k` 4,224 (33 super-chunks: warp 0 three iterations, the last half-filled).
const EDGES: [(usize, usize); 3] = [(16, 1024), (1040, 1152), (32, 4224)];

/// The FP8 kernel's edges (`n` a multiple of 128, its scale grid): one tile row of the grid at
/// the smallest `k`; 9 grid rows at `k` 1,152 (nine super-chunks: warp 0 takes two, its second
/// iteration adds one of two); one at `k` 4,224 (33 super-chunks, four blocks a tile: the last
/// iteration half-filled).
const EDGES_FP8: [(usize, usize); 3] = [(128, 1024), (1152, 1152), (128, 4224)];

/// Row counts against float64: one tile partly and wholly filled, then two.
const ROWS: [usize; 7] = [1, 2, 3, 4, 8, 9, MAX_ROWS];

/// The bound of output `i` for reduction width `k`.
fn bound(want: &[f64], sum_abs: &[f64], k: usize) -> impl Fn(usize) -> f64 {
    move |i| bounds::dot_mma_output(want[i], accumulation_depth(k), sum_abs[i])
}

/// `gemv_tc_nvfp4` on the first `m` rows of `x`, plain or with a planted fault.
pub(crate) fn run(
    gpu: &Gpu,
    tc: &GemvTc,
    x: &DeviceBuffer<Bf16>,
    w: &Nvfp4Matrix,
    m: usize,
    plant: Plant,
) -> Result<DeviceBuffer<Bf16>, String> {
    let mut y = zeroed(gpu, m * w.n)?;
    let s = gpu.stream();
    match plant {
        Plant::None => tc.nvfp4(s, x, w.weight(), m, w.n, w.k, &mut y),
        _ => tc.nvfp4_planted(s, x, w.weight(), (m, w.n, w.k), &mut y, plant),
    }
    .map_err(text)?;
    Ok(y)
}

pub(crate) fn load(gpu: &Gpu) -> Result<GemvTc, String> {
    GemvTc::load(gpu.context()).map_err(text)
}

/// Every output against float64, with `dot_mma_output`.
fn gemv_tc_nvfp4_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let tc = load(gpu)?;
    for (case, (n, k)) in PROJECTIONS.into_iter().chain(EDGES).enumerate() {
        let seed = 7100 + 10 * case as u64;
        let w = Nvfp4Matrix::random(gpu, seed, (n, k), GLOBALS[case % GLOBALS.len()])?;
        let x = random_bf16(seed + 1, MAX_ROWS * k, 1.0);
        let (want, sum_abs) = w.reference(&x, MAX_ROWS)?;
        let bound = bound(&want, &sum_abs, k);
        let x = crate::kit::upload(gpu, &x)?;
        for m in ROWS {
            expect_pass(
                &format!("gemv_tc_nvfp4 m {m} n {n} k {k}"),
                &download(gpu, &run(gpu, &tc, &x, &w, m, Plant::None)?)?,
                &want[..m * n],
                &bound,
            )?;
        }
    }
    Ok(())
}

/// The exact-input case, bound zero: every E2M1 code, block scales 1, 2 and 4 by block (a scale
/// from the wrong block changes the sum), global 1/4, `x` integers from -16 to 16. Weights are
/// multiples of 1/8 up to 6, products up to 96: counted in eighths, `k · 96 · 8 < 2^24` keeps
/// every partial an FP32 value, the MMAs' included (their alignment drops nothing from a
/// multiple of 1/8 below `2^21`), so each output is the BF16 rounding of the exact sum. Then
/// the warp-order case ([`order`]) and the split order cases (2 and 4 blocks a tile) against the
/// tc order reference, bound zero. The shapes run 4 (12,288 and 4,224), 1 (1,024) and 2 (4,112 ×
/// 2,176: 17 super-chunks, the last iteration half used) blocks a tile.
fn gemv_tc_nvfp4_exact_inputs(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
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
        if !exact_in_fp32(48 * k, 4) {
            return Err(format!("k {k} is not exact in FP32 for these inputs"));
        }
        let seed = 7300 + 10 * case as u64;
        let packed = random_packed(seed, n * k / 2);
        let scales = (0..n * k / 16).map(|b| [0x38, 0x40, 0x48][b % 3]).collect();
        let w = Nvfp4Matrix::new(gpu, (n, k), packed, scales, 0.25)?;
        let x = small_integers(seed + 1, MAX_ROWS * k, MAX);
        let (want, _) = w.reference(&x, MAX_ROWS)?;
        let x = crate::kit::upload(gpu, &x)?;
        for m in [1, 5, MAX_ROWS] {
            expect_pass(
                &format!("gemv_tc_nvfp4 exact inputs m {m} n {n} k {k}"),
                &download(gpu, &run(gpu, &tc, &x, &w, m, Plant::None)?)?,
                &want[..m * n],
                &|_| bounds::exact(),
            )?;
        }
    }
    let case = order::WarpOrderCase::new(gpu)?;
    let want = case.want(order::WARP_ORDER);
    expect_pass(
        "gemv_tc_nvfp4 warp-order case against the tc order reference",
        &download(
            gpu,
            &run(gpu, &tc, &case.x, &case.w, MAX_ROWS, Plant::None)?,
        )?,
        &want,
        &|_| bounds::exact(),
    )?;
    for k in order::SPLIT_CASES {
        let case = order::SplitOrderCase::new(gpu, k)?;
        expect_pass(
            &format!(
                "gemv_tc_nvfp4 split order case 16 x {k} ({} blocks a tile) against the tc order \
                 reference",
                torclm_kernels::gemv_tc::splits(16, k)
            ),
            &download(
                gpu,
                &run(gpu, &tc, &case.x, &case.w, MAX_ROWS, Plant::None)?,
            )?,
            &case.want(),
            &|_| bounds::exact(),
        )?;
    }
    Ok(())
}

/// Every row of 1- to 16-row launches has the bits a one-row launch of that row gives, on the
/// served projections.
fn gemv_tc_nvfp4_rows_invariant(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let tc = load(gpu)?;
    for (case, (n, k)) in PROJECTIONS.into_iter().chain(EDGES).enumerate() {
        let w = Nvfp4Matrix::random(gpu, 7700 + case as u64, (n, k), GLOBALS[case % 3])?;
        let x = scattered_bf16(7800 + case as u64, MAX_ROWS * k);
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
                    &format!("gemv_tc_nvfp4 row {r} of {m} n {n} k {k}"),
                    &batch[r * n..(r + 1) * n],
                    want,
                )?;
            }
        }
        println!(
            "INFO gemv_tc_nvfp4 n {n} k {k}: every row of 1- to 16-row launches has its one-row \
             bits"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use torclm_kernels::gemv_tc::accepts;

    #[test]
    fn the_shapes_are_taken() {
        for (n, k) in PROJECTIONS.into_iter().chain(EDGES) {
            assert!(accepts(n, k), "{n} x {k}");
        }
        assert!(EDGES.iter().any(|&(_, k)| (k / 128) % 8 != 0));
        for (n, k) in PROJECTIONS.into_iter().chain(EDGES_FP8) {
            assert!(torclm_kernels::gemv_tc::accepts_fp8(n, k), "{n} x {k}");
        }
        assert!(ROWS.contains(&8) && ROWS.contains(&9));
    }

    #[test]
    fn the_exact_case_stays_exact() {
        assert!(exact_in_fp32(48 * 12_288, 4));
    }
}
