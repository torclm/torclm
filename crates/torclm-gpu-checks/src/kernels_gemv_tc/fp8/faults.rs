//! The planted faults of the FP8 tensor-core kernel (`gemv_tc::Plant`, the entries
//! `gemv_tc_fp8_planted` and `gemv_tc_fp8_planted_split4`): each must fail the comparison that
//! guards against it, and the same launch without the fault must pass it.

use std::path::Path;

use torclm_gpu::Gpu;
use torclm_kernels::fp8::grid_cells;
use torclm_kernels::gemv::MAX_ROWS;
use torclm_kernels::gemv_tc::Plant;
use torclm_kernels::launches;
use torclm_reference::compare::bounds;

use super::super::order::{WARP_ORDER, WARP_ORDER_SWAPPED, case_x, split_case_x};
use super::super::{bound, load};
use super::{OrderCase, RANK_K, rank_case_want, rank_case_x, run};
use crate::kernels_gemv_fp8::{Fp8Matrix, random_fp8};
use crate::kit::{download, expect_pass, expect_planted, random_bf16, upload};

/// The warps' partials added in order 7 to 0: on the warp-order case every output moves by a
/// BF16 step, which only a bit-exact comparison sees; the planted result is the CPU order
/// reference's in order 7 to 0, bit for bit.
pub(super) fn gemv_tc_fp8_planted_warp_order_swapped(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    let tc = load(gpu)?;
    let case = OrderCase::new(gpu, 1024, case_x())?;
    let got = download(
        gpu,
        &run(
            gpu,
            &tc,
            &case.x,
            &case.w,
            MAX_ROWS,
            Plant::WarpOrderSwapped,
        )?,
    )?;
    expect_planted(
        "gemv_tc_fp8_planted_warp_order_swapped",
        &got,
        &case.want(WARP_ORDER, 1),
        &|_| bounds::exact(),
        &|_| true,
    )?;
    expect_pass(
        "gemv_tc_fp8_planted_warp_order_swapped against the reference in order 7 to 0",
        &got,
        &case.want(WARP_ORDER_SWAPPED, 1),
        &|_| bounds::exact(),
    )?;
    println!("INFO gemv_tc_fp8_planted_warp_order_swapped: caught, bit for bit");
    Ok(())
}

/// The ranks' sums added in order 3 to 0 (entry `gemv_tc_fp8_planted_split4`): on the rank-order
/// case every output moves by a BF16 step; the planted result is the reversed reference's, bit
/// for bit. A shape that does not split in 4 is refused for this plant.
pub(super) fn gemv_tc_fp8_planted_rank_order_reversed(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    let tc = load(gpu)?;
    let case = OrderCase::new(gpu, RANK_K, rank_case_x())?;
    let got = download(
        gpu,
        &run(
            gpu,
            &tc,
            &case.x,
            &case.w,
            MAX_ROWS,
            Plant::RankOrderReversed,
        )?,
    )?;
    expect_planted(
        "gemv_tc_fp8_planted_rank_order_reversed",
        &got,
        &rank_case_want(&case, true),
        &|_| bounds::exact(),
        &|_| true,
    )?;
    expect_pass(
        "gemv_tc_fp8_planted_rank_order_reversed against the reference in rank order 3 to 0",
        &got,
        &rank_case_want(&case, false),
        &|_| bounds::exact(),
    )?;
    let two = OrderCase::new(gpu, 2048, split_case_x(2048, 2))?;
    let before = launches::count();
    if run(gpu, &tc, &two.x, &two.w, MAX_ROWS, Plant::RankOrderReversed).is_ok()
        || launches::count() != before
    {
        return Err("the rank-order plant ran on a shape split in 2".to_string());
    }
    println!("INFO gemv_tc_fp8_planted_rank_order_reversed: caught, bit for bit");
    Ok(())
}

/// The matrix of the scale and fragment faults: `[1024][4096]`.
const N: usize = 1024;
const K: usize = 4096;

/// A grid whose neighbouring cells along a row differ by a factor of 2 to 8.
fn planted_grid() -> Vec<f32> {
    let per_row = K / 128;
    (0..grid_cells(N, K))
        .map(|c| [0.0039, 0.0078, 0.0156, 0.0312][(c / per_row + c % per_row) % 4])
        .collect()
}

/// Every even super-chunk reads the next one's cell: the outputs leave `dot_mma_output`.
pub(super) fn gemv_tc_fp8_planted_next_scale_cell(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    let tc = load(gpu)?;
    let w = Fp8Matrix::new(gpu, (N, K), random_fp8(9400, N * K), planted_grid())?;
    let m = 4;
    let x = random_bf16(9401, m * K, 1.0);
    let (want, sum_abs) = w.reference(&x, m)?;
    let bound = bound(&want, &sum_abs, K);
    let x = upload(gpu, &x)?;
    expect_pass(
        "gemv_tc_fp8_planted_next_scale_cell, not planted",
        &download(gpu, &run(gpu, &tc, &x, &w, m, Plant::None)?)?,
        &want,
        &bound,
    )?;
    let got = download(gpu, &run(gpu, &tc, &x, &w, m, Plant::NextBlockScale)?)?;
    expect_planted(
        "gemv_tc_fp8_planted_next_scale_cell",
        &got,
        &want,
        &bound,
        &|_| true,
    )?;
    let outside = (0..got.len())
        .filter(|&i| (got[i] - want[i]).abs() > bound(i))
        .count();
    println!(
        "INFO gemv_tc_fp8_planted_next_scale_cell: caught, {outside} of {} outputs outside the \
         bound",
        got.len()
    );
    Ok(())
}

/// Batch row `g` reads row `g ^ 1` of `x`: at 4 and 9 rows the outputs leave the bound; at one
/// row there is no neighbour, and the planted launch passes.
pub(super) fn gemv_tc_fp8_planted_neighbour_b_fragment(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    let tc = load(gpu)?;
    let w = Fp8Matrix::random(gpu, 9500, (N, K))?;
    let x = random_bf16(9501, 9 * K, 1.0);
    let (want, sum_abs) = w.reference(&x, 9)?;
    let bound = bound(&want, &sum_abs, K);
    let x = upload(gpu, &x)?;
    for m in [4, 9] {
        let got = download(gpu, &run(gpu, &tc, &x, &w, m, Plant::NeighbourBFragment)?)?;
        expect_planted(
            &format!("gemv_tc_fp8_planted_neighbour_b_fragment m {m}"),
            &got,
            &want[..m * N],
            &bound,
            &|_| true,
        )?;
    }
    expect_pass(
        "gemv_tc_fp8_planted_neighbour_b_fragment m 1 (no neighbour)",
        &download(gpu, &run(gpu, &tc, &x, &w, 1, Plant::NeighbourBFragment)?)?,
        &want[..N],
        &bound,
    )?;
    println!("INFO gemv_tc_fp8_planted_neighbour_b_fragment: caught at 4 and 9 rows");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbouring_cells_differ() {
        let (g, per_row) = (planted_grid(), K / 128);
        for c in 0..g.len() {
            if c % per_row + 1 < per_row {
                assert_ne!(g[c], g[c + 1], "cell {c}");
            }
        }
    }
}
