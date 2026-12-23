//! The planted faults of the tensor-core kernel (`gemv_tc::Plant`, the entry
//! `gemv_tc_nvfp4_planted`): each must fail the comparison that guards against it, and the same
//! launch without the fault must pass it.

use std::path::Path;

use torclm_gpu::Gpu;
use torclm_kernels::gemv_tc::Plant;
use torclm_reference::compare::bounds;

use super::order::{WARP_ORDER, WARP_ORDER_SWAPPED, WarpOrderCase};
use super::{bound, load, run};
use crate::kernels_gemv_nvfp4::{GLOBALS, Nvfp4Matrix, random_packed};
use crate::kit::{download, expect_pass, expect_planted, random_bf16, upload};

/// The matrix of the scale and fragment faults: `[1024][4096]`.
const N: usize = 1024;
const K: usize = 4096;

/// The warps' partials added in order 7 to 0: on the warp-order case every output moves by a
/// BF16 step (`2^24` against `2^24 + 2^17`, times the row's power of two), which only a
/// bit-exact comparison sees (both are within `dot_mma_output` of float64). The planted result
/// is the CPU order reference's in order 7 to 0, bit for bit.
pub(super) fn gemv_tc_planted_warp_order_swapped(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let tc = load(gpu)?;
    let case = WarpOrderCase::new(gpu)?;
    let m = torclm_kernels::gemv::MAX_ROWS;
    let got = download(
        gpu,
        &run(gpu, &tc, &case.x, &case.w, m, Plant::WarpOrderSwapped)?,
    )?;
    expect_planted(
        "gemv_tc_planted_warp_order_swapped",
        &got,
        &case.want(WARP_ORDER),
        &|_| bounds::exact(),
        &|_| true,
    )?;
    expect_pass(
        "gemv_tc_planted_warp_order_swapped against the reference in order 7 to 0",
        &got,
        &case.want(WARP_ORDER_SWAPPED),
        &|_| bounds::exact(),
    )?;
    println!("INFO gemv_tc_planted_warp_order_swapped: caught, bit for bit");
    Ok(())
}

/// Block scales whose neighbours along a row differ by a factor of 2 to 8 (E4M3 `0x30` to
/// `0x48`, a pattern that never repeats between two neighbours).
fn planted_scales() -> Vec<u8> {
    let per_row = K / 16;
    (0..N * per_row)
        .map(|b| [0x30u8, 0x38, 0x40, 0x48][(b / per_row + b % per_row) % 4])
        .collect()
}

/// Half the blocks read their neighbour's scale: every output leaves `dot_mma_output`.
pub(super) fn gemv_tc_planted_next_block_scale(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let tc = load(gpu)?;
    let w = Nvfp4Matrix::new(
        gpu,
        (N, K),
        random_packed(7400, N * K / 2),
        planted_scales(),
        GLOBALS[0],
    )?;
    let m = 4;
    let x = random_bf16(7401, m * K, 1.0);
    let (want, sum_abs) = w.reference(&x, m)?;
    let bound = bound(&want, &sum_abs, K);
    let x = upload(gpu, &x)?;
    expect_pass(
        "gemv_tc_planted_next_block_scale, not planted",
        &download(gpu, &run(gpu, &tc, &x, &w, m, Plant::None)?)?,
        &want,
        &bound,
    )?;
    let got = download(gpu, &run(gpu, &tc, &x, &w, m, Plant::NextBlockScale)?)?;
    expect_planted(
        "gemv_tc_planted_next_block_scale",
        &got,
        &want,
        &bound,
        &|_| true,
    )?;
    let outside = (0..got.len())
        .filter(|&i| (got[i] - want[i]).abs() > bound(i))
        .count();
    println!(
        "INFO gemv_tc_planted_next_block_scale: caught, {outside} of {} outputs outside the bound",
        got.len()
    );
    Ok(())
}

/// Batch row `g` reads row `g ^ 1` of `x` (the B fragment's neighbouring column): at 4 and 9
/// rows the outputs leave `dot_mma_output`; at one row there is no neighbour, and the planted
/// launch passes (the fault is confined to what it says).
pub(super) fn gemv_tc_planted_neighbour_b_fragment(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    let tc = load(gpu)?;
    let w = Nvfp4Matrix::random(gpu, 7500, (N, K), GLOBALS[1])?;
    let x = random_bf16(7501, 9 * K, 1.0);
    let (want, sum_abs) = w.reference(&x, 9)?;
    let bound = bound(&want, &sum_abs, K);
    let x = upload(gpu, &x)?;
    for m in [4, 9] {
        let got = download(gpu, &run(gpu, &tc, &x, &w, m, Plant::NeighbourBFragment)?)?;
        expect_planted(
            &format!("gemv_tc_planted_neighbour_b_fragment m {m}"),
            &got,
            &want[..m * N],
            &bound,
            &|_| true,
        )?;
    }
    expect_pass(
        "gemv_tc_planted_neighbour_b_fragment m 1 (no neighbour)",
        &download(gpu, &run(gpu, &tc, &x, &w, 1, Plant::NeighbourBFragment)?)?,
        &want[..N],
        &bound,
    )?;
    println!("INFO gemv_tc_planted_neighbour_b_fragment: caught at 4 and 9 rows");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbouring_block_scales_differ() {
        let (s, per_row) = (planted_scales(), K / 16);
        for b in 0..s.len() {
            let next = s[(b / per_row) * per_row + (b % per_row + 1) % per_row];
            assert_ne!(s[b], next, "block {b}");
        }
    }
}
