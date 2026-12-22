//! `gemv_nvfp4_planted`: the planted faults of the NVFP4 GEMV (review focus 1, "the wrong scale,
//! plausibly"): each gives fluent wrong values, and each must fail at its place in both kernels.

use std::path::Path;

use torclm_gpu::Gpu;
use torclm_kernels::gemv::accumulation_depth;
use torclm_reference::compare::bounds;

use super::{GLOBALS, Nvfp4Matrix, load, random_packed};
use crate::kit::{download, expect_planted_only, random_bf16, upload};

/// The matrix: `[1024][4096]`, 256 block scales a row.
const N: usize = 1024;
const K: usize = 4096;
/// Rows of `x` the batched kernel runs.
const M: usize = 4;
/// The weight row the row faults are planted in.
const ROW: usize = 777;
/// The fused region's global scale, and the other region's (gate/up beside q/k/v).
const GLOBAL: f32 = GLOBALS[0];
const OTHER_REGION: f32 = GLOBALS[1];

/// Block scales whose neighbours along a row differ by a factor of 2 to 8 (E4M3 `0x30` to
/// `0x48`, by a pattern that never repeats between two neighbours): a scale read from the next
/// block always changes that block's products.
fn planted_scales() -> Vec<u8> {
    let per_row = K / 16;
    (0..N * per_row)
        .map(|b| [0x30u8, 0x38, 0x40, 0x48][(b / per_row + b % per_row) % 4])
        .collect()
}

/// Each fault is planted after the float64 reference was made, alone (the previous repaired):
/// - `nvfp4_planted_nibble_swap`: one byte of row 777 holding codes 7 (6) and 1 (0.5) at two
///   positions where every row of `x` differs by more than 1/2 has its nibbles swapped: row 777;
/// - `nvfp4_planted_next_block_scale`: row 777 reads each block's scale from the next block
///   (the last from the first): row 777;
/// - `nvfp4_planted_wrong_region_global`: the other fused region's global scale: every output;
/// - `nvfp4_planted_inverted_global`: `1 / global` (Red Hat's convention read as ModelOpt's):
///   every output;
/// - `nvfp4_planted_byte_flip`: the sign bit of a code 7 (6) at row 777 flipped: row 777.
pub(super) fn gemv_nvfp4_planted(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let x = random_bf16(4000, M * K, 1.0);
    // An even position past 2,000 where both values of a byte differ by more than 1/2 in every row
    // of `x`, and another where every row's value is large.
    let swap_at = (2000..K / 2)
        .find(|&b| (0..M).all(|r| (x[r * K + 2 * b] - x[r * K + 2 * b + 1]).abs() > 0.5))
        .ok_or("no byte where every row of x differs")?;
    let flip_at = (swap_at + 8..K / 2)
        .find(|&b| (0..M).all(|r| x[r * K + 2 * b].abs() > 0.5))
        .ok_or("no byte where every row of x is large")?;
    let mut packed = random_packed(4001, N * K / 2);
    packed[ROW * K / 2 + swap_at] = 0x17;
    packed[ROW * K / 2 + flip_at] = 0x07;
    // The two planted bytes' blocks get scale 16 (`0x58`, above every other block's), so each
    // fault moves its output by many times the bound.
    let mut scales = planted_scales();
    for b in [swap_at, flip_at] {
        scales[ROW * (K / 16) + 2 * b / 16] = 0x58;
    }
    let mut w = Nvfp4Matrix::new(gpu, (N, K), packed.clone(), scales.clone(), GLOBAL)?;
    let (want, sum_abs) = w.reference(&x, M)?;
    let bound = |i: usize| bounds::dot_output(want[i], accumulation_depth(K), sum_abs[i]);
    let x = upload(gpu, &x)?;
    let at_row = |i: usize| i % N == ROW;
    let everywhere = |_: usize| true;

    let check = |what: &str, w: &Nvfp4Matrix, planted: &dyn Fn(usize) -> bool| {
        let one = download(gpu, &kernels.reference(gpu, &x, w)?)?;
        let batch = download(gpu, &kernels.rows(gpu, &x, w, M)?)?;
        expect_planted_only(
            &format!("gemv_nvfp4_reference {what}"),
            &one,
            &want[..N],
            &bound,
            planted,
        )?;
        expect_planted_only(
            &format!("gemv_nvfp4_rows {what}"),
            &batch,
            &want,
            &bound,
            planted,
        )?;
        // Every row of the batch sees the fault.
        for r in 0..M {
            let i = r * N + ROW;
            if (batch[i] - want[i]).abs() <= bound(i) {
                return Err(format!("gemv_nvfp4_rows {what}: row {r} of x missed it"));
            }
        }
        println!("INFO {what}: fails at its place in both kernels, nowhere else");
        Ok::<(), String>(())
    };

    let mut swapped = packed.clone();
    swapped[ROW * K / 2 + swap_at] = 0x71;
    w.set(gpu, &swapped, &scales)?;
    check("nvfp4_planted_nibble_swap", &w, &at_row)?;

    let per_row = K / 16;
    let mut shifted = scales.clone();
    for b in 0..per_row {
        shifted[ROW * per_row + b] = scales[ROW * per_row + (b + 1) % per_row];
    }
    w.set(gpu, &packed, &shifted)?;
    check("nvfp4_planted_next_block_scale", &w, &at_row)?;
    w.set(gpu, &packed, &scales)?;

    w.global = OTHER_REGION;
    check("nvfp4_planted_wrong_region_global", &w, &everywhere)?;
    w.global = 1.0 / GLOBAL;
    check("nvfp4_planted_inverted_global", &w, &everywhere)?;
    w.global = GLOBAL;

    let mut flipped = packed.clone();
    flipped[ROW * K / 2 + flip_at] ^= 0x08;
    w.set(gpu, &flipped, &scales)?;
    check("nvfp4_planted_byte_flip", &w, &at_row)?;

    // Repaired, the matrix passes again (the faults were the only difference).
    w.set(gpu, &packed, &scales)?;
    let one = download(gpu, &kernels.reference(gpu, &x, &w)?)?;
    crate::kit::expect_pass(
        "gemv_nvfp4_reference after the repair",
        &one,
        &want[..N],
        &bound,
    )?;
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
        assert_ne!(GLOBAL, OTHER_REGION);
    }
}
