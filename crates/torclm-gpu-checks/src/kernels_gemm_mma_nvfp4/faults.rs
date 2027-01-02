//! `gemm_mma_nvfp4_planted`: the planted faults of the NVFP4 GEMM (review focus 1, "the wrong
//! scale, plausibly"), the GEMV's five, and a stale stage (0.9.0 W5), each failing at its place in
//! every configuration and the reference.

use std::path::Path;

use torclm_gpu::Gpu;

use super::{Kernel, load};
use crate::kernels_gemv_nvfp4::{GLOBALS, Nvfp4Matrix, random_packed};
use crate::kit::{download, expect_pass, expect_planted_only, random_bf16, upload};

/// The matrix: `[1024][4096]`, 256 block scales a row (`k` is four times `n`, so 1,024 rows run
/// on `gemm_mma_nvfp4_deep`).
const N: usize = 1024;
const K: usize = 4096;
/// The weight row the row faults are planted in.
const ROW: usize = 777;
/// The planted bytes of row [`ROW`] (byte `b` holds values `2 b` and `2 b + 1`), in different
/// blocks.
const SWAP_AT: usize = 1500;
const FLIP_AT: usize = 1600;
/// The byte the stale-stage fault hangs on, in stage [`STALE_STAGE`] (32 values, 16 bytes), away
/// from the other faults' blocks: in row [`ROW`] that stage is zeros but this byte (code 7, scale
/// 16, beside value 1 of every row of `x`) and the stage before it all zeros, so a stage whose
/// producer was skipped (the BF16 tile still holding the earlier stage) loses that byte's product.
const STALE_AT: usize = 800;
const STALE_STAGE: usize = STALE_AT / 16;
/// The fused region's global scale, and the other region's.
const GLOBAL: f32 = GLOBALS[0];
const OTHER_REGION: f32 = GLOBALS[1];

/// The launches: `gemm_mma_nvfp4` at 7 rows (small), 17 (large) and 1,024 (deep), and the
/// reference at 17.
const RUNS: [(Kernel, usize); 4] = [
    (Kernel::Mma, 7),
    (Kernel::Mma, 17),
    (Kernel::Mma, 1024),
    (Kernel::Reference, 17),
];

/// The rows of `y` compared for a launch of `m` rows: the first 17 and three far ones (another
/// tile of every configuration), those below `m`.
fn checked_rows(m: usize) -> Vec<usize> {
    (0..17).chain([300, 777, 1023]).filter(|&r| r < m).collect()
}

/// Block scales whose neighbours along a row differ by a factor of 2 to 8 (E4M3 `0x30` to `0x48`,
/// a pattern that never repeats between two neighbours): a scale read from the next block always
/// changes that block's products.
fn planted_scales() -> Vec<u8> {
    let per_row = K / 16;
    (0..N * per_row)
        .map(|b| [0x30u8, 0x38, 0x40, 0x48][(b / per_row + b % per_row) % 4])
        .collect()
}

/// A planted fault: its name, the packed codes, the block scales and the global scale it runs
/// with, and whether only column [`ROW`] may fail.
type Fault<'a> = (&'a str, &'a [u8], &'a [u8], f32, bool);

/// Each fault is planted after the float64 reference was made, alone (the previous repaired),
/// for every launch of [`RUNS`] at the rows [`checked_rows`] gives:
/// - `nvfp4_planted_nibble_swap`: one byte of row 777 holding codes 7 (6) and 1 (0.5), beside
///   values 1 and -1 of every row of `x`, has its nibbles swapped: column 777 only;
/// - `nvfp4_planted_next_block_scale`: row 777 reads each block's scale from the next block (the
///   last from the first): column 777;
/// - `nvfp4_planted_wrong_region_global`: the other fused region's global scale: every output;
/// - `nvfp4_planted_inverted_global`: `1 / global`: every output;
/// - `nvfp4_planted_byte_flip`: the sign bit of a code 7 (6) at row 777 flipped: column 777;
/// - `nvfp4_planted_producer_stage_skipped` (0.9.0 W5): row 777's stage [`STALE_STAGE`] reads as
///   the stage before it, as a BF16 tile left unconverted would: column 777.
///
/// The two planted bytes' blocks get scale 16 (`0x58`, above every other block's), so each fault
/// moves its output by many times the bound; the column faults must be seen by every checked row.
pub(super) fn gemm_mma_nvfp4_planted(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let most = RUNS.iter().map(|&(_, m)| m).max().unwrap_or(1);
    // Random `x`, then at the two planted bytes' positions values set in every row, so each fault
    // must change every row's output: 1 and -1 beside the swapped byte, 1 at the flipped one.
    let mut x = random_bf16(6100, most * K, 1.0);
    let (swap_at, flip_at) = (SWAP_AT, FLIP_AT);
    for r in 0..most {
        x[r * K + 2 * swap_at] = 1.0;
        x[r * K + 2 * swap_at + 1] = -1.0;
        x[r * K + 2 * flip_at] = 1.0;
        x[r * K + 2 * STALE_AT] = 1.0;
    }
    let mut packed = random_packed(6101, N * K / 2);
    let stale = ROW * K / 2 + STALE_STAGE * 16;
    packed[stale - 16..stale + 16].fill(0);
    packed[ROW * K / 2 + STALE_AT] = 0x07;
    packed[ROW * K / 2 + swap_at] = 0x17;
    packed[ROW * K / 2 + flip_at] = 0x07;
    let mut scales = planted_scales();
    for b in [swap_at, flip_at, STALE_AT] {
        scales[ROW * (K / 16) + 2 * b / 16] = 0x58;
    }
    let mut w = Nvfp4Matrix::new(gpu, (N, K), packed.clone(), scales.clone(), GLOBAL)?;
    let x_device = upload(gpu, &x)?;

    let per_row = K / 16;
    let mut swapped = packed.clone();
    swapped[ROW * K / 2 + swap_at] = 0x71;
    let mut shifted = scales.clone();
    for b in 0..per_row {
        shifted[ROW * per_row + b] = scales[ROW * per_row + (b + 1) % per_row];
    }
    let mut flipped = packed.clone();
    flipped[ROW * K / 2 + flip_at] ^= 0x08;
    let mut skipped = packed.clone();
    skipped.copy_within(stale - 16..stale, stale);
    let faults: [Fault; 6] = [
        ("nvfp4_planted_nibble_swap", &swapped, &scales, GLOBAL, true),
        (
            "nvfp4_planted_next_block_scale",
            &packed,
            &shifted,
            GLOBAL,
            true,
        ),
        (
            "nvfp4_planted_wrong_region_global",
            &packed,
            &scales,
            OTHER_REGION,
            false,
        ),
        (
            "nvfp4_planted_inverted_global",
            &packed,
            &scales,
            1.0 / GLOBAL,
            false,
        ),
        ("nvfp4_planted_byte_flip", &flipped, &scales, GLOBAL, true),
        (
            "nvfp4_planted_producer_stage_skipped",
            &skipped,
            &scales,
            GLOBAL,
            true,
        ),
    ];

    for (kernel, m) in RUNS {
        let rows = checked_rows(m);
        let x_rows: Vec<f64> = rows
            .iter()
            .flat_map(|&r| x[r * K..(r + 1) * K].iter().copied())
            .collect();
        let (want, sum_abs) = w.reference(&x_rows, rows.len())?;
        let bound = |i: usize| kernel.bound(want[i], K, sum_abs[i]);
        let name = kernel.name(m, N, K);
        let run = |w: &Nvfp4Matrix| -> Result<Vec<f64>, String> {
            let y = download(gpu, &kernels.run(gpu, kernel, &x_device, w, m)?)?;
            Ok(rows
                .iter()
                .flat_map(|&r| y[r * N..(r + 1) * N].iter().copied())
                .collect())
        };
        expect_pass(
            &format!("{name} m {m} before the planted faults"),
            &run(&w)?,
            &want,
            &bound,
        )?;
        for (what, faulty_packed, faulty_scales, global, at_row) in faults {
            w.set(gpu, faulty_packed, faulty_scales)?;
            w.global = global;
            let got = run(&w)?;
            w.set(gpu, &packed, &scales)?;
            w.global = GLOBAL;
            let planted = |i: usize| !at_row || i % N == ROW;
            expect_planted_only(
                &format!("{name} m {m} {what}"),
                &got,
                &want,
                &bound,
                &planted,
            )?;
            if at_row {
                for (at, &r) in rows.iter().enumerate() {
                    let i = at * N + ROW;
                    if (got[i] - want[i]).abs() <= bound(i) {
                        return Err(format!("{name} m {m} {what}: row {r} of x missed it"));
                    }
                }
            }
        }
        expect_pass(
            &format!("{name} m {m} after the repair"),
            &run(&w)?,
            &want,
            &bound,
        )?;
        println!("INFO {name} m {m}: the six planted faults fail at their places");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use torclm_kernels::gemm_mma_nvfp4::{Config, config};

    #[test]
    fn the_runs_reach_every_configuration() {
        let configs: Vec<Config> = RUNS.iter().take(3).map(|&(_, m)| config(m, N, K)).collect();
        assert_eq!(configs, [Config::Small, Config::Large, Config::Deep]);
    }

    #[test]
    fn the_stale_stage_is_away_from_the_other_faults() {
        for at in [SWAP_AT, FLIP_AT] {
            assert!((at / 16).abs_diff(STALE_STAGE) > 2);
        }
    }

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
