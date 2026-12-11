//! The fused q/k/v weight's scale bands, and the planted faults of the FP8 GEMM.

use std::path::Path;

use torclm_gpu::Gpu;
use torclm_kernels::fp8::grid_cells;
use torclm_model::fp8::stack_grids;

use super::{Kernel, load};
use crate::kernels_gemv::scattered_bf16;
use crate::kernels_gemv_fp8::faults::{BANDS, BLOCK_ROW, BYTE_ROW, HIDDEN, K, N, planted_grid};
use crate::kernels_gemv_fp8::{Fp8Matrix, bits, random_fp8, same_bits, upload_bf16};
use crate::kit::{download, expect_pass, expect_planted_only, random_bf16, upload};

/// Rows of `x`: 64 as the task gives (`gemm_mma_fp8_large`), and 7 (`gemm_mma_fp8_small`).
const FUSED_ROWS: [usize; 2] = [64, 7];

/// F3's `[6144][4096]` weight stacked from q (4,096 rows), k (1,024) and v (1,024), each with its
/// own scalar repeated over its grid, the grids stacked by `stack_grids` as the loader stacks
/// them: `gemm_mma_fp8`'s outputs on the fused weight equal the three separate products, bit for
/// bit, on every row of `x` and every column (the band edges 4,095 / 4,096 and 5,119 / 5,120 and
/// the last column 6,143 included).
pub(super) fn gemm_mma_fp8_fused_bands(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let width = HIDDEN / 128;
    let mut members = Vec::new();
    for (i, &(rows, scale)) in BANDS.iter().enumerate() {
        let bytes = random_fp8(3100 + i as u64, rows * HIDDEN);
        let grid = vec![scale; grid_cells(rows, HIDDEN)];
        members.push(Fp8Matrix::new(gpu, (rows, HIDDEN), bytes, grid)?);
    }
    let parts: Vec<&[f32]> = members.iter().map(|m| m.grid.as_slice()).collect();
    let grid = stack_grids(&parts, width).map_err(|e| e.to_string())?;
    let bytes = members.iter().flat_map(|m| m.bytes.clone()).collect();
    let n: usize = BANDS.iter().map(|&(rows, _)| rows).sum();
    let fused = Fp8Matrix::new(gpu, (n, HIDDEN), bytes, grid)?;
    let most = FUSED_ROWS.into_iter().max().unwrap_or(1);
    let x = upload_bf16(gpu, &scattered_bf16(3150, most * HIDDEN))?;
    for m in FUSED_ROWS {
        let name = Kernel::Mma.name(m, n, HIDDEN);
        let all = bits(gpu, &kernels.run(gpu, Kernel::Mma, &x, &fused, m)?)?;
        let mut first = 0usize;
        for (member, &(rows, scale)) in members.iter().zip(&BANDS) {
            let alone = bits(gpu, &kernels.run(gpu, Kernel::Mma, &x, member, m)?)?;
            for r in 0..m {
                same_bits(
                    &format!(
                        "{name} m {m} row {r}, fused columns {first}..{} (scale {scale})",
                        first + rows
                    ),
                    &all[r * n + first..r * n + first + rows],
                    &alone[r * rows..(r + 1) * rows],
                )?;
            }
            first += rows;
        }
        println!(
            "INFO {name} fused q/k/v m {m}: every column (4095, 4096, 5119, 5120 and 6143 \
             included) equals its band's own product"
        );
    }
    Ok(())
}

/// The launches of the planted faults: `gemm_mma_fp8` at 7 rows (small), 17 (large) and 1,024
/// (deep: `k` is four times `n`), and the reference at 17.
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

/// F3's planted faults on the GEMM: F3's `[1024][4096]` matrix and grid (neighbouring cells differ
/// by a factor of 2 to 8 along `k` and along `n`). Each fault is planted after the float64
/// reference was made, alone (the previous one repaired), and the comparator of the matching
/// check must fail at the planted place, for every launch of [`RUNS`], at the rows
/// [`checked_rows`] gives:
/// - the grid shifted one block in `k`: block row 3 reads its right neighbours' scales: only
///   columns 384 to 511 of `y` may fail;
/// - shifted one block in `n`: block row 3 reads block row 4's scales: columns 384 to 511;
/// - one cell inverted, `1 / s` for cell (3, 5): columns 384 to 511;
/// - one FP8 byte flipped (its sign bit), a weight of 448 at weight row 777, in a block of scale
///   `2^-6`, at a position where every checked row of `x` is at least 0.1 in magnitude (a change of
///   at least `2 · 448 · 2^-6 · 0.1 = 1.4`, against bounds below 0.5): column 777 only, and every
///   checked row must miss it.
pub(super) fn gemm_mma_fp8_planted(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let width = K / 128;
    let most = RUNS.iter().map(|&(_, m)| m).max().unwrap_or(1);
    let x = random_bf16(3200, most * K, 1.0);
    let rows = checked_rows(most);
    let grid = planted_grid();
    // A position past 2,000 in a block of scale 2^-6 (the planted grid's largest) of the byte's
    // block row, where every checked row of `x` is large.
    let j = (2053..K)
        .find(|&j| {
            grid[(BYTE_ROW / 128) * width + j / 128] == 2f32.powi(-6)
                && rows.iter().all(|&r| x[r * K + j].abs() >= 0.1)
        })
        .ok_or("no position where every checked row of x is large")?;
    let mut bytes = random_fp8(3201, N * K);
    bytes[BYTE_ROW * K + j] = 0x7e;
    let mut w = Fp8Matrix::new(gpu, (N, K), bytes.clone(), grid.clone())?;
    let x_device = upload(gpu, &x)?;
    let mut faults: Vec<(&str, Option<Vec<f32>>)> = Vec::new();
    let mut shifted_k = grid.clone();
    for c in 0..width {
        shifted_k[BLOCK_ROW * width + c] = grid[BLOCK_ROW * width + (c + 1) % width];
    }
    faults.push(("grid shifted one block in k", Some(shifted_k)));
    let mut shifted_n = grid.clone();
    shifted_n[BLOCK_ROW * width..(BLOCK_ROW + 1) * width]
        .copy_from_slice(&grid[(BLOCK_ROW + 1) * width..(BLOCK_ROW + 2) * width]);
    faults.push(("grid shifted one block in n", Some(shifted_n)));
    let mut inverted = grid.clone();
    let cell = BLOCK_ROW * width + crate::kernels_gemv_fp8::faults::CELL;
    inverted[cell] = 1.0 / grid[cell];
    faults.push(("one cell inverted", Some(inverted)));
    faults.push(("one byte flipped", None));

    for (kernel, m) in RUNS {
        let rows = checked_rows(m);
        let x_rows: Vec<f64> = rows
            .iter()
            .flat_map(|&r| x[r * K..(r + 1) * K].iter().copied())
            .collect();
        let (want, sum_abs) = w.reference(&x_rows, rows.len())?;
        let bound = |i: usize| kernel.bound(want[i], K, sum_abs[i]);
        let name = kernel.name(m, N, K);
        let run = |w: &Fp8Matrix| -> Result<Vec<f64>, String> {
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
        for (what, faulty) in &faults {
            let got = match faulty {
                Some(faulty) => {
                    w.set_grid(gpu, faulty)?;
                    let got = run(&w)?;
                    w.set_grid(gpu, &grid)?;
                    expect_planted_only(
                        &format!("{name} m {m} {what}"),
                        &got,
                        &want,
                        &bound,
                        &|i| (i % N) / 128 == BLOCK_ROW,
                    )?;
                    continue;
                }
                None => {
                    let mut flipped = bytes.clone();
                    flipped[BYTE_ROW * K + j] ^= 0x80;
                    w.set_bytes(gpu, &flipped)?;
                    let got = run(&w)?;
                    w.set_bytes(gpu, &bytes)?;
                    got
                }
            };
            expect_planted_only(&format!("{name} m {m} {what}"), &got, &want, &bound, &|i| {
                i % N == BYTE_ROW
            })?;
            for (at, &r) in rows.iter().enumerate() {
                let i = at * N + BYTE_ROW;
                if (got[i] - want[i]).abs() <= bound(i) {
                    return Err(format!(
                        "{name} m {m} one byte flipped: row {r} of x missed it"
                    ));
                }
            }
        }
        println!("INFO {name} m {m}: the four planted faults fail at their places");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_runs_reach_every_configuration() {
        let names: Vec<&str> = RUNS.iter().map(|&(kn, m)| kn.name(m, N, K)).collect();
        assert_eq!(
            names,
            [
                "gemm_mma_fp8_small",
                "gemm_mma_fp8_large",
                "gemm_mma_fp8_deep",
                "gemm_fp8_reference"
            ]
        );
        assert_eq!(checked_rows(7).len(), 7);
        assert_eq!(checked_rows(1024).len(), 20);
    }

    #[test]
    fn the_planted_grid_has_scales_of_two_to_the_minus_6_in_the_byte_row() {
        let (grid, width) = (planted_grid(), K / 128);
        let row = BYTE_ROW / 128;
        let hits = (2053..K)
            .filter(|&j| grid[row * width + j / 128] == 2f32.powi(-6))
            .count();
        assert!(hits >= 256, "{hits}");
    }
}
