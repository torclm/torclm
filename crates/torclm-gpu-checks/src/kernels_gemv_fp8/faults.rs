//! The fused q/k/v weight's scale bands, and the planted faults of the FP8 GEMV.

use std::path::Path;

use torclm_gpu::Gpu;
use torclm_kernels::fp8::grid_cells;
use torclm_kernels::gemv::accumulation_depth;
use torclm_model::fp8::stack_grids;
use torclm_reference::compare::bounds;

use super::{Fp8Matrix, bits, load, random_fp8, same_bits, upload_bf16};
use crate::kernels_gemv::scattered_bf16;
use crate::kit::{download, expect_pass, expect_planted_only, random_bf16, upload};

/// Rows of the members of the fused q/k/v weight of the served model, and their scalar scales
/// (a ModelOpt checkpoint's three per-tensor scales, as three bands of one grid).
pub(crate) const BANDS: [(usize, f32); 3] = [(4096, 0.5), (1024, 0.25), (1024, 0.125)];
pub(crate) const HIDDEN: usize = 4096;
/// Rows of `x` the batched kernel runs.
const FUSED_ROWS: usize = 4;

/// A `[6144][4096]` weight stacked from q (4,096 rows), k (1,024) and v (1,024), each with its own
/// scalar repeated over its grid, the grids stacked by `stack_grids` as the loader stacks them:
/// both kernels' outputs on the fused weight equal the three separate products, bit for bit, on
/// every row (the band edges 4,095 / 4,096 and 5,119 / 5,120 and the last row 6,143 included).
pub(super) fn gemv_fp8_fused_bands(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let width = HIDDEN / 128;
    let mut members = Vec::new();
    for (i, &(rows, scale)) in BANDS.iter().enumerate() {
        let bytes = random_fp8(1900 + i as u64, rows * HIDDEN);
        let grid = vec![scale; grid_cells(rows, HIDDEN)];
        members.push(Fp8Matrix::new(gpu, (rows, HIDDEN), bytes, grid)?);
    }
    let parts: Vec<&[f32]> = members.iter().map(|m| m.grid.as_slice()).collect();
    let grid = stack_grids(&parts, width).map_err(|e| e.to_string())?;
    let bytes = members.iter().flat_map(|m| m.bytes.clone()).collect();
    let n: usize = BANDS.iter().map(|&(rows, _)| rows).sum();
    let fused = Fp8Matrix::new(gpu, (n, HIDDEN), bytes, grid)?;
    let x = upload_bf16(gpu, &scattered_bf16(1950, FUSED_ROWS * HIDDEN))?;

    let fused_one = bits(gpu, &kernels.reference(gpu, &x, &fused)?)?;
    let fused_rows = bits(gpu, &kernels.rows(gpu, &x, &fused, FUSED_ROWS)?)?;
    let mut first = 0usize;
    for (member, &(rows, scale)) in members.iter().zip(&BANDS) {
        let one = bits(gpu, &kernels.reference(gpu, &x, member)?)?;
        same_bits(
            &format!(
                "gemv_fp8_reference fused rows {first}..{} (scale {scale})",
                first + rows
            ),
            &fused_one[first..first + rows],
            &one,
        )?;
        let batch = bits(gpu, &kernels.rows(gpu, &x, member, FUSED_ROWS)?)?;
        for r in 0..FUSED_ROWS {
            same_bits(
                &format!(
                    "gemv_fp8_rows row {r} fused rows {first}..{} (scale {scale})",
                    first + rows
                ),
                &fused_rows[r * n + first..r * n + first + rows],
                &batch[r * rows..(r + 1) * rows],
            )?;
        }
        first += rows;
    }
    println!(
        "INFO gemv_fp8 fused q/k/v: every row (4095, 4096, 5119, 5120 and 6143 included) equals \
         its band's own product, both kernels"
    );
    Ok(())
}

/// The planted faults' matrix: `[1024][4096]`, so 8 block rows of 32 cells.
pub(crate) const N: usize = 1024;
pub(crate) const K: usize = 4096;
/// Rows of `x` the batched kernel runs.
const M: usize = 4;
/// The block row the grid faults are planted in, and the cell inverted.
pub(crate) const BLOCK_ROW: usize = 3;
pub(crate) const CELL: usize = 5;
/// The weight row whose byte is flipped.
pub(crate) const BYTE_ROW: usize = 777;

/// A grid whose neighbours, along `k` and along `n`, differ by a factor of 2 to 8: a scale read
/// from the next block always changes the products of that block.
pub(crate) fn planted_grid() -> Vec<f32> {
    let width = K / 128;
    (0..grid_cells(N, K))
        .map(|c| 2f32.powi(-6 - ((c / width + c % width) % 4) as i32))
        .collect()
}

/// Each fault is planted after the float64 reference was made, alone (the previous one repaired),
/// and the comparator of `gemv_fp8_matches_cpu` must fail at the planted place, for both kernels:
/// - the grid shifted one block in `k`: block row 3 reads its right neighbours' scales (cell `j`
///   gets cell `j + 1`'s, the last the first's): only rows 384 to 511 may fail;
/// - shifted one block in `n`: block row 3 reads block row 4's scales: rows 384 to 511;
/// - one cell inverted, `1 / s` for cell (3, 5): rows 384 to 511;
/// - one FP8 byte flipped (its sign bit), a weight of 448 at row 777 where every row of `x` is
///   large: row 777 only.
pub(super) fn gemv_fp8_planted(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let width = K / 128;
    let x = random_bf16(2000, M * K, 1.0);
    // A position past 2,000 where every row of `x` is large, for the flipped byte.
    let j = (2053..K)
        .find(|&j| (0..M).all(|r| x[r * K + j].abs() > 0.25))
        .ok_or("no position where every row of x is large")?;
    let mut bytes = random_fp8(2001, N * K);
    bytes[BYTE_ROW * K + j] = 0x7e;
    let grid = planted_grid();
    let mut w = Fp8Matrix::new(gpu, (N, K), bytes.clone(), grid.clone())?;
    let (want, sum_abs) = w.reference(&x, M)?;
    let bound = |i: usize| bounds::dot_output(want[i], accumulation_depth(K), sum_abs[i]);
    let x = upload(gpu, &x)?;
    let run = |w: &Fp8Matrix| -> Result<(Vec<f64>, Vec<f64>), String> {
        Ok((
            download(gpu, &kernels.reference(gpu, &x, w)?)?,
            download(gpu, &kernels.rows(gpu, &x, w, M)?)?,
        ))
    };
    let (one, batch) = run(&w)?;
    expect_pass(
        "gemv_fp8_reference before the planted faults",
        &one,
        &want[..N],
        &bound,
    )?;
    expect_pass(
        "gemv_fp8_rows before the planted faults",
        &batch,
        &want,
        &bound,
    )?;

    let in_block_row = |i: usize| (i % N) / 128 == BLOCK_ROW;
    let mut faults: Vec<(&str, Vec<f32>)> = Vec::new();
    let mut shifted_k = grid.clone();
    for c in 0..width {
        shifted_k[BLOCK_ROW * width + c] = grid[BLOCK_ROW * width + (c + 1) % width];
    }
    faults.push(("grid shifted one block in k", shifted_k));
    let mut shifted_n = grid.clone();
    shifted_n[BLOCK_ROW * width..(BLOCK_ROW + 1) * width]
        .copy_from_slice(&grid[(BLOCK_ROW + 1) * width..(BLOCK_ROW + 2) * width]);
    faults.push(("grid shifted one block in n", shifted_n));
    let mut inverted = grid.clone();
    inverted[BLOCK_ROW * width + CELL] = 1.0 / grid[BLOCK_ROW * width + CELL];
    faults.push(("one cell inverted", inverted));
    for (what, faulty) in faults {
        w.set_grid(gpu, &faulty)?;
        let (one, batch) = run(&w)?;
        expect_planted_only(
            &format!("gemv_fp8_reference {what}"),
            &one,
            &want[..N],
            &bound,
            &in_block_row,
        )?;
        expect_planted_only(
            &format!("gemv_fp8_rows {what}"),
            &batch,
            &want,
            &bound,
            &in_block_row,
        )?;
    }
    w.set_grid(gpu, &grid)?;

    bytes[BYTE_ROW * K + j] ^= 0x80;
    w.set_bytes(gpu, &bytes)?;
    let (one, batch) = run(&w)?;
    let at_row = |i: usize| i % N == BYTE_ROW;
    expect_planted_only(
        "gemv_fp8_reference one byte flipped",
        &one,
        &want[..N],
        &bound,
        &at_row,
    )?;
    expect_planted_only(
        "gemv_fp8_rows one byte flipped",
        &batch,
        &want,
        &bound,
        &at_row,
    )?;
    // Every row of the batch sees the flipped byte.
    for r in 0..M {
        let i = r * N + BYTE_ROW;
        if (batch[i] - want[i]).abs() <= bound(i) {
            return Err(format!(
                "gemv_fp8_rows one byte flipped: row {r} of x missed it"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbouring_cells_differ_in_both_directions() {
        let (g, width) = (planted_grid(), K / 128);
        for c in 0..g.len() {
            let right = g[(c / width) * width + (c % width + 1) % width];
            assert_ne!(g[c], right, "cell {c} and its right neighbour");
            if c + width < g.len() {
                assert_ne!(g[c], g[c + width], "cell {c} and the one below");
            }
            assert_ne!(g[c], 1.0 / g[c]);
        }
        assert!(BLOCK_ROW + 1 < N / 128 && CELL < width && BYTE_ROW / 128 != BLOCK_ROW);
    }

    #[test]
    fn the_bands_are_the_fused_qkv() {
        let n: usize = BANDS.iter().map(|&(rows, _)| rows).sum();
        assert_eq!(n, 6144);
        assert!(BANDS.iter().all(|&(rows, _)| rows % 128 == 0));
    }
}
