//! The fused q/k/v weight's scale bands, the promotion the kernels take, and the planted faults of
//! the W8A8 GEMM.

use std::path::Path;

use torclm_gpu::Gpu;
use torclm_kernels::fp8::grid_cells;
use torclm_model::fp8::stack_grids;
use torclm_reference::compare::bounds;
use torclm_reference::fp8::e4m3_to_f32;
use torclm_reference::w8a8::{BLOCK, Promote, output};

use super::{Acts, GB10, Kernel, Outputs, load, values_at, weight_row};
use crate::kernels_gemv_fp8::faults::{BLOCK_ROW, BYTE_ROW, HIDDEN, K, N, planted_grid};
use crate::kernels_gemv_fp8::{Fp8Matrix, PER_TENSOR, random_fp8, same_bits};
use crate::kit::{expect_pass, expect_planted_only, random_bf16, splitmix};

/// Rows of `x`: 7 (`gemm_w8a8_small`) and 64 (`gemm_w8a8_large`).
const FUSED_ROWS: [usize; 2] = [7, 64];

/// The fused q/k/v weight `[6144][4096]` stacked from q (4,096 rows), k (1,024) and v (1,024),
/// each with one of NVIDIA's per-tensor FP32 scalars (0.0123, 0.0071, 0.0042: not BF16 values)
/// over its grid, the grids stacked by `stack_grids` as the loader stacks them: the outputs on
/// the fused weight equal the three separate products, bit for bit, every row and every column
/// (the band edges 4,095 / 4,096 and 5,119 / 5,120 and the last column 6,143 included).
pub(super) fn gemm_w8a8_fused_bands(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let width = HIDDEN / 128;
    let bands = [
        (4096usize, PER_TENSOR[0]),
        (1024, PER_TENSOR[1]),
        (1024, PER_TENSOR[2]),
    ];
    let mut members = Vec::new();
    for (i, &(rows, scale)) in bands.iter().enumerate() {
        let bytes = random_fp8(5900 + i as u64, rows * HIDDEN);
        let grid = vec![scale; grid_cells(rows, HIDDEN)];
        members.push(Fp8Matrix::new(gpu, (rows, HIDDEN), bytes, grid)?);
    }
    let parts: Vec<&[f32]> = members.iter().map(|m| m.grid.as_slice()).collect();
    let grid = stack_grids(&parts, width).map_err(|e| e.to_string())?;
    let bytes = members.iter().flat_map(|m| m.bytes.clone()).collect();
    let n: usize = bands.iter().map(|&(rows, _)| rows).sum();
    let fused = Fp8Matrix::new(gpu, (n, HIDDEN), bytes, grid)?;
    let most = FUSED_ROWS.into_iter().max().unwrap_or(1);
    let acts = Acts::random(5950, most, HIDDEN)?;
    for m in FUSED_ROWS {
        for kernel in [Kernel::Mma, Kernel::Reference] {
            let name = kernel.name(m, n, HIDDEN);
            let all = kernels.run_bits(gpu, kernel, &acts, &fused, m)?;
            let mut first = 0usize;
            for (member, &(rows, scale)) in members.iter().zip(&bands) {
                let alone = kernels.run_bits(gpu, kernel, &acts, member, m)?;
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
                "INFO {name} fused q/k/v m {m}, NVIDIA's three FP32 scalars: every column (4095, \
                 4096, 5119, 5120 and 6143 included) equals its band's own product"
            );
        }
    }
    Ok(())
}

/// The e4m3 code of an exact e4m3 value.
fn code(value: f32) -> Result<u8, String> {
    (0..=255u8)
        .find(|&b| e4m3_to_f32(b) == Some(value) && (value != 0.0 || b == 0))
        .ok_or_else(|| format!("{value} is not an e4m3 value"))
}

/// Where the two promotions differ (the CPU test `promotions_differ_where_the_hardware_truncates`
/// at scale): in each 128-wide block, MMA 1 multiplies 448 by 448 (32 times: a partial of
/// 6,422,528), MMA 2 small values (activations `±(1 + i/8) 2^-e`, `e` 1 to 3; weights the same
/// with `e` 0 to 2), MMA 3 -448 by 448, MMA 4 zeros, every scale 1. Chained through `C` from zero
/// (`PerBlock`), MMA 2's products are aligned with `C` and truncated to multiples of 2^-3, and the
/// sum to FP32's 2^-1 steps toward zero; each MMA from zero (`PerMma`) keeps them, and the FP32
/// sum rounds to nearest instead. `n` 128 and `k` 384 at 7, 17 and 1,024 rows reach the three
/// configurations, and the reference runs at 17: every output must be the `PerBlock` model's (the
/// probe's `truncated:26`), on a case where at least a quarter of them differ under `PerMma`.
pub(super) fn gemm_w8a8_promotion_matches_probe(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let (n, k, rows) = (128usize, 384usize, 1024usize);
    let (big, minus, zero) = (code(448.0)?, code(-448.0)?, 0u8);
    let mut state = 6000u64;
    let mut small = |exponent_low: i32| -> Result<u8, String> {
        let r = splitmix(&mut state);
        let magnitude =
            (1.0 + (r % 8) as f32 / 8.0) * 2f32.powi(-(((r >> 8) % 3) as i32) - exponent_low);
        code(if (r >> 16).is_multiple_of(2) {
            magnitude
        } else {
            -magnitude
        })
    };
    let mut block = |first: u8, third: u8, exponent_low: i32| -> Result<Vec<u8>, String> {
        let mut out = vec![first; 32];
        for _ in 0..32 {
            out.push(small(exponent_low)?);
        }
        out.extend([third; 32]);
        out.extend([zero; 32]);
        Ok(out)
    };
    let mut a = Vec::with_capacity(rows * k);
    for _ in 0..rows * k / BLOCK {
        a.extend(block(big, minus, 1)?);
    }
    let mut bytes = Vec::with_capacity(n * k);
    for _ in 0..n * k / BLOCK {
        bytes.extend(block(big, big, 0)?);
    }
    let acts = Acts {
        k,
        codes: a,
        scales: vec![1.0; rows * k / BLOCK],
    };
    let w = Fp8Matrix::new(gpu, (n, k), bytes, vec![1.0; grid_cells(n, k)])?;
    for (kernel, m) in [
        (Kernel::Mma, 7usize),
        (Kernel::Mma, 17),
        (Kernel::Mma, rows),
        (Kernel::Reference, 17),
    ] {
        let name = kernel.name(m, n, k);
        let got = kernels.run_bits(gpu, kernel, &acts, &w, m)?;
        let (mut differ, mut outputs) = (0usize, 0usize);
        for r in 0..m {
            for c in 0..n {
                let per_block = output(acts.row(r), weight_row(&w, c), Promote::PerBlock, GB10);
                let per_mma = output(acts.row(r), weight_row(&w, c), Promote::PerMma, GB10);
                let g = got[r * n + c];
                if g != per_block {
                    return Err(format!(
                        "{name} m {m}: output ({r}, {c}) is {g:#06x}; PerBlock (the probe's \
                         truncated:26) gives {per_block:#06x}, PerMma {per_mma:#06x}"
                    ));
                }
                differ += usize::from(per_mma != per_block);
                outputs += 1;
            }
        }
        if differ * 4 < outputs {
            return Err(format!(
                "{name} m {m}: only {differ} of {outputs} outputs tell the promotions apart"
            ));
        }
        println!(
            "INFO {name} m {m}: every output is PerBlock's (truncated:26 chained through C); \
             {differ} of {outputs} differ under PerMma"
        );
    }
    Ok(())
}

/// The launches of the planted faults: the configurations at 7 rows (small), 17 (large) and
/// 1,024 (deep: `k` is four times `n`), and the reference at 17.
const RUNS: [(Kernel, usize); 4] = [
    (Kernel::Mma, 7),
    (Kernel::Mma, 17),
    (Kernel::Mma, 1024),
    (Kernel::Reference, 17),
];
/// The row whose activation scales and code are planted.
const ROW: usize = 5;

/// The rows of `y` compared for a launch of `m` rows: the first 17 and three far ones (another
/// tile of every configuration), those below `m`.
fn checked_rows(m: usize) -> Vec<usize> {
    (0..17).chain([300, 777, 1023]).filter(|&r| r < m).collect()
}

/// `rows x k` activations whose every 128-wide block is uniform in `[-1, 1]` times `2^((r + kb)
/// % 3)`: the scales of neighbouring rows and of neighbouring blocks differ by a factor of 2 or 4,
/// so one read from the wrong place shows.
fn varied(seed: u64, rows: usize, k: usize) -> Vec<f64> {
    let mut x = random_bf16(seed, rows * k, 1.0);
    for (i, v) in x.iter_mut().enumerate() {
        *v *= f64::from(1u32 << ((i / k + (i % k) / BLOCK) % 3));
    }
    x
}

/// Review Focus 1 on W8A8: F3's `[1024][4096]` weight grid (neighbouring cells differ by 2 to 8
/// along `k` and `n`) and activations whose scales differ between neighbouring rows and blocks.
/// Each fault is planted on the device input after the float64 reference was made, alone (the
/// previous one repaired), and the comparator must fail at the planted place only, for every
/// launch of [`RUNS`], at the rows [`checked_rows`] gives:
/// - row 5 reads row 6's activation scales: only row 5 may fail;
/// - row 5 reads its scales shifted one block in `k` (block `kb` takes `kb + 1`'s): row 5;
/// - the weight grid shifted one block in `k` for block row 3: columns 384 to 511;
/// - one weight code flipped (its sign bit), a 448 at weight row 777 in a block of scale `2^-6`,
///   where every checked activation is at least 0.1 in magnitude: column 777 only, every checked
///   row missing it;
/// - one activation code flipped (its sign bit), row 5's largest code of block 7: row 5.
pub(super) fn gemm_w8a8_planted(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let (width, blocks) = (K / 128, K / BLOCK);
    let most = RUNS.iter().map(|&(_, m)| m).max().unwrap_or(1);
    let x = varied(6100, most, K);
    let acts = Acts::quantized(&x, most, K)?;
    let rows = checked_rows(most);
    let grid = planted_grid();
    let j = (2053..K)
        .find(|&j| {
            grid[(BYTE_ROW / 128) * width + j / 128] == 2f32.powi(-6)
                && rows.iter().all(|&r| x[r * K + j].abs() >= 0.1)
        })
        .ok_or("no position where every checked row of x is large")?;
    let mut bytes = random_fp8(6101, N * K);
    bytes[BYTE_ROW * K + j] = 0x7e;
    let mut w = Fp8Matrix::new(gpu, (N, K), bytes.clone(), grid.clone())?;
    let mut shifted_k = grid.clone();
    for c in 0..width {
        shifted_k[BLOCK_ROW * width + c] = grid[BLOCK_ROW * width + (c + 1) % width];
    }
    let mut flipped = bytes.clone();
    flipped[BYTE_ROW * K + j] ^= 0x80;
    // Row 5's largest code of block 7.
    let at = (ROW * K + 7 * BLOCK..ROW * K + 8 * BLOCK)
        .max_by_key(|&i| acts.codes[i] & 0x7f)
        .ok_or("an empty block")?;

    for (kernel, m) in RUNS {
        let name = kernel.name(m, N, K);
        let outputs = Outputs {
            rows: checked_rows(m),
            columns: (0..N).collect(),
        };
        let (want, sum_abs) = outputs.exact(&acts, &w);
        let bound = |i: usize| bounds::dot_w8a8_output(want[i], K, sum_abs[i]);
        let at_row = outputs
            .rows
            .iter()
            .position(|&r| r == ROW)
            .ok_or("row 5 unchecked")?;
        let run = |w: &Fp8Matrix, acts: &Acts| -> Result<Vec<f64>, String> {
            let y = kernels.run_bits(gpu, kernel, acts, w, m)?;
            Ok(values_at(&outputs, &y, N))
        };
        expect_pass(
            &format!("{name} m {m} before the planted faults"),
            &run(&w, &acts)?,
            &want,
            &bound,
        )?;
        let in_row = |i: usize| i / N == at_row;
        let planted = |what: &str, got: &[f64], place: &dyn Fn(usize) -> bool| {
            expect_planted_only(&format!("{name} m {m} {what}"), got, &want, &bound, place)
        };
        // The activations' faults, on a copy of the host activations.
        let mut faulty = Acts {
            k: K,
            codes: acts.codes.clone(),
            scales: acts.scales.clone(),
        };
        let row_scales = ROW * blocks..(ROW + 1) * blocks;
        faulty.scales[row_scales.clone()]
            .copy_from_slice(&acts.scales[(ROW + 1) * blocks..(ROW + 2) * blocks]);
        planted(
            "the neighbour row's activation scales",
            &run(&w, &faulty)?,
            &in_row,
        )?;
        for kb in 0..blocks {
            faulty.scales[ROW * blocks + kb] = acts.scales[ROW * blocks + (kb + 1) % blocks];
        }
        planted(
            "the neighbour block's activation scales",
            &run(&w, &faulty)?,
            &in_row,
        )?;
        faulty.scales[row_scales.clone()].copy_from_slice(&acts.scales[row_scales]);
        faulty.codes[at] ^= 0x80;
        planted("one activation code flipped", &run(&w, &faulty)?, &in_row)?;
        // The weight's faults.
        w.set_grid(gpu, &shifted_k)?;
        let got = run(&w, &acts)?;
        w.set_grid(gpu, &grid)?;
        planted("the weight grid shifted one block in k", &got, &|i| {
            (i % N) / 128 == BLOCK_ROW
        })?;
        w.set_bytes(gpu, &flipped)?;
        let got = run(&w, &acts)?;
        w.set_bytes(gpu, &bytes)?;
        planted("one weight code flipped", &got, &|i| i % N == BYTE_ROW)?;
        for (place, &r) in outputs.rows.iter().enumerate() {
            let i = place * N + BYTE_ROW;
            if (got[i] - want[i]).abs() <= bound(i) {
                return Err(format!(
                    "{name} m {m} one weight code flipped: row {r} missed it"
                ));
            }
        }
        println!("INFO {name} m {m}: the five planted faults fail at their places");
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
                "gemm_w8a8_small",
                "gemm_w8a8_large",
                "gemm_w8a8_deep",
                "gemm_w8a8_reference"
            ]
        );
        assert_eq!(checked_rows(7).len(), 7);
        assert_eq!(checked_rows(1024).len(), 20);
        assert!(checked_rows(7).contains(&ROW));
    }

    #[test]
    fn neighbouring_scales_differ() {
        let x = varied(1, 3, 384);
        let acts = Acts::quantized(&x, 3, 384).unwrap();
        // Row 0's blocks against row 1's, and block 0 against block 1, by a factor of 2 or more.
        for (a, b) in [(0usize, 3usize), (0, 1), (1, 2)] {
            let ratio = acts.scales[a] / acts.scales[b];
            assert!(!(0.6..=1.6).contains(&ratio), "{a} {b}: {ratio}");
        }
    }
}
