//! `gemv_tc_fused_equals_members_at_fused_splits` (0.7.0 V14a): a fused q/k/v weight
//! (`[6,144][4,096]`, NVFP4 and FP8) against its three members (rows 0..4,096, 4,096..5,120,
//! 5,120..6,144, each its own matrix, the same codes and scales) launched at the fused shape's
//! split count (`GemvTc::nvfp4_at_splits`, `GemvTc::fp8_at_splits`): every output equal bit for
//! bit at 1, 4 and 16 rows. [`splits`] gives the fused weight 2 blocks a tile and q, k and v 4,
//! so at their own count the members' sums are ordered differently (printed, not judged: two
//! orders may happen to round alike). This is what the model family's fused-bands check leans
//! on to compare a fused product with its members on the tc route.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::fp8::BLOCK;
use torclm_kernels::gemv::MAX_ROWS;
use torclm_kernels::gemv_tc::{GemvTc, splits};

use super::load;
use crate::kernels_gemv::scattered_bf16;
use crate::kernels_gemv_fp8::{Fp8Matrix, bits, same_bits, upload_bf16};
use crate::kernels_gemv_nvfp4::Nvfp4Matrix;
use crate::kernels_rows::{text, zeroed};

/// The fused q/k/v shape and its members' row counts.
const N: usize = 6144;
const K: usize = 4096;
const MEMBERS: [usize; 3] = [4096, 1024, 1024];

/// Row counts compared: one, a few, a whole launch.
const ROWS: [usize; 3] = [1, 4, MAX_ROWS];

/// A weight the check runs: the fused one or a member, NVFP4 or FP8.
enum Weight {
    Nvfp4(Nvfp4Matrix),
    Fp8(Fp8Matrix),
}

impl Weight {
    fn n(&self) -> usize {
        match self {
            Self::Nvfp4(w) => w.n,
            Self::Fp8(w) => w.n,
        }
    }

    /// `y = x . w^T` for `m` rows at the shape's own split count, or at `at` when given.
    fn run(
        &self,
        gpu: &Gpu,
        tc: &GemvTc,
        x: &DeviceBuffer<Bf16>,
        m: usize,
        at: Option<usize>,
    ) -> Result<Vec<u16>, String> {
        let n = self.n();
        let mut y = zeroed(gpu, m * n)?;
        let s = gpu.stream();
        match (self, at) {
            (Self::Nvfp4(w), None) => tc.nvfp4(s, x, w.weight(), m, n, K, &mut y),
            (Self::Nvfp4(w), Some(a)) => tc.nvfp4_at_splits(s, x, w.weight(), (m, n, K), &mut y, a),
            (Self::Fp8(w), None) => tc.fp8(s, x, &w.w, &w.scales, m, n, K, &mut y),
            (Self::Fp8(w), Some(a)) => {
                tc.fp8_at_splits(s, x, (&w.w, &w.scales), (m, n, K), &mut y, a)
            }
        }
        .map_err(text)?;
        bits(gpu, &y)
    }
}

/// The fused weight and its members, cut from it row by row.
fn weights(gpu: &Gpu, fp8: bool) -> Result<(Weight, Vec<Weight>), String> {
    let mut members = Vec::new();
    let mut first = 0;
    if fp8 {
        let fused = Fp8Matrix::random(gpu, 14_100, (N, K))?;
        let cells = K / BLOCK;
        for rows in MEMBERS {
            let bytes = fused.bytes[first * K..(first + rows) * K].to_vec();
            let grid = fused.grid[first / BLOCK * cells..(first + rows) / BLOCK * cells].to_vec();
            members.push(Weight::Fp8(Fp8Matrix::new(gpu, (rows, K), bytes, grid)?));
            first += rows;
        }
        Ok((Weight::Fp8(fused), members))
    } else {
        let fused = Nvfp4Matrix::random(gpu, 14_200, (N, K), 0.25)?;
        for rows in MEMBERS {
            let packed = fused.packed[first * K / 2..(first + rows) * K / 2].to_vec();
            let scales = fused.scales[first * K / 16..(first + rows) * K / 16].to_vec();
            let member = Nvfp4Matrix::new(gpu, (rows, K), packed, scales, fused.global)?;
            members.push(Weight::Nvfp4(member));
            first += rows;
        }
        Ok((Weight::Nvfp4(fused), members))
    }
}

/// The members' outputs side by side, as the fused weight lays them out.
fn side_by_side(parts: &[(usize, Vec<u16>)], m: usize) -> Vec<u16> {
    (0..m)
        .flat_map(|r| {
            parts
                .iter()
                .flat_map(move |(n, y)| y[r * n..(r + 1) * n].iter().copied())
        })
        .collect()
}

pub(super) fn gemv_tc_fused_equals_members_at_fused_splits(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    let tc = load(gpu)?;
    let fused_splits = splits(N, K);
    let x = upload_bf16(gpu, &scattered_bf16(14_300, MAX_ROWS * K))?;
    for (format, fp8) in [("nvfp4", false), ("fp8", true)] {
        let (fused, members) = weights(gpu, fp8)?;
        for m in ROWS {
            let got = fused.run(gpu, &tc, &x, m, None)?;
            let mut at_fused = Vec::new();
            let mut at_own = Vec::new();
            for w in &members {
                at_fused.push((w.n(), w.run(gpu, &tc, &x, m, Some(fused_splits))?));
                at_own.push((w.n(), w.run(gpu, &tc, &x, m, None)?));
            }
            same_bits(
                &format!(
                    "gemv_tc_{format} fused q/k/v, {m} rows, against its members at {fused_splits} \
                     splits"
                ),
                &got,
                &side_by_side(&at_fused, m),
            )?;
            let own = side_by_side(&at_own, m);
            let apart = got.iter().zip(&own).filter(|(a, b)| a != b).count();
            println!(
                "INFO gemv_tc_{format} fused q/k/v [{N}][{K}], {m} rows: equal to its members at \
                 the fused {fused_splits} splits; at their own ({}, {}, {}) {apart} of {} outputs \
                 differ",
                splits(MEMBERS[0], K),
                splits(MEMBERS[1], K),
                splits(MEMBERS[2], K),
                got.len()
            );
        }
    }
    Ok(())
}
