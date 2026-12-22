//! `gemm_mma_nvfp4_rows_are_invariant`: `gemm_mma_rows_are_invariant` on NVFP4 weights.

use std::path::Path;

use torclm_gpu::Gpu;
use torclm_gpu::copy::buffer_prefix_to_host;
use torclm_kernels::Bf16;

use super::{Kernel, load};
use crate::gemm_inputs::PROJECTIONS;
use crate::kernels_gemm_mma::{
    DEEP_OFFSET, FIXED_ROWS, INVARIANT_ROWS, OFFSET_BATCH, OFFSETS, batch,
};
use crate::kernels_gemv_nvfp4::{GLOBALS, Nvfp4Matrix};
use crate::kernels_rows::text;
use crate::kit::random_bf16;

/// Seven fixed rows of `x` at the top of batches of 1 to 4,096 rows, at rows 9 and 133 of a batch
/// of 300 and at row 300 of a batch of 2,048: their outputs must have the same bits in every
/// placement (the first `m` of them when `m < 7`), for every served projection on NVFP4 weights. A
/// result that depended on the tile a row fell in, its place in the tile, the configuration (16
/// rows against 17; `down` on `gemm_mma_nvfp4_deep` from 1,024 rows), or the rows beside it would
/// differ here.
pub(super) fn gemm_mma_nvfp4_rows_are_invariant(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    for (case, (n, k)) in PROJECTIONS.into_iter().enumerate() {
        let w = Nvfp4Matrix::random(gpu, 6000 + case as u64, (n, k), GLOBALS[case % 3])?;
        let fixed: Vec<Bf16> = random_bf16(6010 + case as u64, FIXED_ROWS * k, 1.0)
            .iter()
            .map(|&v| Bf16::from_f32(v as f32))
            .collect();
        let mut first: Option<Vec<u16>> = None;
        // The seven-row batch first: it holds every fixed row, the baseline of the others.
        let order = std::iter::once((FIXED_ROWS, 0))
            .chain(
                INVARIANT_ROWS
                    .iter()
                    .filter(|&&m| m != FIXED_ROWS)
                    .map(|&m| (m, 0)),
            )
            .chain(OFFSETS.map(|at| (OFFSET_BATCH, at)))
            .chain([DEEP_OFFSET]);
        let mut names = Vec::new();
        for (m, at) in order {
            let x = batch(gpu, &fixed, m, k, 6020 + (m + at) as u64, at)?;
            let y = kernels.run(gpu, Kernel::Mma, &x, &w, m)?;
            let top = m.min(FIXED_ROWS) * n;
            let bits: Vec<u16> = buffer_prefix_to_host(gpu, &y, at * n + top).map_err(text)?
                [at * n..]
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let base = first.get_or_insert_with(|| bits.clone());
            if let Some(i) = (0..top).find(|&i| bits[i] != base[i]) {
                return Err(format!(
                    "n {n} k {k}: in a batch of {m} rows at row {at}, fixed output ({}, {}) has \
                     bits {:#06x}, in the batch of {FIXED_ROWS} {:#06x}",
                    i / n,
                    i % n,
                    bits[i],
                    base[i]
                ));
            }
            names.push(format!("{m}@{at} ({})", Kernel::Mma.name(m, n, k)));
        }
        println!(
            "INFO gemm_mma_nvfp4 rows invariant n {n} k {k}: the {FIXED_ROWS} fixed rows \
             bit-identical at m@row {}",
            names.join(", ")
        );
    }
    Ok(())
}
