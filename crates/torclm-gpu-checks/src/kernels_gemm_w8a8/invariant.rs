//! `gemm_w8a8_rows_are_invariant`: `gemm_mma_rows_are_invariant` for W8A8 (Review Focus 5), with
//! the activations quantized on the device as the engine will (`gemm_w8a8_quantize`, then the
//! product).

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_gpu::copy::buffer_prefix_to_host;
use torclm_kernels::Bf16;

use super::{Kernel, Loaded, load};
use crate::gemm_inputs::PROJECTIONS;
use crate::kernels_gemm_mma::{
    DEEP_OFFSET, FIXED_ROWS, INVARIANT_ROWS, OFFSET_BATCH, OFFSETS, batch,
};
use crate::kernels_gemv_fp8::Fp8Matrix;
use crate::kernels_rows::text;
use crate::kit::random_bf16;

/// `x` (`m x k` BF16 on the device) quantized by `gemm_w8a8_quantize`, then multiplied by `w` on
/// the configuration the shape picks.
pub(crate) fn quantized_product(
    gpu: &Gpu,
    kernels: &Loaded,
    x: &DeviceBuffer<Bf16>,
    w: &Fp8Matrix,
    m: usize,
) -> Result<DeviceBuffer<Bf16>, String> {
    let (k, s) = (w.k, gpu.stream());
    let mut codes = DeviceBuffer::<u8>::zeroed(s, m * k).map_err(text)?;
    let mut scales = DeviceBuffer::<f32>::zeroed(s, m * k / 128).map_err(text)?;
    kernels
        .w8a8
        .quantize(s, x, m, k, &mut codes, &mut scales)
        .map_err(text)?;
    kernels.run(gpu, Kernel::Mma, (&codes, &scales), w, m)
}

/// Batch sizes past `gemm_mma`'s list: the 8,192-row prompt step a request alone may take (0.9.0
/// W2), checked since 0.9.0 W3 moved `gemm_w8a8_large` to 64-row tiles.
const LONG_ROWS: [usize; 1] = [8192];

/// Seven fixed rows of `x` at the top of batches of 1 to 8,192 rows, at rows 9 and 133 of a batch
/// of 300 and at row 300 of a batch of 2,048: quantized and multiplied, their outputs must have
/// the same bits in every placement (the first `m` of them when `m < 7`), for every served
/// projection. W8A8 applies to every row the GEMM takes, the small configuration (the
/// reproducible mode's decode steps) included: a result that depended on the tile a row fell in,
/// its place in the tile (64 rows in `gemm_w8a8_large` since 0.9.0 W3: row 133 is in its third), the configuration (16 rows against 17; `down` on `gemm_w8a8_deep` from
/// 1,024 rows), or the rows beside it would differ here.
pub(super) fn gemm_w8a8_rows_are_invariant(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    for (case, (n, k)) in PROJECTIONS.into_iter().enumerate() {
        let w = Fp8Matrix::random(gpu, 5800 + case as u64, (n, k))?;
        let fixed: Vec<Bf16> = random_bf16(5810 + case as u64, FIXED_ROWS * k, 1.0)
            .iter()
            .map(|&v| Bf16::from_f32(v as f32))
            .collect();
        let mut first: Option<Vec<u16>> = None;
        let order = std::iter::once((FIXED_ROWS, 0))
            .chain(
                INVARIANT_ROWS
                    .iter()
                    .filter(|&&m| m != FIXED_ROWS)
                    .chain(LONG_ROWS.iter())
                    .map(|&m| (m, 0)),
            )
            .chain(OFFSETS.map(|at| (OFFSET_BATCH, at)))
            .chain([DEEP_OFFSET]);
        let mut names = Vec::new();
        for (m, at) in order {
            let x = batch(gpu, &fixed, m, k, 5820 + (m + at) as u64, at)?;
            let y = quantized_product(gpu, &kernels, &x, &w, m)?;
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
            "INFO gemm_w8a8 rows invariant n {n} k {k}: the {FIXED_ROWS} fixed rows \
             bit-identical at m@row {}",
            names.join(", ")
        );
    }
    Ok(())
}
