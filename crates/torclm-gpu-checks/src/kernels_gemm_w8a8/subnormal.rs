//! `gemm_w8a8_subnormal_products` (0.4.0 K6, K5b's Minor 8): the W8A8 rule below the FP32 normal
//! range, bit for bit against the CPU model. The bound of `gemm_w8a8_matches_cpu` excludes that
//! range; this case shows the kernels keep IEEE subnormals there (no flush to zero) exactly as
//! the CPU model (`f32` multiplications and `mul_add`) does.

use std::path::Path;

use torclm_gpu::Gpu;
use torclm_reference::w8a8::{Promote, gemm};

use super::{GB10, Kernel, load};
use crate::kernels_gemv_fp8::{Fp8Matrix, bits, integer_codes};
use crate::kernels_rows::text;
use crate::kit::splitmix;

/// Integer codes from -16 to 16 (activations and weights) with power-of-two scales so small that `t = p ·
/// a_scale` (first case) or the FMA's product and `acc` (second case: `t` normal, the grid
/// small) fall below 2^-126; outputs on every configuration (small, large, deep) and on the
/// reference, each against `w8a8::gemm` with `Promote::PerBlock` and the GB10's accumulation.
pub(super) fn gemm_w8a8_subnormal_products(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let codes = integer_codes()?;
    let mut state = 0x5ab_0001u64;
    let mut pick = |len: usize| -> Vec<u8> {
        (0..len)
            .map(|_| codes[(splitmix(&mut state) % codes.len() as u64) as usize])
            .collect()
    };
    let mut cases = 0;
    let mut subnormal_outputs = 0;
    // (a_scale, grid): t subnormal; then t normal and t · grid (and acc) subnormal.
    for (a_scale, cell) in [(2f32.powi(-140), 1.0f32), (2f32.powi(-110), 2f32.powi(-30))] {
        for (m, n, k) in [
            (3usize, 128usize, 512usize),
            (24, 256, 384),
            (1030, 128, 640),
        ] {
            let w = Fp8Matrix::new(gpu, (n, k), pick(n * k), vec![cell; (n / 128) * (k / 128)])?;
            let a = pick(m * k);
            let a_scales = vec![a_scale; m * k / 128];
            let want = gemm(
                &a,
                &a_scales,
                &w.bytes,
                &w.grid,
                m,
                n,
                k,
                Promote::PerBlock,
                &GB10,
            )?;
            subnormal_outputs += want
                .iter()
                .filter(|&&b| b & 0x7f80 == 0 && b & 0x007f != 0)
                .count();
            let s = gpu.stream();
            let a_dev = cuda_core::DeviceBuffer::from_host(s, &a).map_err(text)?;
            let s_dev = cuda_core::DeviceBuffer::from_host(s, &a_scales).map_err(text)?;
            s.synchronize().map_err(text)?;
            for kernel in [Kernel::Reference, Kernel::Mma] {
                let got = bits(gpu, &kernels.run(gpu, kernel, (&a_dev, &s_dev), &w, m)?)?;
                if let Some(i) = (0..want.len()).find(|&i| got[i] != want[i]) {
                    return Err(format!(
                        "{} m {m} n {n} k {k}, a_scale {a_scale:e}, grid {cell:e}: output {} \
                         (row {}, column {}) has bits {:#06x}, the CPU model's {:#06x}",
                        kernel.name(m, n, k),
                        i,
                        i / n,
                        i % n,
                        got[i],
                        want[i]
                    ));
                }
                cases += 1;
            }
        }
    }
    if subnormal_outputs == 0 {
        return Err("no output fell in the BF16 subnormal range: the case tests nothing".into());
    }
    println!(
        "INFO gemm_w8a8_subnormal_products: {cases} launches (small, large, deep and the \
         reference) below the FP32 normal range give the CPU model's bits; {subnormal_outputs} \
         expected outputs are BF16 subnormals"
    );
    Ok(())
}
