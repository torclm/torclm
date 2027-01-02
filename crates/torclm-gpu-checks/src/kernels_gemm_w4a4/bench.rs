//! `gemm_w4a4_bench`: information, not a verdict. The W4A4 product (the quantization of the
//! activations, then the FP4 MMA) beside W4A16 (`gemm_mma_nvfp4`) on the served projections at
//! prompt row counts, in TFLOP/s against the FP4 tensor cores' measured peak.

use std::path::Path;

use torclm_gpu::Gpu;
use torclm_kernels::gemm_mma_nvfp4::GemmMmaNvfp4Kernels;
use torclm_kernels::gemm_w4a4::GemmW4a4Kernels;
use torclm_kernels::gemv_nvfp4::Nvfp4Weight;

use super::{SERVED, activations, device_u8};
use crate::kernels_gemm_mma_fp8::bench::time;
use crate::kernels_gemv_fp8::upload_bf16;
use crate::kernels_gemv_nvfp4::{GLOBALS, random_packed, random_scales};
use crate::kernels_rows::{text, zeroed};

/// The FP4 tensor cores' peak measured by N1's probe (`fp4mma_probe_peak`), TFLOP/s.
const FP4_PEAK_TFLOP_S: f64 = 465.5;

pub(super) fn gemm_w4a4_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let w4a4 = GemmW4a4Kernels::load(gpu.context()).map_err(text)?;
    let w4a16 = GemmMmaNvfp4Kernels::load(gpu.context()).map_err(text)?;
    let s = gpu.stream();
    let m_max = 8192usize;
    let x = upload_bf16(gpu, &activations(7800, m_max, 12288, 1.0))?;
    let mut a = device_u8(gpu, &vec![0; m_max * 12288 / 2])?;
    let mut sa = device_u8(gpu, &vec![0; m_max * 12288 / 16])?;
    let mut y = zeroed(gpu, m_max * 24576)?;
    println!("INFO bench gemm_w4a4: quantize then the FP4 MMA, beside W4A16 (gemm_mma_nvfp4)");
    for (n, k) in SERVED {
        let (b, sb) = (
            device_u8(gpu, &random_packed(7801, n * k / 2))?,
            device_u8(gpu, &random_scales(7802, n * k / 16))?,
        );
        let w = Nvfp4Weight {
            packed: &b,
            scales: &sb,
            global: GLOBALS[0],
        };
        for m in [512usize, 1024, 2048, 4096, 8192] {
            let quant = time(gpu, &mut |_| {
                w4a4.quantize(s, &x, m, k, 0.0123, &mut a, &mut sa)
            })?;
            let mma = time(gpu, &mut |_| {
                w4a4.matmul_t(s, (&a, &sa), (&b, &sb), 2.6e-6, m, n, k, &mut y)
            })?;
            let base = time(gpu, &mut |_| w4a16.matmul_t(s, &x, w, m, n, k, &mut y))?;
            let tflop = 2.0 * (m * n * k) as f64 / (mma * 1e-6) / 1e12;
            println!(
                "INFO bench gemm_w4a4 m {m} n {n} k {k}: quantize {quant:.1} µs, mma {mma:.1} µs \
                 ({tflop:.1} TFLOP/s, {:.1}% of the {FP4_PEAK_TFLOP_S} measured FP4 peak); \
                 W4A16 {base:.1} µs; W4A4 time / W4A16 time {:.3}",
                tflop / FP4_PEAK_TFLOP_S * 100.0,
                (quant + mma) / base
            );
        }
    }
    Ok(())
}
