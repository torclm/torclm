//! `gemm_mma_nvfp4_bench`: information, not a verdict. `gemm_mma_nvfp4` beside `gemm_mma` on the
//! same shapes, in the same process (the method of `gemm_mma_fp8_bench`): prompts (`m` 512 to
//! 4,096) in TFLOP/s against the tensor cores' measured peak, decode batches (`m` 2 to 16, the
//! reproducible mode only) in GB/s against the day's streaming ceiling with the weights read from
//! memory, and the NVFP4 time over the BF16 time (prompts to 8,192 rows since 0.9.0 W5). The design's target for prompts is an NVFP4
//! time within 10 % of BF16's.

use std::path::Path;

use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::gemv_nvfp4::Nvfp4Weight;

use super::load;
use crate::gemm_inputs::{CHUNK_VALUES, PROJECTIONS};
use crate::kernels_gemm_mma::bench::MEASURED_PEAK_TFLOP_S;
use crate::kernels_gemm_mma_fp8::bench::{repeated, time};
use crate::kernels_gemv_nvfp4::{GLOBALS, random_packed, random_scales};
use crate::kernels_rows::{ceiling_gb_s, zeroed};
use crate::kit::random_bf16;

/// Prompt rows, to the largest prompt chunk (8,192 rows, 0.9.0 W2).
const PROMPT_ROWS: [usize; 5] = [512, 1024, 2048, 4096, 8192];
const DECODE_ROWS: [usize; 4] = [2, 4, 8, 16];

/// Decode batches rotate through copies of the weight adding up to this much, more than the L2
/// holds, so each launch reads its weight from memory (at most [`MAX_COPIES`] copies).
const ROTATION_BYTES: usize = 256 << 20;
const MAX_COPIES: usize = 32;

pub(super) fn gemm_mma_nvfp4_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let ceiling = ceiling_gb_s(gpu)?;
    let s = gpu.stream();
    let block_bf16: Vec<Bf16> = random_bf16(6400, CHUNK_VALUES, 1.0)
        .iter()
        .map(|&v| Bf16::from_f32(v as f32))
        .collect();
    let block_packed = random_packed(6401, CHUNK_VALUES);
    let block_scales = random_scales(6402, CHUNK_VALUES);
    println!("INFO bench gemm_mma_nvfp4: each stage dequantized once into a BF16 tile");
    for (n, k) in PROJECTIONS {
        let x = repeated(gpu, &block_bf16, PROMPT_ROWS[4] * k)?;
        let mut y = zeroed(gpu, PROMPT_ROWS[4] * n)?;
        let weight_bytes = n * k / 2 + n * k / 16;
        let copies_bf16 = ROTATION_BYTES.div_ceil(2 * n * k).clamp(1, MAX_COPIES);
        let copies_nvfp4 = ROTATION_BYTES.div_ceil(weight_bytes).clamp(1, MAX_COPIES);
        let w_bf16 = (0..copies_bf16)
            .map(|_| repeated(gpu, &block_bf16, n * k))
            .collect::<Result<Vec<_>, _>>()?;
        let w_nvfp4 = (0..copies_nvfp4)
            .map(|_| {
                Ok((
                    repeated(gpu, &block_packed, n * k / 2)?,
                    repeated(gpu, &block_scales, n * k / 16)?,
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let weight = |i: usize| Nvfp4Weight {
            packed: &w_nvfp4[i].0,
            scales: &w_nvfp4[i].1,
            global: GLOBALS[0],
        };
        for m in PROMPT_ROWS.into_iter().chain(DECODE_ROWS) {
            let prompt = m > 16;
            // Prompts reuse one weight (it is read once per tile, from the L2 as much as memory).
            let (c16, c4) = if prompt {
                (1, 1)
            } else {
                (copies_bf16, copies_nvfp4)
            };
            let bf16 = time(gpu, &mut |i| {
                kernels
                    .mma
                    .matmul_t(s, &x, &w_bf16[i % c16], m, n, k, &mut y)
            })?;
            let nvfp4 = time(gpu, &mut |i| {
                kernels
                    .mma_nvfp4
                    .matmul_t(s, &x, weight(i % c4), m, n, k, &mut y)
            })?;
            let ratio = nvfp4 / bf16;
            if prompt {
                let tflop = |micros: f64| 2.0 * (m * n * k) as f64 / (micros * 1e-6) / 1e12;
                let share = |micros: f64| tflop(micros) / MEASURED_PEAK_TFLOP_S * 100.0;
                println!(
                    "INFO bench gemm_mma_nvfp4 m {m} n {n} k {k}: {nvfp4:.1} µs, {:.1} TFLOP/s, \
                     {:.1}% of the {MEASURED_PEAK_TFLOP_S} TFLOP/s measured peak; gemm_mma \
                     {bf16:.1} µs, {:.1} TFLOP/s, {:.1}%; NVFP4 time / BF16 time {ratio:.3}",
                    tflop(nvfp4),
                    share(nvfp4),
                    tflop(bf16),
                    share(bf16)
                );
            } else {
                let gb_s = |bytes: usize, micros: f64| bytes as f64 / (micros * 1e-6) / 1e9;
                let nvfp4_bytes = weight_bytes + 2 * m * k + 2 * m * n;
                let bf16_bytes = 2 * n * k + 2 * m * k + 2 * m * n;
                let (g4, g16) = (gb_s(nvfp4_bytes, nvfp4), gb_s(bf16_bytes, bf16));
                println!(
                    "INFO bench gemm_mma_nvfp4 m {m} n {n} k {k}: {nvfp4:.1} µs, {g4:.1} GB/s, \
                     {:.1}% of the day's ceiling (weights from memory); gemm_mma {bf16:.1} µs, \
                     {:.1}%; NVFP4 time / BF16 time {ratio:.3}",
                    g4 / ceiling * 100.0,
                    g16 / ceiling * 100.0
                );
            }
        }
    }
    Ok(())
}
