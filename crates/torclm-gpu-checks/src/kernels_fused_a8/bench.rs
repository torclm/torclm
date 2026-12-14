//! `fused_a8_bench`: information, not a verdict. For each served projection from 1,024 rows,
//! its producer and its GEMM timed together, three ways, in the same process: the fused W8A8
//! pair (the producer quantizes as it writes, then `gemm_w8a8`), the unfused W8A8 chain (the
//! plain producer, `gemm_w8a8_quantize`, then `gemm_w8a8`), and W8A16 (the plain producer, then
//! `gemm_mma_fp8`). The `o` projection keeps the standalone quantizer (its producer is the
//! attention), so its line times the quantizer and the GEMM against `gemm_mma_fp8`.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, prefix_mut};
use torclm_kernels::Bf16;
use torclm_kernels::fp8::grid_cells;
use torclm_kernels::gemm_mma_fp8::GemmMmaFp8Kernels;

use super::{EPS, HIDDEN, INTER, load};
use crate::gemm_inputs::CHUNK_VALUES;
use crate::kernels_gemm_w8a8::bench::{repeated, time};
use crate::kernels_gemv_fp8::{random_fp8, random_grid};
use crate::kernels_rows::text;
use crate::kit::random_bf16;

const ROWS: [usize; 3] = [1024, 2048, 4096];

pub(super) fn fused_a8_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = load(gpu)?;
    let fp8 = GemmMmaFp8Kernels::load(gpu.context()).map_err(text)?;
    let s = gpu.stream();
    let block_bf16: Vec<Bf16> = random_bf16(6500, CHUNK_VALUES, 1.0)
        .iter()
        .map(|&v| Bf16::from_f32(v as f32))
        .collect();
    let block_fp8 = random_fp8(6501, CHUNK_VALUES);
    let most = ROWS[2];
    // The producers' inputs and outputs, sized for the most rows.
    let (a, b) = (
        repeated(gpu, &block_bf16, most * HIDDEN)?,
        repeated(gpu, &block_bf16[7..], most * HIDDEN)?,
    );
    let weight = repeated(gpu, &block_bf16, HIDDEN)?;
    let gate_up = repeated(gpu, &block_bf16, most * 2 * INTER)?;
    let zero = |n| DeviceBuffer::<Bf16>::zeroed(s, n).map_err(text);
    let (mut sum, mut normed, mut act, mut attn) = (
        zero(most * HIDDEN)?,
        zero(most * HIDDEN)?,
        zero(most * INTER)?,
        repeated(gpu, &block_bf16, most * HIDDEN)?,
    );
    let mut codes = DeviceBuffer::<u8>::zeroed(s, most * INTER).map_err(text)?;
    let mut scales_all = DeviceBuffer::<f32>::zeroed(s, most * INTER / 128).map_err(text)?;
    // (name, n, k): the producer of q/k/v and gate/up is the add and norm, of down SwiGLU, of o
    // the attention (not timed).
    for (name, n, kk) in [
        ("qkv", 6144, HIDDEN),
        ("o", HIDDEN, HIDDEN),
        ("gate_up", 2 * INTER, HIDDEN),
        ("down", HIDDEN, INTER),
    ] {
        let grid =
            DeviceBuffer::from_host(s, &random_grid(6502, grid_cells(n, kk))).map_err(text)?;
        let w = repeated(gpu, &block_fp8, n * kk)?;
        let mut y = zero(most * n)?;
        for m in ROWS {
            let mut scales = prefix_mut(&mut scales_all, m * kk / 128).map_err(text)?;
            // The plain producer, writing the projection's BF16 input `x`.
            let mut plain = |x: &mut DeviceBuffer<Bf16>| -> Result<(), torclm_gpu::GpuError> {
                match name {
                    "down" => k.swiglu.swiglu(s, &gate_up, x, m, INTER),
                    "o" => Ok(()),
                    _ => {
                        k.add_rmsnorm
                            .add_rmsnorm(s, (&a, &b), &weight, &mut sum, x, m, HIDDEN, EPS)
                    }
                }
            };
            let x: &mut DeviceBuffer<Bf16> = match name {
                "down" => &mut act,
                "o" => &mut attn,
                _ => &mut normed,
            };
            let w8a16 = time(gpu, &mut || {
                plain(&mut *x)?;
                fp8.matmul_t(s, &*x, &w, &grid, m, n, kk, &mut y)
            })?;
            let unfused = time(gpu, &mut || {
                plain(&mut *x)?;
                k.w8a8.quantize(s, &*x, m, kk, &mut codes, &mut scales)?;
                k.w8a8
                    .matmul_t(s, (&codes, &scales), (&w, &grid), m, n, kk, &mut y)
            })?;
            let fused = time(gpu, &mut || {
                match name {
                    "down" => {
                        k.swiglu
                            .swiglu_a8(s, &gate_up, (&mut codes, &mut scales), m, INTER)?
                    }
                    "o" => k.w8a8.quantize(s, &*x, m, kk, &mut codes, &mut scales)?,
                    _ => k.add_rmsnorm.add_rmsnorm_a8(
                        s,
                        (&a, &b),
                        &weight,
                        (&mut sum, &mut *x),
                        (&mut codes, &mut scales),
                        m,
                        HIDDEN,
                        EPS,
                    )?,
                }
                k.w8a8
                    .matmul_t(s, (&codes, &scales), (&w, &grid), m, n, kk, &mut y)
            })?;
            let producer = match name {
                "down" => "swiglu",
                "o" => "(attention, not timed)",
                _ => "add_rmsnorm",
            };
            println!(
                "INFO bench fused_a8 {name} m {m} n {n} k {kk} (producer {producer}): fused \
                 {fused:.1} µs, unfused (producer + gemm_w8a8_quantize + gemm_w8a8) {unfused:.1} \
                 µs, W8A16 (producer + gemm_mma_fp8) {w8a16:.1} µs; unfused / fused {:.3}, W8A16 \
                 / fused {:.3}",
                unfused / fused,
                w8a16 / fused
            );
        }
    }
    Ok(())
}
