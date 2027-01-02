//! `gemm_w8a8_bench`: information, not a verdict. The W8A8 product (the quantizer, then the
//! configuration the shape picks) beside `gemm_mma_fp8` (W8A16, M4b's FP8-weight GEMM) on the
//! served prompt shapes (`m` 512 to 8,192), in the same process: the time of each, the W8A8
//! rate in TFLOP/s against the e4m3 tensor cores' measured peak, and `gemm_mma_fp8`'s time over
//! W8A8's with the quantizer included (the speed-up). The task's target is 1.5 from 1,024 rows,
//! on which the design's first-token bar (K6) depends.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::Bf16;
use torclm_kernels::fp8::grid_cells;

use super::load;
use crate::gemm_inputs::{CHUNK_VALUES, PROJECTIONS};
use crate::kernels_gemv_fp8::{random_fp8, random_grid};
use crate::kernels_rows::{text, zeroed};
use crate::kit::random_bf16;

/// The e4m3 `mma.sync` peak the probe measured (11 December 2026, `docs/kernels.md`).
const FP8_PEAK_TFLOP_S: f64 = 235.0;
/// Prompt rows timed: up to the 8,192-row step a request alone may take (0.9.0 W2).
const PROMPT_ROWS: [usize; 5] = [512, 1024, 2048, 4096, 8192];

/// Launches queued back to back between two events, warm-up and timed batches (as
/// `gemm_mma_bench`).
const BATCH: usize = 8;
const WARMUP_BATCHES: usize = 2;
const TIMED_BATCHES: usize = 20;

/// `values` copies of one block of values, on the device (content does not change the speed of a
/// dense kernel).
pub(crate) fn repeated<T: Copy + cuda_core::DeviceCopy>(
    gpu: &Gpu,
    block: &[T],
    values: usize,
) -> Result<DeviceBuffer<T>, String> {
    let mut host = Vec::with_capacity(values);
    while host.len() < values {
        host.extend_from_slice(&block[..block.len().min(values - host.len())]);
    }
    let device = DeviceBuffer::from_host(gpu.stream(), &host).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(device)
}

/// The median time of one call of `launch` in microseconds, over timed batches of [`BATCH`].
pub(crate) fn time(
    gpu: &Gpu,
    launch: &mut dyn FnMut() -> Result<(), GpuError>,
) -> Result<f64, String> {
    let s = gpu.stream();
    let start = gpu.context().new_event().map_err(text)?;
    let stop = gpu.context().new_event().map_err(text)?;
    let mut times = Vec::with_capacity(TIMED_BATCHES);
    for batch in 0..WARMUP_BATCHES + TIMED_BATCHES {
        start.record(s).map_err(text)?;
        for _ in 0..BATCH {
            launch().map_err(text)?;
        }
        stop.record(s).map_err(text)?;
        let ms = start.elapsed_ms(&stop).map_err(text)?;
        if batch >= WARMUP_BATCHES {
            times.push(f64::from(ms) * 1e3 / BATCH as f64);
        }
    }
    times.sort_by(f64::total_cmp);
    Ok(times[times.len() / 2])
}

pub(super) fn gemm_w8a8_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let s = gpu.stream();
    let block_bf16: Vec<Bf16> = random_bf16(6400, CHUNK_VALUES, 1.0)
        .iter()
        .map(|&v| Bf16::from_f32(v as f32))
        .collect();
    let block_fp8 = random_fp8(6401, CHUNK_VALUES);
    let most = PROMPT_ROWS[PROMPT_ROWS.len() - 1];
    for (n, k) in PROJECTIONS {
        let grid =
            DeviceBuffer::from_host(s, &random_grid(6402, grid_cells(n, k))).map_err(text)?;
        let x = repeated(gpu, &block_bf16, most * k)?;
        let w = repeated(gpu, &block_fp8, n * k)?;
        let mut y = zeroed(gpu, most * n)?;
        for m in PROMPT_ROWS {
            let mut codes = DeviceBuffer::<u8>::zeroed(s, m * k).map_err(text)?;
            let mut scales = DeviceBuffer::<f32>::zeroed(s, m * k / 128).map_err(text)?;
            let fp8 = time(gpu, &mut || {
                kernels.mma_fp8.matmul_t(s, &x, &w, &grid, m, n, k, &mut y)
            })?;
            let quantize = time(gpu, &mut || {
                kernels.w8a8.quantize(s, &x, m, k, &mut codes, &mut scales)
            })?;
            let product = time(gpu, &mut || {
                kernels
                    .w8a8
                    .matmul_t(s, (&codes, &scales), (&w, &grid), m, n, k, &mut y)
            })?;
            let both = time(gpu, &mut || {
                kernels
                    .w8a8
                    .quantize(s, &x, m, k, &mut codes, &mut scales)?;
                kernels
                    .w8a8
                    .matmul_t(s, (&codes, &scales), (&w, &grid), m, n, k, &mut y)
            })?;
            let tflop = |micros: f64| 2.0 * (m * n * k) as f64 / (micros * 1e-6) / 1e12;
            println!(
                "INFO bench gemm_w8a8 m {m} n {n} k {k}: {both:.1} µs with the quantizer \
                 ({quantize:.1} + {product:.1} apart), {:.1} TFLOP/s, {:.1}% of the \
                 {FP8_PEAK_TFLOP_S} TFLOP/s e4m3 peak (the product alone {:.1}%); gemm_mma_fp8 \
                 {fp8:.1} µs, {:.1} TFLOP/s; gemm_mma_fp8 time / W8A8 time {:.3}",
                tflop(both),
                tflop(both) / FP8_PEAK_TFLOP_S * 100.0,
                tflop(product) / FP8_PEAK_TFLOP_S * 100.0,
                tflop(fp8),
                fp8 / both
            );
        }
    }
    Ok(())
}
