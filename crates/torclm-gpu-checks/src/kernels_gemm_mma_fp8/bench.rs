//! `gemm_mma_fp8_bench`: information, not a verdict. `gemm_mma_fp8` beside `gemm_mma` on the same
//! shapes, in the same process: prompts (`m` 512 to 4,096) in TFLOP/s against the tensor cores'
//! measured peak, decode batches (`m` 2 to 16, `--reproducible`) in GB/s against the day's
//! streaming ceiling with the weights read from memory, and the FP8 time over the BF16 time. The
//! design's target for prompts is an FP8 time within 10 % of BF16's.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::Bf16;
use torclm_kernels::fp8::grid_cells;

use super::load;
use crate::gemm_inputs::{CHUNK_VALUES, PROJECTIONS};
use crate::kernels_gemm_mma::bench::MEASURED_PEAK_TFLOP_S;
use crate::kernels_gemv_fp8::{random_fp8, random_grid};
use crate::kernels_rows::{ceiling_gb_s, text, zeroed};
use crate::kit::random_bf16;

const PROMPT_ROWS: [usize; 4] = [512, 1024, 2048, 4096];
const DECODE_ROWS: [usize; 4] = [2, 4, 8, 16];

/// Launches queued back to back between two events, warm-up and timed batches (as
/// `gemm_mma_bench`).
const BATCH: usize = 8;
const WARMUP_BATCHES: usize = 2;
const TIMED_BATCHES: usize = 20;
/// Decode batches rotate through copies of the weight adding up to this much, more than the L2
/// holds, so each launch reads its weight from memory (at most [`MAX_COPIES`] copies).
const ROTATION_BYTES: usize = 256 << 20;
const MAX_COPIES: usize = 32;

/// `values` copies of one block of random values, on the device (content does not change the
/// speed of a dense kernel).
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

/// The median time of one launch in microseconds, over timed batches of [`BATCH`] launches;
/// `launch(i)` queues launch `i`.
pub(crate) fn time(
    gpu: &Gpu,
    launch: &mut dyn FnMut(usize) -> Result<(), GpuError>,
) -> Result<f64, String> {
    let s = gpu.stream();
    let start = gpu.context().new_event().map_err(text)?;
    let stop = gpu.context().new_event().map_err(text)?;
    let mut times = Vec::with_capacity(TIMED_BATCHES);
    let mut launches = 0usize;
    for batch in 0..WARMUP_BATCHES + TIMED_BATCHES {
        start.record(s).map_err(text)?;
        for _ in 0..BATCH {
            launch(launches).map_err(text)?;
            launches += 1;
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

pub(super) fn gemm_mma_fp8_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let ceiling = ceiling_gb_s(gpu)?;
    let s = gpu.stream();
    let block_bf16: Vec<Bf16> = random_bf16(3400, CHUNK_VALUES, 1.0)
        .iter()
        .map(|&v| Bf16::from_f32(v as f32))
        .collect();
    let block_fp8 = random_fp8(3401, CHUNK_VALUES);
    for (n, k) in PROJECTIONS {
        let scales =
            DeviceBuffer::from_host(s, &random_grid(3402, grid_cells(n, k))).map_err(text)?;
        let x = repeated(gpu, &block_bf16, PROMPT_ROWS[3] * k)?;
        let mut y = zeroed(gpu, PROMPT_ROWS[3] * n)?;
        // Decode batches read their weight from memory: copies of each, rotated.
        let copies_bf16 = ROTATION_BYTES.div_ceil(2 * n * k).clamp(1, MAX_COPIES);
        let copies_fp8 = ROTATION_BYTES.div_ceil(n * k).clamp(1, MAX_COPIES);
        let w_bf16 = (0..copies_bf16)
            .map(|_| repeated(gpu, &block_bf16, n * k))
            .collect::<Result<Vec<_>, _>>()?;
        let w_fp8 = (0..copies_fp8)
            .map(|_| repeated(gpu, &block_fp8, n * k))
            .collect::<Result<Vec<_>, _>>()?;
        for m in PROMPT_ROWS.into_iter().chain(DECODE_ROWS) {
            let prompt = m > 16;
            // Prompts reuse one weight (it is read once per tile, from the L2 as much as memory).
            let (c16, c8) = if prompt {
                (1, 1)
            } else {
                (copies_bf16, copies_fp8)
            };
            let bf16 = time(gpu, &mut |i| {
                kernels
                    .mma
                    .matmul_t(s, &x, &w_bf16[i % c16], m, n, k, &mut y)
            })?;
            let fp8 = time(gpu, &mut |i| {
                kernels
                    .mma_fp8
                    .matmul_t(s, &x, &w_fp8[i % c8], &scales, m, n, k, &mut y)
            })?;
            let ratio = fp8 / bf16;
            if prompt {
                let tflop = |micros: f64| 2.0 * (m * n * k) as f64 / (micros * 1e-6) / 1e12;
                let share = |micros: f64| tflop(micros) / MEASURED_PEAK_TFLOP_S * 100.0;
                println!(
                    "INFO bench gemm_mma_fp8 m {m} n {n} k {k}: {fp8:.1} µs, {:.1} TFLOP/s, \
                     {:.1}% of the {MEASURED_PEAK_TFLOP_S} TFLOP/s measured peak; gemm_mma \
                     {bf16:.1} µs, {:.1}%; FP8 time / BF16 time {ratio:.3}",
                    tflop(fp8),
                    share(fp8),
                    share(bf16)
                );
            } else {
                let gb_s = |bytes: usize, micros: f64| bytes as f64 / (micros * 1e-6) / 1e9;
                let fp8_bytes = n * k + 4 * grid_cells(n, k) + 2 * m * k + 2 * m * n;
                let bf16_bytes = 2 * n * k + 2 * m * k + 2 * m * n;
                let (g8, g16) = (gb_s(fp8_bytes, fp8), gb_s(bf16_bytes, bf16));
                println!(
                    "INFO bench gemm_mma_fp8 m {m} n {n} k {k}: {fp8:.1} µs, {g8:.1} GB/s, \
                     {:.1}% of the day's ceiling (weights from memory); gemm_mma {bf16:.1} µs, \
                     {:.1}%; FP8 time / BF16 time {ratio:.3}",
                    g8 / ceiling * 100.0,
                    g16 / ceiling * 100.0
                );
            }
        }
    }
    Ok(())
}
