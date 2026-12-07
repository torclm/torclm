//! `gemm_mma_bench`: information, not a verdict. Prompts (`m` 512, 2,048, 4,096) are held
//! against the tensor cores' measured peak in TFLOP/s; decode batches (`m` 2 to 16) against the
//! day's streaming ceiling in GB/s, with the weights read from memory as decode reads them. The
//! shapes are the served projections and, for comparison with earlier receipts, the separate
//! key/value (1,024 x 4,096) and gate or up (12,288 x 4,096) widths served before the fusion.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::gemm_mma::GemmMmaKernels;

use crate::gemm_inputs::{CHUNK_VALUES, LM_HEAD, PROJECTIONS};
use crate::kernels_rows::{ceiling_gb_s, text, zeroed};
use crate::kit::random_bf16;

/// The dense BF16 peak measured by `mma_peak` (Task 2 of M3, `docs/kernels.md`), in TFLOP/s:
/// what a prompt's GEMM is judged against.
pub(crate) const MEASURED_PEAK_TFLOP_S: f64 = 116.2;

/// The widths served before q/k/v and gate/up were fused, benched for comparison.
const UNFUSED: [(usize, usize); 2] = [(1024, 4096), (12_288, 4096)];

/// Prompt row counts, and decode batch row counts.
const PROMPT_ROWS: [usize; 4] = [512, 1024, 2048, 4096];
const DECODE_ROWS: [usize; 4] = [2, 4, 8, 16];

/// Launches queued back to back between two events, so a figure is the kernel's time on the
/// device and not the host's cost of a launch; warm-up and timed batches.
const BATCH: usize = 8;
const WARMUP_BATCHES: usize = 2;
const TIMED_BATCHES: usize = 20;
/// Decode batches rotate through copies of the weight adding up to this much, more than the L2
/// holds, so each launch reads its weight from memory (at most [`MAX_COPIES`] copies).
const ROTATION_BYTES: usize = 256 << 20;
const MAX_COPIES: usize = 32;

/// `values` BF16 values on the device: one block of random values, repeated (content does not
/// change the speed of a dense kernel).
fn filled(gpu: &Gpu, values: usize, seed: u64) -> Result<DeviceBuffer<Bf16>, String> {
    let block: Vec<Bf16> = random_bf16(seed, CHUNK_VALUES.min(values), 1.0)
        .iter()
        .map(|&v| Bf16::from_f32(v as f32))
        .collect();
    let mut host = Vec::with_capacity(values);
    while host.len() < values {
        host.extend_from_slice(&block[..block.len().min(values - host.len())]);
    }
    let device = DeviceBuffer::from_host(gpu.stream(), &host).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(device)
}

/// The median time of one launch in microseconds, over timed batches of [`BATCH`] launches,
/// rotating through `copies` weights.
fn time_shape(
    gpu: &Gpu,
    kernels: &GemmMmaKernels,
    (m, n, k): (usize, usize, usize),
    copies: usize,
) -> Result<f64, String> {
    let weights = (0..copies)
        .map(|_| filled(gpu, n * k, 201))
        .collect::<Result<Vec<_>, _>>()?;
    let x = filled(gpu, m * k, 202)?;
    let mut y = zeroed(gpu, m * n)?;
    let s = gpu.stream();
    let start = gpu.context().new_event().map_err(text)?;
    let stop = gpu.context().new_event().map_err(text)?;
    let mut times = Vec::with_capacity(TIMED_BATCHES);
    let mut launches = 0usize;
    for batch in 0..WARMUP_BATCHES + TIMED_BATCHES {
        start.record(s).map_err(text)?;
        for _ in 0..BATCH {
            let w = &weights[launches % copies];
            launches += 1;
            kernels.matmul_t(s, &x, w, m, n, k, &mut y).map_err(text)?;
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

pub(crate) fn gemm_mma_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = GemmMmaKernels::load(gpu.context()).map_err(text)?;
    let ceiling = ceiling_gb_s(gpu)?;
    let shapes: Vec<(usize, usize)> = PROJECTIONS
        .iter()
        .copied()
        .chain(UNFUSED)
        .chain([LM_HEAD])
        .collect();
    for &(n, k) in &shapes {
        let rows: &[usize] = if (n, k) == LM_HEAD {
            &[64]
        } else {
            &PROMPT_ROWS
        };
        for &m in rows {
            let micros = time_shape(gpu, &kernels, (m, n, k), 1)?;
            let tflop_s = 2.0 * (m * n * k) as f64 / (micros * 1e-6) / 1e12;
            println!(
                "INFO bench gemm_mma m {m} n {n} k {k}: {micros:.1} µs, {tflop_s:.1} TFLOP/s, \
                 {:.1}% of the {MEASURED_PEAK_TFLOP_S} TFLOP/s measured peak",
                tflop_s / MEASURED_PEAK_TFLOP_S * 100.0
            );
        }
    }
    for &(n, k) in &shapes {
        let copies = ROTATION_BYTES.div_ceil(2 * n * k).clamp(1, MAX_COPIES);
        for m in DECODE_ROWS {
            let micros = time_shape(gpu, &kernels, (m, n, k), copies)?;
            let bytes = 2 * (n * k + m * k + m * n);
            let gb_s = bytes as f64 / (micros * 1e-6) / 1e9;
            println!(
                "INFO bench gemm_mma m {m} n {n} k {k}: {micros:.1} µs, {gb_s:.1} GB/s, {:.1}% \
                 of the day's ceiling (weights from memory)",
                gb_s / ceiling * 100.0
            );
        }
    }
    Ok(())
}
