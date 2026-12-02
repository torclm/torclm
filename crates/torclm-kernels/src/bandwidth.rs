//! The streaming read ceiling: the best read bandwidth the probe kernels reach, which every
//! decode kernel is held against.
//!
//! The figure is measured, never assumed: each streaming kernel reads a buffer of device memory
//! once per run, over a few grid sizes, and the best time of its runs gives its bandwidth. The
//! result of every kernel is compared with the CPU fold of the data, so a wrong kernel cannot
//! report a speed.

use cuda_core::{DeviceBuffer, DriverError};
use cuda_device::vector::U32x4;
use torclm_gpu::{Gpu, GpuError};

use crate::probe::{BLOCK_THREADS, ProbeKernels, ProbeLaunch};

/// How a streaming measurement is made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamingConfig {
    /// Bytes read per run; a multiple of 16.
    pub bytes: usize,
    /// Runs that are not timed.
    pub warmup: usize,
    /// Timed runs; the best of them counts.
    pub runs: usize,
}

/// The bandwidth one streaming kernel reached.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamingResult {
    /// The kernel's name.
    pub kernel: &'static str,
    /// Billions of bytes per second at the best run of the best grid.
    pub gb_per_s: f64,
    /// The grid size that gave it: blocks of [`BLOCK_THREADS`] threads per multiprocessor.
    pub blocks_per_sm: u32,
}

/// The grid sizes tried for each kernel.
const BLOCKS_PER_SM: [u32; 3] = [8, 16, 32];

type Prepare = fn(&ProbeKernels, usize) -> Result<ProbeLaunch, GpuError>;

/// Every streaming kernel, prepared by name.
const KERNELS: [(&str, Prepare); 2] = [
    ("probe_read_all", ProbeKernels::prepare_read_all),
    ("probe_read_unrolled", ProbeKernels::prepare_read_unrolled),
];

fn driver(context: &'static str) -> impl FnOnce(DriverError) -> GpuError {
    move |source| GpuError::Driver { context, source }
}

/// Word `i` of the data: well mixed, cheap to make.
fn word(i: u64) -> u32 {
    let x = (i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (x ^ (x >> 29)) as u32
}

/// Measures every streaming kernel, one result each, in the order of
/// [`KERNEL_NAMES`](crate::probe::KERNEL_NAMES).
pub fn measure_streaming(
    gpu: &Gpu,
    config: StreamingConfig,
) -> Result<Vec<StreamingResult>, GpuError> {
    let kernels = ProbeKernels::load(gpu.context())?;
    let stream = gpu.stream();
    let host: Vec<u32> = (0..(config.bytes / 4) as u64).map(word).collect();
    let want = host.iter().fold(0, |a, w| a ^ w);
    let src = DeviceBuffer::from_host(stream, &host)
        .map_err(driver("uploading the probe data"))?
        .cast_chunks::<U32x4>()
        .map_err(|_| GpuError::KernelLaunch {
            kernel: "probe",
            detail: "the probe buffer does not divide into 16-byte vectors".to_string(),
        })?;
    // GB10 copy rule: synchronize before the data is used.
    stream
        .synchronize()
        .map_err(driver("waiting for the upload"))?;
    drop(host);
    let start = gpu
        .context()
        .new_event()
        .map_err(driver("creating an event"))?;
    let stop = gpu
        .context()
        .new_event()
        .map_err(driver("creating an event"))?;

    let mut results = Vec::new();
    for (kernel, prepare) in KERNELS {
        let mut best: Option<StreamingResult> = None;
        for blocks_per_sm in BLOCKS_PER_SM {
            let threads = (gpu.info().sm_count * blocks_per_sm * BLOCK_THREADS) as usize;
            let mut out = DeviceBuffer::<u32>::zeroed(stream, threads)
                .map_err(driver("allocating the probe output"))?;
            let launch = prepare(&kernels, threads)?;
            let mut best_ms = f32::INFINITY;
            for run in 0..config.warmup + config.runs {
                start.record(stream).map_err(driver("timing a run"))?;
                launch.launch(stream, &src, &mut out)?;
                stop.record(stream).map_err(driver("timing a run"))?;
                if run >= config.warmup {
                    let ms = start.elapsed_ms(&stop).map_err(driver("timing a run"))?;
                    best_ms = best_ms.min(ms);
                }
            }
            let got = out
                .to_host_vec(stream)
                .map_err(driver("reading the probe output"))?
                .iter()
                .fold(0, |a, w| a ^ w);
            if got != want {
                return Err(GpuError::KernelLaunch {
                    kernel,
                    detail: format!("the fold of the data is {got:#010x}, expected {want:#010x}"),
                });
            }
            let gb_per_s = config.bytes as f64 / (f64::from(best_ms) * 1e6);
            if best.is_none_or(|b| gb_per_s > b.gb_per_s) {
                best = Some(StreamingResult {
                    kernel,
                    gb_per_s,
                    blocks_per_sm,
                });
            }
        }
        results.extend(best);
    }
    Ok(results)
}

/// The best of the results: the streaming ceiling.
pub fn ceiling(results: &[StreamingResult]) -> Option<StreamingResult> {
    results
        .iter()
        .copied()
        .max_by(|a, b| a.gb_per_s.total_cmp(&b.gb_per_s))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result(kernel: &'static str, gb_per_s: f64) -> StreamingResult {
        StreamingResult {
            kernel,
            gb_per_s,
            blocks_per_sm: 16,
        }
    }

    #[test]
    fn the_ceiling_is_the_best_kernel() {
        let results = [result("a", 230.0), result("b", 241.5), result("c", 12.0)];
        assert_eq!(ceiling(&results).unwrap().kernel, "b");
        assert!(ceiling(&[]).is_none());
    }
}
