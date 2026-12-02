//! The streaming read ceiling: the best read bandwidth the probe kernels reach, which every
//! decode kernel is held against.
//!
//! The figure is measured, never assumed: each streaming kernel reads a buffer of device memory
//! once per run, at each grid size in [`BLOCKS_PER_SM`], and the time of every timed run is
//! kept so the caller picks the statistic (the ceiling uses the best, the checks a median). The
//! result of every kernel is compared with the CPU fold of the data, so a wrong kernel cannot
//! report a speed.

use cuda_core::DeviceBuffer;
use cuda_device::vector::U32x4;
use torclm_gpu::{Gpu, GpuError};

use crate::probe::{BLOCK_THREADS, ProbeKernels, STREAMING_KERNELS};

/// How a streaming measurement is made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamingConfig {
    /// Bytes read per run; a multiple of 16.
    pub bytes: usize,
    /// Runs that are not timed, at each grid size.
    pub warmup: usize,
    /// Timed runs at each grid size.
    pub runs: usize,
}

/// The grid sizes tried for each kernel: blocks of [`BLOCK_THREADS`] threads per multiprocessor.
pub const BLOCKS_PER_SM: [u32; 3] = [8, 16, 32];

/// The timed runs of one kernel at one grid size.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamingRun {
    /// The kernel's name.
    pub kernel: &'static str,
    /// The grid size.
    pub blocks_per_sm: u32,
    /// Bytes read per run.
    pub bytes: usize,
    /// The time of each timed run, in milliseconds, in run order.
    pub times_ms: Vec<f32>,
}

impl StreamingRun {
    /// Billions of bytes per second for a run of `ms` milliseconds.
    pub fn gb_per_s(&self, ms: f64) -> f64 {
        self.bytes as f64 / (ms * 1e6)
    }

    /// The fastest run's time, `None` if no run was timed.
    pub fn best_ms(&self) -> Option<f64> {
        self.times_ms
            .iter()
            .copied()
            .min_by(f32::total_cmp)
            .map(f64::from)
    }

    /// The median run's time (the upper middle for an even count), `None` if no run was timed.
    pub fn median_ms(&self) -> Option<f64> {
        let mut sorted = self.times_ms.clone();
        sorted.sort_by(f32::total_cmp);
        sorted.get(sorted.len() / 2).copied().map(f64::from)
    }

    /// Bandwidth of the fastest run.
    pub fn best_gb_per_s(&self) -> Option<f64> {
        self.best_ms().map(|ms| self.gb_per_s(ms))
    }
}

/// Word `i` of the data: well mixed, cheap to make.
fn word(i: u64) -> u32 {
    let x = (i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (x ^ (x >> 29)) as u32
}

/// Runs every streaming kernel at every grid size: one [`StreamingRun`] each, kernels in the
/// order of [`STREAMING_KERNELS`], grid sizes in the order of [`BLOCKS_PER_SM`].
pub fn measure_streaming(
    gpu: &Gpu,
    config: StreamingConfig,
) -> Result<Vec<StreamingRun>, GpuError> {
    let kernels = ProbeKernels::load(gpu.context())?;
    let stream = gpu.stream();
    let host: Vec<u32> = (0..(config.bytes / 4) as u64).map(word).collect();
    let want = host.iter().fold(0, |a, w| a ^ w);
    let src = DeviceBuffer::from_host(stream, &host)
        .map_err(GpuError::driver("uploading the probe data"))?
        .cast_chunks::<U32x4>()
        .map_err(|_| GpuError::KernelLaunch {
            kernel: "probe",
            detail: "the probe buffer does not divide into 16-byte vectors".to_string(),
        })?;
    // GB10 copy rule: synchronize before the data is used.
    stream
        .synchronize()
        .map_err(GpuError::driver("waiting for the upload"))?;
    drop(host);
    let start = gpu
        .context()
        .new_event()
        .map_err(GpuError::driver("creating an event"))?;
    let stop = gpu
        .context()
        .new_event()
        .map_err(GpuError::driver("creating an event"))?;

    let mut runs = Vec::new();
    for (kernel, prepare) in STREAMING_KERNELS {
        for blocks_per_sm in BLOCKS_PER_SM {
            let threads = (gpu.info().sm_count * blocks_per_sm * BLOCK_THREADS) as usize;
            let mut out = DeviceBuffer::<u32>::zeroed(stream, threads)
                .map_err(GpuError::driver("allocating the probe output"))?;
            // Prepared once, so the timed window holds the kernel and little else.
            let launch = prepare(&kernels, threads)?;
            let mut times_ms = Vec::with_capacity(config.runs);
            for run in 0..config.warmup + config.runs {
                start
                    .record(stream)
                    .map_err(GpuError::driver("timing a run"))?;
                launch.launch(stream, &src, &mut out)?;
                stop.record(stream)
                    .map_err(GpuError::driver("timing a run"))?;
                if run >= config.warmup {
                    times_ms.push(
                        start
                            .elapsed_ms(&stop)
                            .map_err(GpuError::driver("timing a run"))?,
                    );
                }
            }
            let got = out
                .to_host_vec(stream)
                .map_err(GpuError::driver("reading the probe output"))?
                .iter()
                .fold(0, |a, w| a ^ w);
            if got != want {
                return Err(GpuError::ResultMismatch {
                    kernel,
                    detail: format!("the fold of the data is {got:#010x}, expected {want:#010x}"),
                });
            }
            runs.push(StreamingRun {
                kernel,
                blocks_per_sm,
                bytes: config.bytes,
                times_ms,
            });
        }
    }
    Ok(runs)
}

/// The best run of each kernel (its best grid size), in kernel order.
pub fn best_per_kernel(runs: &[StreamingRun]) -> Vec<&StreamingRun> {
    let mut best: Vec<&StreamingRun> = Vec::new();
    for run in runs {
        match best.iter_mut().find(|b| b.kernel == run.kernel) {
            Some(b) if run.best_gb_per_s() > b.best_gb_per_s() => *b = run,
            Some(_) => {}
            None => best.push(run),
        }
    }
    best
}

/// The streaming ceiling: the run with the highest bandwidth.
pub fn ceiling(runs: &[StreamingRun]) -> Option<&StreamingRun> {
    runs.iter().max_by(|a, b| {
        a.best_gb_per_s()
            .unwrap_or(0.0)
            .total_cmp(&b.best_gb_per_s().unwrap_or(0.0))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(kernel: &'static str, blocks_per_sm: u32, times_ms: &[f32]) -> StreamingRun {
        StreamingRun {
            kernel,
            blocks_per_sm,
            bytes: 1_000_000,
            times_ms: times_ms.to_vec(),
        }
    }

    #[test]
    fn statistics_come_from_the_kept_times() {
        let r = run("a", 8, &[5.0, 1.0, 3.0]);
        assert_eq!(r.best_ms(), Some(1.0));
        assert_eq!(r.median_ms(), Some(3.0));
        assert_eq!(r.best_gb_per_s(), Some(1.0));
        assert_eq!(run("a", 8, &[]).best_ms(), None);
    }

    #[test]
    fn the_ceiling_is_the_best_run_and_each_kernel_keeps_its_best_grid() {
        let runs = [
            run("a", 8, &[2.0]),
            run("a", 16, &[1.5]),
            run("b", 8, &[1.0]),
            run("b", 16, &[4.0]),
        ];
        let top = ceiling(&runs).unwrap();
        assert_eq!((top.kernel, top.blocks_per_sm), ("b", 8));
        let best = best_per_kernel(&runs);
        assert_eq!(
            best.iter()
                .map(|r| (r.kernel, r.blocks_per_sm))
                .collect::<Vec<_>>(),
            [("a", 16), ("b", 8)]
        );
        assert!(ceiling(&[]).is_none());
    }
}
