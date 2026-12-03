//! The streaming read ceiling: the best read bandwidth the probe kernels and the decode GEMV
//! reach, which every decode kernel is held against.
//!
//! The figure is measured, never assumed: each streaming kernel reads a buffer of device memory
//! once per run, at each grid size in [`BLOCKS_PER_SM`], and the time of every timed run is
//! kept so the caller picks the statistic (the ceiling uses the best, the checks a median). The
//! result of every kernel is compared with the CPU fold of the data, so a wrong kernel cannot
//! report a speed. The decode GEMV ([`GEMV_KERNEL`]) joins the probes: it is a kernel that does
//! real work on what it reads, and if it reads faster than a probe, that is the ceiling. Its
//! weight is a matrix of small integers, so every sum is exact in FP32 and the CPU computes
//! each output with no tolerance.

use cuda_core::DeviceBuffer;
use cuda_device::vector::U32x4;
use torclm_gpu::{Gpu, GpuError};

use crate::Bf16;
use crate::gemv::GemvKernels;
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

/// The one method behind "the day's streaming ceiling", used by `torclm check` and by every
/// `INFO bench` line of the GPU checks, so the figure a kernel is held against is the figure the
/// machine check prints: 256 MiB read per run, 2 warm-up runs, then 10 timed runs of each kernel
/// at each grid size; the ceiling is the fastest of them ([`ceiling`]). This follows the rule
/// that the ceiling is the best streaming figure measured on the day, by the probes and the
/// decode GEMV.
///
/// Why 256 MiB: on a GB10 the same kernels stream a few percent faster over 256 MiB than over
/// 1 GiB (in one recorded run of the GPU checks, 247.6 GB/s for the probe benchmark over 256 MiB
/// against a ceiling of 238.4 GB/s measured over 1 GiB). Why is not known: not the L2 cache (24
/// MiB); TLB reach or page placement in unified memory are untested guesses. The kernels'
/// benchmarks read working sets of at most 256 MiB, so this is the regime they are compared in.
/// A decode step streams about 15 GB, closer to the large-buffer regime, so a floor computed
/// from this ceiling is the floor at the best measured rate; [`LARGE_BUFFER_METHOD`] is printed
/// beside it as information.
pub const CEILING_METHOD: StreamingConfig = StreamingConfig {
    bytes: 256 << 20,
    warmup: 2,
    runs: 10,
};

/// The same measurement over 1 GiB a run: information printed next to the ceiling, never used
/// as a reference for a kernel (see [`CEILING_METHOD`]).
pub const LARGE_BUFFER_METHOD: StreamingConfig = StreamingConfig {
    bytes: 1 << 30,
    warmup: 2,
    runs: 10,
};

/// The grid sizes tried for each kernel: blocks of [`BLOCK_THREADS`] threads per multiprocessor.
pub const BLOCKS_PER_SM: [u32; 3] = [8, 16, 32];

/// The name the GEMV's run goes by in the results.
pub const GEMV_KERNEL: &str = "gemv_reference";

/// The row length (`k`) of the GEMV's weight in the measurement.
const GEMV_K: usize = 4096;

/// The timed runs of one kernel at one grid size.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamingRun {
    /// The kernel's name.
    pub kernel: &'static str,
    /// The grid size, in blocks per multiprocessor; `None` for the GEMV, whose grid is its own
    /// (one block per eight rows).
    pub blocks_per_sm: Option<u32>,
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
                blocks_per_sm: Some(blocks_per_sm),
                bytes: config.bytes,
                times_ms,
            });
        }
    }
    drop(src);
    runs.push(measure_gemv(gpu, config)?);
    Ok(runs)
}

/// The integer in `-8..=7` that the GEMV's data takes from word `i`.
fn small(i: u64) -> i32 {
    (word(i) & 15) as i32 - 8
}

/// The decode GEMV over a weight of `config.bytes` bytes (rows of [`GEMV_K`] values), timed as the
/// probes are. `bytes` is the weight, `x` and `y`. Every output is compared with the exact sum:
/// a sum of at most 4,096 products of integers up to 8 is below 2^24, which FP32 adds in any
/// order without a rounding, so the result is the BF16 rounding of the integer.
fn measure_gemv(gpu: &Gpu, config: StreamingConfig) -> Result<StreamingRun, GpuError> {
    let stream = gpu.stream();
    let n = config.bytes / (2 * GEMV_K);
    if n == 0 {
        return Err(GpuError::KernelLaunch {
            kernel: GEMV_KERNEL,
            detail: format!(
                "{} bytes hold no row of {GEMV_K} BF16 values; the measurement needs at least {}",
                config.bytes,
                2 * GEMV_K
            ),
        });
    }
    let to_bf16 = |v: i32| Bf16::from_f32(v as f32);
    let x: Vec<i32> = (0..GEMV_K as u64).map(|j| small(j + (1 << 40))).collect();
    let mut want = Vec::with_capacity(n);
    let mut host = Vec::with_capacity(n * GEMV_K);
    for row in 0..n as u64 {
        let mut sum = 0i32;
        for (j, xj) in x.iter().enumerate() {
            let w = small(row * GEMV_K as u64 + j as u64);
            host.push(to_bf16(w));
            sum += w * xj;
        }
        want.push(to_bf16(sum));
    }
    let w = DeviceBuffer::from_host(stream, &host)
        .map_err(GpuError::driver("uploading the GEMV weight"))?;
    let x = DeviceBuffer::from_host(stream, &x.iter().copied().map(to_bf16).collect::<Vec<_>>())
        .map_err(GpuError::driver("uploading the GEMV input"))?;
    let mut y = DeviceBuffer::<Bf16>::zeroed(stream, n)
        .map_err(GpuError::driver("allocating the GEMV output"))?;
    // GB10 copy rule: synchronize before the data is used.
    stream
        .synchronize()
        .map_err(GpuError::driver("waiting for the upload"))?;
    drop(host);
    let kernels = GemvKernels::load(gpu.context())?;
    let start = gpu
        .context()
        .new_event()
        .map_err(GpuError::driver("creating an event"))?;
    let stop = gpu
        .context()
        .new_event()
        .map_err(GpuError::driver("creating an event"))?;
    let mut times_ms = Vec::with_capacity(config.runs);
    for run in 0..config.warmup + config.runs {
        start
            .record(stream)
            .map_err(GpuError::driver("timing a run"))?;
        kernels.reference(stream, &x, &w, n, GEMV_K, &mut y)?;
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
    let got = y
        .to_host_vec(stream)
        .map_err(GpuError::driver("reading the GEMV output"))?;
    if let Some(row) = (0..n).find(|&r| got[r] != want[r]) {
        return Err(GpuError::ResultMismatch {
            kernel: GEMV_KERNEL,
            detail: format!(
                "output {row} is {:#06x}, expected {:#06x}",
                got[row].to_bits(),
                want[row].to_bits()
            ),
        });
    }
    Ok(StreamingRun {
        kernel: GEMV_KERNEL,
        blocks_per_sm: None,
        bytes: 2 * (n * GEMV_K + GEMV_K + n),
        times_ms,
    })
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
            blocks_per_sm: Some(blocks_per_sm),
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
        assert_eq!((top.kernel, top.blocks_per_sm), ("b", Some(8)));
        let best = best_per_kernel(&runs);
        assert_eq!(
            best.iter()
                .map(|r| (r.kernel, r.blocks_per_sm))
                .collect::<Vec<_>>(),
            [("a", Some(16)), ("b", Some(8))]
        );
        assert!(ceiling(&[]).is_none());
    }
}
