//! The NVFP4 tensor-core probe (0.6.0 N1): what `fp4mma`'s two instructions compute and how fast,
//! before a W4A4 GEMM is built on them. No engine path uses these kernels.
//!
//! - `fp4mma_probe_tile`: one warp, one `m16n8k64` from zero accumulators, operands read from
//!   global memory in `fp4mma`'s layout: every output of the tile is checked against a CPU
//!   product (exact for inputs whose sums FP32 holds).
//! - `fp4mma_probe_cvt`: `cvt.rn.satfinite.e2m1x2.f32` on pairs of values, checked against the CPU
//!   rounding (`torclm_model::nvfp4::e2m1_round`).
//! - `fp4mma_probe_peak`: every warp runs independent MMAs from registers (as `mma_probe_peak`
//!   does for BF16), for the rate a W4A4 GEMM could reach; at several occupancies.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract, thread};
use torclm_gpu::{Gpu, GpuError, KernelResources, kernel_resources};

use crate::fp4mma::{self, FLOP_PER_MMA_K64, NVF4_ROW_WORDS, UE4M3_ONES};
use crate::mma_probe::{PEAK_CHAINS, PEAK_ITERATIONS, PEAK_RUNS, Peak};
use crate::mma_tile;
use crate::registry::ModuleInfo;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "fp4mma_probe",
    kernels: &["fp4mma_probe_tile", "fp4mma_probe_cvt", "fp4mma_probe_peak"],
};

/// Words of the `A` tile: 16 rows of 64 E2M1 values.
pub const A_WORDS: usize = 16 * NVF4_ROW_WORDS;
/// Words of the `B` tile: 8 rows (output columns) of 64 E2M1 values.
pub const B_WORDS: usize = 8 * NVF4_ROW_WORDS;
/// Outputs of the tile.
pub const TILE_OUTPUTS: usize = 16 * 8;
/// Threads in a block of `fp4mma_probe_peak` (`block = (128, 1, 1)`, kept equal by hand).
pub const PEAK_THREADS: u32 = 128;
/// Threads in a block of `fp4mma_probe_cvt` (`block = (256, 1, 1)`, kept equal by hand).
pub const CVT_THREADS: u32 = 256;

#[cuda_module]
mod kernels {
    use super::*;

    /// One warp: `d[r * 8 + c] = sum over j < 64 of A[r][j] · sa(r, j) · B[c][j] · sb(c, j)` in
    /// FP32, `a` 16 rows and `b` 8 rows of eight words (E2M1, lowest `k` in the lowest nibble),
    /// `sa[r]` and `sb[c]` the four UE4M3 block scales of row `r` and column `c`. One block of
    /// one warp.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (32, 1, 1),
        requires = (a.len() >= 128, b.len() >= 64, sa.len() >= 16, sb.len() >= 8, d.len() >= 128)
    )]
    pub fn fp4mma_probe_tile(
        a: &[u32],
        b: &[u32],
        sa: &[u32],
        sb: &[u32],
        mut d: DisjointSlice<f32>,
    ) {
        let lane = thread::threadIdx_x() as usize;
        let (g, t) = (lane / 4, lane % 4);
        let w = NVF4_ROW_WORDS;
        // SAFETY: g < 8 and t < 4, so every index is below 16 rows (or 8) of 8 words, inside
        // a, b (launch contract); the scale rows are g or g + 8 < 16 and g < 8.
        let (fa, fb, scale_a, scale_b) = unsafe {
            (
                [
                    *a.get_unchecked(g * w + t),
                    *a.get_unchecked((g + 8) * w + t),
                    *a.get_unchecked(g * w + 4 + t),
                    *a.get_unchecked((g + 8) * w + 4 + t),
                ],
                [*b.get_unchecked(g * w + t), *b.get_unchecked(g * w + 4 + t)],
                *sa.get_unchecked(if t & 1 == 0 { g } else { g + 8 }),
                *sb.get_unchecked(g),
            )
        };
        // SAFETY: one warp (launch contract), all lanes converged; operands in fp4mma's layout.
        let acc = unsafe { fp4mma::mma_m16n8k64_nvf4(fa, fb, scale_a, scale_b, [0.0; 4]) };
        let mut j = 0usize;
        while j < 4 {
            let (row, col) = mma_tile::acc_coords(lane, j);
            // SAFETY: row < 16 and col < 8, so the index is below 128 <= d.len(); the (lane, j)
            // to (row, col) map is a bijection, so no two writes share a slot.
            unsafe {
                *d.get_unchecked_mut(row * 8 + col) = acc[j];
            }
            j += 1;
        }
    }

    /// `out[i]` = the E2M1 byte of `x[2i]` (low nibble) and `x[2i + 1]` (high nibble), for
    /// `i < n`.
    #[kernel]
    #[launch_contract(domain = 1, block = (256, 1, 1), requires = (x.len() >= 2 * n, out.len() >= n))]
    pub fn fp4mma_probe_cvt(x: &[f32], n: u32, mut out: DisjointSlice<u32>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if i < n as usize
            && let Some(slot) = out.get_mut(idx)
        {
            // SAFETY: 2i + 1 < 2n <= x.len() (launch contract).
            let (lo, hi) = unsafe { (*x.get_unchecked(2 * i), *x.get_unchecked(2 * i + 1)) };
            *slot = u32::from(fp4mma::cvt_e2m1x2_f32(lo, hi));
        }
    }

    /// Every warp runs `iterations` rounds of 8 independent NVFP4 MMAs from registers (every
    /// scale 1), then thread `t` writes the sum of its 32 accumulators to `out[t]`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), requires = (out.len() >= threads))]
    pub fn fp4mma_probe_peak(iterations: u32, threads: u32, mut out: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        let lane = thread::threadIdx_x() % 32;
        // E2M1 codes 1 to 3 (0.5 to 1.5), different per lane: the sums stay small and finite.
        let x = 1 + (lane & 1);
        let y = 1 + ((lane >> 1) & 1);
        let nib = |v: u32| v * 0x1111_1111;
        let a = [nib(x), nib(y), nib(x) ^ 0x0101_0101, nib(y)];
        let b = [nib(y), nib(x)];
        let (mut c0, mut c1, mut c2, mut c3) = ([0.0f32; 4], [1.0f32; 4], [2.0f32; 4], [3.0f32; 4]);
        let (mut c4, mut c5, mut c6, mut c7) = ([4.0f32; 4], [5.0f32; 4], [6.0f32; 4], [7.0f32; 4]);
        let mut i = 0u32;
        while i < iterations {
            // SAFETY: every thread of the block runs the same number of rounds, so each MMA is
            // executed by the whole warp, converged; the operands are plain register values.
            unsafe {
                let s = UE4M3_ONES;
                c0 = fp4mma::mma_m16n8k64_nvf4(a, b, s, s, c0);
                c1 = fp4mma::mma_m16n8k64_nvf4(a, b, s, s, c1);
                c2 = fp4mma::mma_m16n8k64_nvf4(a, b, s, s, c2);
                c3 = fp4mma::mma_m16n8k64_nvf4(a, b, s, s, c3);
                c4 = fp4mma::mma_m16n8k64_nvf4(a, b, s, s, c4);
                c5 = fp4mma::mma_m16n8k64_nvf4(a, b, s, s, c5);
                c6 = fp4mma::mma_m16n8k64_nvf4(a, b, s, s, c6);
                c7 = fp4mma::mma_m16n8k64_nvf4(a, b, s, s, c7);
            }
            i += 1;
        }
        let lane_sum = |c: [f32; 4]| c[0] + c[1] + c[2] + c[3];
        let sum = lane_sum(c0)
            + lane_sum(c1)
            + lane_sum(c2)
            + lane_sum(c3)
            + lane_sum(c4)
            + lane_sum(c5)
            + lane_sum(c6)
            + lane_sum(c7);
        if idx.get() < threads as usize
            && let Some(slot) = out.get_mut(idx)
        {
            *slot = sum;
        }
    }
}

/// The probe kernels, loaded on a device.
pub struct Fp4mmaProbeKernels {
    module: kernels::LoadedModule,
}

fn launch_error(kernel: &'static str, detail: &dyn std::fmt::Display) -> GpuError {
    GpuError::KernelLaunch {
        kernel,
        detail: detail.to_string(),
    }
}

impl Fp4mmaProbeKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// `d` = one `m16n8k64` tile (`fp4mma_probe_tile`): `a` [`A_WORDS`], `b` [`B_WORDS`], `sa` 16
    /// and `sb` 8 scale words, `d` 128 values row-major. Refused when a buffer is shorter.
    /// Asynchronous: ordered on `stream`.
    pub fn tile(
        &self,
        stream: &CudaStream,
        (a, b): (&DeviceBuffer<u32>, &DeviceBuffer<u32>),
        (sa, sb): (&DeviceBuffer<u32>, &DeviceBuffer<u32>),
        d: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let name = "fp4mma_probe_tile";
        for (what, have, need) in [
            ("a", a.len(), A_WORDS),
            ("b", b.len(), B_WORDS),
            ("sa", sa.len(), 16),
            ("sb", sb.len(), 8),
            ("d", d.len(), TILE_OUTPUTS),
        ] {
            if have < need {
                return Err(launch_error(
                    name,
                    &format!("{what} holds {have} values; it needs {need}"),
                ));
            }
        }
        let e = |x: &dyn std::fmt::Display| launch_error(name, x);
        let prepared = self
            .module
            .prepare_fp4mma_probe_tile(LaunchConfig1D::new(1, 32, 0))
            .map_err(|x| e(&x))?;
        crate::launches::record();
        self.module
            .fp4mma_probe_tile(stream, &prepared, a, b, sa, sb, d)
            .map_err(|x| e(&x))
    }

    /// `out[i]` = the E2M1 byte of `x[2i]`, `x[2i + 1]` for every `i < out.len()`; refused when
    /// `x` holds fewer than `2 · out.len()` values or `out` is empty. Asynchronous.
    pub fn cvt(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let name = "fp4mma_probe_cvt";
        let n = u32::try_from(out.len())
            .ok()
            .filter(|&n| n > 0 && x.len() >= 2 * n as usize)
            .ok_or_else(|| {
                launch_error(
                    name,
                    &format!("x holds {} values for {} pairs", x.len(), out.len()),
                )
            })?;
        let e = |v: &dyn std::fmt::Display| launch_error(name, v);
        let config = LaunchConfig1D::new(n.div_ceil(CVT_THREADS), CVT_THREADS, 0);
        let prepared = self
            .module
            .prepare_fp4mma_probe_cvt(config)
            .map_err(|v| e(&v))?;
        crate::launches::record();
        self.module
            .fp4mma_probe_cvt(stream, &prepared, x, n, out)
            .map_err(|v| e(&v))
    }

    /// The peak loop over `out.len()` threads (a non-zero multiple of [`PEAK_THREADS`]):
    /// [`peak_flop`] operations. Asynchronous.
    pub fn peak(
        &self,
        stream: &CudaStream,
        iterations: u32,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let name = "fp4mma_probe_peak";
        let threads = u32::try_from(out.len())
            .ok()
            .filter(|&t| t > 0 && t % PEAK_THREADS == 0)
            .ok_or_else(|| {
                launch_error(
                    name,
                    &format!(
                        "out holds {} values; it needs a multiple of {PEAK_THREADS}",
                        out.len()
                    ),
                )
            })?;
        let e = |v: &dyn std::fmt::Display| launch_error(name, v);
        let config = LaunchConfig1D::new(threads / PEAK_THREADS, PEAK_THREADS, 0);
        let prepared = self
            .module
            .prepare_fp4mma_probe_peak(config)
            .map_err(|v| e(&v))?;
        crate::launches::record();
        self.module
            .fp4mma_probe_peak(stream, &prepared, iterations, threads, out)
            .map_err(|v| e(&v))
    }

    /// The registers, local memory and shared memory of each kernel, as [`INFO`].
    pub fn resources(&self) -> Result<Vec<(&'static str, KernelResources)>, GpuError> {
        INFO.kernels
            .iter()
            .copied()
            .map(|name| Ok((name, kernel_resources(self.module.as_cuda_module(), name)?)))
            .collect()
    }
}

/// Floating-point operations of one peak run over `threads` threads.
pub fn peak_flop(threads: u32, iterations: u32) -> u64 {
    u64::from(threads / 32) * u64::from(iterations) * PEAK_CHAINS * FLOP_PER_MMA_K64
}

/// The NVFP4 MMA's rate with `blocks_per_sm` blocks of [`PEAK_THREADS`] a multiprocessor,
/// measured as `mma_probe::measure_peak` measures BF16's: [`PEAK_ITERATIONS`] rounds, CUDA
/// events around each launch, the median of the timed runs after the warm-ups ([`PEAK_RUNS`]),
/// every checksum positive and finite.
pub fn measure_peak(gpu: &Gpu, blocks_per_sm: u32) -> Result<Peak, GpuError> {
    let kernels = Fp4mmaProbeKernels::load(gpu.context())?;
    let threads = gpu.info().sm_count * blocks_per_sm * PEAK_THREADS;
    let stream = gpu.stream();
    let mut out = torclm_gpu::alloc::zeroed::<f32>(stream, threads as usize)?;
    let event = || {
        gpu.context()
            .new_event()
            .map_err(GpuError::driver("creating an event"))
    };
    let (start, stop) = (event()?, event()?);
    let (warmup, runs) = PEAK_RUNS;
    let mut times = Vec::with_capacity(runs);
    for run in 0..warmup + runs {
        start
            .record(stream)
            .map_err(GpuError::driver("timing a run"))?;
        kernels.peak(stream, PEAK_ITERATIONS, &mut out)?;
        stop.record(stream)
            .map_err(GpuError::driver("timing a run"))?;
        let ms = start
            .elapsed_ms(&stop)
            .map_err(GpuError::driver("timing a run"))?;
        if run >= warmup {
            times.push(f64::from(ms));
        }
    }
    let sums = out
        .to_host_vec(stream)
        .map_err(GpuError::driver("reading the peak probe's output"))?;
    stream
        .synchronize()
        .map_err(GpuError::driver("waiting for the peak probe"))?;
    if !sums.iter().all(|s| s.is_finite() && *s > 0.0) {
        return Err(GpuError::ResultMismatch {
            kernel: "fp4mma_probe_peak",
            detail: "a checksum is not a positive finite value".to_string(),
        });
    }
    times.sort_by(f64::total_cmp);
    let ms = times[times.len() / 2];
    Ok(Peak {
        tflop_s: peak_flop(threads, PEAK_ITERATIONS) as f64 / (ms * 1e-3) / 1e12,
        micros: ms * 1e3,
        warps: threads / 32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_nvfp4_mma_is_16384_flop() {
        assert_eq!(FLOP_PER_MMA_K64, 16_384);
        assert_eq!(peak_flop(256, 10), 8 * 10 * 8 * 16_384);
        assert_eq!((A_WORDS, B_WORDS), (128, 64));
        assert_eq!(UE4M3_ONES.to_le_bytes(), [0x38; 4]);
    }
}
