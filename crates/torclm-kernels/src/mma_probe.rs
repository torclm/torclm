//! The tensor-core probe: the BF16 `mma.sync` path of [`mma_tile`](crate::mma_tile) run alone,
//! before any GEMM is built on it.
//!
//! - `mma_probe_fragment`: one warp computes `D[16 x 8] = A[16 x k] · B[8 x k]^T`, `A` row-major,
//!   `B` stored `[n][k]` row-major as a weight is, in FP32, through the whole path of a GEMM step:
//!   `cp.async` from global to shared memory, `ldmatrix`, the MMA into one accumulator, `k`
//!   ascending in steps of 16, and the store through the accumulator layout. It takes a planted
//!   fault as an argument ([`Plant`]): the probe exists to be broken on purpose, so the checks
//!   can show their comparison catches a wrong fragment and a missing step. The GEMM has no such
//!   argument.
//! - `mma_probe_peak`: every warp runs independent MMAs from registers, as many as the tensor
//!   cores take, for the BF16 peak a GEMM is judged against. It writes a checksum per thread so
//!   nothing is optimised away.
//! - `mma_probe_fp8_fragment`, `mma_probe_peak_e4m3`, `mma_probe_peak_f8f6f4`,
//!   `mma_probe_peak_mxf8f6f4`: the same for the three FP8 `m16n8k32` instructions ([`fp8`]);
//!   `mma_probe_fp8_accumulation`: how the plain one accumulates ([`accumulation`]). Information.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, launch_contract, thread};
use torclm_gpu::{Gpu, GpuError, KernelResources, kernel_resources};

use crate::Bf16;
use crate::mma_tile::{self, MMA_K, MMA_M, MMA_N, STEP_ROW_WORDS};
use crate::registry::ModuleInfo;

pub mod accumulation;
pub mod fp8;

use fp8::{E4m3, F8f6f4, FORM_E4M3, FORM_F8F6F4, FORM_MXF8F6F4, Mxf8f6f4};
pub use fp8::{FLOP_PER_MMA_K32, PeakKind, ScaleSelectors};

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "mma_probe",
    kernels: &[
        "mma_probe_fragment",
        "mma_probe_peak",
        "mma_probe_fp8_fragment",
        "mma_probe_peak_e4m3",
        "mma_probe_peak_f8f6f4",
        "mma_probe_peak_mxf8f6f4",
        "mma_probe_fp8_accumulation",
    ],
};

/// Threads in a block of `mma_probe_fragment`: one warp. The kernel's `block = (32, 1, 1)` is this
/// value, kept equal by hand (the attribute takes literals).
pub const FRAGMENT_THREADS: u32 = 32;

/// Threads in a block of `mma_probe_peak`: four warps (`block = (128, 1, 1)`, kept equal by hand).
pub const PEAK_THREADS: u32 = 128;

/// Blocks of `mma_probe_peak` per multiprocessor: 32 warps a multiprocessor, each with
/// [`PEAK_CHAINS`] independent MMAs in flight.
pub const PEAK_BLOCKS_PER_SM: u32 = 8;

/// Independent accumulators (dependency chains) per warp in `mma_probe_peak`.
pub const PEAK_CHAINS: u64 = 8;

/// Floating-point operations of one `m16n8k16` MMA: `2 · 16 · 8 · 16`.
pub const FLOP_PER_MMA: u64 = 2 * (MMA_M * MMA_N * MMA_K) as u64;

/// Values in the output tile.
pub const TILE_OUTPUTS: usize = MMA_M * MMA_N;

/// A fault planted in `mma_probe_fragment`, so a check can show its comparison catches it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Plant {
    /// No fault: the path as the GEMM runs it.
    None,
    /// The two `B` fragment registers swapped in every lane (`k` 0-7 and 8-15 of each step
    /// exchanged): a fragment-order bug.
    SwapB,
    /// The last step of 16 skipped: a dropped `k` step.
    SkipLastK,
}

/// The kernel's codes for [`Plant`] (cuda-oxide kernel arguments are plain values, not enums).
const PLANT_NONE: u32 = 0;
const PLANT_SWAP_B: u32 = 1;
const PLANT_SKIP_LAST_K: u32 = 2;

impl Plant {
    /// The code the kernel takes.
    pub const fn code(self) -> u32 {
        match self {
            Self::None => PLANT_NONE,
            Self::SwapB => PLANT_SWAP_B,
            Self::SkipLastK => PLANT_SKIP_LAST_K,
        }
    }
}

/// Words of the shared `A` tile of one step: 16 rows of 8 words.
const A_TILE_WORDS: usize = MMA_M * STEP_ROW_WORDS;
/// Words of the shared `B` tile of one step: 8 rows of 8 words.
const B_TILE_WORDS: usize = MMA_N * STEP_ROW_WORDS;

#[cuda_module]
mod kernels {
    use super::*;

    /// One warp: `d[r * 8 + c] = sum over j < k of a[r * k + j] · b[c * k + j]`, FP32, for the
    /// 16 x 8 tile, `k` ascending in steps of 16 into one accumulator. `plant` (a [`Plant`]
    /// code) breaks it on purpose. The host checks that `k` is a non-zero multiple of 16 and that
    /// `a` and `b` start 16-byte aligned (so every 16-byte chunk copied is aligned), and launches
    /// exactly one block of one warp.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (32, 1, 1),
        requires = (a.len() >= 16 * k, b.len() >= 8 * k, d.len() >= 128)
    )]
    pub fn mma_probe_fragment(
        a: &[Bf16],
        b: &[Bf16],
        k: u64,
        plant: u32,
        mut d: DisjointSlice<f32>,
    ) {
        // One step of A and of B, rows of 32 bytes, 16-byte aligned for cp.async and ldmatrix.
        static mut A_TILE: SharedArray<u32, A_TILE_WORDS, 16> = SharedArray::UNINIT;
        static mut B_TILE: SharedArray<u32, B_TILE_WORDS, 16> = SharedArray::UNINIT;

        let lane = thread::threadIdx_x() as usize;
        let k = k as usize;
        let a_tile = core::ptr::addr_of_mut!(A_TILE) as *mut u32;
        let b_tile = core::ptr::addr_of_mut!(B_TILE) as *mut u32;
        let mut steps = k / MMA_K;
        if plant == PLANT_SKIP_LAST_K && steps > 0 {
            steps -= 1;
        }

        let mut acc = [0.0f32; 4];
        let mut step = 0usize;
        while step < steps {
            let k0 = step * MMA_K;
            // A: 16 rows x 2 chunks, one chunk a lane; B: 8 rows x 2 chunks, lanes 0-15.
            // SAFETY: lane < 32 = 16 rows x 2 chunks of A; row lane / 2 < 16 and k0 + 16 <= k, so
            // the source is inside a (a.len() >= 16 k, launch contract); a starts 16-byte aligned
            // and k, k0 are multiples of 16 (host checks), so the chunk at a + 2 (row k + k0 +
            // 8 half) bytes is 16-byte aligned, and so is the shared row (16-byte
            // aligned array, rows of 8 words). Nothing reads the tile before the wait and barrier
            // below, and the barrier at the end of the previous step ended its reads.
            unsafe {
                mma_tile::copy_step_chunk(a_tile, STEP_ROW_WORDS, a.as_ptr().add(k0), k, lane);
            }
            if lane < MMA_N * 2 {
                // SAFETY: as for A, with lane < 16 = 8 rows x 2 chunks and b.len() >= 8 k.
                unsafe {
                    mma_tile::copy_step_chunk(b_tile, STEP_ROW_WORDS, b.as_ptr().add(k0), k, lane);
                }
            }
            // SAFETY: commits and waits for this thread's own copies only; the barrier below makes
            // every thread's copies visible to the whole warp.
            unsafe {
                cp_async_commit_group();
                cp_async_wait_group(0);
            }
            thread::sync_threads();

            // SAFETY: all 32 lanes run these with no divergence (`plant` is the same for all);
            // the tiles were written by copies completed before the barrier above.
            let (a_frag, b_frag) = unsafe {
                (
                    mma_tile::load_a(a_tile, STEP_ROW_WORDS, lane),
                    mma_tile::load_b(b_tile, STEP_ROW_WORDS, lane),
                )
            };
            let b_frag = if plant == PLANT_SWAP_B {
                [b_frag[1], b_frag[0]]
            } else {
                b_frag
            };
            // SAFETY: the whole warp, converged, fragments from load_a and load_b.
            acc = unsafe { mma_tile::mma(acc, a_frag, b_frag) };
            // Every lane has read the tiles before any copy of the next step overwrites them.
            thread::sync_threads();
            step += 1;
        }

        let mut j = 0usize;
        while j < 4 {
            let (row, col) = mma_tile::acc_coords(lane, j);
            // SAFETY: row < 16 and col < 8, so the index is below 128 <= d.len() (launch
            // contract); the (lane, j) to (row, col) map is a bijection (mma_frag), so no two
            // writes share a slot.
            unsafe {
                *d.get_unchecked_mut(row * MMA_N + col) = acc[j];
            }
            j += 1;
        }
    }

    /// Every warp runs `iterations` rounds of 8 independent MMAs (8 accumulators, each starting
    /// from a different value) from registers, then thread `t` writes the sum of its 32
    /// accumulators to `out[t]`. The fragments depend on the lane, so no MMA can be folded away.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), requires = (out.len() >= threads))]
    pub fn mma_probe_peak(iterations: u32, threads: u32, mut out: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        let lane = thread::threadIdx_x() % 32;
        // Small BF16 values (about 2^-10), different per lane: the sums stay far from overflow
        // and from the subnormal range.
        let x = 0x3a80u32 + (lane & 7);
        let y = 0x3a80u32 + ((lane >> 3) & 3);
        let a = [x | (y << 16), y | (x << 16), x | (x << 16), y | (y << 16)];
        let b = [y | (x << 16), x | (y << 16)];
        // Each chain starts from its own accumulator, so no two chains compute the same values and
        // none can be merged with another.
        let (mut c0, mut c1, mut c2, mut c3) = ([0.0f32; 4], [1.0f32; 4], [2.0f32; 4], [3.0f32; 4]);
        let (mut c4, mut c5, mut c6, mut c7) = ([4.0f32; 4], [5.0f32; 4], [6.0f32; 4], [7.0f32; 4]);
        let mut i = 0u32;
        while i < iterations {
            // SAFETY: every thread of the block runs the same number of rounds (`iterations` is
            // one value for all), so each MMA is executed by the whole warp, converged; the
            // fragments are plain values (any bits are valid BF16 values).
            unsafe {
                c0 = mma_tile::mma(c0, a, b);
                c1 = mma_tile::mma(c1, a, b);
                c2 = mma_tile::mma(c2, a, b);
                c3 = mma_tile::mma(c3, a, b);
                c4 = mma_tile::mma(c4, a, b);
                c5 = mma_tile::mma(c5, a, b);
                c6 = mma_tile::mma(c6, a, b);
                c7 = mma_tile::mma(c7, a, b);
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

    /// One warp, one `m16n8k32` of the FP8 instruction `form` (a [`PeakKind`] code, not BF16)
    /// from zero accumulators: `d[r * 8 + c] = sum over j < 32 of a[r][j] · b[c][j]`, FP32, `a`
    /// a `16 x 32` e4m3 tile and `b` an `8 x 32` one (`[n][k]`), each row-major in words of four
    /// bytes, read from global memory in [`fp8`]'s layout. Scales and selectors: as
    /// [`MmaProbeKernels::fp8_fragment`] takes them. One block of one warp.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (32, 1, 1),
        requires = (a.len() >= 128, b.len() >= 64, scales.len() >= 8, d.len() >= 128)
    )]
    pub fn mma_probe_fp8_fragment(
        a: &[u32],
        b: &[u32],
        form: u32,
        scales: &[u32],
        selectors: u32,
        mut d: DisjointSlice<f32>,
    ) {
        let lane = thread::threadIdx_x() as usize;
        // SAFETY: one warp (the launch contract), lane < 32, all lanes converged: `form` is one
        // value for the warp. a.len() >= 128 = FP8_A_WORDS, b.len() >= 64 = FP8_B_WORDS and
        // scales.len() >= 8 by the launch contract; the host checked the selectors' ranges.
        let acc = unsafe {
            if form == FORM_E4M3 {
                fp8::fragment::<E4m3>(a, b, lane)
            } else if form == FORM_F8F6F4 {
                fp8::fragment::<F8f6f4>(a, b, lane)
            } else if form == FORM_MXF8F6F4 {
                fp8::fragment_scaled(a, b, lane, scales, selectors)
            } else {
                [f32::NAN; 4]
            }
        };
        let mut j = 0usize;
        while j < 4 {
            let (row, col) = fp8::acc_coords(lane, j);
            // SAFETY: row < 16 and col < 8, so the index is below 128 <= d.len() (launch
            // contract); the (lane, j) to (row, col) map is a bijection, so no two writes share
            // a slot.
            unsafe {
                *d.get_unchecked_mut(row * MMA_N + col) = acc[j];
            }
            j += 1;
        }
    }

    /// `mma_probe_peak` with `mma.sync … m16n8k32 … f32.e4m3.e4m3.f32`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), requires = (out.len() >= threads))]
    pub fn mma_probe_peak_e4m3(iterations: u32, threads: u32, mut out: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        // SAFETY: every thread of the block runs the loop with the same `iterations`.
        let sum = unsafe { fp8::peak_loop::<E4m3>(iterations, thread::threadIdx_x() % 32) };
        if idx.get() < threads as usize
            && let Some(slot) = out.get_mut(idx)
        {
            *slot = sum;
        }
    }

    /// `mma_probe_peak` with `mma.sync … m16n8k32 … kind::f8f6f4.f32.e4m3.e4m3.f32`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), requires = (out.len() >= threads))]
    pub fn mma_probe_peak_f8f6f4(iterations: u32, threads: u32, mut out: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        // SAFETY: every thread of the block runs the loop with the same `iterations`.
        let sum = unsafe { fp8::peak_loop::<F8f6f4>(iterations, thread::threadIdx_x() % 32) };
        if idx.get() < threads as usize
            && let Some(slot) = out.get_mut(idx)
        {
            *slot = sum;
        }
    }

    /// `mma_probe_peak` with `mma.sync … m16n8k32 … kind::mxf8f6f4.block_scale … ue8m0`, every
    /// scale 1.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), requires = (out.len() >= threads))]
    pub fn mma_probe_peak_mxf8f6f4(iterations: u32, threads: u32, mut out: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        // SAFETY: every thread of the block runs the loop with the same `iterations`.
        let sum = unsafe { fp8::peak_loop::<Mxf8f6f4>(iterations, thread::threadIdx_x() % 32) };
        if idx.get() < threads as usize
            && let Some(slot) = out.get_mut(idx)
        {
            *slot = sum;
        }
    }
}

/// The probe kernels, loaded on a device.
pub struct MmaProbeKernels {
    module: kernels::LoadedModule,
}

impl MmaProbeKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// `d = a · b^T` for one `16 x 8` tile: `a` is `16 x k` row-major, `b` is `8 x k` row-major
    /// (`[n][k]`, as a weight is stored), `d` receives 128 FP32 values row-major, with `plant`
    /// planted. Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]) when `k` is zero or not a multiple of 16, or a buffer
    /// is shorter than it needs (`a`: `16 k`, `b`: `8 k`, `d`: 128).
    pub fn fragment(
        &self,
        stream: &CudaStream,
        a: &DeviceBuffer<Bf16>,
        b: &DeviceBuffer<Bf16>,
        k: usize,
        plant: Plant,
        d: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let fail = |detail: String| launch_error("mma_probe_fragment", &detail);
        if k == 0 || !k.is_multiple_of(MMA_K) {
            return Err(fail(format!(
                "k is {k}; it must be a non-zero multiple of {MMA_K}"
            )));
        }
        let need = |rows: usize| {
            rows.checked_mul(k)
                .ok_or_else(|| fail(format!("{rows} x {k} values overflow")))
        };
        for (name, have, need) in [
            ("a", a.len(), need(MMA_M)?),
            ("b", b.len(), need(MMA_N)?),
            ("d", d.len(), TILE_OUTPUTS),
        ] {
            if have < need {
                return Err(fail(format!("{name} holds {have} values; it needs {need}")));
            }
        }
        // cp.async copies 16 bytes from 16-byte aligned addresses: the rows start at multiples of
        // 32 bytes from the buffer's start (k is a multiple of 16), so the start must be aligned.
        // A whole allocation is (256 bytes); a view into an arena need not be, so it is checked.
        for (name, start) in [("a", a.cu_deviceptr()), ("b", b.cu_deviceptr())] {
            if start % 16 != 0 {
                return Err(fail(format!(
                    "{name} starts at a device address that is not 16-byte aligned"
                )));
            }
        }
        let config = LaunchConfig1D::new(1, FRAGMENT_THREADS, 0);
        let prepared = self
            .module
            .prepare_mma_probe_fragment(config)
            .map_err(|e| fail(e.to_string()))?;
        crate::launches::record();
        self.module
            .mma_probe_fragment(stream, &prepared, a, b, k as u64, plant.code(), d)
            .map_err(|e| fail(e.to_string()))
    }

    /// Runs the BF16 peak loop: [`MmaProbeKernels::peak_of`] with [`PeakKind::Bf16`].
    pub fn peak(
        &self,
        stream: &CudaStream,
        iterations: u32,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        self.peak_of(stream, PeakKind::Bf16, iterations, out)
    }

    /// Runs the peak loop of `kind`: one thread per value of `out`, whose length is a non-zero
    /// multiple of [`PEAK_THREADS`] that fits 32 bits; each warp runs `iterations` rounds of
    /// [`PEAK_CHAINS`] MMAs and each thread writes its checksum. Asynchronous: ordered on
    /// `stream`. A run computes [`peak_flop_of`] floating-point operations.
    pub fn peak_of(
        &self,
        stream: &CudaStream,
        kind: PeakKind,
        iterations: u32,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let name = kind.kernel();
        let fail = |detail: String| launch_error(name, &detail);
        let threads = u32::try_from(out.len())
            .ok()
            .filter(|&t| t > 0 && t % PEAK_THREADS == 0)
            .ok_or_else(|| {
                fail(format!(
                    "out holds {} values; it needs a non-zero multiple of {PEAK_THREADS} that fits 32 bits",
                    out.len()
                ))
            })?;
        let blocks = threads / PEAK_THREADS;
        let config = LaunchConfig1D::new(blocks, PEAK_THREADS, 0);
        let m = &self.module;
        let e = |e: &dyn std::fmt::Display| launch_error(name, e);
        match kind {
            PeakKind::Bf16 => {
                let prepared = m.prepare_mma_probe_peak(config).map_err(|x| e(&x))?;
                crate::launches::record();
                m.mma_probe_peak(stream, &prepared, iterations, threads, out)
                    .map_err(|x| e(&x))
            }
            PeakKind::E4m3 => {
                let prepared = m.prepare_mma_probe_peak_e4m3(config).map_err(|x| e(&x))?;
                crate::launches::record();
                m.mma_probe_peak_e4m3(stream, &prepared, iterations, threads, out)
                    .map_err(|x| e(&x))
            }
            PeakKind::F8f6f4 => {
                let prepared = m.prepare_mma_probe_peak_f8f6f4(config).map_err(|x| e(&x))?;
                crate::launches::record();
                m.mma_probe_peak_f8f6f4(stream, &prepared, iterations, threads, out)
                    .map_err(|x| e(&x))
            }
            PeakKind::Mxf8f6f4 => {
                let prepared = m
                    .prepare_mma_probe_peak_mxf8f6f4(config)
                    .map_err(|x| e(&x))?;
                crate::launches::record();
                m.mma_probe_peak_mxf8f6f4(stream, &prepared, iterations, threads, out)
                    .map_err(|x| e(&x))
            }
        }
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

/// Floating-point operations of one [`MmaProbeKernels::peak`] run over `threads` threads.
pub fn peak_flop(threads: u32, iterations: u32) -> u64 {
    peak_flop_of(PeakKind::Bf16, threads, iterations)
}

/// Floating-point operations of one [`MmaProbeKernels::peak_of`] run of `kind` over `threads`
/// threads.
pub fn peak_flop_of(kind: PeakKind, threads: u32, iterations: u32) -> u64 {
    let warps = u64::from(threads / 32);
    warps * u64::from(iterations) * PEAK_CHAINS * kind.flop_per_mma()
}

/// Rounds of [`PEAK_CHAINS`] MMAs per warp in one run of [`measure_peak_of`].
pub const PEAK_ITERATIONS: u32 = 1024;

/// Warm-up runs, then timed runs, of [`measure_peak_of`].
pub const PEAK_RUNS: (usize, usize) = (2, 20);

/// A measured tensor-core peak ([`measure_peak_of`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Peak {
    /// TFLOP/s of the median run.
    pub tflop_s: f64,
    /// The median run's device time, in microseconds.
    pub micros: f64,
    /// Warps of the grid (each with [`PEAK_CHAINS`] MMAs in flight).
    pub warps: u32,
}

/// The day's BF16 tensor-core peak, the figure a prompt step is held against: `mma_probe_peak`
/// at [`PEAK_BLOCKS_PER_SM`] blocks a multiprocessor, [`PEAK_ITERATIONS`] rounds a warp, timed
/// with CUDA events around each launch, the median of the timed runs after the warm-ups
/// ([`PEAK_RUNS`]). Every thread's checksum must come back positive and finite, so a run that
/// did not compute cannot report a speed.
pub fn measure_peak(gpu: &Gpu) -> Result<Peak, GpuError> {
    measure_peak_of(gpu, PeakKind::Bf16)
}

/// The day's peak of the tensor-core instruction `kind`, measured as [`measure_peak`] measures
/// BF16's: the same grid, chains, rounds, runs and checksum test, with `kind`'s MMA (each FP8 MMA
/// counted as [`FLOP_PER_MMA_K32`]).
pub fn measure_peak_of(gpu: &Gpu, kind: PeakKind) -> Result<Peak, GpuError> {
    let kernels = MmaProbeKernels::load(gpu.context())?;
    let threads = gpu.info().sm_count * PEAK_BLOCKS_PER_SM * PEAK_THREADS;
    let stream = gpu.stream();
    let mut out = DeviceBuffer::<f32>::zeroed(stream, threads as usize)
        .map_err(GpuError::driver("allocating the peak probe's output"))?;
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
        kernels.peak_of(stream, kind, PEAK_ITERATIONS, &mut out)?;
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
            kernel: kind.kernel(),
            detail: "a checksum is not a positive finite value".to_string(),
        });
    }
    times.sort_by(f64::total_cmp);
    let ms = times[times.len() / 2];
    Ok(Peak {
        tflop_s: peak_flop_of(kind, threads, PEAK_ITERATIONS) as f64 / (ms * 1e-3) / 1e12,
        micros: ms * 1e3,
        warps: threads / 32,
    })
}

fn launch_error(kernel: &'static str, detail: &dyn std::fmt::Display) -> GpuError {
    GpuError::KernelLaunch {
        kernel,
        detail: detail.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_mma_is_4096_flop() {
        assert_eq!(FLOP_PER_MMA, 4096);
        // 256 threads (8 warps), 10 rounds of 8 MMAs.
        assert_eq!(peak_flop(256, 10), 8 * 10 * 8 * 4096);
    }

    #[test]
    fn plant_codes_are_distinct() {
        let codes = [Plant::None, Plant::SwapB, Plant::SkipLastK].map(Plant::code);
        assert_eq!(codes, [0, 1, 2]);
    }
}
