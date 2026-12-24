//! Residual add then RMSNorm, in one launch: `sum = round(a + b)`, written, and
//! `out = round(round(sum * rsqrt(mean(sum^2) + eps)) * weight)`, written: the chain `add_apply`,
//! `rmsnorm_rows` fused, with the same arithmetic in the same order.
//!
//! One block of 256 threads per row, as `rmsnorm_rows`. Thread `t` makes the sums of values `t`,
//! `t + 256`, ... of its row exactly as `add_apply` makes them (FP32, rounded once to BF16),
//! writes them, and adds their squares in that order; the block's butterfly, the eight warp sums
//! in order and `1 / sqrt(sum / width + eps)` are `rmsnorm_rows`' own. The second pass makes each
//! sum again (the same operation on the same two values, so the same BF16 value: cheaper than
//! reading back what the block wrote) and writes `round(round(sum * inv) * weight)`. Every value
//! written has the bits of the chain (checked bit for bit by `add_rmsnorm_equals_chain`).
//!
//! **`add_rmsnorm_rows_a8`** (0.4.0 K6, W8A8): the same two passes, the same `sum` and `out`, and
//! a third pass that quantizes `out` for the projection that reads it (`gate_up`, or the next
//! layer's `qkv`), so no separate quantizer launch reads it again from memory. After a barrier
//! (which makes the block's writes of `out` visible to the whole block), warp `w` takes blocks
//! `w`, `w + 8`, ... of 128 values of its row, reads them back from `out` (lane `l` values
//! `4 l .. 4 l + 4`, still in the L1 or L2 cache) and writes their e4m3 codes and the block's
//! scale by `gemm_w8a8_quantize`'s rule ([`quantize_four`]): bit for bit the quantizer's on the
//! same BF16 values (`add_rmsnorm_a8_equals_standalone_quantize`). It writes `sum` (the residual
//! stream), `out` (BF16, what the plain kernel writes) and the codes and scales.
//!
//! **`add_rmsnorm_rows_a4`** (0.7.0 V4b, W4A4): the same two passes, then a third that quantizes
//! `out` to NVFP4 for the W4A4 product that reads it, with that projection's static
//! `input_scale`: after the barrier, thread `t` takes blocks `t`, `t + 256`, ... of 16 values of
//! its row, reads them back from `out` and writes their packed codes and E4M3 scale by
//! `gemm_w4a4_quantize`'s own body ([`quantize_block16`]): bit for bit the standalone quantizer on
//! the same BF16 values (`add_rmsnorm_a4_equals_standalone_quantize`). W4A4 runs on the GEMM
//! route only (prompt steps, and the reproducible mode), which stays plain: no PDL twin.

use cuda_device::vector::{U32x2, U32x4};

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_contract,
    programmatic_dependent_launch, thread, warp,
};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::Bf16;
use crate::fp8::BLOCK;
use crate::gemm_w4a4::{GROUP as A4_GROUP, quantize_block16};
use crate::gemm_w8a8::{quantize_four, widen_four};
use crate::gemv::{ALIGNMENT, misaligned};
use crate::registry::ModuleInfo;

/// Threads in a block: the kernel's `block = (256, 1, 1)`, kept equal by hand. Eight warps, as
/// `rmsnorm_rows`.
pub const BLOCK_THREADS: u32 = 256;

/// Warps in a block: one partial sum each in shared memory.
const WARPS: usize = BLOCK_THREADS as usize / 32;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "add_rmsnorm",
    kernels: &[
        "add_rmsnorm_rows",
        "add_rmsnorm_rows_a8",
        "add_rmsnorm_rows_pdl",
        "add_rmsnorm_rows_a8_pdl",
        "add_rmsnorm_rows_a4",
    ],
};

#[cuda_module]
mod kernels {
    use super::*;

    /// One block per row of `width` values: block `r` writes `sum[r][j] = round(a[r][j] +
    /// b[r][j])` and `out[r][j] = round(round(sum[r][j] * inv) * weight[j])`, `inv` the row's
    /// `1 / sqrt(mean(sum^2) + eps)`; thread `t` handles values `t`, `t + 256`, ...
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            a.len() >= rows * width,
            b.len() >= rows * width,
            weight.len() >= width,
            sum.len() >= rows * width,
            out.len() >= rows * width
        )
    )]
    pub fn add_rmsnorm_rows(
        a: &[Bf16],
        b: &[Bf16],
        weight: &[Bf16],
        width: u64,
        rows: u64,
        eps: f32,
        mut sum: DisjointSlice<Bf16>,
        mut out: DisjointSlice<Bf16>,
    ) {
        rows_body(a, b, weight, width, rows, eps, &mut sum, &mut out);
    }

    /// `add_rmsnorm_rows` launched with programmatic dependent launch: the same body.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            a.len() >= rows * width,
            b.len() >= rows * width,
            weight.len() >= width,
            sum.len() >= rows * width,
            out.len() >= rows * width
        )
    )]
    #[programmatic_dependent_launch]
    pub fn add_rmsnorm_rows_pdl(
        a: &[Bf16],
        b: &[Bf16],
        weight: &[Bf16],
        width: u64,
        rows: u64,
        eps: f32,
        mut sum: DisjointSlice<Bf16>,
        mut out: DisjointSlice<Bf16>,
    ) {
        rows_body(a, b, weight, width, rows, eps, &mut sum, &mut out);
    }

    /// The body of `add_rmsnorm_rows` and its twin: waits first ([PDL contract](crate::pdl)), lets the kernel after it start once the row's sum is made.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn rows_body(
        a: &[Bf16],
        b: &[Bf16],
        weight: &[Bf16],
        width: u64,
        rows: u64,
        eps: f32,
        sum: &mut DisjointSlice<Bf16>,
        out: &mut DisjointSlice<Bf16>,
    ) {
        /// One partial sum per warp.
        static mut WARP_SUMS: SharedArray<f32, WARPS> = SharedArray::UNINIT;

        crate::pdl::wait();
        let row = thread::blockIdx_x() as u64;
        // The same for every thread of the block, so the barrier below is reached by all.
        if row >= rows {
            return;
        }
        let tid = thread::threadIdx_x() as usize;
        let width = width as usize;
        let base = (row * width as u64) as usize;

        let mut acc = 0.0f32;
        let mut j = tid;
        while j < width {
            // SAFETY: row < rows and j < width, so base + j < rows * width <= the lengths of a,
            // b and sum (launch contract); the block's threads write different values of the
            // row, and no other block writes it.
            let v = unsafe {
                let s = added(a.get_unchecked(base + j), b.get_unchecked(base + j));
                *sum.get_unchecked_mut(base + j) = s;
                s.to_f32()
            };
            acc += v * v;
            j += BLOCK_THREADS as usize;
        }
        let warp_sum = warp::reduce_sum_f32(acc);
        if warp::lane_id() == 0 {
            // SAFETY: tid < 256 (the exact block of the launch contract), so tid / 32 < WARPS; one
            // lane per warp writes its own slot, and the barrier below orders it before any read.
            unsafe { WARP_SUMS[tid / 32] = warp_sum };
        }
        thread::sync_threads();
        let mut total = 0.0f32;
        let mut w = 0usize;
        while w < WARPS {
            // SAFETY: w < WARPS; every slot was written before the barrier, and none is written after.
            total += unsafe { WARP_SUMS[w] };
            w += 1;
        }
        let inv = 1.0 / (total / width as f32 + eps).sqrt();
        crate::pdl::trigger(crate::pdl::TRIGGER_ROWS);

        let mut j = tid;
        while j < width {
            // SAFETY: as for the first pass; and j < width <= weight.len() (launch contract).
            let (v, wt) = unsafe {
                (
                    added(a.get_unchecked(base + j), b.get_unchecked(base + j)).to_f32(),
                    weight.get_unchecked(j).to_f32(),
                )
            };
            let normalized = Bf16::from_f32(v * inv).to_f32();
            // SAFETY: base + j < rows * width <= out.len() (launch contract); one thread a value.
            unsafe { *out.get_unchecked_mut(base + j) = Bf16::from_f32(normalized * wt) };
            j += BLOCK_THREADS as usize;
        }
    }

    /// `add_rmsnorm_rows`, then the quantization of `out` (the module documentation): block `r`
    /// also writes the e4m3 codes of `out[r]` to `codes[r]` and the scale of its block `q` of 128
    /// values to `scales[r · width / 128 + q]`. `width` is a multiple of 128 and `out` starts on a
    /// 16-byte boundary (host checks).
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            a.len() >= rows * width,
            b.len() >= rows * width,
            weight.len() >= width,
            sum.len() >= rows * width,
            out.len() >= rows * width,
            codes.len() >= rows * width,
            scales.len() * 128 >= rows * width
        )
    )]
    pub fn add_rmsnorm_rows_a8(
        a: &[Bf16],
        b: &[Bf16],
        weight: &[Bf16],
        width: u64,
        rows: u64,
        eps: f32,
        mut sum: DisjointSlice<Bf16>,
        mut out: DisjointSlice<Bf16>,
        mut codes: DisjointSlice<u8>,
        mut scales: DisjointSlice<f32>,
    ) {
        a8_body(
            a,
            b,
            weight,
            width,
            rows,
            eps,
            &mut sum,
            &mut out,
            &mut codes,
            &mut scales,
        );
    }

    /// `add_rmsnorm_rows_a8` launched with programmatic dependent launch: the same body.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            a.len() >= rows * width,
            b.len() >= rows * width,
            weight.len() >= width,
            sum.len() >= rows * width,
            out.len() >= rows * width,
            codes.len() >= rows * width,
            scales.len() * 128 >= rows * width
        )
    )]
    #[programmatic_dependent_launch]
    pub fn add_rmsnorm_rows_a8_pdl(
        a: &[Bf16],
        b: &[Bf16],
        weight: &[Bf16],
        width: u64,
        rows: u64,
        eps: f32,
        mut sum: DisjointSlice<Bf16>,
        mut out: DisjointSlice<Bf16>,
        mut codes: DisjointSlice<u8>,
        mut scales: DisjointSlice<f32>,
    ) {
        a8_body(
            a,
            b,
            weight,
            width,
            rows,
            eps,
            &mut sum,
            &mut out,
            &mut codes,
            &mut scales,
        );
    }

    /// The body of `add_rmsnorm_rows_a8` and its twin: waits first ([PDL contract](crate::pdl)), lets the kernel after it start once the row's sum is made.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn a8_body(
        a: &[Bf16],
        b: &[Bf16],
        weight: &[Bf16],
        width: u64,
        rows: u64,
        eps: f32,
        sum: &mut DisjointSlice<Bf16>,
        out: &mut DisjointSlice<Bf16>,
        codes: &mut DisjointSlice<u8>,
        scales: &mut DisjointSlice<f32>,
    ) {
        /// One partial sum per warp.
        static mut WARP_SUMS_A8: SharedArray<f32, WARPS> = SharedArray::UNINIT;

        crate::pdl::wait();
        let row = thread::blockIdx_x() as u64;
        // The same for every thread of the block, so the barriers below are reached by all.
        if row >= rows {
            return;
        }
        let tid = thread::threadIdx_x() as usize;
        let width = width as usize;
        let base = (row * width as u64) as usize;

        // The first two passes: `add_rmsnorm_rows`' own, line for line.
        let mut acc = 0.0f32;
        let mut j = tid;
        while j < width {
            // SAFETY: as in `add_rmsnorm_rows`: base + j < rows * width <= the lengths of a, b
            // and sum (launch contract); one thread a value of the row, one block a row.
            let v = unsafe {
                let s = added(a.get_unchecked(base + j), b.get_unchecked(base + j));
                *sum.get_unchecked_mut(base + j) = s;
                s.to_f32()
            };
            acc += v * v;
            j += BLOCK_THREADS as usize;
        }
        let warp_sum = warp::reduce_sum_f32(acc);
        if warp::lane_id() == 0 {
            // SAFETY: tid < 256, so tid / 32 < WARPS; one lane per warp writes its own slot, and
            // the barrier below orders it before any read.
            unsafe { WARP_SUMS_A8[tid / 32] = warp_sum };
        }
        thread::sync_threads();
        let mut total = 0.0f32;
        let mut w = 0usize;
        while w < WARPS {
            // SAFETY: w < WARPS; every slot was written before the barrier, and none after.
            total += unsafe { WARP_SUMS_A8[w] };
            w += 1;
        }
        let inv = 1.0 / (total / width as f32 + eps).sqrt();
        crate::pdl::trigger(crate::pdl::TRIGGER_ROWS);

        let mut j = tid;
        while j < width {
            // SAFETY: as for the first pass; and j < width <= weight.len() (launch contract).
            let (v, wt) = unsafe {
                (
                    added(a.get_unchecked(base + j), b.get_unchecked(base + j)).to_f32(),
                    weight.get_unchecked(j).to_f32(),
                )
            };
            let normalized = Bf16::from_f32(v * inv).to_f32();
            // SAFETY: base + j < rows * width <= out.len() (launch contract); one thread a value.
            unsafe { *out.get_unchecked_mut(base + j) = Bf16::from_f32(normalized * wt) };
            j += BLOCK_THREADS as usize;
        }

        // The third pass: the row's blocks of 128 values of `out`, one warp a block.
        thread::sync_threads();
        let (lane, blocks) = (tid % 32, width / BLOCK);
        let out_ptr = out.as_mut_ptr() as *const Bf16;
        let mut q = tid / 32;
        // `q` depends on the warp only: every lane of a warp runs the same blocks.
        while q < blocks {
            let at = base + q * BLOCK + 4 * lane;
            // SAFETY: at + 4 <= base + width <= rows * width <= out.len() (launch contract); the
            // block wrote these values before the barrier above, which makes them visible to it;
            // `out` starts on a 16-byte boundary (host check), `at` is a multiple of 4 values, so
            // the 8 bytes are aligned.
            let words = unsafe { (*out_ptr.add(at).cast::<U32x2>()).to_array() };
            let (pairs, scale) = quantize_four(widen_four(words));
            // SAFETY: at + 3 < rows * width <= codes.len(), and the scale's index
            // row * blocks + q < rows * width / 128 <= scales.len() (launch contract); each code
            // has one writer (its lane), the scale one (lane 0 of the block's warp).
            unsafe {
                *codes.get_unchecked_mut(at) = pairs[0] as u8;
                *codes.get_unchecked_mut(at + 1) = (pairs[0] >> 8) as u8;
                *codes.get_unchecked_mut(at + 2) = pairs[1] as u8;
                *codes.get_unchecked_mut(at + 3) = (pairs[1] >> 8) as u8;
                if lane == 0 {
                    *scales.get_unchecked_mut(row as usize * blocks + q) = scale;
                }
            }
            q += WARPS;
        }
    }

    /// `add_rmsnorm_rows`, then `out` quantized to NVFP4 (the module documentation): block `r`
    /// also writes the packed codes of `out[r]` to `codes[r · width / 2 ..]` and the E4M3 scale of
    /// its block `q` of 16 values to `scales[r · width / 16 + q]`. `width` is a multiple of 128,
    /// `out` and `codes` start on a 16-byte boundary (host checks).
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            a.len() >= rows * width,
            b.len() >= rows * width,
            weight.len() >= width,
            sum.len() >= rows * width,
            out.len() >= rows * width,
            codes.len() * 2 >= rows * width,
            scales.len() * 16 >= rows * width
        )
    )]
    pub fn add_rmsnorm_rows_a4(
        a: &[Bf16],
        b: &[Bf16],
        weight: &[Bf16],
        width: u64,
        rows: u64,
        eps: f32,
        input_scale: f32,
        mut sum: DisjointSlice<Bf16>,
        mut out: DisjointSlice<Bf16>,
        mut codes: DisjointSlice<u8>,
        mut scales: DisjointSlice<u8>,
    ) {
        /// One partial sum per warp.
        static mut WARP_SUMS_A4: SharedArray<f32, WARPS> = SharedArray::UNINIT;

        let row = thread::blockIdx_x() as u64;
        // The same for every thread of the block, so the barriers below are reached by all.
        if row >= rows {
            return;
        }
        let tid = thread::threadIdx_x() as usize;
        let width = width as usize;
        let base = (row * width as u64) as usize;

        // The first two passes: `add_rmsnorm_rows`' own, line for line.
        let mut acc = 0.0f32;
        let mut j = tid;
        while j < width {
            // SAFETY: as in `add_rmsnorm_rows`: base + j < rows * width <= the lengths of a, b
            // and sum (launch contract); one thread a value of the row, one block a row.
            let v = unsafe {
                let s = added(a.get_unchecked(base + j), b.get_unchecked(base + j));
                *sum.get_unchecked_mut(base + j) = s;
                s.to_f32()
            };
            acc += v * v;
            j += BLOCK_THREADS as usize;
        }
        let warp_sum = warp::reduce_sum_f32(acc);
        if warp::lane_id() == 0 {
            // SAFETY: tid < 256, so tid / 32 < WARPS; one lane per warp writes its own slot, and
            // the barrier below orders it before any read.
            unsafe { WARP_SUMS_A4[tid / 32] = warp_sum };
        }
        thread::sync_threads();
        let mut total = 0.0f32;
        let mut w = 0usize;
        while w < WARPS {
            // SAFETY: w < WARPS; every slot was written before the barrier, and none after.
            total += unsafe { WARP_SUMS_A4[w] };
            w += 1;
        }
        let inv = 1.0 / (total / width as f32 + eps).sqrt();

        let mut j = tid;
        while j < width {
            // SAFETY: as for the first pass; and j < width <= weight.len() (launch contract).
            let (v, wt) = unsafe {
                (
                    added(a.get_unchecked(base + j), b.get_unchecked(base + j)).to_f32(),
                    weight.get_unchecked(j).to_f32(),
                )
            };
            let normalized = Bf16::from_f32(v * inv).to_f32();
            // SAFETY: base + j < rows * width <= out.len() (launch contract); one thread a value.
            unsafe { *out.get_unchecked_mut(base + j) = Bf16::from_f32(normalized * wt) };
            j += BLOCK_THREADS as usize;
        }

        // The third pass: the row's blocks of 16 values of `out`, one thread a block.
        thread::sync_threads();
        let blocks = width / A4_GROUP;
        let out_ptr = out.as_mut_ptr() as *const Bf16;
        let mut q = tid;
        while q < blocks {
            let at = base + q * A4_GROUP;
            // SAFETY: at + 16 <= base + width <= rows * width <= out.len() (launch contract); the
            // block wrote these values before the barrier above, which makes them visible to it;
            // `out` starts on a 16-byte boundary (host check) and `at` is a multiple of 16
            // values, so both 16-byte reads are aligned.
            let words = unsafe {
                let p = out_ptr.add(at).cast::<U32x4>();
                let (lo, hi) = ((*p).to_array(), (*p.add(1)).to_array());
                [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
            };
            let (packed, scale) = quantize_block16(words, input_scale);
            // SAFETY: at / 2 + 8 <= rows * width / 2 <= codes.len() and at / 16 < rows * width /
            // 16 <= scales.len() (launch contract); `codes` starts on a 16-byte boundary (host
            // check) and at / 2 is a multiple of 8 bytes; one thread a block, one writer a byte.
            unsafe {
                *codes.as_mut_ptr().add(at / 2).cast::<U32x2>() = U32x2::new(packed);
                *scales.get_unchecked_mut(at / A4_GROUP) = scale;
            }
            q += BLOCK_THREADS as usize;
        }
    }

    /// `round(a + b)`, the sum in FP32 rounded once to BF16: `add_apply`'s operation.
    #[inline(always)]
    fn added(a: &Bf16, b: &Bf16) -> Bf16 {
        Bf16::from_f32(a.to_f32() + b.to_f32())
    }
}

/// The fused residual add and RMSNorm, loaded on a device.
pub struct AddRmsnormKernels {
    module: kernels::LoadedModule,
    pdl: bool,
}

impl AddRmsnormKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module, pdl: false })
    }

    /// Launches the PDL entries (`add_rmsnorm_rows_pdl`, `add_rmsnorm_rows_a8_pdl`) from now on when `on`, the plain ones when off (the
    /// default).
    pub fn set_pdl(&mut self, on: bool) {
        self.pdl = on;
    }

    /// For `rows` rows of `width` values: `sum = round(a + b)` (the residual add) and `out` the
    /// RMSNorm of `sum` scaled by `weight` (`width` values), with the bits `add` and then
    /// `rmsnorm` give. Asynchronous: ordered on `stream`. Refused ([`GpuError::KernelLaunch`])
    /// when `width` is zero, `eps` is negative or not finite, a size overflows, the grid would be
    /// too large, or a buffer is shorter than it needs (`a`, `b`, `sum`, `out`: `rows * width`;
    /// `weight`: `width`).
    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm(
        &self,
        stream: &CudaStream,
        (a, b): (&DeviceBuffer<Bf16>, &DeviceBuffer<Bf16>),
        weight: &DeviceBuffer<Bf16>,
        sum: &mut DeviceBuffer<Bf16>,
        out: &mut DeviceBuffer<Bf16>,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "add_rmsnorm_rows",
            detail,
        };
        if width == 0 {
            return Err(launch_error("rows of 0 values".into()));
        }
        if !(eps.is_finite() && eps >= 0.0) {
            return Err(launch_error(format!(
                "eps {eps} is not a finite value >= 0"
            )));
        }
        let values = rows
            .checked_mul(width)
            .ok_or_else(|| launch_error(format!("{rows} rows of {width} overflow")))?;
        for (what, have, need) in [
            ("a", a.len(), values),
            ("b", b.len(), values),
            ("sum", sum.len(), values),
            ("out", out.len(), values),
            ("weight", weight.len(), width),
        ] {
            if have < need {
                return Err(launch_error(format!(
                    "{what} holds {have} values, {need} are needed"
                )));
            }
        }
        let blocks = u32::try_from(rows)
            .map_err(|_| launch_error(format!("{rows} rows do not fit one grid")))?;
        if blocks == 0 {
            return Ok(());
        }
        let config = LaunchConfig1D::new(blocks, BLOCK_THREADS, 0);
        crate::pdl::launch_entry!(
            self.module,
            self.pdl,
            config,
            launch_error,
            [prepare_add_rmsnorm_rows, add_rmsnorm_rows],
            [prepare_add_rmsnorm_rows_pdl, add_rmsnorm_rows_pdl],
            stream,
            (a, b, weight, width as u64, rows as u64, eps, sum, out,)
        )
    }

    /// [`add_rmsnorm`](Self::add_rmsnorm), and `out` quantized for the W8A8 product that reads
    /// it (`add_rmsnorm_rows_a8`): each row's every block of 128 values of `out` to e4m3 `codes`
    /// (`rows x width`) with one FP32 scale in `scales` (`[rows][width / 128]`), bit for bit
    /// `gemm_w8a8_quantize` on `out`. `sum` and `out` get the bits the plain kernel writes.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, as the plain kernel, and when
    /// `width` is not a multiple of 128, `codes` holds fewer than `rows · width` values, `scales`
    /// not exactly `rows · width / 128` (the W8A8 product's contract), or `out` does not start on
    /// a 16-byte boundary.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm_a8(
        &self,
        stream: &CudaStream,
        (a, b): (&DeviceBuffer<Bf16>, &DeviceBuffer<Bf16>),
        weight: &DeviceBuffer<Bf16>,
        (sum, out): (&mut DeviceBuffer<Bf16>, &mut DeviceBuffer<Bf16>),
        (codes, scales): (&mut DeviceBuffer<u8>, &mut DeviceBuffer<f32>),
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "add_rmsnorm_rows_a8",
            detail,
        };
        let blocks = a8_grid(
            (rows, width, eps),
            [a.len(), b.len(), sum.len(), out.len(), weight.len()],
            (codes.len(), scales.len()),
            out.cu_deviceptr(),
        )
        .map_err(launch_error)?;
        let Some(blocks) = blocks else {
            return Ok(());
        };
        let config = LaunchConfig1D::new(blocks, BLOCK_THREADS, 0);
        crate::pdl::launch_entry!(
            self.module,
            self.pdl,
            config,
            launch_error,
            [prepare_add_rmsnorm_rows_a8, add_rmsnorm_rows_a8],
            [prepare_add_rmsnorm_rows_a8_pdl, add_rmsnorm_rows_a8_pdl],
            stream,
            (
                a,
                b,
                weight,
                width as u64,
                rows as u64,
                eps,
                sum,
                out,
                codes,
                scales,
            )
        )
    }

    /// [`add_rmsnorm`](Self::add_rmsnorm), and `out` quantized to NVFP4 for the W4A4 product that
    /// reads it, with that projection's static `input_scale` (`add_rmsnorm_rows_a4`): packed codes
    /// in `codes` (`[rows][width / 2]`) and E4M3 block scales in `scales` (`[rows][width / 16]`),
    /// bit for bit `gemm_w4a4_quantize` on `out`. `sum` and `out` get the bits the plain kernel
    /// writes. A plain launch whatever the PDL switch (the GEMM route stays plain).
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, as the plain kernel, and when
    /// `width` is not a multiple of 128, `input_scale` is not a positive finite value, `codes`
    /// holds fewer than `rows · width / 2` bytes, `scales` fewer than `rows · width / 16`, or
    /// `out` or `codes` does not start on a 16-byte boundary.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm_a4(
        &self,
        stream: &CudaStream,
        (a, b): (&DeviceBuffer<Bf16>, &DeviceBuffer<Bf16>),
        weight: &DeviceBuffer<Bf16>,
        (sum, out): (&mut DeviceBuffer<Bf16>, &mut DeviceBuffer<Bf16>),
        (codes, scales): (&mut DeviceBuffer<u8>, &mut DeviceBuffer<u8>),
        input_scale: f32,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "add_rmsnorm_rows_a4",
            detail,
        };
        let blocks = a4_grid(
            (rows, width, eps, input_scale),
            [a.len(), b.len(), sum.len(), out.len(), weight.len()],
            (codes.len(), scales.len()),
            (out.cu_deviceptr(), codes.cu_deviceptr()),
        )
        .map_err(launch_error)?;
        let Some(blocks) = blocks else {
            return Ok(());
        };
        let prepared = self
            .module
            .prepare_add_rmsnorm_rows_a4(LaunchConfig1D::new(blocks, BLOCK_THREADS, 0))
            .map_err(|e| launch_error(e.to_string()))?;
        crate::launches::record();
        self.module
            .add_rmsnorm_rows_a4(
                stream,
                &prepared,
                a,
                b,
                weight,
                width as u64,
                rows as u64,
                eps,
                input_scale,
                sum,
                out,
                codes,
                scales,
            )
            .map_err(|e| launch_error(e.to_string()))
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

/// The host checks of `add_rmsnorm_rows_a8`, in order: `width`, `eps`, the sizes, the lengths
/// (`[a, b, sum, out, weight]`, then the codes and the scales), `out`'s address, the grid.
/// Returns the number of blocks (one a row), `None` when `rows` is zero.
fn a8_grid(
    (rows, width, eps): (usize, usize, f32),
    [a, b, sum, out, weight]: [usize; 5],
    (codes, scales): (usize, usize),
    out_address: u64,
) -> Result<Option<u32>, String> {
    if width == 0 || !width.is_multiple_of(BLOCK) {
        return Err(format!(
            "rows of {width} values; the width must be a non-zero multiple of {BLOCK}"
        ));
    }
    if !(eps.is_finite() && eps >= 0.0) {
        return Err(format!("eps {eps} is not a finite value >= 0"));
    }
    let values = rows
        .checked_mul(width)
        .ok_or_else(|| format!("{rows} rows of {width} overflow"))?;
    for (what, have, need) in [
        ("a", a, values),
        ("b", b, values),
        ("sum", sum, values),
        ("out", out, values),
        ("weight", weight, width),
        ("codes", codes, values),
    ] {
        if have < need {
            return Err(format!("{what} holds {have} values, {need} are needed"));
        }
    }
    if scales != values / BLOCK {
        return Err(format!(
            "scales holds {scales} values; [{rows}][{width}] has exactly {}",
            values / BLOCK
        ));
    }
    if rows == 0 {
        return Ok(None);
    }
    if misaligned(out_address) {
        return Err(format!(
            "out starts at an address that is not a multiple of {ALIGNMENT}"
        ));
    }
    u32::try_from(rows)
        .map(Some)
        .map_err(|_| format!("{rows} rows do not fit one grid"))
}

/// The host checks of `add_rmsnorm_rows_a4`, in order: `width`, `eps`, `input_scale`, the sizes,
/// the lengths (`[a, b, sum, out, weight]`, then the codes and the scales), the addresses of `out`
/// and `codes`, the grid. Returns the number of blocks (one a row), `None` when `rows` is zero.
fn a4_grid(
    (rows, width, eps, input_scale): (usize, usize, f32, f32),
    [a, b, sum, out, weight]: [usize; 5],
    (codes, scales): (usize, usize),
    (out_address, codes_address): (u64, u64),
) -> Result<Option<u32>, String> {
    if width == 0 || !width.is_multiple_of(BLOCK) {
        return Err(format!(
            "rows of {width} values; the width must be a non-zero multiple of {BLOCK}"
        ));
    }
    if !(eps.is_finite() && eps >= 0.0) {
        return Err(format!("eps {eps} is not a finite value >= 0"));
    }
    if !(input_scale.is_finite() && input_scale > 0.0) {
        return Err(format!(
            "input_scale {input_scale} is not a positive finite value"
        ));
    }
    let values = rows
        .checked_mul(width)
        .ok_or_else(|| format!("{rows} rows of {width} overflow"))?;
    for (what, have, need) in [
        ("a", a, values),
        ("b", b, values),
        ("sum", sum, values),
        ("out", out, values),
        ("weight", weight, width),
        ("codes", codes, values / 2),
        ("scales", scales, values / A4_GROUP),
    ] {
        if have < need {
            return Err(format!("{what} holds {have} values, {need} are needed"));
        }
    }
    if rows == 0 {
        return Ok(None);
    }
    for (what, at) in [("out", out_address), ("codes", codes_address)] {
        if misaligned(at) {
            return Err(format!(
                "{what} starts at an address that is not a multiple of {ALIGNMENT}"
            ));
        }
    }
    u32::try_from(rows)
        .map(Some)
        .map_err(|_| format!("{rows} rows do not fit one grid"))
}

#[cfg(test)]
mod tests;
