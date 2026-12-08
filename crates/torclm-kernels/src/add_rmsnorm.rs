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

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, launch_contract, thread, warp};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::Bf16;
use crate::registry::ModuleInfo;

/// Threads in a block: the kernel's `block = (256, 1, 1)`, kept equal by hand. Eight warps, as
/// `rmsnorm_rows`.
pub const BLOCK_THREADS: u32 = 256;

/// Warps in a block: one partial sum each in shared memory.
const WARPS: usize = BLOCK_THREADS as usize / 32;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "add_rmsnorm",
    kernels: &["add_rmsnorm_rows"],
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
        /// One partial sum per warp.
        static mut WARP_SUMS: SharedArray<f32, WARPS> = SharedArray::UNINIT;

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

    /// `round(a + b)`, the sum in FP32 rounded once to BF16: `add_apply`'s operation.
    #[inline(always)]
    fn added(a: &Bf16, b: &Bf16) -> Bf16 {
        Bf16::from_f32(a.to_f32() + b.to_f32())
    }
}

/// The fused residual add and RMSNorm, loaded on a device.
pub struct AddRmsnormKernels {
    module: kernels::LoadedModule,
}

impl AddRmsnormKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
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
        let prepared = self
            .module
            .prepare_add_rmsnorm_rows(config)
            .map_err(|e| launch_error(e.to_string()))?;
        crate::launches::record();
        self.module
            .add_rmsnorm_rows(
                stream,
                &prepared,
                a,
                b,
                weight,
                width as u64,
                rows as u64,
                eps,
                sum,
                out,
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
