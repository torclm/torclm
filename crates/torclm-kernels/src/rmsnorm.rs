//! RMSNorm over rows: `out = round(round(x * rsqrt(mean(x^2) + eps)) * weight)`.
//!
//! One block per row. The sum of squares is made in FP32: each thread adds the squares of its
//! values in a fixed order, a butterfly adds the 32 lanes of each warp, and the eight warps are
//! added in order. The normalized value is rounded to BF16 before the weight multiply, then the
//! product is rounded again, which is where the model rounds. The kernel is its own readable
//! reference; fusing the residual add into it is a later step.
//!
//! Accumulation depth, for the error bound of the sum of squares (`gamma(depth)` of
//! `torclm_reference::compare::bounds`): the square (1), the terms one thread adds
//! ([`terms_per_thread`]), the 5 levels of the butterfly, and the 7 additions across the eight
//! warps: [`sum_depth`]. Four more roundings follow in the inverse (the divide by the width, the
//! addition of `eps`, the square root and the final `1 /`); they are negligible next to the
//! sixteenth of a BF16 step that the unit test of the depth leaves as margin, and so they are
//! not counted. `1 / sqrt` is the same function as `rsqrt` but not the same value: `rsqrt` as a
//! hardware instruction is approximate, this is two correctly rounded operations.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, launch_contract, thread, warp};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::Bf16;
use crate::registry::ModuleInfo;

/// Threads in a block: the kernel's `block = (256, 1, 1)`, kept equal by hand. Eight warps.
pub const BLOCK_THREADS: u32 = 256;

/// Warps in a block: one partial sum each in shared memory.
const WARPS: usize = BLOCK_THREADS as usize / 32;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "rmsnorm",
    kernels: &["rmsnorm_rows"],
};

/// Values one thread squares and adds for a row of `width`: `ceil(width / 256)`.
pub fn terms_per_thread(width: usize) -> usize {
    width.div_ceil(BLOCK_THREADS as usize)
}

/// The longest chain of rounded FP32 operations in the sum of squares of a row of `width`: the
/// square, the thread's own terms, 5 butterfly levels and 7 additions across the eight warps.
/// The four roundings of the inverse that follow (divide, `+ eps`, `sqrt`, `1 /`) are left out:
/// negligible against the margin the unit test of the depth keeps (a sixteenth of a BF16 step).
pub fn sum_depth(width: usize) -> usize {
    1 + terms_per_thread(width) + 5 + 7
}

#[cuda_module]
mod kernels {
    use super::*;

    /// One block per row of `width` values. Every thread of block `r` adds the squares of values
    /// `t`, `t + 256`, ... of row `r`; the block's sum gives
    /// `inv = 1 / sqrt(sum / width + eps)` (a correctly rounded square root and divide, once per
    /// row); thread `t` then writes `round(round(x * inv) * weight)` for the same values.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (x.len() >= rows * width, weight.len() >= width, out.len() >= rows * width)
    )]
    pub fn rmsnorm_rows(
        x: &[Bf16],
        weight: &[Bf16],
        width: u64,
        rows: u64,
        eps: f32,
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
        let (width, base) = (width as usize, (row * width) as usize);

        let mut acc = 0.0f32;
        let mut j = tid;
        while j < width {
            // SAFETY: row < rows and j < width, so base + j < rows * width <= x.len()
            // (launch contract).
            let v = unsafe { x.get_unchecked(base + j) }.to_f32();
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
            // SAFETY: as for the read above; and j < width <= weight.len() (launch contract).
            let (v, wt) = unsafe {
                (
                    x.get_unchecked(base + j).to_f32(),
                    weight.get_unchecked(j).to_f32(),
                )
            };
            let normalized = Bf16::from_f32(v * inv).to_f32();
            // SAFETY: base + j < rows * width <= out.len() (launch contract); the block's
            // threads write different values of the row, and no other block writes this row.
            unsafe { *out.get_unchecked_mut(base + j) = Bf16::from_f32(normalized * wt) };
            j += BLOCK_THREADS as usize;
        }
    }
}

/// The RMSNorm kernel, loaded on a device.
pub struct RmsnormKernels {
    module: kernels::LoadedModule,
}

impl RmsnormKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// Normalizes `rows` rows of `width` values of `x` into `out`, scaled by `weight` (`width`
    /// values). Asynchronous: ordered on `stream`. Refused ([`GpuError::KernelLaunch`]) when
    /// `width` is zero, `eps` is negative or not finite, or a buffer is shorter than it needs
    /// (`x` and `out`: `rows * width`; `weight`: `width`).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        weight: &DeviceBuffer<Bf16>,
        out: &mut DeviceBuffer<Bf16>,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "rmsnorm_rows",
            detail,
        };
        if width == 0 {
            return Err(launch_error("the row width is zero".to_string()));
        }
        if !(eps.is_finite() && eps >= 0.0) {
            return Err(launch_error(format!(
                "eps {eps} is not a finite value >= 0"
            )));
        }
        let blocks = u32::try_from(rows)
            .map_err(|_| launch_error(format!("{rows} rows do not fit one grid")))?;
        if blocks == 0 {
            return Ok(());
        }
        let config = LaunchConfig1D::new(blocks, BLOCK_THREADS, 0);
        let prepared = self
            .module
            .prepare_rmsnorm_rows(config)
            .map_err(|e| launch_error(e.to_string()))?;
        self.module
            .rmsnorm_rows(
                stream,
                &prepared,
                x,
                weight,
                width as u64,
                rows as u64,
                eps,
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
