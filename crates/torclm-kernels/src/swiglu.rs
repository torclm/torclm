//! SwiGLU: `out = round(round(silu(gate)) * up)`, one thread per element.
//!
//! `silu(g) = g / (1 + exp(-g))` is computed in FP32 and rounded to BF16 before the multiply by
//! `up`, then the product is rounded again: the two roundings the model makes. The kernel is its
//! own readable reference; a vectorised version would only move more values per thread.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract, thread};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::Bf16;
use crate::registry::ModuleInfo;

/// Threads in a block: the kernel's `block = (256, 1, 1)`, kept equal by hand.
pub const BLOCK_THREADS: u32 = 256;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "swiglu",
    kernels: &["swiglu_apply"],
};

#[cuda_module]
mod kernels {
    use super::*;

    /// Thread `t` writes `out[t] = round(round(silu(gate[t])) * up[t])` for `t < n`.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (gate.len() >= n, up.len() >= n, out.len() >= n)
    )]
    pub fn swiglu_apply(gate: &[Bf16], up: &[Bf16], n: u64, mut out: DisjointSlice<Bf16>) {
        let idx = thread::index_1d();
        let t = idx.get();
        if t >= n as usize {
            return;
        }
        // SAFETY: t < n <= gate.len() and t < n <= up.len() (launch contract).
        let (g, u) = unsafe { (gate.get_unchecked(t).to_f32(), up.get_unchecked(t).to_f32()) };
        let silu = Bf16::from_f32(g / (1.0 + (-g).exp())).to_f32();
        // Each thread writes only the slot of its own index.
        if let Some(slot) = out.get_mut(idx) {
            *slot = Bf16::from_f32(silu * u);
        }
    }
}

/// The SwiGLU kernel, loaded on a device.
pub struct SwigluKernels {
    module: kernels::LoadedModule,
}

impl SwigluKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// `out[i] = round(round(silu(gate[i])) * up[i])` for the first `n` values. Asynchronous:
    /// ordered on `stream`. Refused ([`GpuError::KernelLaunch`]) when any buffer holds fewer than
    /// `n` values.
    pub fn swiglu(
        &self,
        stream: &CudaStream,
        gate: &DeviceBuffer<Bf16>,
        up: &DeviceBuffer<Bf16>,
        out: &mut DeviceBuffer<Bf16>,
        n: usize,
    ) -> Result<(), GpuError> {
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "swiglu_apply",
            detail,
        };
        let blocks = u32::try_from(n.div_ceil(BLOCK_THREADS as usize))
            .map_err(|_| launch_error(format!("{n} values do not fit one grid")))?;
        if blocks == 0 {
            return Ok(());
        }
        let config = LaunchConfig1D::new(blocks, BLOCK_THREADS, 0);
        let prepared = self
            .module
            .prepare_swiglu_apply(config)
            .map_err(|e| launch_error(e.to_string()))?;
        self.module
            .swiglu_apply(stream, &prepared, gate, up, n as u64, out)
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
