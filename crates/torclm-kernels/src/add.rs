//! Residual add: `out = round(a + b)`, one thread per element.
//!
//! The sum is made in FP32 and rounded to BF16 once, as the model rounds every residual add.
//! The kernel is its own readable reference; a vectorised version would only move more values
//! per thread.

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
    name: "add",
    kernels: &["add_apply"],
};

#[cuda_module]
mod kernels {
    use super::*;

    /// Thread `t` writes `out[t] = round(a[t] + b[t])` for `t < n`.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (a.len() >= n, b.len() >= n, out.len() >= n)
    )]
    pub fn add_apply(a: &[Bf16], b: &[Bf16], n: u64, mut out: DisjointSlice<Bf16>) {
        let idx = thread::index_1d();
        let t = idx.get();
        if t >= n as usize {
            return;
        }
        // SAFETY: t < n <= a.len() and t < n <= b.len() (launch contract).
        let (x, y) = unsafe { (a.get_unchecked(t).to_f32(), b.get_unchecked(t).to_f32()) };
        // Each thread writes only the slot of its own index.
        if let Some(slot) = out.get_mut(idx) {
            *slot = Bf16::from_f32(x + y);
        }
    }
}

/// The residual-add kernel, loaded on a device.
pub struct AddKernels {
    module: kernels::LoadedModule,
}

impl AddKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// `out[i] = round(a[i] + b[i])` for the first `n` values. Asynchronous: ordered on `stream`.
    /// Refused ([`GpuError::KernelLaunch`]) when any buffer holds fewer than `n` values.
    pub fn add(
        &self,
        stream: &CudaStream,
        a: &DeviceBuffer<Bf16>,
        b: &DeviceBuffer<Bf16>,
        out: &mut DeviceBuffer<Bf16>,
        n: usize,
    ) -> Result<(), GpuError> {
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "add_apply",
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
            .prepare_add_apply(config)
            .map_err(|e| launch_error(e.to_string()))?;
        crate::launches::record();
        self.module
            .add_apply(stream, &prepared, a, b, n as u64, out)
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
