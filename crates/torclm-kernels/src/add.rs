//! Residual add: `out = round(a + b)`, one thread per element.
//!
//! The sum is made in FP32 and rounded to BF16 once, as the model rounds every residual add.
//! The kernel is its own readable reference; a vectorised version would only move more values
//! per thread.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::thread::ThreadIndex;
use cuda_device::{
    DisjointSlice, cuda_module, kernel, launch_contract, programmatic_dependent_launch, thread,
};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::Bf16;
use crate::registry::ModuleInfo;

/// Threads in a block: the kernel's `block = (256, 1, 1)`, kept equal by hand.
pub const BLOCK_THREADS: u32 = 256;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "add",
    kernels: &["add_apply", "add_apply_pdl"],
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
        body(a, b, n, thread::index_1d(), &mut out);
    }

    /// `add_apply` launched with programmatic dependent launch: the same body.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (a.len() >= n, b.len() >= n, out.len() >= n)
    )]
    #[programmatic_dependent_launch]
    pub fn add_apply_pdl(a: &[Bf16], b: &[Bf16], n: u64, mut out: DisjointSlice<Bf16>) {
        body(a, b, n, thread::index_1d(), &mut out);
    }

    /// The body of both entries: waits first ([PDL contract](crate::pdl)), lets the kernel after
    /// it start once the sum is made.
    #[inline(always)]
    fn body(a: &[Bf16], b: &[Bf16], n: u64, idx: ThreadIndex<'_>, out: &mut DisjointSlice<Bf16>) {
        crate::pdl::wait();
        let t = idx.get();
        if t >= n as usize {
            return;
        }
        // SAFETY: t < n <= a.len() and t < n <= b.len() (launch contract).
        let (x, y) = unsafe { (a.get_unchecked(t).to_f32(), b.get_unchecked(t).to_f32()) };
        crate::pdl::trigger(crate::pdl::TRIGGER_ROWS);
        // Each thread writes only the slot of its own index.
        if let Some(slot) = out.get_mut(idx) {
            *slot = Bf16::from_f32(x + y);
        }
    }
}

/// The residual-add kernel, loaded on a device.
pub struct AddKernels {
    module: kernels::LoadedModule,
    pdl: bool,
}

impl AddKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module, pdl: false })
    }

    /// Launches the PDL entry (`add_apply_pdl`) from now on when `on`, the plain one when off
    /// (the default).
    pub fn set_pdl(&mut self, on: bool) {
        self.pdl = on;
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
        crate::pdl::launch_entry!(
            self.module,
            self.pdl,
            config,
            launch_error,
            [prepare_add_apply, add_apply],
            [prepare_add_apply_pdl, add_apply_pdl],
            stream,
            (a, b, n as u64, out)
        )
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
