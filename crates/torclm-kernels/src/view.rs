//! A kernel that only copies words, to prove a buffer viewed from an arena region is accepted by
//! a launcher and read correctly: the check `arena_view_round_trip` writes bytes into an arena
//! region, views the region as words, copies it with this kernel and compares.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract, thread};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::registry::ModuleInfo;

/// Threads in a block: the kernel's `block = (256, 1, 1)`, kept equal by hand (the attribute
/// takes literals).
pub const BLOCK_THREADS: u32 = 256;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "view",
    kernels: &["view_copy_words"],
};

#[cuda_module]
mod kernels {
    use super::*;

    /// Thread `t` copies word `t` of `src` to `out[t]`, for `t < n`.
    #[kernel]
    #[launch_contract(domain = 1, block = (256, 1, 1), requires = (src.len() >= n, out.len() >= n))]
    pub fn view_copy_words(src: &[u32], n: u64, mut out: DisjointSlice<u32>) {
        let idx = thread::index_1d();
        let tid = idx.get();
        if tid >= n as usize {
            return;
        }
        // SAFETY: tid < n <= src.len() by the launch contract.
        let word = unsafe { *src.get_unchecked(tid) };
        // Each thread writes only the slot of its own index; `None` past the end of `out`.
        if let Some(slot) = out.get_mut(idx) {
            *slot = word;
        }
    }
}

/// The view kernels, loaded on a device.
pub struct ViewKernels {
    module: kernels::LoadedModule,
}

impl ViewKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// Copies all of `src` into the first `src.len()` words of `out`; `out.len()` must be a
    /// non-zero multiple of [`BLOCK_THREADS`] and at least `src.len()`. Asynchronous: ordered on
    /// `stream`.
    pub fn copy_words(
        &self,
        stream: &CudaStream,
        src: &DeviceBuffer<u32>,
        out: &mut DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "view_copy_words",
            detail,
        };
        let threads = u32::try_from(out.len())
            .ok()
            .filter(|t| *t > 0 && t % BLOCK_THREADS == 0 && *t as usize >= src.len())
            .ok_or_else(|| {
                launch_error(format!(
                    "{} output words; it needs a non-zero multiple of {BLOCK_THREADS} that holds the {} input words",
                    out.len(),
                    src.len()
                ))
            })?;
        let config = LaunchConfig1D::new(threads / BLOCK_THREADS, BLOCK_THREADS, 0);
        let prepared = self
            .module
            .prepare_view_copy_words(config)
            .map_err(|e| launch_error(e.to_string()))?;
        crate::launches::record();
        self.module
            .view_copy_words(stream, &prepared, src, src.len() as u64, out)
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
