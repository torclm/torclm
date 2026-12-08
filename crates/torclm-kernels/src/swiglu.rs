//! SwiGLU: `out = round(round(silu(gate)) * up)`, one thread per element.
//!
//! The input is the fused gate/up projection's output: each of `rows` rows holds the
//! `inter` gate values, then the `inter` up values (`[row][gate | up]`, as one matrix product
//! over the stacked `gate_proj` and `up_proj` weights writes it); the output is `[row][inter]`.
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

    /// Thread `t` (`t < rows * inter`) is value `c = t % inter` of row `r = t / inter`: it
    /// writes `out[t] = round(round(silu(g)) * u)` with `g = gate_up[r][c]` and
    /// `u = gate_up[r][inter + c]` (rows of `2 inter` values).
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (gate_up.len() >= rows * inter * 2, out.len() >= rows * inter)
    )]
    pub fn swiglu_apply(gate_up: &[Bf16], rows: u64, inter: u64, mut out: DisjointSlice<Bf16>) {
        let idx = thread::index_1d();
        let t = idx.get();
        let (rows, inter) = (rows as usize, inter as usize);
        if inter == 0 || t >= rows * inter {
            return;
        }
        let gate_at = (t / inter) * 2 * inter + t % inter;
        // SAFETY: t < rows * inter, so row t / inter < rows and gate_at + inter <
        // rows * 2 * inter <= gate_up.len() (launch contract).
        let (g, u) = unsafe {
            (
                gate_up.get_unchecked(gate_at).to_f32(),
                gate_up.get_unchecked(gate_at + inter).to_f32(),
            )
        };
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

    /// `out[r][c] = round(round(silu(gate_up[r][c])) * gate_up[r][inter + c])` for `rows` rows
    /// of `inter` values, `gate_up` holding rows of `2 inter` (the gate, then the up
    /// projection). Asynchronous: ordered on `stream`. Refused ([`GpuError::KernelLaunch`]) when
    /// `gate_up` holds fewer than `rows * 2 inter` values, `out` fewer than `rows * inter`, or a
    /// size overflows.
    pub fn swiglu(
        &self,
        stream: &CudaStream,
        gate_up: &DeviceBuffer<Bf16>,
        out: &mut DeviceBuffer<Bf16>,
        rows: usize,
        inter: usize,
    ) -> Result<(), GpuError> {
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "swiglu_apply",
            detail,
        };
        let n = rows
            .checked_mul(inter)
            .filter(|n| n.checked_mul(2).is_some())
            .ok_or_else(|| launch_error(format!("{rows} rows of {inter} values overflow")))?;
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
        crate::launches::record();
        self.module
            .swiglu_apply(stream, &prepared, gate_up, rows as u64, inter as u64, out)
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
