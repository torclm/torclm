//! Loading the `gemm_mma` kernels and launching them: the configuration by shape
//! ([`config`]), the host checks, the launch sizes.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use super::tiling::*;
use super::{INFO, kernels};
use crate::Bf16;
use crate::gemv::{ALIGNMENT, misaligned};

/// A launch error of `kernel` from anything printable.
fn text<E: ToString>(kernel: &'static str) -> impl Fn(E) -> GpuError {
    move |e| GpuError::KernelLaunch {
        kernel,
        detail: e.to_string(),
    }
}

/// The tensor-core GEMM kernels, loaded on a device.
pub struct GemmMmaKernels {
    module: kernels::LoadedModule,
}

impl GemmMmaKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// `y = x . w^T`: `x` is `m x k`, `w` is `n x k` (one row per output), `y` is `m x n`, all
    /// row-major BF16, each output accumulated in FP32 by the tensor cores, `k` ascending, and
    /// rounded once. `m <= 16` runs `gemm_mma_small`; more rows `gemm_mma_large`, or
    /// `gemm_mma_deep` for a deep product of at least 1,024 rows ([`config`]); a row gets the
    /// same bits from all three. Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, when `k` is zero or not a
    /// multiple of 32, `m` is above [`MAX_ROWS`], a buffer is shorter than it needs (`x`:
    /// `m * k`, `w`: `n * k`, `y`: `m * n`), `x` or `w` does not start on a 16-byte boundary
    /// (the kernels copy 16-byte chunks), or the grid does not fit 32 bits. With `m` or `n` zero
    /// there is nothing to compute and nothing is launched.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_t(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        w: &DeviceBuffer<Bf16>,
        m: usize,
        n: usize,
        k: usize,
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        let config = config(m, n, k);
        let kernel = match config {
            Config::Small => "gemm_mma_small",
            Config::Large => "gemm_mma_large",
            Config::Deep => "gemm_mma_deep",
        };
        let fail = |detail: String| GpuError::KernelLaunch { kernel, detail };
        let Some(blocks) = grid(m, n, k, (x.len(), w.len(), y.len())).map_err(fail)? else {
            return Ok(());
        };
        for (name, address) in [("x", x.cu_deviceptr()), ("w", w.cu_deviceptr())] {
            if misaligned(address) {
                return Err(fail(format!(
                    "{name} starts at an address that is not a multiple of {ALIGNMENT}"
                )));
            }
        }
        let (m, n, k) = (m as u64, n as u64, k as u64);
        let s = stream;
        match config {
            Config::Small => {
                let launch = LaunchConfig1D::new(blocks, SMALL_THREADS, 0);
                let prepared = self
                    .module
                    .prepare_gemm_mma_small(launch)
                    .map_err(text(kernel))?;
                crate::launches::record();
                self.module.gemm_mma_small(s, &prepared, x, w, m, n, k, y)
            }
            Config::Large => {
                let shared = LARGE_SHARED_BYTES as u32;
                let launch = LaunchConfig1D::new(blocks, LARGE_THREADS, shared);
                let prepared = self
                    .module
                    .prepare_gemm_mma_large(launch)
                    .map_err(text(kernel))?;
                crate::launches::record();
                self.module.gemm_mma_large(s, &prepared, x, w, m, n, k, y)
            }
            Config::Deep => {
                let shared = DEEP_SHARED_BYTES as u32;
                let launch = LaunchConfig1D::new(blocks, LARGE_THREADS, shared);
                let prepared = self
                    .module
                    .prepare_gemm_mma_deep(launch)
                    .map_err(text(kernel))?;
                crate::launches::record();
                self.module.gemm_mma_deep(s, &prepared, x, w, m, n, k, y)
            }
        }
        .map_err(text(kernel))
    }

    /// `y = swiglu(x . w^T)` (`gemm_mma_large_swiglu`): `x` is `m x k`, `w` the stacked gate/up
    /// weight (`2 inter x k`: the `inter` gate rows, then the `inter` up rows), `y` the activation
    /// (`m x inter`), each value `round(round(silu(g)) * u)` of `g` and `u` as
    /// [`matmul_t`](Self::matmul_t) rounds them: the bits of `matmul_t` then `swiglu_apply`, with
    /// no `gate_up` product written. For prompts (more than 16 rows; any `m` computes the same
    /// bits). Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, when `k` is zero or not a
    /// multiple of 32, `inter` zero or not a multiple of 64, `m` above [`MAX_ROWS`], a buffer is
    /// shorter than it needs (`x`: `m * k`, `w`: `2 inter * k`, `y`: `m * inter`), `x` or `w` does
    /// not start on a 16-byte boundary, or the grid does not fit 32 bits. With `m` zero nothing is
    /// launched.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_swiglu(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        w: &DeviceBuffer<Bf16>,
        m: usize,
        inter: usize,
        k: usize,
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        let kernel = "gemm_mma_large_swiglu";
        let fail = |detail: String| GpuError::KernelLaunch { kernel, detail };
        let Some(blocks) = swiglu_grid(m, inter, k, (x.len(), w.len(), y.len())).map_err(fail)?
        else {
            return Ok(());
        };
        for (name, address) in [("x", x.cu_deviceptr()), ("w", w.cu_deviceptr())] {
            if misaligned(address) {
                return Err(fail(format!(
                    "{name} starts at an address that is not a multiple of {ALIGNMENT}"
                )));
            }
        }
        let launch = LaunchConfig1D::new(blocks, LARGE_THREADS, LARGE_SHARED_BYTES as u32);
        let prepared = self
            .module
            .prepare_gemm_mma_large_swiglu(launch)
            .map_err(text(kernel))?;
        crate::launches::record();
        self.module
            .gemm_mma_large_swiglu(stream, &prepared, x, w, m as u64, inter as u64, k as u64, y)
            .map_err(text(kernel))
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
