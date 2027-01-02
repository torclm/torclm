//! Loading the `gemm_mma_nvfp4` kernels and launching them: the configuration by shape
//! (`gemm_mma::config`), the host checks, the launch sizes.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use super::{DEEP_SHARED_BYTES, INFO, LARGE_SHARED_BYTES, Nvfp4Weight, kernels};
use crate::Bf16;
use crate::gemm_mma::tiling::{Config, LARGE_THREADS, SMALL_THREADS, config, grid};
use crate::gemv::{ALIGNMENT, misaligned};
use crate::gemv_nvfp4::check_matrix;

/// A launch error of `kernel` from anything printable.
fn text<E: ToString>(kernel: &'static str) -> impl Fn(E) -> GpuError {
    move |e| GpuError::KernelLaunch {
        kernel,
        detail: e.to_string(),
    }
}

/// The NVFP4 tensor-core GEMM kernels, loaded on a device.
pub struct GemmMmaNvfp4Kernels {
    module: kernels::LoadedModule,
}

impl GemmMmaNvfp4Kernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// `y = x . w^T`: `x` is `m x k` BF16, `w` the `[n][k]` NVFP4 matrix, `y` is `m x n` BF16,
    /// row-major. Each output has the bits `gemm_mma` gives on the matrix ModelOpt's rule
    /// dequantizes `w` into, from the configuration `gemm_mma::config` picks for the shape (a row
    /// gets the same bits from all three). Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, as `gemv_nvfp4::check_matrix`
    /// refuses the matrix (`n` zero, `k` zero or not a multiple of 16, `n · k` overflowing, a
    /// short `packed`, block scales of another count, a global scale that is not positive,
    /// finite and below `2^100`), when `k` is not a multiple of 32, `m` is above
    /// [`MAX_ROWS`](crate::gemm_mma::MAX_ROWS), `x` holds fewer than `m · k` values or `y`
    /// fewer than `m · n`, `x` or `packed` does not start on a 16-byte boundary (the kernels copy
    /// 16-byte chunks of both), or the grid does not fit 32 bits. With `m` zero there is nothing
    /// to compute and nothing is launched.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_t(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        w: Nvfp4Weight<'_>,
        m: usize,
        n: usize,
        k: usize,
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        let config = config(m, n, k);
        let kernel = match config {
            Config::Small => "gemm_mma_nvfp4_small",
            Config::Large => "gemm_mma_nvfp4_large",
            Config::Deep => "gemm_mma_nvfp4_deep",
        };
        let Some(blocks) = checks(kernel, x, w, (m, n, k), y)? else {
            return Ok(());
        };
        let (m, n, k) = (m as u64, n as u64, k as u64);
        let (s, module) = (stream, &self.module);
        let (packed, scales, global) = (w.packed, w.scales, w.global);
        match config {
            Config::Small => {
                let launch = LaunchConfig1D::new(blocks, SMALL_THREADS, 0);
                let prepared = module
                    .prepare_gemm_mma_nvfp4_small(launch)
                    .map_err(text(kernel))?;
                crate::launches::record();
                module.gemm_mma_nvfp4_small(s, &prepared, x, packed, scales, global, m, n, k, y)
            }
            Config::Large => {
                let launch = LaunchConfig1D::new(blocks, LARGE_THREADS, LARGE_SHARED_BYTES as u32);
                let prepared = module
                    .prepare_gemm_mma_nvfp4_large(launch)
                    .map_err(text(kernel))?;
                crate::launches::record();
                module.gemm_mma_nvfp4_large(s, &prepared, x, packed, scales, global, m, n, k, y)
            }
            Config::Deep => {
                let launch = LaunchConfig1D::new(blocks, LARGE_THREADS, DEEP_SHARED_BYTES as u32);
                let prepared = module
                    .prepare_gemm_mma_nvfp4_deep(launch)
                    .map_err(text(kernel))?;
                crate::launches::record();
                module.gemm_mma_nvfp4_deep(s, &prepared, x, packed, scales, global, m, n, k, y)
            }
        }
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

/// The host checks of a launch, in order: the matrix (`gemv_nvfp4::check_matrix`), then `k`,
/// `m`, the lengths of `x` and `y` and the grid (`gemm_mma`'s `grid`), then the alignment of `x`
/// and `packed`. Returns the number of blocks, `None` when `m` is zero.
fn checks(
    kernel: &'static str,
    x: &DeviceBuffer<Bf16>,
    w: Nvfp4Weight<'_>,
    (m, n, k): (usize, usize, usize),
    y: &DeviceBuffer<Bf16>,
) -> Result<Option<u32>, GpuError> {
    let fail = |detail: String| GpuError::KernelLaunch { kernel, detail };
    // `n · k` values, which `packed` holds (two a byte) once the matrix is accepted.
    let values = check_matrix(kernel, w, n, k)?;
    let blocks = grid(m, n, k, (x.len(), values, y.len())).map_err(fail)?;
    if blocks.is_none() {
        return Ok(None);
    }
    for (name, address) in [("x", x.cu_deviceptr()), ("packed", w.packed.cu_deviceptr())] {
        if misaligned(address) {
            return Err(fail(format!(
                "{name} starts at an address that is not a multiple of {ALIGNMENT}"
            )));
        }
    }
    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::super::{DEEP_SHARED_BYTES, LARGE_SHARED_BYTES, SMALL_SHARED_BYTES};

    #[test]
    fn the_shared_memory_is_pinned() {
        // gemm_mma_nvfp4_small: 4 stages of 16 rows of x (64 bytes) and of 32 packed rows (16
        // bytes), and one BF16 tile of 32 rows (64 bytes).
        assert_eq!(SMALL_SHARED_BYTES, 4 * (16 * 64 + 32 * 16) + 32 * 64);
        assert_eq!(SMALL_SHARED_BYTES, 8192);
        // gemm_mma_nvfp4_large's launch contract says `dynamic_shared = 49152` (two blocks a
        // multiprocessor still fit).
        assert_eq!(
            LARGE_SHARED_BYTES,
            3 * 128 * 64 + 4 * 128 * 16 + 2 * 128 * 64
        );
        assert_eq!(LARGE_SHARED_BYTES, 49_152);
        // gemm_mma_nvfp4_deep's says `dynamic_shared = 92160`.
        assert_eq!(
            DEEP_SHARED_BYTES,
            4 * 256 * 64 + 5 * 128 * 16 + 2 * 128 * 64
        );
        assert_eq!(DEEP_SHARED_BYTES, 92_160);
    }
}
