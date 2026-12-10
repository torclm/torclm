//! Loading the `gemm_mma_fp8` kernels and launching them: the configuration by shape
//! (`gemm_mma::config`), the host checks, the launch sizes.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use super::{DEEP_SHARED_BYTES, INFO, LARGE_SHARED_BYTES, kernels};
use crate::Bf16;
use crate::fp8;
use crate::gemm_mma::tiling::{Config, LARGE_THREADS, SMALL_THREADS, config, grid};
use crate::gemv::{ALIGNMENT, misaligned};

/// A launch error of `kernel` from anything printable.
fn text<E: ToString>(kernel: &'static str) -> impl Fn(E) -> GpuError {
    move |e| GpuError::KernelLaunch {
        kernel,
        detail: e.to_string(),
    }
}

/// The FP8 tensor-core GEMM kernels, loaded on a device.
pub struct GemmMmaFp8Kernels {
    module: kernels::LoadedModule,
}

impl GemmMmaFp8Kernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// `y = x . w^T`: `x` is `m x k` BF16, `w` the `[n][k]` FP8 matrix with its grid `scales`,
    /// `y` is `m x n` BF16, row-major. Each output has the bits `gemm_mma` gives on the matrix
    /// `fp8_dequantize` makes of `w`, from the configuration `gemm_mma::config` picks for the
    /// shape (a row gets the same bits from all three). Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, as `fp8::check_matrix`
    /// refuses the matrix and its grid (`n` or `k` zero or not a multiple of 128, `n · k`
    /// overflowing, a grid of another shape, a short `w`), when `m` is above
    /// [`MAX_ROWS`](crate::gemm_mma::MAX_ROWS), `x` holds fewer than `m · k` values or `y`
    /// fewer than `m · n`, `x` or `w` does not start on a 16-byte boundary (the kernels copy
    /// 16-byte chunks of both), or the grid does not fit 32 bits. With `m` zero there is nothing
    /// to compute and nothing is launched.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_t(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        w: &DeviceBuffer<u8>,
        scales: &DeviceBuffer<f32>,
        m: usize,
        n: usize,
        k: usize,
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        let config = config(m, n, k);
        let kernel = match config {
            Config::Small => "gemm_mma_fp8_small",
            Config::Large => "gemm_mma_fp8_large",
            Config::Deep => "gemm_mma_fp8_deep",
        };
        let Some(blocks) = checks(kernel, x, w, scales, (m, n, k), y)? else {
            return Ok(());
        };
        let (m, n, k) = (m as u64, n as u64, k as u64);
        let (s, module) = (stream, &self.module);
        match config {
            Config::Small => {
                let launch = LaunchConfig1D::new(blocks, SMALL_THREADS, 0);
                let prepared = module
                    .prepare_gemm_mma_fp8_small(launch)
                    .map_err(text(kernel))?;
                crate::launches::record();
                module.gemm_mma_fp8_small(s, &prepared, x, w, scales, m, n, k, y)
            }
            Config::Large => {
                let launch = LaunchConfig1D::new(blocks, LARGE_THREADS, LARGE_SHARED_BYTES as u32);
                let prepared = module
                    .prepare_gemm_mma_fp8_large(launch)
                    .map_err(text(kernel))?;
                crate::launches::record();
                module.gemm_mma_fp8_large(s, &prepared, x, w, scales, m, n, k, y)
            }
            Config::Deep => {
                let launch = LaunchConfig1D::new(blocks, LARGE_THREADS, DEEP_SHARED_BYTES as u32);
                let prepared = module
                    .prepare_gemm_mma_fp8_deep(launch)
                    .map_err(text(kernel))?;
                crate::launches::record();
                module.gemm_mma_fp8_deep(s, &prepared, x, w, scales, m, n, k, y)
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

/// The host checks of a launch, in order: the matrix and its grid (`fp8::check_matrix`), then
/// `m`, the lengths of `x` and `y` and the grid (`gemm_mma`'s `grid`), then the alignment of `x`
/// and `w`. Returns the number of blocks, `None` when `m` is zero.
fn checks(
    kernel: &'static str,
    x: &DeviceBuffer<Bf16>,
    w: &DeviceBuffer<u8>,
    scales: &DeviceBuffer<f32>,
    (m, n, k): (usize, usize, usize),
    y: &DeviceBuffer<Bf16>,
) -> Result<Option<u32>, GpuError> {
    let fail = |detail: String| GpuError::KernelLaunch { kernel, detail };
    fp8::check_matrix(kernel, w, scales, n, k)?;
    // `w` holds one byte a value, so its length in bytes is its length in values.
    let blocks = grid(m, n, k, (x.len(), w.len(), y.len())).map_err(fail)?;
    if blocks.is_none() {
        return Ok(None);
    }
    for (name, address) in [("x", x.cu_deviceptr()), ("w", w.cu_deviceptr())] {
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
        // gemm_mma_fp8_small: 4 stages of 16 rows of x (64 bytes) and of 32 FP8 rows (32 bytes).
        assert_eq!(SMALL_SHARED_BYTES, 4 * (16 * 64 + 32 * 32));
        assert_eq!(SMALL_SHARED_BYTES, 8192);
        // gemm_mma_fp8_large's launch contract says `dynamic_shared = 36864`: 3 stages of 128
        // rows of x and 128 FP8 rows.
        assert_eq!(LARGE_SHARED_BYTES, 3 * (128 * 64 + 128 * 32));
        assert_eq!(LARGE_SHARED_BYTES, 36_864);
        // gemm_mma_fp8_deep's says `dynamic_shared = 90112`: 4 stages of 256 + 128 FP8 rows, and
        // one BF16 tile of 128 rows.
        assert_eq!(DEEP_SHARED_BYTES, 4 * (256 * 64 + 128 * 32) + 128 * 64);
        assert_eq!(DEEP_SHARED_BYTES, 90_112);
    }
}
