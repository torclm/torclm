//! Loading the `gemm_w4a4` kernels and launching them: the host checks, the launch sizes.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use super::{GROUP, INFO, QUANTIZE_THREADS, THREADS, TILE, kernels};
use crate::Bf16;
use crate::gemv::{ALIGNMENT, misaligned};

/// The W4A4 kernels, loaded on a device.
pub struct GemmW4a4Kernels {
    module: kernels::LoadedModule,
}

/// A launch error of `kernel` from anything printable.
fn text<E: ToString>(kernel: &'static str) -> impl Fn(E) -> GpuError {
    move |e| GpuError::KernelLaunch {
        kernel,
        detail: e.to_string(),
    }
}

/// A launch error of `kernel` from its detail.
fn fail(kernel: &'static str) -> impl Fn(String) -> GpuError {
    move |detail| GpuError::KernelLaunch { kernel, detail }
}

/// The refusals of `input_scale` (and of `alpha`): a finite value above zero.
fn positive(what: &str, v: f32) -> Result<(), String> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(format!("{what} {v} is not a finite value above zero"))
    }
}

/// `k`: a non-zero multiple of [`TILE`].
fn check_k(k: usize) -> Result<(), String> {
    if k == 0 || !k.is_multiple_of(TILE) {
        return Err(format!(
            "rows of {k} values; W4A4 inputs are non-zero multiples of {TILE}"
        ));
    }
    Ok(())
}

/// The host checks of [`GemmW4a4Kernels::quantize`], in order: `k`, `input_scale`, the sizes,
/// the lengths (`x`, `packed`, `scales`), the addresses (`x`, `packed`), the grid. Returns the
/// number of blocks of threads, `None` when `m` is zero.
pub fn quantize_grid(
    (m, k, input_scale): (usize, usize, f32),
    (x, packed, scales): (usize, usize, usize),
    (x_at, packed_at): (u64, u64),
) -> Result<Option<u32>, String> {
    check_k(k)?;
    positive("input_scale", input_scale)?;
    let values = m
        .checked_mul(k)
        .ok_or_else(|| format!("{m} rows of {k} overflow"))?;
    for (what, have, need) in [
        ("x", x, values),
        ("packed", packed, values / 2),
        ("scales", scales, values / GROUP),
    ] {
        if have < need {
            return Err(format!("{what} holds {have} values, {need} are needed"));
        }
    }
    if m == 0 {
        return Ok(None);
    }
    for (what, at) in [("x", x_at), ("packed", packed_at)] {
        if misaligned(at) {
            return Err(format!(
                "{what} starts at an address that is not a multiple of {ALIGNMENT}"
            ));
        }
    }
    u32::try_from((values / GROUP).div_ceil(QUANTIZE_THREADS as usize))
        .map(Some)
        .map_err(|_| format!("{m} rows of {k} do not fit one grid"))
}

/// The host checks of [`GemmW4a4Kernels::matmul_t`], in order: `n` and `k`, `alpha`, the sizes,
/// the lengths (`a`, `a_scales`, `b`, `b_scales`, `y`), the addresses (`a`, `b` on 16 bytes, the
/// scales on 4), the grid. Returns the number of blocks, `None` when `m` is zero.
pub fn matmul_grid(
    (m, n, k, alpha): (usize, usize, usize, f32),
    [a, a_scales, b, b_scales, y]: [usize; 5],
    [a_at, a_scales_at, b_at, b_scales_at]: [u64; 4],
) -> Result<Option<u32>, String> {
    if n == 0 || !n.is_multiple_of(TILE) {
        return Err(format!(
            "{n} output columns; W4A4 products have a non-zero multiple of {TILE}"
        ));
    }
    check_k(k)?;
    positive("alpha", alpha)?;
    let over = || format!("[{m}][{n}][{k}] overflows");
    let (mk, nk, mn) = (
        m.checked_mul(k).ok_or_else(over)?,
        n.checked_mul(k).ok_or_else(over)?,
        m.checked_mul(n).ok_or_else(over)?,
    );
    for (what, have, need) in [
        ("a", a, mk / 2),
        ("a_scales", a_scales, mk / GROUP),
        ("b", b, nk / 2),
        ("b_scales", b_scales, nk / GROUP),
        ("y", y, mn),
    ] {
        if have < need {
            return Err(format!("{what} holds {have} values, {need} are needed"));
        }
    }
    // The kernel addresses its operands by 32-bit byte offsets.
    if mk / 2 > u32::MAX as usize || nk / 2 > u32::MAX as usize {
        return Err(format!("[{m}][{n}][{k}]: an operand of 4 GiB or more"));
    }
    if m == 0 {
        return Ok(None);
    }
    for (what, at, align) in [
        ("a", a_at, ALIGNMENT),
        ("b", b_at, ALIGNMENT),
        ("a_scales", a_scales_at, 4),
        ("b_scales", b_scales_at, 4),
    ] {
        if !at.is_multiple_of(align) {
            return Err(format!(
                "{what} starts at an address that is not a multiple of {align}"
            ));
        }
    }
    u32::try_from(m.div_ceil(TILE) * (n / TILE))
        .map(Some)
        .map_err(|_| format!("[{m}][{n}] does not fit one grid"))
}

impl GemmW4a4Kernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// The BF16 input `x` (`m x k`, row-major) quantized to NVFP4 with the projection's
    /// `input_scale` (the module documentation): `packed` `[m][k / 2]`, `scales` `[m][k / 16]`.
    /// Asynchronous: ordered on `stream`; with `m` zero nothing is launched. Refused
    /// ([`GpuError::KernelLaunch`]), with nothing launched, by [`quantize_grid`].
    #[allow(clippy::too_many_arguments)]
    pub fn quantize(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        m: usize,
        k: usize,
        input_scale: f32,
        packed: &mut DeviceBuffer<u8>,
        scales: &mut DeviceBuffer<u8>,
    ) -> Result<(), GpuError> {
        const KERNEL: &str = "gemm_w4a4_quantize";
        let Some(grid) = quantize_grid(
            (m, k, input_scale),
            (x.len(), packed.len(), scales.len()),
            (x.cu_deviceptr(), packed.cu_deviceptr()),
        )
        .map_err(fail(KERNEL))?
        else {
            return Ok(());
        };
        let prepared = self
            .module
            .prepare_gemm_w4a4_quantize(LaunchConfig1D::new(grid, QUANTIZE_THREADS, 0))
            .map_err(text(KERNEL))?;
        crate::launches::record();
        let blocks = (m * k / GROUP) as u64;
        self.module
            .gemm_w4a4_quantize(stream, &prepared, x, input_scale, blocks, packed, scales)
            .map_err(text(KERNEL))
    }

    /// `y = bf16(fp32(acc · alpha))` for the activations' codes `a` (`[m][k / 2]`) and scales
    /// `a_scales` (`[m][k / 16]`) and the NVFP4 weight `b` (`[n][k / 2]`), `b_scales`
    /// (`[n][k / 16]`); `alpha = fp32(input_scale · weight_scale_2)`. Asynchronous: ordered on
    /// `stream`; with `m` zero nothing is launched. Refused ([`GpuError::KernelLaunch`]), with
    /// nothing launched, by [`matmul_grid`].
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_t(
        &self,
        stream: &CudaStream,
        (a, a_scales): (&DeviceBuffer<u8>, &DeviceBuffer<u8>),
        (b, b_scales): (&DeviceBuffer<u8>, &DeviceBuffer<u8>),
        alpha: f32,
        m: usize,
        n: usize,
        k: usize,
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        const KERNEL: &str = "gemm_w4a4_mma";
        let Some(grid) = matmul_grid(
            (m, n, k, alpha),
            [a.len(), a_scales.len(), b.len(), b_scales.len(), y.len()],
            [
                a.cu_deviceptr(),
                a_scales.cu_deviceptr(),
                b.cu_deviceptr(),
                b_scales.cu_deviceptr(),
            ],
        )
        .map_err(fail(KERNEL))?
        else {
            return Ok(());
        };
        let prepared = self
            .module
            .prepare_gemm_w4a4_mma(LaunchConfig1D::new(grid, THREADS, 0))
            .map_err(text(KERNEL))?;
        crate::launches::record();
        let (m, n, k) = (m as u64, n as u64, k as u64);
        self.module
            .gemm_w4a4_mma(
                stream, &prepared, a, a_scales, b, b_scales, alpha, m, n, k, y,
            )
            .map_err(text(KERNEL))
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
