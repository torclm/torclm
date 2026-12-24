//! Loading the `add_rmsnorm` kernels and launching them: the host checks and the launch sizes.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use super::{BLOCK_THREADS, INFO, kernels};
use crate::Bf16;
use crate::fp8::BLOCK;
use crate::gemm_w4a4::GROUP as A4_GROUP;
use crate::gemv::{ALIGNMENT, misaligned};

/// The fused residual add and RMSNorm, loaded on a device.
pub struct AddRmsnormKernels {
    module: kernels::LoadedModule,
    pdl: bool,
}

impl AddRmsnormKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module, pdl: false })
    }

    /// Launches the PDL entries (`add_rmsnorm_rows_pdl`, `add_rmsnorm_rows_a8_pdl`) from now on when `on`, the plain ones when off (the
    /// default).
    pub fn set_pdl(&mut self, on: bool) {
        self.pdl = on;
    }

    /// For `rows` rows of `width` values: `sum = round(a + b)` (the residual add) and `out` the
    /// RMSNorm of `sum` scaled by `weight` (`width` values), with the bits `add` and then
    /// `rmsnorm` give. Asynchronous: ordered on `stream`. Refused ([`GpuError::KernelLaunch`])
    /// when `width` is zero, `eps` is negative or not finite, a size overflows, the grid would be
    /// too large, or a buffer is shorter than it needs (`a`, `b`, `sum`, `out`: `rows * width`;
    /// `weight`: `width`).
    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm(
        &self,
        stream: &CudaStream,
        (a, b): (&DeviceBuffer<Bf16>, &DeviceBuffer<Bf16>),
        weight: &DeviceBuffer<Bf16>,
        sum: &mut DeviceBuffer<Bf16>,
        out: &mut DeviceBuffer<Bf16>,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "add_rmsnorm_rows",
            detail,
        };
        if width == 0 {
            return Err(launch_error("rows of 0 values".into()));
        }
        if !(eps.is_finite() && eps >= 0.0) {
            return Err(launch_error(format!(
                "eps {eps} is not a finite value >= 0"
            )));
        }
        let values = rows
            .checked_mul(width)
            .ok_or_else(|| launch_error(format!("{rows} rows of {width} overflow")))?;
        for (what, have, need) in [
            ("a", a.len(), values),
            ("b", b.len(), values),
            ("sum", sum.len(), values),
            ("out", out.len(), values),
            ("weight", weight.len(), width),
        ] {
            if have < need {
                return Err(launch_error(format!(
                    "{what} holds {have} values, {need} are needed"
                )));
            }
        }
        let blocks = u32::try_from(rows)
            .map_err(|_| launch_error(format!("{rows} rows do not fit one grid")))?;
        if blocks == 0 {
            return Ok(());
        }
        let config = LaunchConfig1D::new(blocks, BLOCK_THREADS, 0);
        crate::pdl::launch_entry!(
            self.module,
            self.pdl,
            config,
            launch_error,
            [prepare_add_rmsnorm_rows, add_rmsnorm_rows],
            [prepare_add_rmsnorm_rows_pdl, add_rmsnorm_rows_pdl],
            stream,
            (a, b, weight, width as u64, rows as u64, eps, sum, out,)
        )
    }

    /// [`add_rmsnorm`](Self::add_rmsnorm), and `out` quantized for the W8A8 product that reads
    /// it (`add_rmsnorm_rows_a8`): each row's every block of 128 values of `out` to e4m3 `codes`
    /// (`rows x width`) with one FP32 scale in `scales` (`[rows][width / 128]`), bit for bit
    /// `gemm_w8a8_quantize` on `out`. `sum` and `out` get the bits the plain kernel writes.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, as the plain kernel, and when
    /// `width` is not a multiple of 128, `codes` holds fewer than `rows · width` values, `scales`
    /// not exactly `rows · width / 128` (the W8A8 product's contract), or `out` does not start on
    /// a 16-byte boundary.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm_a8(
        &self,
        stream: &CudaStream,
        (a, b): (&DeviceBuffer<Bf16>, &DeviceBuffer<Bf16>),
        weight: &DeviceBuffer<Bf16>,
        (sum, out): (&mut DeviceBuffer<Bf16>, &mut DeviceBuffer<Bf16>),
        (codes, scales): (&mut DeviceBuffer<u8>, &mut DeviceBuffer<f32>),
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "add_rmsnorm_rows_a8",
            detail,
        };
        let blocks = a8_grid(
            (rows, width, eps),
            [a.len(), b.len(), sum.len(), out.len(), weight.len()],
            (codes.len(), scales.len()),
            out.cu_deviceptr(),
        )
        .map_err(launch_error)?;
        let Some(blocks) = blocks else {
            return Ok(());
        };
        let config = LaunchConfig1D::new(blocks, BLOCK_THREADS, 0);
        crate::pdl::launch_entry!(
            self.module,
            self.pdl,
            config,
            launch_error,
            [prepare_add_rmsnorm_rows_a8, add_rmsnorm_rows_a8],
            [prepare_add_rmsnorm_rows_a8_pdl, add_rmsnorm_rows_a8_pdl],
            stream,
            (
                a,
                b,
                weight,
                width as u64,
                rows as u64,
                eps,
                sum,
                out,
                codes,
                scales,
            )
        )
    }

    /// [`add_rmsnorm`](Self::add_rmsnorm), and `out` quantized to NVFP4 for the W4A4 product that
    /// reads it, with that projection's static `input_scale` (`add_rmsnorm_rows_a4`): packed codes
    /// in `codes` (`[rows][width / 2]`) and E4M3 block scales in `scales` (`[rows][width / 16]`),
    /// bit for bit `gemm_w4a4_quantize` on `out`. `sum` and `out` get the bits the plain kernel
    /// writes. A plain launch whatever the PDL switch (the GEMM route stays plain).
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, as the plain kernel, and when
    /// `width` is not a multiple of 128, `input_scale` is not a positive finite value, `codes`
    /// holds fewer than `rows · width / 2` bytes, `scales` fewer than `rows · width / 16`, or
    /// `out` or `codes` does not start on a 16-byte boundary.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm_a4(
        &self,
        stream: &CudaStream,
        (a, b): (&DeviceBuffer<Bf16>, &DeviceBuffer<Bf16>),
        weight: &DeviceBuffer<Bf16>,
        (sum, out): (&mut DeviceBuffer<Bf16>, &mut DeviceBuffer<Bf16>),
        (codes, scales): (&mut DeviceBuffer<u8>, &mut DeviceBuffer<u8>),
        input_scale: f32,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "add_rmsnorm_rows_a4",
            detail,
        };
        let blocks = a4_grid(
            (rows, width, eps, input_scale),
            [a.len(), b.len(), sum.len(), out.len(), weight.len()],
            (codes.len(), scales.len()),
            (out.cu_deviceptr(), codes.cu_deviceptr()),
        )
        .map_err(launch_error)?;
        let Some(blocks) = blocks else {
            return Ok(());
        };
        let prepared = self
            .module
            .prepare_add_rmsnorm_rows_a4(LaunchConfig1D::new(blocks, BLOCK_THREADS, 0))
            .map_err(|e| launch_error(e.to_string()))?;
        crate::launches::record();
        self.module
            .add_rmsnorm_rows_a4(
                stream,
                &prepared,
                a,
                b,
                weight,
                width as u64,
                rows as u64,
                eps,
                input_scale,
                sum,
                out,
                codes,
                scales,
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

/// The host checks of `add_rmsnorm_rows_a8`, in order: `width`, `eps`, the sizes, the lengths
/// (`[a, b, sum, out, weight]`, then the codes and the scales), `out`'s address, the grid.
/// Returns the number of blocks (one a row), `None` when `rows` is zero.
fn a8_grid(
    (rows, width, eps): (usize, usize, f32),
    [a, b, sum, out, weight]: [usize; 5],
    (codes, scales): (usize, usize),
    out_address: u64,
) -> Result<Option<u32>, String> {
    if width == 0 || !width.is_multiple_of(BLOCK) {
        return Err(format!(
            "rows of {width} values; the width must be a non-zero multiple of {BLOCK}"
        ));
    }
    if !(eps.is_finite() && eps >= 0.0) {
        return Err(format!("eps {eps} is not a finite value >= 0"));
    }
    let values = rows
        .checked_mul(width)
        .ok_or_else(|| format!("{rows} rows of {width} overflow"))?;
    for (what, have, need) in [
        ("a", a, values),
        ("b", b, values),
        ("sum", sum, values),
        ("out", out, values),
        ("weight", weight, width),
        ("codes", codes, values),
    ] {
        if have < need {
            return Err(format!("{what} holds {have} values, {need} are needed"));
        }
    }
    if scales != values / BLOCK {
        return Err(format!(
            "scales holds {scales} values; [{rows}][{width}] has exactly {}",
            values / BLOCK
        ));
    }
    if rows == 0 {
        return Ok(None);
    }
    if misaligned(out_address) {
        return Err(format!(
            "out starts at an address that is not a multiple of {ALIGNMENT}"
        ));
    }
    u32::try_from(rows)
        .map(Some)
        .map_err(|_| format!("{rows} rows do not fit one grid"))
}

/// The host checks of `add_rmsnorm_rows_a4`, in order: `width`, `eps`, `input_scale`, the sizes,
/// the lengths (`[a, b, sum, out, weight]`, then the codes and the scales), the addresses of `out`
/// and `codes`, the grid. Returns the number of blocks (one a row), `None` when `rows` is zero.
fn a4_grid(
    (rows, width, eps, input_scale): (usize, usize, f32, f32),
    [a, b, sum, out, weight]: [usize; 5],
    (codes, scales): (usize, usize),
    (out_address, codes_address): (u64, u64),
) -> Result<Option<u32>, String> {
    if width == 0 || !width.is_multiple_of(BLOCK) {
        return Err(format!(
            "rows of {width} values; the width must be a non-zero multiple of {BLOCK}"
        ));
    }
    if !(eps.is_finite() && eps >= 0.0) {
        return Err(format!("eps {eps} is not a finite value >= 0"));
    }
    if !(input_scale.is_finite() && input_scale > 0.0) {
        return Err(format!(
            "input_scale {input_scale} is not a positive finite value"
        ));
    }
    let values = rows
        .checked_mul(width)
        .ok_or_else(|| format!("{rows} rows of {width} overflow"))?;
    for (what, have, need) in [
        ("a", a, values),
        ("b", b, values),
        ("sum", sum, values),
        ("out", out, values),
        ("weight", weight, width),
        ("codes", codes, values / 2),
        ("scales", scales, values / A4_GROUP),
    ] {
        if have < need {
            return Err(format!("{what} holds {have} values, {need} are needed"));
        }
    }
    if rows == 0 {
        return Ok(None);
    }
    for (what, at) in [("out", out_address), ("codes", codes_address)] {
        if misaligned(at) {
            return Err(format!(
                "{what} starts at an address that is not a multiple of {ALIGNMENT}"
            ));
        }
    }
    u32::try_from(rows)
        .map(Some)
        .map_err(|_| format!("{rows} rows do not fit one grid"))
}

#[cfg(test)]
mod tests;
