//! The decode GEMV on FP8 weights (W8A16): `y = w . x` with `w` an `[n][k]` e4m3 matrix (one byte
//! a value, row-major, as the checkpoint stores it) and its FP32 scale grid (one scale per
//! 128 × 128 block, `[n / 128][k / 128]`), `x` and `y` BF16. Each weight is dequantized to BF16 by
//! the rule of [`fp8`](crate::fp8) (`fp8::dequant`), then multiplied and added exactly as the BF16
//! GEMV does, **in the BF16 GEMV's order**, so the FP8 kernels give the bits the BF16 kernels give
//! on the dequantized matrix (`gemv_fp8_equals_bf16_on_dequantized`).
//!
//! [`gemv_fp8_reference`](GemvFp8Kernels::reference) is `gemv_reference`'s walk: one warp per
//! output row, eight rows a block; lane `l` takes the 8-value groups `l`, `l + 32`, `l + 64`, ... of
//! the row (8 bytes of FP8, and beside them the 16-byte word of `x` with the same 8 positions),
//! dequantizes the group with its block's scale (group `c` of weight row `r` takes cell
//! `(r / 128, c / 16)`), and adds the eight products to its accumulator in value order (where
//! `gemv_reference`'s `add_word` adds the eight products of a BF16 word); then the same butterfly
//! (`gemv::sum_over_warp`) and one rounding to BF16.
//!
//! [`gemv_fp8_rows`](GemvFp8Kernels::rows) is `gemv_rows`' structure for 1 to 16 rows of `x`: the
//! same walk per weight row, each group dequantized once and applied to every row of `x` in that
//! row's own accumulator, `x` staged through shared memory 64 words of each row at a time. Per row
//! the order is the reference's, so every row has the bits `gemv_fp8_reference` gives it alone.
//!
//! The bound of an output is the BF16 GEMV's, on the dequantized weights:
//! `bounds::dot_output(want, gemv::accumulation_depth(k), sum_abs)`. The dequantized weights are
//! BF16 values, so each product is a BF16 × BF16 product, exact in FP32, and the additions are
//! the BF16 GEMV's, the same depth.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use torclm_gpu::{GpuError, KernelResources};

use crate::Bf16;
use crate::fp8;
use crate::gemv::{BLOCK_THREADS, MAX_ROWS, ROWS_PER_BLOCK, misaligned};
use crate::registry::ModuleInfo;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "gemv_fp8",
    kernels: &["gemv_fp8_reference", "gemv_fp8_rows"],
};

/// The FP8 GEMV kernels, loaded on a device.
pub struct GemvFp8Kernels {}

impl GemvFp8Kernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(_ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        Ok(Self {})
    }

    /// `y = w . x` for one row: `w` is the `[n][k]` FP8 matrix with its grid `scales`, `x` has `k`
    /// values and `y` `n`. Each output has the bits `gemv_reference` gives on the dequantized
    /// matrix. Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), nothing launched, as `fp8::check_matrix` refuses the
    /// matrix and its grid (`n` or `k` zero or not a multiple of 128, a grid of another shape, a
    /// short or misaligned `w`), and when `x` does not start on a 16-byte boundary, holds fewer
    /// than `k` values, or `y` fewer than `n`.
    #[allow(clippy::too_many_arguments)]
    pub fn reference(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        w: &DeviceBuffer<u8>,
        scales: &DeviceBuffer<f32>,
        n: usize,
        k: usize,
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        const KERNEL: &str = "gemv_fp8_reference";
        let config = launch_config(KERNEL, (x, 1), w, scales, (n, k), y)?;
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: KERNEL,
            detail,
        };
        let _ = (stream, config);
        Err(launch_error(
            "the kernel is not written yet (M4b F3: checks first)".to_string(),
        ))
    }

    /// `y = x . w^T` for `m` rows of activations, `1 <= m <=` [`MAX_ROWS`]: `w` is the `[n][k]` FP8
    /// matrix with its grid `scales`, `x` is `m x k` and `y` `m x n`, row-major. Every row's output
    /// has the bits [`reference`](Self::reference) gives that row alone. Asynchronous: ordered on
    /// `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]) as [`reference`](Self::reference) is, and when `m` is
    /// 0 or above [`MAX_ROWS`] or a buffer is shorter than it needs (`x`: `m · k`, `y`: `m · n`).
    #[allow(clippy::too_many_arguments)]
    pub fn rows(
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
        const KERNEL: &str = "gemv_fp8_rows";
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: KERNEL,
            detail,
        };
        if m == 0 || m > MAX_ROWS {
            return Err(launch_error(format!(
                "m is {m}; it must be between 1 and {MAX_ROWS}"
            )));
        }
        let config = launch_config(KERNEL, (x, m), w, scales, (n, k), y)?;
        let _ = (stream, config);
        Err(launch_error(
            "the kernel is not written yet (M4b F3: checks first)".to_string(),
        ))
    }

    /// The registers, local memory and shared memory of each kernel, as [`INFO`].
    pub fn resources(&self) -> Result<Vec<(&'static str, KernelResources)>, GpuError> {
        Ok(Vec::new())
    }
}

/// Checks the launch for `m` rows of `x` and returns its configuration: the matrix and its grid
/// by `fp8::check_matrix`, then `x` and `y`.
fn launch_config(
    kernel: &'static str,
    (x, m): (&DeviceBuffer<Bf16>, usize),
    w: &DeviceBuffer<u8>,
    scales: &DeviceBuffer<f32>,
    (n, k): (usize, usize),
    y: &DeviceBuffer<Bf16>,
) -> Result<LaunchConfig1D, GpuError> {
    let launch_error = |detail: String| GpuError::KernelLaunch { kernel, detail };
    fp8::check_matrix(kernel, w, scales, n, k)?;
    let values = |a: usize, b: usize| {
        a.checked_mul(b)
            .ok_or_else(|| launch_error(format!("{a} x {b} values overflow")))
    };
    for (name, have, need) in [("x", x.len(), values(m, k)?), ("y", y.len(), values(m, n)?)] {
        if have < need {
            return Err(launch_error(format!(
                "{name} holds {have} values; it needs {need}"
            )));
        }
    }
    if misaligned(x.cu_deviceptr()) {
        return Err(launch_error(
            "x starts at an address that is not a multiple of 16".to_string(),
        ));
    }
    let blocks = u32::try_from(n.div_ceil(ROWS_PER_BLOCK))
        .map_err(|_| launch_error(format!("{n} rows do not fit one grid")))?;
    Ok(LaunchConfig1D::new(blocks, BLOCK_THREADS, 0))
}

#[cfg(test)]
mod tests {
    use crate::fp8::{BLOCK, GROUP_VALUES, GROUPS_PER_BLOCK};
    use crate::gemv::STAGE_WORDS;

    #[test]
    fn a_group_is_a_bf16_word_of_positions() {
        // A group of 8 FP8 values sits beside one 16-byte word of 8 BF16 values of `x`, so group
        // `c` and word `c` cover the same positions, and 16 groups make a 128-wide block.
        assert_eq!(GROUP_VALUES, 8);
        assert_eq!(GROUPS_PER_BLOCK * GROUP_VALUES, BLOCK);
        assert_eq!(STAGE_WORDS, 64);
    }
}
