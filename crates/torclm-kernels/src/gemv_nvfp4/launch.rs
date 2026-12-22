//! The NVFP4 GEMV launchers' checks: what they refuse, before anything is launched.

use cuda_core::{DeviceBuffer, LaunchConfig1D};
use torclm_gpu::GpuError;

use super::{BLOCK_VALUES, MAX_GLOBAL, Nvfp4Weight, WEIGHT_ALIGNMENT};
use crate::Bf16;
use crate::gemv::{BLOCK_THREADS, ROWS_PER_BLOCK, misaligned};

/// Checks an `[n][k]` NVFP4 matrix for `kernel`, and returns `n · k`. Refused
/// ([`GpuError::KernelLaunch`]) when `n` is zero, `k` is zero or not a multiple of 16, `n · k`
/// overflows, `packed` holds fewer than `n · k / 2` bytes or does not start on a 4-byte boundary,
/// `scales` does not hold exactly `n · k / 16` bytes (a grid of another shape is a grid of another
/// matrix), or `global` is not a positive finite number below [`MAX_GLOBAL`].
pub fn check_matrix(
    kernel: &'static str,
    w: Nvfp4Weight<'_>,
    n: usize,
    k: usize,
) -> Result<usize, GpuError> {
    let launch_error = |detail: String| GpuError::KernelLaunch { kernel, detail };
    if n == 0 {
        return Err(launch_error("n is 0; it must be at least 1".to_string()));
    }
    if k == 0 || !k.is_multiple_of(BLOCK_VALUES) {
        return Err(launch_error(format!(
            "k is {k}; it must be a non-zero multiple of {BLOCK_VALUES}"
        )));
    }
    let values = n
        .checked_mul(k)
        .ok_or_else(|| launch_error(format!("{n} x {k} values overflow")))?;
    if w.packed.len() < values / 2 {
        return Err(launch_error(format!(
            "packed holds {} bytes; it needs {}",
            w.packed.len(),
            values / 2
        )));
    }
    if w.scales.len() != values / BLOCK_VALUES {
        return Err(launch_error(format!(
            "scales holds {} bytes; a [{n}][{k}] matrix has {} blocks",
            w.scales.len(),
            values / BLOCK_VALUES
        )));
    }
    if !w.packed.cu_deviceptr().is_multiple_of(WEIGHT_ALIGNMENT) {
        return Err(launch_error(format!(
            "packed starts at an address that is not a multiple of {WEIGHT_ALIGNMENT}"
        )));
    }
    if !(w.global.is_finite() && w.global > 0.0 && w.global < MAX_GLOBAL) {
        return Err(launch_error(format!(
            "the global scale is {:e}; it must be positive, finite and below 2^100",
            w.global
        )));
    }
    Ok(values)
}

/// Checks the launch for `m` rows of `x` and returns its configuration: the matrix by
/// [`check_matrix`], then `x` and `y`.
pub(super) fn launch_config(
    kernel: &'static str,
    (x, m): (&DeviceBuffer<Bf16>, usize),
    w: Nvfp4Weight<'_>,
    (n, k): (usize, usize),
    y: &DeviceBuffer<Bf16>,
) -> Result<LaunchConfig1D, GpuError> {
    let launch_error = |detail: String| GpuError::KernelLaunch { kernel, detail };
    check_matrix(kernel, w, n, k)?;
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
