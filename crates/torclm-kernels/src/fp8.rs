//! FP8 (e4m3) weights on the device: the one rule that turns a stored FP8 weight and its scale
//! into the BF16 value every kernel multiplies, and a kernel, [`fp8_dequantize`]
//! (`Fp8Kernels::dequantize`), that applies it to a whole matrix.
//!
//! **The rule** (design §3 of M4b, `torclm_reference::fp8::dequantize` on the CPU): each weight is
//! widened to FP32 (exact: every e4m3 value is an FP32 value), multiplied by its 128 × 128 block's
//! scale in FP32, and rounded once to BF16, to nearest even. A kernel that then multiplies the
//! BF16 value as the BF16 kernels do computes, bit for bit, what the BF16 kernel computes on the
//! dequantized matrix.
//!
//! **Two routes to the FP32 value** ([`ConvertRoute`]), which give the same bits:
//! - [`ConvertRoute::Cvt`]: `cvt.rn.f16x2.e4m3x2` (cuda-oxide's `cvt_rn_f16x2_e4m3x2`) turns two
//!   e4m3 bytes into two FP16 values, exactly (FP16 holds every e4m3 value), then each FP16 widens
//!   to FP32, exactly; then the product with the scale.
//! - [`ConvertRoute::Integer`]: the byte's 4 exponent and 3 mantissa bits are moved into an FP32's
//!   exponent and mantissa (bits 26-20), its sign to bit 31. That FP32 is the e4m3 value times
//!   `2^-120` (exponent bias 127 against 7; an e4m3 subnormal lands on an FP32 subnormal with the
//!   same scaling), so the product with `scale · 2^120` is the product with the scale, rounded
//!   once, as long as `scale · 2^120` is an FP32 value (`scale < 2^8`; an FP8 checkpoint's scale is
//!   its block's largest magnitude over 448, far below).
//!
//! Both end in `cvt.rn.bf16x2.f32` (cuda-oxide's `cvt_bf16x2_f32`, round to nearest even), and
//! the BF16 pair widens back to FP32 by a shift. The e4m3 NaN codes (`0x7f`, `0xff`) are not
//! values: the loader refuses a checkpoint holding one, and the two routes read them differently
//! (NaN through `cvt`, ±480 through the integer route).
//!
//! [`dequant`] is the route the GEMV and GEMM kernels use ([`KERNEL_ROUTE`], the faster one in the
//! micro-bench of M4b's F3, `docs/kernels.md`); `fp8_dequantize` takes either, so the checks hold
//! the two routes to the CPU rule and to each other.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::convert::{cvt_bf16x2_f32, cvt_f32x2_f16x2, cvt_rn_f16x2_e4m3x2};
use cuda_device::vector::U32x2;
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract, thread};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::Bf16;
use crate::registry::ModuleInfo;

/// The side of the square block of weights that shares one scale.
pub const BLOCK: usize = 128;

/// FP8 values in a group: the 8 bytes a lane reads at once, beside one 16-byte word of BF16
/// activations.
pub const GROUP_VALUES: usize = 8;

/// Groups along a row that share one scale: `BLOCK / GROUP_VALUES`.
pub const GROUPS_PER_BLOCK: usize = BLOCK / GROUP_VALUES;

/// Bytes an FP8 weight must be aligned to: the kernels read it in 8-byte groups.
pub const WEIGHT_ALIGNMENT: u64 = 8;

/// Threads in a block of `fp8_dequantize`.
pub const BLOCK_THREADS: u32 = 256;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "fp8",
    kernels: &["fp8_dequantize"],
};

/// How an e4m3 byte becomes an FP32 value on the device (see the module documentation). Both
/// give the same bits; [`KERNEL_ROUTE`] is the one the GEMV and GEMM kernels use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvertRoute {
    /// `cvt.rn.f16x2.e4m3x2`, then FP16 to FP32.
    Cvt,
    /// The bits moved into an FP32, multiplied by `scale · 2^120`.
    Integer,
}

impl ConvertRoute {
    /// Both routes, for the checks.
    pub const ALL: [ConvertRoute; 2] = [ConvertRoute::Cvt, ConvertRoute::Integer];

    /// The kernel parameter that selects the route.
    fn code(self) -> u32 {
        match self {
            ConvertRoute::Cvt => 0,
            ConvertRoute::Integer => 1,
        }
    }

    /// How the checks and the documentation name it.
    pub fn as_str(self) -> &'static str {
        match self {
            ConvertRoute::Cvt => "cvt",
            ConvertRoute::Integer => "integer",
        }
    }
}

/// The route [`dequant`] takes, so the route of the GEMV and GEMM kernels.
pub const KERNEL_ROUTE: ConvertRoute = ConvertRoute::Cvt;

/// Cells of the scale grid of an `[n][k]` matrix: one per 128 × 128 block, `(n / 128) · (k / 128)`
/// (the loader's `torclm_model::fp8::grid_cells`).
pub fn grid_cells(n: usize, k: usize) -> usize {
    (n / BLOCK) * (k / BLOCK)
}

/// `2^120`: the integer route's FP32 holds the e4m3 value times `2^-120`.
const TWO_TO_120: f32 = f32::from_bits((127 + 120) << 23);

/// Two FP32 values rounded to BF16 (to nearest even) and widened back, `cvt.rn.bf16x2.f32`.
#[inline(always)]
pub(crate) fn round_pair(lo: f32, hi: f32) -> (f32, f32) {
    let packed = cvt_bf16x2_f32(lo, hi);
    (
        f32::from_bits(packed << 16),
        f32::from_bits(packed & 0xffff_0000),
    )
}

/// The two e4m3 bytes of `pair` (the low byte first) dequantized with `scale` by the `cvt` route.
#[inline(always)]
pub fn dequant_cvt(pair: u16, scale: f32) -> (f32, f32) {
    let (lo, hi) = cvt_f32x2_f16x2(cvt_rn_f16x2_e4m3x2(pair));
    round_pair(lo * scale, hi * scale)
}

/// The two e4m3 bytes of `pair` (the low byte first) dequantized with `scale` by the integer
/// route. Exact for `scale < 2^8` (see the module documentation).
#[inline(always)]
pub fn dequant_integer(pair: u16, scale: f32) -> (f32, f32) {
    let p = u32::from(pair);
    // Sign to bit 31, exponent and mantissa to bits 26-20, for each byte.
    let lo = f32::from_bits(((p & 0x80) << 24) | ((p & 0x7f) << 20));
    let hi = f32::from_bits(((p & 0x8000) << 16) | ((p & 0x7f00) << 12));
    let scaled = scale * TWO_TO_120;
    round_pair(lo * scaled, hi * scaled)
}

/// The two e4m3 bytes of `pair` (the low byte first) dequantized with `scale`: each widened to
/// FP32, multiplied by `scale` in FP32, rounded once to BF16 (to nearest even), and returned
/// widened to FP32 (exact). The route is [`KERNEL_ROUTE`]. Shared by the FP8 GEMV and GEMM.
#[inline(always)]
pub fn dequant(pair: u16, scale: f32) -> (f32, f32) {
    match KERNEL_ROUTE {
        ConvertRoute::Cvt => dequant_cvt(pair, scale),
        ConvertRoute::Integer => dequant_integer(pair, scale),
    }
}

/// The two e4m3 bytes of `pair` dequantized by [`dequant`] and packed as one word of two BF16
/// values, the low byte's in the low half (an MMA operand register, or two values of a BF16 row).
/// `dequant` returns BF16 values widened to FP32, so the top half of each is its bits.
#[inline(always)]
pub fn dequant_bf16x2(pair: u16, scale: f32) -> u32 {
    let (lo, hi) = dequant(pair, scale);
    (lo.to_bits() >> 16) | (hi.to_bits() & 0xffff_0000)
}

/// The eight values of a group (8 bytes, value `j` in byte `j % 4` of word `j / 4`, little
/// endian) dequantized with `scale` by [`dequant`], in value order.
#[inline(always)]
pub fn dequant_group(group: U32x2, scale: f32) -> [f32; GROUP_VALUES] {
    let [a, b] = group.to_array();
    let (v0, v1) = dequant(a as u16, scale);
    let (v2, v3) = dequant((a >> 16) as u16, scale);
    let (v4, v5) = dequant(b as u16, scale);
    let (v6, v7) = dequant((b >> 16) as u16, scale);
    [v0, v1, v2, v3, v4, v5, v6, v7]
}

#[cuda_module]
mod kernels {
    use super::*;

    /// `out[r][c]`, the BF16 value of FP8 weight `(r, c)`: each thread dequantizes one group of 8
    /// values (group `g` of the matrix: bytes `8 g .. 8 g + 8`) with its block's scale, by the
    /// route `route` selects (0: `cvt`, 1: integer; one value for the grid, so no warp diverges
    /// on it), and writes the eight BF16 values.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (w.len() >= n * k, scales.len() * 16384 >= n * k, out.len() >= n * k)
    )]
    pub fn fp8_dequantize(
        w: &[u8],
        scales: &[f32],
        n: u64,
        k: u64,
        route: u32,
        mut out: DisjointSlice<Bf16>,
    ) {
        let g =
            thread::blockIdx_x() as usize * BLOCK_THREADS as usize + thread::threadIdx_x() as usize;
        let (n, k) = (n as usize, k as usize);
        let groups_per_row = k / GROUP_VALUES;
        if g >= n * groups_per_row {
            return;
        }
        let (row, c) = (g / groups_per_row, g % groups_per_row);
        // SAFETY: the host launcher refuses a `w` off an 8-byte boundary and `n`, `k` that are
        // not multiples of 128, so group `g` starts on an 8-byte boundary; g < n k / 8 keeps its
        // 8 bytes inside `w` (n k <= w.len(), launch contract). The cell index is below
        // (n / 128) (k / 128) <= scales.len() (launch contract, with n and k multiples of 128).
        let (group, scale) = unsafe {
            (
                *w.as_ptr().cast::<U32x2>().add(g),
                *scales
                    .as_ptr()
                    .add((row / BLOCK) * (k / BLOCK) + c / GROUPS_PER_BLOCK),
            )
        };
        let [a, b] = group.to_array();
        let pairs = [a as u16, (a >> 16) as u16, b as u16, (b >> 16) as u16];
        let mut j = 0usize;
        while j < 4 {
            let (lo, hi) = if route == 0 {
                dequant_cvt(pairs[j], scale)
            } else {
                dequant_integer(pairs[j], scale)
            };
            // SAFETY: 8 g + 2 j + 1 < 8 g + 8 <= n k <= out.len() (launch contract); each value
            // is written by the one thread of its group. The values are BF16 already, so the
            // top half of each is its bits.
            unsafe {
                *out.get_unchecked_mut(GROUP_VALUES * g + 2 * j) =
                    Bf16::from_bits((lo.to_bits() >> 16) as u16);
                *out.get_unchecked_mut(GROUP_VALUES * g + 2 * j + 1) =
                    Bf16::from_bits((hi.to_bits() >> 16) as u16);
            }
            j += 1;
        }
    }
}

/// The FP8 dequantization kernel, loaded on a device.
pub struct Fp8Kernels {
    module: kernels::LoadedModule,
}

impl Fp8Kernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// `out`, the `[n][k]` FP8 matrix `w` (row-major, one byte a value) dequantized to BF16 with
    /// its grid `scales` (`[n / 128][k / 128]` FP32, row-major) by `route`. Asynchronous: ordered
    /// on `stream`. Not on the serving path: the checks' reference for the FP8 kernels.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), nothing launched, as [`check_matrix`] says, and when
    /// `out` holds fewer than `n · k` values.
    #[allow(clippy::too_many_arguments)]
    pub fn dequantize(
        &self,
        stream: &CudaStream,
        w: &DeviceBuffer<u8>,
        scales: &DeviceBuffer<f32>,
        n: usize,
        k: usize,
        route: ConvertRoute,
        out: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        const KERNEL: &str = "fp8_dequantize";
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: KERNEL,
            detail,
        };
        let values = check_matrix(KERNEL, w, scales, n, k)?;
        if out.len() < values {
            return Err(launch_error(format!(
                "out holds {} values; it needs {values}",
                out.len()
            )));
        }
        let blocks = u32::try_from((values / GROUP_VALUES).div_ceil(BLOCK_THREADS as usize))
            .map_err(|_| launch_error(format!("{values} values do not fit one grid")))?;
        let prepared = self
            .module
            .prepare_fp8_dequantize(LaunchConfig1D::new(blocks, BLOCK_THREADS, 0))
            .map_err(|e| launch_error(e.to_string()))?;
        crate::launches::record();
        self.module
            .fp8_dequantize(
                stream,
                &prepared,
                w,
                scales,
                n as u64,
                k as u64,
                route.code(),
                out,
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

/// Checks an `[n][k]` FP8 matrix and its grid for `kernel`, and returns `n · k`. Refused
/// ([`GpuError::KernelLaunch`]) when `n` or `k` is zero or not a multiple of 128, `n · k`
/// overflows, `w` holds fewer than `n · k` bytes or does not start on an 8-byte boundary, or
/// `scales` does not hold exactly [`grid_cells`]`(n, k)` values (a grid of another shape is a
/// grid of another matrix).
pub fn check_matrix(
    kernel: &'static str,
    w: &DeviceBuffer<u8>,
    scales: &DeviceBuffer<f32>,
    n: usize,
    k: usize,
) -> Result<usize, GpuError> {
    let launch_error = |detail: String| GpuError::KernelLaunch { kernel, detail };
    for (name, value) in [("n", n), ("k", k)] {
        if value == 0 || !value.is_multiple_of(BLOCK) {
            return Err(launch_error(format!(
                "{name} is {value}; it must be a non-zero multiple of {BLOCK}"
            )));
        }
    }
    let values = n
        .checked_mul(k)
        .ok_or_else(|| launch_error(format!("{n} x {k} values overflow")))?;
    if w.len() < values {
        return Err(launch_error(format!(
            "w holds {} bytes; it needs {values}",
            w.len()
        )));
    }
    let cells = grid_cells(n, k);
    if scales.len() != cells {
        return Err(launch_error(format!(
            "scales holds {} values; a [{n}][{k}] matrix has {cells} blocks",
            scales.len()
        )));
    }
    if !w.cu_deviceptr().is_multiple_of(WEIGHT_ALIGNMENT) {
        return Err(launch_error(format!(
            "w starts at an address that is not a multiple of {WEIGHT_ALIGNMENT}"
        )));
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_to_the_120_is_exact() {
        assert_eq!(TWO_TO_120, 2f32.powi(120));
        assert_eq!(TWO_TO_120.to_bits(), (127 + 120) << 23);
    }

    /// The integer route's bit move, on the host: every finite e4m3 byte, put in an FP32 as the
    /// device does and multiplied by `2^120`, is the CPU reference's value.
    #[test]
    fn the_integer_route_moves_every_finite_code_exactly() {
        for byte in 0..=255u8 {
            let Some(want) = torclm_reference_value(byte) else {
                continue;
            };
            let b = u32::from(byte);
            let moved = f32::from_bits(((b & 0x80) << 24) | ((b & 0x7f) << 20));
            assert_eq!(
                (moved * TWO_TO_120).to_bits(),
                want.to_bits(),
                "byte {byte:#04x}"
            );
        }
    }

    /// The e4m3 value of `byte` from its definition (`torclm_reference::fp8::e4m3_to_f32` is the
    /// engine's; this crate does not depend on it, so the definition is restated here).
    fn torclm_reference_value(byte: u8) -> Option<f32> {
        let (e, m) = (i32::from((byte >> 3) & 0xf), f32::from(byte & 7));
        if e == 15 && m == 7.0 {
            return None;
        }
        let magnitude = if e == 0 {
            2f32.powi(-6) * m / 8.0
        } else {
            2f32.powi(e - 7) * (1.0 + m / 8.0)
        };
        Some(if byte & 0x80 == 0 {
            magnitude
        } else {
            -magnitude
        })
    }

    #[test]
    fn a_grid_has_one_cell_a_block() {
        assert_eq!(grid_cells(4096, 4096), 1024);
        assert_eq!(grid_cells(6144, 4096), 48 * 32);
        assert_eq!(grid_cells(4096, 12_288), 32 * 96);
        assert_eq!(GROUPS_PER_BLOCK, 16);
    }
}
