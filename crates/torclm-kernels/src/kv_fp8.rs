//! The FP8 KV cache's rows (0.4.0): a row of 128 BF16 values (one position, one key/value head)
//! stored as 128 e4m3 codes and one FP32 scale, and read back as BF16.
//!
//! **The two roundings** (`torclm_reference::fp8_rows`, which the kernels must equal bit for bit
//! on the committed vectors):
//!
//! - *Quantize a row* `x` (each value a BF16 value widened exactly to FP32): `amax = max |x|`;
//!   `s = amax / 448`, an FP32 division (`div.rn`, subnormals kept), or `s = 1` when `amax` is 0;
//!   each code is `cvt.rn.satfinite.e4m3(x / s)`, a division per value, never a multiplication by
//!   `1 / s` (cuda-oxide's `cvt_rn_satfinite_e4m3x2_f32`, whose first argument lands in the low
//!   byte). `x / s` can exceed 448 by the rounding of `s`; it saturates to 448.
//! - *Read a code* `c` with its scale `s`: `bf16_rne(e4m3_to_f32(c) * s)`, the product rounded in
//!   FP32 first: [`fp8::dequant`](crate::fp8::dequant), the rule of the FP8 weights.
//!
//! **The pool** ([`KvFp8`], [`KvFp8Mut`]): per layer, key codes and value codes
//! `[slot][kv_head][128]` (one byte a value) and their scales `[slot][kv_head]` (FP32), 132 bytes a
//! row against 256 in BF16. The store (`qk_norm_rope_store_fp8`) writes the rows the BF16 store
//! would write, quantized; the decode attention (`attention_decode_split_fp8`) reads them back by
//! the second rounding and then computes as the BF16 kernel does, so an FP8 pool gives, bit for
//! bit, the BF16 kernel's result on the dequantized pool.
//!
//! The two kernels of this module apply the roundings to plain rows: `kv_fp8_quantize` (one warp a
//! row) and `kv_fp8_dequantize` (one thread for 4 codes). They are the checks' way to build and
//! read an FP8 pool, off the serving path.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::convert::cvt_rn_satfinite_e4m3x2_f32;
use cuda_device::vector::U32x2;
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract, thread, warp};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::Bf16;
use crate::attention::HEAD_DIM;
use crate::fp8::dequant;
use crate::gemv::{ALIGNMENT, misaligned};
use crate::registry::ModuleInfo;

/// Values of one row: one position of one key/value head, sharing one scale.
pub const ROW: usize = HEAD_DIM;

/// The largest finite e4m3 value: a row's largest magnitude is stored as ±448.
pub const E4M3_MAX: f32 = 448.0;

/// Bytes of one row in the pool: the codes and the scale.
pub const ROW_BYTES: usize = ROW + 4;

/// Threads in a block of either kernel: the kernels' `block = (256, 1, 1)`, kept equal by hand.
pub const BLOCK_THREADS: u32 = 256;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "kv_fp8",
    kernels: &["kv_fp8_quantize", "kv_fp8_dequantize"],
};

/// Rows a block of `kv_fp8_quantize` takes, one a warp; `kv_fp8_dequantize`'s blocks take as
/// many (32 threads a row, 4 codes a thread).
const ROWS_PER_BLOCK: usize = BLOCK_THREADS as usize / 32;

/// `|x|`: the sign bit cleared (exact, a NaN stays a NaN).
#[inline(always)]
pub fn magnitude(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7fff_ffff)
}

/// The largest of the 32 lanes' `m` (each a magnitude, or 0), on every lane: a butterfly of
/// maxima (xor 16, 8, 4, 2, 1). A NaN is never taken (a comparison with it is false), as
/// `f32::max` in the CPU rounding skips one. Every lane of the warp must call it.
#[inline(always)]
pub fn warp_max(mut m: f32) -> f32 {
    let mut lanes = 16u32;
    while lanes > 0 {
        let other = warp::shuffle_xor_f32(m, lanes);
        if other > m {
            m = other;
        }
        lanes /= 2;
    }
    m
}

/// The scale of a row whose largest magnitude is `amax`: `amax / 448`, one FP32 division
/// (`div.rn`: a subnormal result is kept), or 1 when `amax` is 0.
#[inline(always)]
pub fn row_scale(amax: f32) -> f32 {
    if amax == 0.0 { 1.0 } else { amax / E4M3_MAX }
}

/// The codes of two values of a row of scale `scale`, `lo`'s in the low byte:
/// `cvt.rn.satfinite.e4m3x2` of `lo / scale` and `hi / scale` (a division each, never a product
/// with `1 / scale`).
#[inline(always)]
pub fn encode_pair(lo: f32, hi: f32, scale: f32) -> u16 {
    cvt_rn_satfinite_e4m3x2_f32(lo / scale, hi / scale)
}

#[cuda_module]
mod kernels {
    use super::*;

    /// The first BF16 value of a word (the lower half, little endian), as `f32`.
    #[inline(always)]
    fn lo(w: u32) -> f32 {
        f32::from_bits(w << 16)
    }

    /// The second BF16 value of a word, as `f32`.
    #[inline(always)]
    fn hi(w: u32) -> f32 {
        f32::from_bits(w & 0xffff_0000)
    }

    /// Warp `w` of block `b` quantizes row `r = 8 b + w` of `x` (`rows` rows of 128 values):
    /// lane `l` reads values `4 l .. 4 l + 4` (8 bytes), the warp takes the row's largest
    /// magnitude ([`warp_max`]), and lane `l` writes the four codes of its values to
    /// `codes[128 r + 4 l ..]`, lane 0 the scale to `scales[r]`.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (x.len() >= rows * 128, codes.len() >= rows * 128, scales.len() >= rows)
    )]
    pub fn kv_fp8_quantize(
        x: &[Bf16],
        rows: u64,
        mut codes: DisjointSlice<u8>,
        mut scales: DisjointSlice<f32>,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let row = thread::blockIdx_x() as usize * ROWS_PER_BLOCK + tid / 32;
        // The return depends on the warp only: a warp that reaches the butterfly has 32 lanes.
        if row >= rows as usize {
            return;
        }
        let lane = tid % 32;
        let at = row * ROW + 4 * lane;
        // SAFETY: row < rows, so at + 4 <= rows * 128 <= x.len() (launch contract); `x` starts
        // on a 16-byte boundary (host check) and `at` is a multiple of 4 values, so the 8 bytes
        // are aligned.
        let w = unsafe { (*x.as_ptr().add(at).cast::<U32x2>()).to_array() };
        let v = [lo(w[0]), hi(w[0]), lo(w[1]), hi(w[1])];
        let mut m = 0.0f32;
        let mut j = 0usize;
        #[unroll]
        while j < 4 {
            let a = magnitude(v[j]);
            if a > m {
                m = a;
            }
            j += 1;
        }
        let scale = row_scale(warp_max(m));
        let (p0, p1) = (
            encode_pair(v[0], v[1], scale),
            encode_pair(v[2], v[3], scale),
        );
        // SAFETY: at + 3 < rows * 128 <= codes.len() and row < rows <= scales.len() (launch
        // contract); each code has one writer (its lane), the scale one (lane 0 of the row's
        // warp).
        unsafe {
            *codes.get_unchecked_mut(at) = p0 as u8;
            *codes.get_unchecked_mut(at + 1) = (p0 >> 8) as u8;
            *codes.get_unchecked_mut(at + 2) = p1 as u8;
            *codes.get_unchecked_mut(at + 3) = (p1 >> 8) as u8;
            if lane == 0 {
                *scales.get_unchecked_mut(row) = scale;
            }
        }
    }

    /// Thread `t` reads codes `4 t .. 4 t + 4` (one 32-bit word, of row `r = t / 32` of `rows`)
    /// and writes their values, [`fp8::dequant`](crate::fp8::dequant) with `scales[r]`, to
    /// `out[4 t ..]`.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (codes.len() >= rows * 128, scales.len() >= rows, out.len() >= rows * 128)
    )]
    pub fn kv_fp8_dequantize(
        codes: &[u8],
        scales: &[f32],
        rows: u64,
        mut out: DisjointSlice<Bf16>,
    ) {
        let t =
            thread::blockIdx_x() as usize * BLOCK_THREADS as usize + thread::threadIdx_x() as usize;
        if t >= rows as usize * (ROW / 4) {
            return;
        }
        let row = t / (ROW / 4);
        // SAFETY: t < rows * 32, so the word's 4 bytes are below rows * 128 <= codes.len(), and
        // row < rows <= scales.len() (launch contract); `codes` starts on a 16-byte boundary
        // (host check), so word t is aligned.
        let (w, scale) = unsafe {
            (
                *codes.as_ptr().cast::<u32>().add(t),
                *scales.get_unchecked(row),
            )
        };
        let (a, b) = dequant(w as u16, scale);
        let (c, d) = dequant((w >> 16) as u16, scale);
        let values = [a, b, c, d];
        let mut j = 0usize;
        #[unroll]
        while j < 4 {
            // SAFETY: 4 t + j < rows * 128 <= out.len() (launch contract); one writer a value.
            // The values are BF16 already, so the top half of each is its bits.
            unsafe {
                *out.get_unchecked_mut(4 * t + j) =
                    Bf16::from_bits((values[j].to_bits() >> 16) as u16);
            }
            j += 1;
        }
    }
}

/// One layer's FP8 pool, to read: key and value codes `[slot][kv_head][128]` and their scales
/// `[slot][kv_head]`.
#[derive(Clone, Copy)]
pub struct KvFp8<'a> {
    /// The keys' e4m3 codes.
    pub k: &'a DeviceBuffer<u8>,
    /// The keys' scales, one a row.
    pub k_scales: &'a DeviceBuffer<f32>,
    /// The values' e4m3 codes.
    pub v: &'a DeviceBuffer<u8>,
    /// The values' scales, one a row.
    pub v_scales: &'a DeviceBuffer<f32>,
}

/// One layer's FP8 pool, to write (the store's).
pub struct KvFp8Mut<'a> {
    /// The keys' e4m3 codes.
    pub k: &'a mut DeviceBuffer<u8>,
    /// The keys' scales, one a row.
    pub k_scales: &'a mut DeviceBuffer<f32>,
    /// The values' e4m3 codes.
    pub v: &'a mut DeviceBuffer<u8>,
    /// The values' scales, one a row.
    pub v_scales: &'a mut DeviceBuffer<f32>,
}

impl KvFp8<'_> {
    /// The first problem with this pool as one of `slots` slots of `kv_heads` rows, as
    /// [`check_pool`] finds it.
    pub fn check(&self, slots: usize, kv_heads: usize) -> Result<(), String> {
        check_pool(
            [self.k, self.v].map(|b| (b.len(), b.cu_deviceptr())),
            [self.k_scales.len(), self.v_scales.len()],
            slots,
            kv_heads,
        )
    }
}

impl KvFp8Mut<'_> {
    /// [`KvFp8::check`] for the pool to write.
    pub fn check(&self, slots: usize, kv_heads: usize) -> Result<(), String> {
        check_pool(
            [&*self.k, &*self.v].map(|b| (b.len(), b.cu_deviceptr())),
            [self.k_scales.len(), self.v_scales.len()],
            slots,
            kv_heads,
        )
    }
}

/// The first problem with an FP8 pool of `slots` slots of `kv_heads` rows, given the keys' and
/// the values' codes (length, device address) and their scales' lengths: each codes buffer must
/// hold exactly `slots · kv_heads · 128` bytes and start on a 16-byte boundary (the kernels read
/// 4 codes at once), each scales buffer exactly `slots · kv_heads` values. Exactly, not at least:
/// a pool of another shape is another pool, and its rows would be read at the wrong places.
pub fn check_pool(
    codes: [(usize, u64); 2],
    scales: [usize; 2],
    slots: usize,
    kv_heads: usize,
) -> Result<(), String> {
    let rows = slots
        .checked_mul(kv_heads)
        .ok_or_else(|| format!("{slots} slots of {kv_heads} heads overflow"))?;
    let bytes = rows
        .checked_mul(ROW)
        .ok_or_else(|| format!("{rows} rows of {ROW} codes overflow"))?;
    for (name, (len, address)) in ["k", "v"].into_iter().zip(codes) {
        if len != bytes {
            return Err(format!(
                "the {name} codes hold {len} bytes; a pool of {slots} slots of {kv_heads} heads \
                 has {bytes}"
            ));
        }
        if misaligned(address) {
            return Err(format!(
                "the {name} codes start at an address that is not a multiple of {ALIGNMENT}"
            ));
        }
    }
    for (name, len) in ["k", "v"].into_iter().zip(scales) {
        if len != rows {
            return Err(format!(
                "the {name} scales hold {len} values; a pool of {slots} slots of {kv_heads} heads \
                 has {rows}"
            ));
        }
    }
    Ok(())
}

/// The FP8 row kernels, loaded on a device.
pub struct KvFp8Kernels {
    module: kernels::LoadedModule,
}

impl KvFp8Kernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// `rows` rows of 128 values of `x` quantized: row `r`'s codes to `codes[128 r ..]`, its scale
    /// to `scales[r]`, by the module's first rounding. Asynchronous: ordered on `stream`; no row
    /// launches nothing.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, when a size overflows or does
    /// not fit one grid, `x` or `codes` holds fewer than `128 · rows` values or does not start on
    /// a 16-byte boundary, or `scales` holds fewer than `rows`.
    pub fn quantize(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        rows: usize,
        codes: &mut DeviceBuffer<u8>,
        scales: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const KERNEL: &str = "kv_fp8_quantize";
        let blocks = check_rows(
            KERNEL,
            rows,
            [
                ("x", x.len(), Some(x.cu_deviceptr())),
                ("codes", codes.len(), Some(codes.cu_deviceptr())),
            ],
            scales.len(),
        )?;
        if blocks == 0 {
            return Ok(());
        }
        let fail = |e: &dyn std::fmt::Display| launch_error(KERNEL, e);
        let config = LaunchConfig1D::new(blocks, BLOCK_THREADS, 0);
        let prepared = self
            .module
            .prepare_kv_fp8_quantize(config)
            .map_err(|e| fail(&e))?;
        crate::launches::record();
        self.module
            .kv_fp8_quantize(stream, &prepared, x, rows as u64, codes, scales)
            .map_err(|e| fail(&e))
    }

    /// `rows` rows of 128 codes read back as BF16, row `r` with `scales[r]`, by the module's second
    /// rounding, into `out[128 r ..]`. Asynchronous: ordered on `stream`; no row launches nothing.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, when a size overflows or does
    /// not fit one grid, `codes` or `out` holds fewer than `128 · rows` values, `codes` does not
    /// start on a 16-byte boundary, or `scales` holds fewer than `rows`.
    pub fn dequantize(
        &self,
        stream: &CudaStream,
        codes: &DeviceBuffer<u8>,
        scales: &DeviceBuffer<f32>,
        rows: usize,
        out: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        const KERNEL: &str = "kv_fp8_dequantize";
        let blocks = check_rows(
            KERNEL,
            rows,
            [
                ("codes", codes.len(), Some(codes.cu_deviceptr())),
                ("out", out.len(), None),
            ],
            scales.len(),
        )?;
        if blocks == 0 {
            return Ok(());
        }
        let fail = |e: &dyn std::fmt::Display| launch_error(KERNEL, e);
        let config = LaunchConfig1D::new(blocks, BLOCK_THREADS, 0);
        let prepared = self
            .module
            .prepare_kv_fp8_dequantize(config)
            .map_err(|e| fail(&e))?;
        crate::launches::record();
        self.module
            .kv_fp8_dequantize(stream, &prepared, codes, scales, rows as u64, out)
            .map_err(|e| fail(&e))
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

fn launch_error(kernel: &'static str, detail: &dyn std::fmt::Display) -> GpuError {
    GpuError::KernelLaunch {
        kernel,
        detail: detail.to_string(),
    }
}

/// Checks a launch over `rows` rows for `kernel` and returns its blocks (eight rows a block, for
/// both kernels; zero for no row). `buffers` are the row buffers (name, values, device address when it
/// must be on a 16-byte boundary), each needing `128 · rows` values; `scales` needs `rows`.
fn check_rows(
    kernel: &'static str,
    rows: usize,
    buffers: [(&str, usize, Option<u64>); 2],
    scales: usize,
) -> Result<u32, GpuError> {
    let fail = |detail: String| GpuError::KernelLaunch { kernel, detail };
    let values = rows
        .checked_mul(ROW)
        .ok_or_else(|| fail(format!("{rows} rows of {ROW} values overflow")))?;
    for (name, len, address) in buffers {
        if len < values {
            return Err(fail(format!(
                "{name} holds {len} values; {rows} rows need {values}"
            )));
        }
        if address.is_some_and(misaligned) {
            return Err(fail(format!(
                "{name} starts at an address that is not a multiple of {ALIGNMENT}"
            )));
        }
    }
    if scales < rows {
        return Err(fail(format!(
            "scales holds {scales} values; {rows} rows need {rows}"
        )));
    }
    let warps_per_block = BLOCK_THREADS as usize / 32;
    u32::try_from(rows.div_ceil(warps_per_block))
        .map_err(|_| fail(format!("{rows} rows do not fit one grid")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_is_132_bytes() {
        assert_eq!(ROW, 128);
        assert_eq!(ROW_BYTES, 132);
    }

    #[test]
    fn a_pool_must_have_its_exact_shape() {
        let good = [(16 * 8 * 128, 256u64), (16 * 8 * 128, 512)];
        assert_eq!(check_pool(good, [128, 128], 16, 8), Ok(()));
        let short = [(16 * 8 * 128 - 1, 256u64), good[1]];
        assert!(check_pool(short, [128, 128], 16, 8).is_err());
        let long = [good[0], (16 * 8 * 128 + 128, 512)];
        assert!(check_pool(long, [128, 128], 16, 8).is_err());
        assert!(check_pool(good, [127, 128], 16, 8).is_err());
        assert!(check_pool(good, [128, 129], 16, 8).is_err());
        let off = [(16 * 8 * 128, 260u64), good[1]];
        assert!(check_pool(off, [128, 128], 16, 8).is_err());
        assert!(check_pool(good, [128, 128], usize::MAX, 8).is_err());
    }

    #[test]
    fn rows_are_checked_before_any_launch() {
        let ok = [("x", 256, Some(0u64)), ("codes", 256, Some(16))];
        assert_eq!(check_rows("k", 2, ok, 2).unwrap(), 1);
        assert_eq!(check_rows("k", 0, ok, 0).unwrap(), 0);
        assert_eq!(check_rows("k", 9, [("x", 9 * 128, None); 2], 9).unwrap(), 2);
        assert!(check_rows("k", 3, ok, 3).is_err());
        assert!(check_rows("k", 2, ok, 1).is_err());
        assert!(check_rows("k", 2, [("x", 256, Some(8)), ok[1]], 2).is_err());
        assert!(check_rows("k", usize::MAX, ok, usize::MAX).is_err());
    }
}
