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

use cuda_core::{CudaStream, DeviceBuffer};
use torclm_gpu::{GpuError, KernelResources};

use crate::Bf16;
use crate::attention::HEAD_DIM;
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
    kernels: &[],
};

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
    _private: (),
}

impl KvFp8Kernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(_ctx: &std::sync::Arc<cuda_core::CudaContext>) -> Result<Self, GpuError> {
        Ok(Self { _private: () })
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
        _stream: &CudaStream,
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
        Err(not_written(KERNEL))
    }

    /// `rows` rows of 128 codes read back as BF16, row `r` with `scales[r]`, by the module's second
    /// rounding, into `out[128 r ..]`. Asynchronous: ordered on `stream`; no row launches nothing.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, when a size overflows or does
    /// not fit one grid, `codes` or `out` holds fewer than `128 · rows` values, `codes` does not
    /// start on a 16-byte boundary, or `scales` holds fewer than `rows`.
    pub fn dequantize(
        &self,
        _stream: &CudaStream,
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
        Err(not_written(KERNEL))
    }

    /// The registers, local memory and shared memory of each kernel, as [`INFO`].
    pub fn resources(&self) -> Result<Vec<(&'static str, KernelResources)>, GpuError> {
        Ok(Vec::new())
    }
}

/// A launcher whose kernel is not written yet (Step 1 of 0.4.0's K3: the checks come first).
fn not_written(kernel: &'static str) -> GpuError {
    GpuError::KernelLaunch {
        kernel,
        detail: "not written yet".to_string(),
    }
}

/// Checks a launch over `rows` rows for `kernel` and returns its blocks (one row a warp, eight a
/// block; zero for no row). `buffers` are the row buffers (name, values, device address when it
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
