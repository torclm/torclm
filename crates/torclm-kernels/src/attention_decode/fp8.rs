//! The split-K decode attention over an FP8 pool (0.4.0): `attention_decode_split_fp8` is
//! `attention_decode_split` with each key and value read from the pool's codes and scales
//! ([`kv_fp8`](crate::kv_fp8)) instead of BF16 values; `attention_decode_merge` is reused as it is.
//!
//! A lane of the scores reads its 4 dimensions of a key as 4 code bytes (one 32-bit word) and the
//! row's scale, and turns them into the BF16 values [`fp8::dequant`](crate::fp8::dequant) gives
//! (`bf16_rne(e4m3 · s)`, the product in FP32); a thread of the weighted values reads its 2
//! dimensions as 2 code bytes and the scale. From there every operation is the BF16 kernel's, in
//! the same order, so the output is, bit for bit, `attention_decode_split` then
//! `attention_decode_merge` on the pool `kv_fp8_dequantize` makes of the codes
//! (`attention_decode_fp8_equals_bf16_on_dequantized`). A row of the pool is 132 bytes read
//! (128 codes and a scale) against 256 in BF16.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer};
use torclm_gpu::GpuError;

use super::AttentionDecodeKernels;
use crate::Bf16;
use crate::attention_prefill::check_rows;
use crate::kv_fp8::KvFp8;
use crate::paged::{PagedRows, RowSet};

/// The FP8 split kernel's module, loaded on a device.
pub(super) struct Fp8Module {
    _private: (),
}

impl Fp8Module {
    /// Loads the kernel compiled into this program (`cargo oxide build`, never JIT).
    pub(super) fn load(_ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        Ok(Self { _private: () })
    }
}

impl AttentionDecodeKernels {
    /// [`attention`](AttentionDecodeKernels::attention) over an FP8 pool: the same rows, groups,
    /// scratch and output, each key and value read back from `cache` by the FP8 KV rounding.
    /// Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, as `attention` refuses (a
    /// head size other than 128, heads that are not a multiple of the key/value heads, a scale
    /// that is not finite, a row set of another launch, `q` or `out` too short or `q` off a
    /// 16-byte boundary, a scratch too short), and when `cache` is not a pool of the
    /// `pool_blocks · 16` slots `paged` addresses ([`KvFp8::check`]: codes of exactly
    /// `slots · kv_heads · 128` bytes on a 16-byte boundary, scales of exactly `slots · kv_heads`
    /// values).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_fp8(
        &self,
        stream: &CudaStream,
        q: &DeviceBuffer<Bf16>,
        cache: KvFp8<'_>,
        paged: &PagedRows,
        rows: &RowSet,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        scale: f32,
        scratch: &mut DeviceBuffer<f32>,
        out: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        const KERNEL: &str = "attention_decode_split_fp8";
        let fail = |detail: String| GpuError::KernelLaunch {
            kernel: KERNEL,
            detail,
        };
        let slots = check_rows((q, &*out), paged, rows, (heads, kv_heads, head_dim, scale))
            .map_err(fail)?;
        cache.check(slots, kv_heads).map_err(fail)?;
        self.groups(
            KERNEL,
            stream,
            paged,
            rows,
            (heads, kv_heads, head_dim),
            scratch,
            out,
            &mut |_group, _scratch| {
                let _module = &self.fp8;
                Err(fail("not written yet".to_string()))
            },
        )
    }
}
