//! The tensor-core prefill attention over an FP8 pool (0.4.0): the launcher and its refusals.
//! The kernel, `attention_prefill_mma_flash_fp8`, is not written yet: every launch that passes
//! the checks is refused, so its checks fail until it exists.

use cuda_core::{CudaStream, DeviceBuffer};
use torclm_gpu::GpuError;

use super::{AttentionPrefillMmaKernels, grid};
use crate::Bf16;
use crate::attention_prefill::{PrefillRows, check_rows};
use crate::kv_fp8::KvFp8;
use crate::paged::PagedRows;

impl AttentionPrefillMmaKernels {
    /// [`attention`](AttentionPrefillMmaKernels::attention) over an FP8 pool: the same rows, the
    /// same output, each key and value read back from `cache` by the FP8 KV rounding. The rows'
    /// own keys and values must be stored already (`qk_norm_rope_store_fp8`), so a prompt chunk
    /// reads its own rows rounded, as a later chunk or a prefix hit reads them. Asynchronous:
    /// ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, as `attention` refuses (a
    /// head size other than 128, heads that are not a multiple of the key/value heads, a scale
    /// that is not finite, a row set of another launch, `q` or `out` too short or `q` off a
    /// 16-byte boundary, a grid past 32 bits), and when `cache` is not a pool of the
    /// `pool_blocks · 16` slots `paged` addresses ([`KvFp8::check`]: codes of exactly
    /// `slots · kv_heads · 128` bytes on a 16-byte boundary, scales of exactly `slots · kv_heads`
    /// values). Not written yet: a launch that passes these checks is refused too.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_fp8(
        &self,
        _stream: &CudaStream,
        q: &DeviceBuffer<Bf16>,
        cache: KvFp8<'_>,
        paged: &PagedRows,
        rows: &PrefillRows,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        scale: f32,
        out: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        const KERNEL: &str = "attention_prefill_mma_flash_fp8";
        let fail = |detail: String| GpuError::KernelLaunch {
            kernel: KERNEL,
            detail,
        };
        let slots = check_rows(
            (q, &*out),
            paged,
            rows.set(),
            (heads, kv_heads, head_dim, scale),
        )
        .map_err(fail)?;
        cache.check(slots, kv_heads).map_err(fail)?;
        let blocks = grid(rows.tile_count(), heads, kv_heads).ok_or_else(|| {
            fail(format!(
                "{} tiles of {heads} heads over {kv_heads} key/value heads",
                rows.tile_count()
            ))
        })?;
        if blocks == 0 {
            return Ok(());
        }
        Err(fail("the FP8 prompt kernel is not written yet".to_string()))
    }
}
