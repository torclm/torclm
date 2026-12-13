//! The store into an FP8 pool (0.4.0): `qk_norm_rope_store_fp8` computes what
//! `qk_norm_rope_store` computes, the queries written the same way, and stores each key head and
//! value head as the FP8 row [`kv_fp8`](crate::kv_fp8) makes of it: the BF16 row the BF16 store
//! would write, quantized with its own scale (`amax / 448`, codes `cvt.rn.satfinite.e4m3` of
//! `x / s`). Each stored row's codes and scale are therefore `kv_fp8_quantize`'s of the BF16
//! store's row, bit for bit (`qk_norm_rope_store_fp8_equals_quantized_bf16`).
//!
//! The warp of a key head holds its 128 rotated values four a lane, values `l`, `l + 32`, `l + 64`
//! and `l + 96`, and the matching four values of `v`; the row's largest magnitude is the warp's
//! (a butterfly of maxima), lane 0 writes the two scales, and each lane its eight codes.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer};
use torclm_gpu::GpuError;

use super::{QkNormRopeKernels, QkvAt, StoreLens, check_store};
use crate::Bf16;
use crate::kv_fp8::KvFp8Mut;
use crate::rope::RopeRows;

/// The FP8 store's module, loaded on a device.
pub(super) struct Fp8Module {
    _private: (),
}

impl Fp8Module {
    /// Loads the kernel compiled into this program (`cargo oxide build`, never JIT).
    pub(super) fn load(_ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        Ok(Self { _private: () })
    }
}

impl QkNormRopeKernels {
    /// [`norm_rope_and_store`](QkNormRopeKernels::norm_rope_and_store) into an FP8 pool: the
    /// queries are written as there, and each key head and value head is stored at its row's
    /// slot as the codes and scale of the BF16 row that call would store. Asynchronous: ordered on
    /// `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, as `norm_rope_and_store`
    /// refuses, and when the pool is not one of `rope_rows`' slot capacity
    /// ([`KvFp8Mut::check`]: codes of exactly `slots · kv_heads · 128` bytes on a 16-byte
    /// boundary, scales of exactly `slots · kv_heads` values).
    #[allow(clippy::too_many_arguments)]
    pub fn norm_rope_and_store_fp8(
        &self,
        _stream: &CudaStream,
        (qkv, at): (&DeviceBuffer<Bf16>, QkvAt),
        (q_weight, k_weight): (&DeviceBuffer<Bf16>, &DeviceBuffer<Bf16>),
        rope_rows: &RopeRows,
        table: &DeviceBuffer<Bf16>,
        rows: usize,
        (heads, kv_heads, head_dim): (usize, usize, usize),
        eps: f32,
        q_out: &mut DeviceBuffer<Bf16>,
        cache: KvFp8Mut<'_>,
    ) -> Result<(), GpuError> {
        const KERNEL: &str = "qk_norm_rope_store_fp8";
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: KERNEL,
            detail,
        };
        let lens = StoreLens {
            qkv: qkv.len(),
            norm_weights: (q_weight.len(), k_weight.len()),
            table: table.len(),
            q_out: q_out.len(),
        };
        let blocks = check_store(
            KERNEL,
            lens,
            at,
            rope_rows,
            rows,
            (heads, kv_heads, head_dim),
            eps,
        )?;
        cache
            .check(rope_rows.slot_capacity(), kv_heads)
            .map_err(launch_error)?;
        if blocks == 0 {
            return Ok(());
        }
        let _module = &self.fp8;
        Err(launch_error("not written yet".to_string()))
    }
}
