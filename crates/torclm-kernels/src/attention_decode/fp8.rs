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

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::vector::U32x2;
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_contract,
    programmatic_dependent_launch, thread, warp,
};
use torclm_gpu::GpuError;

use super::{
    AttentionDecodeKernels, DECODE_GROUP, ENTRIES, HEADS_PER_BLOCK, IGNORED, ML_LEN, PART_LEN,
    PARTIAL, QUARTER, S_LEN, SPLIT, SPLIT_THREADS, VALUE_BATCH, group_row, hi, lo,
};
use crate::Bf16;
use crate::attention::HEAD_DIM;
use crate::attention_prefill::check_rows;
use crate::fp8::dequant;
use crate::kv_fp8::KvFp8;
use crate::paged::{BLOCK_SIZE, PagedRows, RowSet};

mod split;

#[cuda_module]
mod kernels {
    use super::*;

    /// `attention_decode_split` over an FP8 pool: the same blocks, the same partial results in the
    /// same scratch, the same arithmetic in the same order. Block `b` is split `b % splits` of
    /// query heads `n c .. n c + n` (`n = heads_per_block`:
    /// the host sends 1 or 4, the kernel takes 1 to 4; `c` the next index, below
    /// `ceil(group / n)`, `group = heads / kv_heads`) of key/value head `kv` (the next) of entry
    /// `g = b / (splits * ceil(group / n) * kv_heads)` of the group, which is entry `first + g` of
    /// `rows` (`g < group_rows`). For each of its heads, writes `m_s`, `l_s` and `o_s` at
    /// `((g * heads + head) * max_splits + split) * 130` of `scratch`.
    ///
    /// A split past the row's position writes nothing (the merge does not read it). A row that is
    /// not a row of the launch writes nothing; one whose sequence has no table, whose position is
    /// past its table's width or `max_splits` splits, or whose table has an entry it reads that is
    /// not a block of the pool, writes `l_s = -1` for its heads, which the merge refuses. All of
    /// it is checked before the key loops, by every thread alike.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            q.len() >= n_rows * heads * head_dim,
            k_cache.len() >= pool_blocks * 16 * kv_heads * head_dim,
            v_cache.len() >= pool_blocks * 16 * kv_heads * head_dim,
            k_scales.len() >= pool_blocks * 16 * kv_heads,
            v_scales.len() >= pool_blocks * 16 * kv_heads,
            scratch.len() >= 16 * heads * max_splits * (head_dim + 2)
        )
    )]
    pub fn attention_decode_split_fp8(
        q: &[Bf16],
        k_cache: &[u8],
        k_scales: &[f32],
        v_cache: &[u8],
        v_scales: &[f32],
        positions: &[u32],
        seq: &[u32],
        tables: &[u32],
        rows: &[u32],
        first: u64,
        group_rows: u64,
        n_rows: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        table_width: u64,
        pool_blocks: u64,
        splits: u64,
        max_splits: u64,
        heads_per_block: u64,
        scale: f32,
        mut scratch: DisjointSlice<f32>,
    ) {
        split::body(
            q,
            k_cache,
            k_scales,
            v_cache,
            v_scales,
            positions,
            seq,
            tables,
            rows,
            first,
            group_rows,
            n_rows,
            heads,
            kv_heads,
            head_dim,
            table_width,
            pool_blocks,
            splits,
            max_splits,
            heads_per_block,
            scale,
            &mut scratch,
        );
    }

    /// `attention_decode_split_fp8` launched with programmatic dependent launch: the same body.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            q.len() >= n_rows * heads * head_dim,
            k_cache.len() >= pool_blocks * 16 * kv_heads * head_dim,
            v_cache.len() >= pool_blocks * 16 * kv_heads * head_dim,
            k_scales.len() >= pool_blocks * 16 * kv_heads,
            v_scales.len() >= pool_blocks * 16 * kv_heads,
            scratch.len() >= 16 * heads * max_splits * (head_dim + 2)
        )
    )]
    #[programmatic_dependent_launch]
    pub fn attention_decode_split_fp8_pdl(
        q: &[Bf16],
        k_cache: &[u8],
        k_scales: &[f32],
        v_cache: &[u8],
        v_scales: &[f32],
        positions: &[u32],
        seq: &[u32],
        tables: &[u32],
        rows: &[u32],
        first: u64,
        group_rows: u64,
        n_rows: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        table_width: u64,
        pool_blocks: u64,
        splits: u64,
        max_splits: u64,
        heads_per_block: u64,
        scale: f32,
        mut scratch: DisjointSlice<f32>,
    ) {
        split::body(
            q,
            k_cache,
            k_scales,
            v_cache,
            v_scales,
            positions,
            seq,
            tables,
            rows,
            first,
            group_rows,
            n_rows,
            heads,
            kv_heads,
            head_dim,
            table_width,
            pool_blocks,
            splits,
            max_splits,
            heads_per_block,
            scale,
            &mut scratch,
        );
    }
}

/// The FP8 split kernel's module, loaded on a device.
pub(super) struct Fp8Module {
    module: kernels::LoadedModule,
}

impl Fp8Module {
    /// Loads the kernel compiled into this program (`cargo oxide build`, never JIT).
    pub(super) fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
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
    /// 16-byte boundary, a scratch too short, a split grid outside it), and when `cache` is not a
    /// pool of the `pool_blocks · 16` slots `paged` addresses ([`KvFp8::check`]: codes of exactly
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
        splits: usize,
    ) -> Result<(), GpuError> {
        const KERNEL: &str = "attention_decode_split_fp8";
        let fail = |detail: String| GpuError::KernelLaunch {
            kernel: KERNEL,
            detail,
        };
        let slots = check_rows((q, &*out), paged, rows, (heads, kv_heads, head_dim, scale))
            .map_err(fail)?;
        cache.check(slots, kv_heads).map_err(fail)?;
        let module = &self.fp8.module;
        self.groups(
            KERNEL,
            stream,
            paged,
            rows,
            (heads, kv_heads, head_dim),
            (scratch, splits),
            out,
            &mut |group, scratch| {
                let config = LaunchConfig1D::new(group.blocks, SPLIT_THREADS, 0);
                crate::pdl::launch_entry!(
                    module,
                    self.pdl,
                    config,
                    fail,
                    [
                        prepare_attention_decode_split_fp8,
                        attention_decode_split_fp8
                    ],
                    [
                        prepare_attention_decode_split_fp8_pdl,
                        attention_decode_split_fp8_pdl
                    ],
                    stream,
                    (
                        q,
                        cache.k,
                        cache.k_scales,
                        cache.v,
                        cache.v_scales,
                        paged.positions(),
                        paged.seq(),
                        paged.tables(),
                        rows.rows(),
                        group.first as u64,
                        group.group_rows as u64,
                        paged.len() as u64,
                        heads as u64,
                        kv_heads as u64,
                        head_dim as u64,
                        paged.table_width() as u64,
                        paged.pool_blocks() as u64,
                        group.splits as u64,
                        group.max_splits as u64,
                        group.hpb as u64,
                        scale,
                        scratch,
                    )
                )
            },
        )
    }
}
