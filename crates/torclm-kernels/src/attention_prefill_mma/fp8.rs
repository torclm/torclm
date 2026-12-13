//! The tensor-core prefill attention over an FP8 pool (0.4.0): `attention_prefill_mma_flash_fp8`
//! is `attention_prefill_mma_flash` with each key and value tile read from the pool's codes and
//! scales ([`kv_fp8`](crate::kv_fp8)) instead of BF16 rows.
//!
//! A tile's 64 rows of codes reach shared memory by `cp.async`, 16 bytes a copy, half the bytes
//! of the BF16 rows, and their 64 scales by 4-byte copies. Once the tile has landed, the block
//! converts it, once, into the BF16 array of the BF16 kernel's layout (`layout.rs`): each pair of
//! codes through [`fp8::dequant`](crate::fp8::dequant) (`bf16_rne(e4m3 · s)`, the product in
//! FP32), a row past the tile's latest position as zeros, as the BF16 kernel's copy gives. From
//! there the same `ldmatrix`, `ldmatrix.trans`, MMAs and online softmax run (`tile.rs`, shared
//! code), in the same order, so the output is, bit for bit, `attention_prefill_mma_flash` on the
//! pool `kv_fp8_dequantize` makes of the codes
//! (`attention_prefill_mma_fp8_equals_bf16_on_dequantized`).
//!
//! The codes are staged in the second half of the tile's own BF16 array (`STAGE_AT`): the query
//! rows and the two BF16 arrays leave too little shared memory for a staging area of their own.
//! The conversion reads every code of the tile into registers, writes BF16 rows 0 to 31 (below
//! the staging), waits for the block, then writes rows 32 to 63 over the codes: two more barriers
//! a tile and array than the BF16 kernel's four a tile.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::async_copy::{
    cp_async_ca_zfill_4, cp_async_cg_zfill_16, cp_async_commit_group, cp_async_wait_group,
};
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::vector::U32x4;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, cuda_module, kernel, launch_contract, thread,
};
use torclm_gpu::GpuError;

use super::layout::*;
use super::tile::{Keys, block_of, copy_queries, scores, softmax, warp_rows, weighted, write_rows};
use super::{AttentionPrefillMmaKernels, KEY_TILE, ROW_TILE};
use crate::Bf16;
use crate::attention_prefill::{PrefillRows, check_rows};
use crate::fp8::dequant_bf16x2;
use crate::kv_fp8::KvFp8;
use crate::paged::PagedRows;

#[cuda_module]
mod kernels {
    use super::*;

    /// Starts the copies of tile `kt` of the codes `codes` and their scales `scales` into the
    /// staging area of the BF16 array at byte `at` of the shared memory `raw` and into the 64
    /// scales at byte `scales_at` (thread `tid`: keys `tid / 8 + 32 j`, chunk `tid % 8` of the
    /// codes; thread `tid < 64` the scale of key `tid`), zeros for a key at or past `keys.end`,
    /// then commits them as one group.
    ///
    /// # Safety
    /// Every table entry `first .. first + (end - 1) / 16` is inside `tables` and below the
    /// pool's blocks, `codes` and `scales` hold the pool (`slots · kv_heads` rows) and the codes
    /// start 16-byte aligned, `kv < kv_heads`; nothing reads the array or the scales before the
    /// group is waited for and a barrier follows, and every read of what they held before is
    /// behind a barrier.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn copy_tile(
        raw: *mut u8,
        (at, scales_at): (usize, usize),
        codes: &[u8],
        scales: &[f32],
        keys: &Keys,
        kt: usize,
        tid: usize,
    ) {
        let mut j = 0usize;
        while j < 2 {
            let (key, chunk) = (tid / FP8_ROW_CHUNKS + 32 * j, tid % FP8_ROW_CHUNKS);
            let position = kt * KEY_TILE + key;
            let valid = position < keys.end;
            // SAFETY: a valid position's entry is one the caller vouches for, so its pool row is
            // below slots * kv_heads and the 16 bytes at row * 128 + 16 chunk are inside the
            // codes and 16-byte aligned; past the end, 0 bytes are read from the codes' start and
            // the 16 bytes are zeros. The destination is inside the array's staging area
            // (key < 64, chunk < 8).
            unsafe {
                let from = if valid {
                    codes
                        .as_ptr()
                        .add(keys.row_of(position) * FP8_ROW_BYTES + 16 * chunk)
                } else {
                    codes.as_ptr()
                };
                cp_async_cg_zfill_16(
                    raw.add(at + STAGE_AT + key * FP8_ROW_BYTES + 16 * chunk)
                        .cast::<u32>(),
                    from,
                    if valid { 16 } else { 0 },
                );
            }
            j += 1;
        }
        if tid < KEY_TILE {
            let position = kt * KEY_TILE + tid;
            let valid = position < keys.end;
            // SAFETY: as for the codes, the scale of a valid position is inside `scales` (4-byte
            // aligned, an f32 slice); past the end, 0 bytes are read and the scale is zero. The
            // destination is scale `tid < 64` of the tile.
            unsafe {
                let from = if valid {
                    scales.as_ptr().add(keys.row_of(position))
                } else {
                    scales.as_ptr()
                };
                cp_async_ca_zfill_4(
                    raw.add(scales_at + 4 * tid).cast::<u32>(),
                    from.cast::<u8>(),
                    if valid { 4 } else { 0 },
                );
            }
        }
        // SAFETY: commits this thread's own copies.
        unsafe { cp_async_commit_group() };
    }

    /// Thread `tid`'s share of the conversion of the tile staged in the BF16 array at byte `at`,
    /// with the scales at `scales_at`: chunk `c = tid % 8` (codes `16 c ..`) of rows
    /// `tid / 8` and `tid / 8 + 32`, written as BF16 chunks `2 c` and `2 c + 1` of the row (the
    /// threads of a chunk `c >= 4` write the second first, so the eight stores of a phase fall in
    /// eight bank groups). A zero-filled row (scale 0, codes 0) gives zeros.
    ///
    /// # Safety
    /// Every thread of the block calls it, converged, after the tile's group was waited for and
    /// a barrier followed; nothing reads the BF16 array before a barrier follows.
    #[inline(always)]
    unsafe fn convert(raw: *mut u8, at: usize, scales_at: usize, tid: usize) {
        let chunk = tid % FP8_ROW_CHUNKS;
        let mut words = [[0u32; 4]; 2];
        let mut scale = [0.0f32; 2];
        let mut j = 0usize;
        while j < 2 {
            let key = tid / FP8_ROW_CHUNKS + 32 * j;
            // SAFETY: the staged chunk is inside the array (key < 64, chunk < 8) and 16-byte
            // aligned (the array is; STAGE_AT and 16 chunk are multiples of 16); the scale is
            // inside the tile's 64. Both landed before the caller's barrier.
            unsafe {
                words[j] = (*raw
                    .add(at + STAGE_AT + key * FP8_ROW_BYTES + 16 * chunk)
                    .cast::<U32x4>())
                .to_array();
                scale[j] = *raw.add(scales_at + 4 * key).cast::<f32>();
            }
            j += 1;
        }
        let mut j = 0usize;
        while j < 2 {
            if j == 1 {
                // Rows 32 to 63 overwrite the staged codes: every thread has read its own first.
                thread::sync_threads();
            }
            let key = tid / FP8_ROW_CHUNKS + 32 * j;
            let (w, s) = (words[j], scale[j]);
            let low = U32x4::new([
                dequant_bf16x2(w[0] as u16, s),
                dequant_bf16x2((w[0] >> 16) as u16, s),
                dequant_bf16x2(w[1] as u16, s),
                dequant_bf16x2((w[1] >> 16) as u16, s),
            ]);
            let high = U32x4::new([
                dequant_bf16x2(w[2] as u16, s),
                dequant_bf16x2((w[2] >> 16) as u16, s),
                dequant_bf16x2(w[3] as u16, s),
                dequant_bf16x2((w[3] >> 16) as u16, s),
            ]);
            let (first, second) = if chunk < FP8_ROW_CHUNKS / 2 {
                ((2 * chunk, low), (2 * chunk + 1, high))
            } else {
                ((2 * chunk + 1, high), (2 * chunk, low))
            };
            // SAFETY: chunks 2 chunk and 2 chunk + 1 of BF16 row key < 64 are inside the array
            // and 16-byte aligned, written by this thread alone (a bijection of tid and j onto
            // rows and chunk pairs). Rows below 32 lie below the staging area; rows from 32 are
            // written after the barrier above, when every staged code has been read.
            unsafe {
                *raw.add(at + chunk_at(key, first.0)).cast::<U32x4>() = first.1;
                *raw.add(at + chunk_at(key, second.0)).cast::<U32x4>() = second.1;
            }
            j += 1;
        }
    }

    /// `attention_prefill_mma_flash` over an FP8 pool: the same blocks, rows and output, each
    /// key and value tile staged as codes and scales and converted into the BF16 kernel's arrays
    /// before the same arithmetic. What is written, and what is ignored (checked before the key
    /// loop by every thread alike), is the BF16 kernel's.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        dynamic_shared = 99360,
        requires = (
            q.len() >= n_rows * heads * head_dim,
            k_cache.len() >= pool_blocks * 16 * kv_heads * head_dim,
            v_cache.len() >= pool_blocks * 16 * kv_heads * head_dim,
            k_scales.len() >= pool_blocks * 16 * kv_heads,
            v_scales.len() >= pool_blocks * 16 * kv_heads,
            out.len() >= n_rows * heads * head_dim
        )
    )]
    pub fn attention_prefill_mma_flash_fp8(
        q: &[Bf16],
        k_cache: &[u8],
        k_scales: &[f32],
        v_cache: &[u8],
        v_scales: &[f32],
        positions: &[u32],
        seq: &[u32],
        tables: &[u32],
        rows: &[u32],
        tiles: &[u32],
        n_rows: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        table_width: u64,
        pool_blocks: u64,
        scale: f32,
        mut out: DisjointSlice<Bf16>,
    ) {
        let (n_rows, heads, kv_heads) = (n_rows as usize, heads as usize, kv_heads as usize);
        let raw = DynamicSharedArray::<u8, 16>::get_raw();
        // SAFETY: the block's dynamic shared memory (SHARED_BYTES_FP8 >= SHARED_BYTES, launch
        // contract); every thread calls it.
        let found = unsafe {
            block_of(
                raw,
                (positions, seq, tables, rows, tiles),
                n_rows,
                heads,
                kv_heads,
                head_dim,
                table_width as usize,
                pool_blocks,
            )
        };
        let Some(block) = found else { return };
        let tid = thread::threadIdx_x() as usize;
        let (lane, w) = (tid % 32, tid / 32);
        let keys = Keys {
            tables,
            first: block.first,
            kv_heads,
            kv: block.kv,
            end: block.end,
        };
        let (k_at, v_at) = ((K_AT, K_SCALES_AT), (V_AT, V_SCALES_AT));
        // SAFETY: after block_of; q's size and alignment as the launch contract and the host
        // check say; the query array is read only after the waits and barriers of the loop.
        unsafe { copy_queries(raw, q, heads, &block, tid) };
        // SAFETY: the table entries up to end were checked by block_of, the codes and scales
        // hold the pool and the codes are 16-byte aligned (launch contract, host check),
        // kv < kv_heads; the arrays are read only after the waits and barriers of the loop.
        unsafe {
            copy_tile(raw, k_at, k_cache, k_scales, &keys, 0, tid);
            copy_tile(raw, v_at, v_cache, v_scales, &keys, 0, tid);
        }
        // SAFETY: after block_of, the whole warp.
        let wr = unsafe { warp_rows(raw, &block, w, lane) };

        // SAFETY: the dynamic shared memory's base, a `.shared` address.
        let base = unsafe { cvta_generic_to_shared_u32(raw) };
        let (q_s, k_s, v_s) = (base + Q_AT as u32, base + K_AT as u32, base + V_AT as u32);
        let q_row = ROW_TILE * (w / 2) + wr.row_base;
        let mut m = [[f32::NEG_INFINITY; 2]; 2];
        let mut l = [[0.0f32; 2]; 2];
        let mut o = [[[0.0f32; 4]; 16]; 2];
        let key_tiles = block.end.div_ceil(KEY_TILE);
        let mut kt = 0usize;
        while kt < key_tiles {
            // The query rows and key tile kt are here (value tile kt may still be in flight):
            // the key tile converted, then the scores.
            // SAFETY: waits for this thread's own groups; every thread converts, converged.
            unsafe {
                cp_async_wait_group(1);
                thread::sync_threads();
                convert(raw, K_AT, K_SCALES_AT, tid);
            }
            thread::sync_threads();
            let live = [
                kt * KEY_TILE < wr.tile_end[0] as usize,
                kt * KEY_TILE < wr.tile_end[1] as usize,
            ];
            let mut a = [[[0u32; 4]; 4]; 2];
            let mut i = 0usize;
            while i < 2 {
                if live[i] {
                    // SAFETY: the whole warp (live is uniform over it), the arrays converted.
                    let s = unsafe { scores(q_s, k_s, q_row + 16 * i, lane) };
                    a[i] = softmax(
                        &s, &mut m[i], &mut l[i], &mut o[i], wr.seen[i], kt, wr.t, scale,
                    );
                }
                i += 1;
            }
            // Every read of key tile kt is done: copy the next one while multiplying by values.
            thread::sync_threads();
            if kt + 1 < key_tiles {
                // SAFETY: as before the loop; the barrier above ended the reads of the array.
                unsafe { copy_tile(raw, k_at, k_cache, k_scales, &keys, kt + 1, tid) };
            } else {
                // SAFETY: an empty group, so the counts of the waits stay the same.
                unsafe { cp_async_commit_group() };
            }
            // SAFETY: waits for this thread's own groups: all but the newest (the next keys);
            // every thread converts, converged.
            unsafe {
                cp_async_wait_group(1);
                thread::sync_threads();
                convert(raw, V_AT, V_SCALES_AT, tid);
            }
            thread::sync_threads();
            let mut i = 0usize;
            while i < 2 {
                if live[i] {
                    // SAFETY: the whole warp, the value tile converted.
                    unsafe { weighted(&mut o[i], &a[i], v_s, lane) };
                }
                i += 1;
            }
            // Every read of value tile kt is done: copy the next one while computing scores.
            thread::sync_threads();
            if kt + 1 < key_tiles {
                // SAFETY: as before the loop; the barrier above ended the reads of the array.
                unsafe { copy_tile(raw, v_at, v_cache, v_scales, &keys, kt + 1, tid) };
            } else {
                // SAFETY: an empty group.
                unsafe { cp_async_commit_group() };
            }
            kt += 1;
        }

        // SAFETY: after block_of and warp_rows, the whole warp; out's size by the launch contract.
        unsafe { write_rows(&mut out, raw, heads, &block, &wr, &l, &o) };
    }
}

/// The FP8 prefill kernel's module, loaded on a device.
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
    /// values). The launch opts in to [`SHARED_BYTES_FP8`] of shared memory a block.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_fp8(
        &self,
        stream: &CudaStream,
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
        let module = &self.fp8.module;
        let config = LaunchConfig1D::new(blocks, THREADS, SHARED_BYTES_FP8 as u32);
        let prepared = module
            .prepare_attention_prefill_mma_flash_fp8(config)
            .map_err(|e| fail(e.to_string()))?;
        crate::launches::record();
        module
            .attention_prefill_mma_flash_fp8(
                stream,
                &prepared,
                q,
                cache.k,
                cache.k_scales,
                cache.v,
                cache.v_scales,
                paged.positions(),
                paged.seq(),
                paged.tables(),
                rows.set().rows(),
                rows.tiles(),
                paged.len() as u64,
                heads as u64,
                kv_heads as u64,
                head_dim as u64,
                paged.table_width() as u64,
                paged.pool_blocks() as u64,
                scale,
                out,
            )
            .map_err(|e| fail(e.to_string()))
    }
}
