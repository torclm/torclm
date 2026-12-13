//! The tensor-core prefill attention: causal grouped-query attention for prompt rows with the
//! structure of FlashAttention-2 (Dao, 2023) on `mma.sync.m16n8k16` BF16, the weights `p` rounded
//! to BF16 before they multiply the values. It computes what the tiled kernel
//! ([`crate::attention_prefill`]) computes, faster and with one more rounding; that kernel stays
//! as the exact path (`--exact`) and as the readable reference of the online softmax.
//!
//! **The block** takes a tile of up to [`ROW_TILE`] prompt rows of one request (the
//! [`PrefillRows`](crate::attention_prefill::PrefillRows) tiles) for [`HEAD_GROUP`] query heads
//! of one key/value head, so each key and value tile is read once for all of them (grouped-query
//! attention packed into the MMA's rows). It walks the request's keys in tiles of [`KEY_TILE`]
//! positions aligned to absolute positions, `0..64`, `64..128`, ..., gathered from the pool
//! through the block table in 16-byte `cp.async` copies. Eight warps: warp `w` holds head
//! `w / 2` of the group, rows `32 (w % 2) ..` of the tile, as two MMA tiles of 16 rows. For each
//! key tile and each of its MMA tiles a warp computes
//!
//! ```text
//! S     = Q . K^T            on the tensor cores, FP32 accumulation, dimensions ascending
//! s     = S * scale          (masked: a key past the row's position is -inf)
//! m_new = max(m, max of the row's s)          alpha = exp(m - m_new)   (exactly 1 if m stays)
//! p     = exp(s - m_new)     in FP32           l = l * alpha + sum of the tile's p   (FP32)
//! O     = O * alpha + bf16(p) . V             on the tensor cores, V through ldmatrix.trans
//! ```
//!
//! and writes `O / l`, rounded to BF16 once. Only `p` is rounded before the second product; the
//! sum `l` takes the FP32 `p`. Shared memory (dynamic, [`SHARED_BYTES`]): the group's query rows,
//! one key tile and one value tile; the next key tile is copied while the warps multiply by the
//! values, and the next value tile while they compute the scores.
//!
//! **What a row's bits depend on.** Only its own position, query and keys: key tiles are at
//! absolute positions, every sum is in a fixed order (dimensions, then key tiles, then keys), an
//! MMA's output row takes products of that row only, and a row's maximum and sum are reduced
//! over the four lanes that hold it, in a fixed order. A key tile past a row's position is a
//! no-op for it (its maximum is `-inf`, `alpha` is 1, every `p` is 0, and the MMA adds exact
//! zeros), and an MMA tile whose rows are all before a key tile skips it. So a row gets the same
//! bits whatever chunk of the prompt it came in (`attention_prefill_mma_chunk_start_invariance`).
//!
//! Error bound: `bounds::attention_mma` with [`SCORE_DEPTH`], [`sum_depth`] and [`rescales`].
//!
//! **Over an FP8 pool** (0.4.0, [`AttentionPrefillMmaKernels::attention_fp8`]),
//! `attention_prefill_mma_flash_fp8` stages each tile's codes and scales instead and converts
//! them, once a tile, into the same BF16 arrays; from there it is this kernel (the device code
//! both share is in `tile.rs`), so its bits are this kernel's on the dequantized pool.

use cuda_device::async_copy::{cp_async_cg_zfill_16, cp_async_commit_group, cp_async_wait_group};
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, cuda_module, kernel, launch_contract, thread,
};

use crate::Bf16;
use crate::attention::HEAD_DIM;
use crate::registry::ModuleInfo;

mod fp8;
mod launch;
mod layout;
mod tile;

use layout::*;
use tile::{Keys, block_of, copy_queries, scores, softmax, warp_rows, weighted, write_rows};

pub use crate::attention_prefill::{KEY_TILE, ROW_TILE};
pub use launch::AttentionPrefillMmaKernels;
pub use layout::{HEAD_GROUP, SHARED_BYTES, SHARED_BYTES_FP8, THREADS, grid};

/// The longest chain of rounded operations in one score, for `bounds::attention_mma`: the MMAs
/// over the 128 dimensions (truncating), then the multiplication by `scale`.
pub const SCORE_DEPTH: usize = HEAD_DIM + 1;

/// The most times a weight is rescaled after it is computed, at a context of `context` keys:
/// once per later key tile, as in the tiled kernel.
pub fn rescales(context: usize) -> usize {
    context.div_ceil(KEY_TILE).saturating_sub(1)
}

/// The accumulation depth of an output at a context of `context` keys, for
/// `bounds::attention_mma`: every key of the key tiles that hold a visible key (the MMAs add a
/// tile's 64 products, masked ones as exact zeros), plus the rescales of the accumulator. The
/// weight sum's chain is shorter: 16 additions and one fused multiply-add a lane and tile, then
/// two additions across the lanes.
pub fn sum_depth(context: usize) -> usize {
    context.div_ceil(KEY_TILE) * KEY_TILE + rescales(context)
}

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "attention_prefill_mma",
    kernels: &[
        "attention_prefill_mma_flash",
        "attention_prefill_mma_flash_fp8",
    ],
};

#[cuda_module]
mod kernels {
    use super::*;

    /// Starts the copies of key tile `kt` of `cache` into the array at byte `at` of the shared
    /// memory `raw` (thread `tid`: keys `tid / 16 + 16 j`, chunk `tid % 16`), zeros for a key at
    /// or past `keys.end`, then commits them as one group.
    ///
    /// # Safety
    /// Every table entry `first .. first + (end - 1) / 16` is inside `tables` and below the pool's
    /// blocks, `cache` holds the pool and starts 16-byte aligned, `kv < kv_heads`; nothing reads
    /// the array before the group is waited for and a barrier follows, and every read of what
    /// it held before is behind a barrier.
    #[inline(always)]
    unsafe fn copy_tile(
        raw: *mut u8,
        at: usize,
        cache: &[Bf16],
        keys: &Keys,
        kt: usize,
        tid: usize,
    ) {
        let mut j = 0usize;
        while j < 4 {
            let (key, chunk) = (tid / ROW_CHUNKS + 16 * j, tid % ROW_CHUNKS);
            let position = kt * KEY_TILE + key;
            let valid = position < keys.end;
            // SAFETY: a valid position's entry is one the caller vouches for, its slot is below
            // blocks * 16, so the 16 bytes at (slot * kv_heads + kv) * 128 + 8 chunk are inside
            // the pool and 16-byte aligned; past the end, 0 bytes are read from the cache's start
            // and the 16 bytes are zeros. The destination is inside the array (key < 64).
            unsafe {
                let from = if valid {
                    cache
                        .as_ptr()
                        .add(keys.row_of(position) * HEAD_DIM + 8 * chunk)
                } else {
                    cache.as_ptr()
                };
                cp_async_cg_zfill_16(
                    raw.add(at + chunk_at(key, chunk)).cast::<u32>(),
                    from.cast::<u8>(),
                    if valid { 16 } else { 0 },
                );
            }
            j += 1;
        }
        // SAFETY: commits this thread's own copies.
        unsafe { cp_async_commit_group() };
    }

    /// Block `b` is key/value head `(b / quads) % kv_heads`, head group `b % quads` (`quads` =
    /// `ceil(heads / kv_heads / 4)`), of tile `tiles.len() / 2 - 1 - b / (kv_heads * quads)`
    /// (the latest tiles, the longest, first). Tiles, rows, tables, `q` and `out` are as for
    /// `attention_prefill_tiled`, and so is what is written: the tile's valid rows of `out` for
    /// the group's heads, each value once, rounded to BF16; nothing for a row or a tile the tiled
    /// kernel ignores, checked before the key loop by every thread alike.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        dynamic_shared = 98848,
        requires = (
            q.len() >= n_rows * heads * head_dim,
            k_cache.len() >= pool_blocks * 16 * kv_heads * head_dim,
            v_cache.len() >= pool_blocks * 16 * kv_heads * head_dim,
            out.len() >= n_rows * heads * head_dim
        )
    )]
    pub fn attention_prefill_mma_flash(
        q: &[Bf16],
        k_cache: &[Bf16],
        v_cache: &[Bf16],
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
        // SAFETY: the block's dynamic shared memory (SHARED_BYTES, launch contract); every
        // thread calls it.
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
        // SAFETY: after block_of; q's size and alignment as the launch contract and the host
        // check say; the query array is read only after the waits and barriers of the loop.
        unsafe { copy_queries(raw, q, heads, &block, tid) };
        // SAFETY: the table entries up to end were checked by block_of, the caches hold the pool
        // and are 16-byte aligned (launch contract, host check), kv < kv_heads; the arrays are
        // read only after the waits and barriers of the loop.
        unsafe {
            copy_tile(raw, K_AT, k_cache, &keys, 0, tid);
            copy_tile(raw, V_AT, v_cache, &keys, 0, tid);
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
            // The query rows and key tile kt are here (value tile kt may still be in flight).
            // SAFETY: waits for this thread's own groups.
            unsafe { cp_async_wait_group(1) };
            thread::sync_threads();
            let live = [
                kt * KEY_TILE < wr.tile_end[0] as usize,
                kt * KEY_TILE < wr.tile_end[1] as usize,
            ];
            let mut a = [[[0u32; 4]; 4]; 2];
            let mut i = 0usize;
            while i < 2 {
                if live[i] {
                    // SAFETY: the whole warp (live is uniform over it), the arrays waited for.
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
                unsafe { copy_tile(raw, K_AT, k_cache, &keys, kt + 1, tid) };
            } else {
                // SAFETY: an empty group, so the counts of the waits stay the same.
                unsafe { cp_async_commit_group() };
            }
            // SAFETY: waits for this thread's own groups: all but the newest (the next keys).
            unsafe { cp_async_wait_group(1) };
            thread::sync_threads();
            let mut i = 0usize;
            while i < 2 {
                if live[i] {
                    // SAFETY: the whole warp, the value tile waited for.
                    unsafe { weighted(&mut o[i], &a[i], v_s, lane) };
                }
                i += 1;
            }
            // Every read of value tile kt is done: copy the next one while computing scores.
            thread::sync_threads();
            if kt + 1 < key_tiles {
                // SAFETY: as before the loop; the barrier above ended the reads of the array.
                unsafe { copy_tile(raw, V_AT, v_cache, &keys, kt + 1, tid) };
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
