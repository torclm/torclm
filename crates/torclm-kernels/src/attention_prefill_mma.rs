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

use cuda_device::async_copy::{cp_async_cg_zfill_16, cp_async_commit_group, cp_async_wait_group};
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::wmma::{ldmatrix_x4_shared_u32, ldmatrix_x4_trans_shared_u32};
use cuda_device::{
    DisjointSlice, DynamicSharedArray, cuda_module, kernel, launch_contract, thread, warp,
};

use crate::Bf16;
use crate::attention::HEAD_DIM;
use crate::attention_prefill::rows::tile_row;
use crate::mma_tile;
use crate::paged::BLOCK_SIZE;
use crate::registry::ModuleInfo;

mod fp8;
mod launch;
mod layout;

use layout::*;

pub use crate::attention_prefill::{KEY_TILE, ROW_TILE};
pub use launch::AttentionPrefillMmaKernels;
pub use layout::{HEAD_GROUP, SHARED_BYTES, THREADS, grid};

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
    kernels: &["attention_prefill_mma_flash"],
};

#[cuda_module]
mod kernels {
    use super::*;

    /// Two FP32 values as one word of two BF16 values (the lower one in the low half), each
    /// rounded to nearest, ties to even.
    #[inline(always)]
    fn pack(lo: f32, hi: f32) -> u32 {
        u32::from(Bf16::from_f32(lo).to_bits()) | (u32::from(Bf16::from_f32(hi).to_bits()) << 16)
    }

    /// The scores `Q . K^T` of the MMA tile of 16 query rows starting at row `q_row` of the
    /// query array, against the 64 keys of the key tile: eight `16 x 8` accumulators, keys `8 n
    /// ..` in `s[n]`, dimensions in steps of 16, ascending.
    ///
    /// # Safety
    /// Called by the whole warp, converged; `q` and `k` are the `.shared` addresses of the query
    /// and key arrays, whose copies have landed and been followed by a barrier.
    #[inline(always)]
    unsafe fn scores(q: u32, k: u32, q_row: usize, lane: usize) -> [[f32; 4]; 8] {
        let mut s = [[0.0f32; 4]; 8];
        let mut kk = 0usize;
        while kk < HEAD_DIM / mma_tile::MMA_K {
            let chunk = 2 * kk + lane / 16;
            // SAFETY: rows q_row + 15 < 256 and keys 16 np + 15 < 64 are inside their arrays;
            // the caller's contract for the rest.
            unsafe {
                let a = ldmatrix_x4_shared_u32(q + chunk_at(q_row + lane % 16, chunk) as u32);
                let mut np = 0usize;
                while np < 4 {
                    let b = ldmatrix_x4_shared_u32(k + chunk_at(16 * np + lane % 16, chunk) as u32);
                    s[2 * np] = mma_tile::mma(s[2 * np], a, [b[0], b[2]]);
                    s[2 * np + 1] = mma_tile::mma(s[2 * np + 1], a, [b[1], b[3]]);
                    np += 1;
                }
            }
            kk += 1;
        }
        s
    }

    /// The online softmax of one MMA tile over key tile `kt`: for the lane's two rows (`g` and
    /// `g + 8`, `h = 0, 1`, one past their positions in `seen`), masks, rescales `m`, `l` and
    /// `o`, and returns the weights rounded to BF16 as the `A` fragments of `p . v` (four steps of
    /// 16 keys). Lane `t = lane % 4` holds keys `8 n + 2 t` and the next of each `s[n]`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn softmax(
        s: &[[f32; 4]; 8],
        m: &mut [f32; 2],
        l: &mut [f32; 2],
        o: &mut [[f32; 4]; 16],
        seen: [u32; 2],
        kt: usize,
        t: usize,
        scale: f32,
    ) -> [[u32; 4]; 4] {
        let mut a = [[0u32; 4]; 4];
        let mut h = 0usize;
        while h < 2 {
            let mut score = [[f32::NEG_INFINITY; 2]; 8];
            let mut live = [[false; 2]; 8];
            let mut top = f32::NEG_INFINITY;
            let mut n = 0usize;
            while n < 8 {
                let mut e = 0usize;
                while e < 2 {
                    live[n][e] = ((kt * KEY_TILE + 8 * n + 2 * t + e) as u32) < seen[h];
                    if live[n][e] {
                        score[n][e] = s[n][2 * h + e] * scale;
                    }
                    if score[n][e] > top {
                        top = score[n][e];
                    }
                    e += 1;
                }
                n += 1;
            }
            // The row's four lanes are lanes 4 g .. 4 g + 3.
            let other = warp::shuffle_xor_f32(top, 1);
            top = if other > top { other } else { top };
            let other = warp::shuffle_xor_f32(top, 2);
            top = if other > top { other } else { top };
            let grows = top > m[h];
            let m_new = if grows { top } else { m[h] };
            let alpha = if grows { (m[h] - m_new).exp() } else { 1.0 };
            let mut p = [[0.0f32; 2]; 8];
            let mut sum = 0.0f32;
            let mut n = 0usize;
            while n < 8 {
                let mut e = 0usize;
                while e < 2 {
                    if live[n][e] {
                        p[n][e] = (score[n][e] - m_new).exp();
                    }
                    sum += p[n][e];
                    e += 1;
                }
                n += 1;
            }
            l[h] = l[h].mul_add(alpha, sum);
            m[h] = m_new;
            let mut d = 0usize;
            while d < 16 {
                o[d][2 * h] *= alpha;
                o[d][2 * h + 1] *= alpha;
                d += 1;
            }
            let mut kk = 0usize;
            while kk < 4 {
                a[kk][h] = pack(p[2 * kk][0], p[2 * kk][1]);
                a[kk][2 + h] = pack(p[2 * kk + 1][0], p[2 * kk + 1][1]);
                kk += 1;
            }
            h += 1;
        }
        a
    }

    /// `o += p . v` for one MMA tile: four steps of 16 keys, ascending, each into the sixteen
    /// `16 x 8` accumulators of the 128 dimensions. Lane `l` points `ldmatrix.trans` at key
    /// `16 kk + l % 8 + 8 ((l / 8) % 2)`, chunk `2 dp + l / 16`: registers 0 and 1 are the `B`
    /// fragment of dimensions `16 dp ..`, 2 and 3 of `16 dp + 8 ..`.
    ///
    /// # Safety
    /// Called by the whole warp, converged; `v` is the `.shared` address of the value array,
    /// whose copies have landed and been followed by a barrier.
    #[inline(always)]
    unsafe fn weighted(o: &mut [[f32; 4]; 16], a: &[[u32; 4]; 4], v: u32, lane: usize) {
        let mut kk = 0usize;
        while kk < KEY_TILE / mma_tile::MMA_K {
            let key = 16 * kk + lane % 8 + 8 * ((lane / 8) % 2);
            let mut dp = 0usize;
            while dp < 8 {
                // SAFETY: key < 64 and chunk < 16 are inside the value array; the caller's
                // contract for the rest.
                unsafe {
                    let b =
                        ldmatrix_x4_trans_shared_u32(v + chunk_at(key, 2 * dp + lane / 16) as u32);
                    o[2 * dp] = mma_tile::mma(o[2 * dp], a[kk], [b[0], b[1]]);
                    o[2 * dp + 1] = mma_tile::mma(o[2 * dp + 1], a[kk], [b[2], b[3]]);
                }
                dp += 1;
            }
            kk += 1;
        }
    }

    /// Where one request's keys are, and the block's share of the pool.
    struct Keys<'a> {
        tables: &'a [u32],
        /// The request's first table entry in `tables`.
        first: usize,
        kv_heads: usize,
        kv: usize,
        /// One past the latest position any valid row of the tile sees.
        end: usize,
    }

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
                    let entry = *keys
                        .tables
                        .get_unchecked(keys.first + position / BLOCK_SIZE);
                    let slot = entry as usize * BLOCK_SIZE + position % BLOCK_SIZE;
                    cache
                        .as_ptr()
                        .add((slot * keys.kv_heads + keys.kv) * HEAD_DIM + 8 * chunk)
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
        let width = table_width as usize;
        if head_dim != 128 || heads == 0 || kv_heads == 0 || heads % kv_heads != 0 || width == 0 {
            return;
        }
        let tid = thread::threadIdx_x() as usize;
        let (lane, w) = (tid % 32, tid / 32);
        let group = heads / kv_heads;
        let quads = group.div_ceil(HEAD_GROUP);
        let block = thread::blockIdx_x() as usize;
        let (order, kv, quad) = (
            block / (kv_heads * quads),
            block / quads % kv_heads,
            block % quads,
        );
        let n_tiles = tiles.len() / 2;
        if order >= n_tiles {
            return;
        }
        let tile = n_tiles - 1 - order;
        // SAFETY: tile < n_tiles = tiles.len() / 2, so 2 tile + 1 < tiles.len().
        let (start, count) = unsafe {
            (
                *tiles.get_unchecked(2 * tile) as usize,
                *tiles.get_unchecked(2 * tile + 1) as usize,
            )
        };
        if count == 0 || count > ROW_TILE || start > rows.len() || count > rows.len() - start {
            return;
        }
        let Some(&row0) = rows.get(start) else { return };
        let Some(&sequence) = seq.get(row0 as usize) else {
            return;
        };
        if row0 as usize >= n_rows || sequence as usize >= tables.len() / width {
            return;
        }
        let first = sequence as usize * width;
        let raw = DynamicSharedArray::<u8, 16>::get_raw();
        let rows_s = raw.wrapping_add(ROWS_AT).cast::<u32>();
        let seen_s = raw.wrapping_add(SEEN_AT).cast::<u32>();
        let flags_s = raw.wrapping_add(FLAGS_AT).cast::<u32>();
        // The tile's rows, once: their launch row and one past their position.
        if tid < ROW_TILE {
            let found = if tid < count {
                tile_row(rows, positions, seq, n_rows, start, tid, sequence, width)
            } else {
                None
            };
            let (row, seen) = found.map_or((u32::MAX, 0), |(r, p)| (r as u32, p as u32 + 1));
            // SAFETY: tid < 64 slots of each array; read after the barrier below.
            unsafe {
                *rows_s.add(tid) = row;
                *seen_s.add(tid) = seen;
            }
        }
        thread::sync_threads();
        let mut end = 0usize;
        let mut r = 0usize;
        while r < ROW_TILE {
            // SAFETY: r < 64, written before the barrier above.
            end = end.max(unsafe { *seen_s.add(r) } as usize);
            r += 1;
        }
        if end == 0 {
            return;
        }
        // Every table entry a row of the tile reads is a block of the pool, checked by the block
        // together: one flag a warp.
        let entries = (end - 1) / BLOCK_SIZE + 1;
        let mut bad = false;
        let mut e = tid;
        while e < entries {
            // SAFETY: e < entries <= width (end - 1 is a valid row's position, below 16 width),
            // so first + e < first + width <= tables.len().
            bad |= u64::from(unsafe { *tables.get_unchecked(first + e) }) >= pool_blocks;
            e += THREADS as usize;
        }
        let any_bad = warp::ballot_sync(u32::MAX, bad) != 0;
        if lane == 0 {
            // SAFETY: w < 8 flags; read after the barrier below, never written again.
            unsafe { *flags_s.add(w) = u32::from(any_bad) };
        }
        thread::sync_threads();
        let mut refused = 0u32;
        let mut f = 0usize;
        while f < WARPS {
            // SAFETY: f < 8, written before the barrier above.
            refused |= unsafe { *flags_s.add(f) };
            f += 1;
        }
        if refused != 0 {
            return;
        }

        let keys = Keys {
            tables,
            first,
            kv_heads,
            kv,
            end,
        };
        // The group's query rows, head-major: thread tid copies chunks tid + 256 j.
        let mut j = 0usize;
        while j < Q_ROWS * ROW_CHUNKS / THREADS as usize {
            let c = tid + THREADS as usize * j;
            let (qv, chunk) = (c / ROW_CHUNKS, c % ROW_CHUNKS);
            let in_group = quad * HEAD_GROUP + qv / ROW_TILE;
            // SAFETY: qv % 64 < 64 slots, written before the barriers above.
            let row = unsafe { *rows_s.add(qv % ROW_TILE) };
            let valid = row != u32::MAX && in_group < group;
            // SAFETY: a valid row is below n_rows and its head below heads, so the 16 bytes at
            // (row * heads + head) * 128 + 8 chunk are inside q (launch contract) and 16-byte
            // aligned (host check); otherwise 0 bytes are read and zeros written. The destination
            // is inside the query array (qv < 256).
            unsafe {
                let from = if valid {
                    q.as_ptr()
                        .add((row as usize * heads + kv * group + in_group) * HEAD_DIM + 8 * chunk)
                } else {
                    q.as_ptr()
                };
                cp_async_cg_zfill_16(
                    raw.add(Q_AT + chunk_at(qv, chunk)).cast::<u32>(),
                    from.cast::<u8>(),
                    if valid { 16 } else { 0 },
                );
            }
            j += 1;
        }
        // SAFETY: the table entries up to end were checked above, the caches hold the pool and
        // are 16-byte aligned (launch contract, host check), kv < kv_heads; the arrays are
        // read only after the waits and barriers of the loop.
        unsafe {
            copy_tile(raw, K_AT, k_cache, &keys, 0, tid);
            copy_tile(raw, V_AT, v_cache, &keys, 0, tid);
        }

        // This warp's head and rows; a head past the group sees nothing.
        let in_group = quad * HEAD_GROUP + w / 2;
        let row_base = 32 * (w % 2);
        let (g, t) = (lane / 4, lane % 4);
        let seen_of = |i: usize| -> u32 {
            // SAFETY: i < 64, written before the barriers above.
            let s = unsafe { *seen_s.add(row_base + i) };
            if in_group < group { s } else { 0 }
        };
        let seen = [
            [seen_of(g), seen_of(g + 8)],
            [seen_of(16 + g), seen_of(16 + g + 8)],
        ];
        // One past the latest position of each MMA tile's rows, over the warp.
        let mut tile_end = [seen[0][0].max(seen[0][1]), seen[1][0].max(seen[1][1])];
        let mut i = 0usize;
        while i < 2 {
            let mut mask = 4u32;
            while mask < 32 {
                tile_end[i] = tile_end[i].max(warp::shuffle_xor(tile_end[i], mask));
                mask *= 2;
            }
            i += 1;
        }

        // SAFETY: the dynamic shared memory's base, a `.shared` address.
        let base = unsafe { cvta_generic_to_shared_u32(raw) };
        let (q_s, k_s, v_s) = (base + Q_AT as u32, base + K_AT as u32, base + V_AT as u32);
        let q_row = ROW_TILE * (w / 2) + row_base;
        let mut m = [[f32::NEG_INFINITY; 2]; 2];
        let mut l = [[0.0f32; 2]; 2];
        let mut o = [[[0.0f32; 4]; 16]; 2];
        let key_tiles = end.div_ceil(KEY_TILE);
        let mut kt = 0usize;
        while kt < key_tiles {
            // The query rows and key tile kt are here (value tile kt may still be in flight).
            // SAFETY: waits for this thread's own groups.
            unsafe { cp_async_wait_group(1) };
            thread::sync_threads();
            let live = [
                kt * KEY_TILE < tile_end[0] as usize,
                kt * KEY_TILE < tile_end[1] as usize,
            ];
            let mut a = [[[0u32; 4]; 4]; 2];
            let mut i = 0usize;
            while i < 2 {
                if live[i] {
                    // SAFETY: the whole warp (live is uniform over it), the arrays waited for.
                    let s = unsafe { scores(q_s, k_s, q_row + 16 * i, lane) };
                    a[i] = softmax(&s, &mut m[i], &mut l[i], &mut o[i], seen[i], kt, t, scale);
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

        // Each row's sum over its four lanes, in one order for all of them, then the output.
        let head = kv * group + in_group;
        let mut i = 0usize;
        while i < 2 {
            let mut h = 0usize;
            while h < 2 {
                let mut sum = l[i][h] + warp::shuffle_xor_f32(l[i][h], 1);
                sum += warp::shuffle_xor_f32(sum, 2);
                let r = row_base + 16 * i + g + 8 * h;
                if seen[i][h] > 0 {
                    // SAFETY: r < 64, written before the barriers above.
                    let row = unsafe { *rows_s.add(r) } as usize;
                    let at = (row * heads + head) * HEAD_DIM + 2 * t;
                    let mut n = 0usize;
                    while n < 16 {
                        // `+ 0.0` turns a zero's sign positive, so it never depends on masked keys.
                        let (x, y) = (o[i][n][2 * h] / sum + 0.0, o[i][n][2 * h + 1] / sum + 0.0);
                        // SAFETY: a seen row is below n_rows and head below heads, so at + 8 n + 1
                        // < n_rows * heads * 128 <= out.len() (launch contract); rows of a row set
                        // are distinct, heads of the blocks of a tile are distinct, and each
                        // (lane, n, h) owns its two values, so no two writes share a slot.
                        unsafe {
                            *out.get_unchecked_mut(at + 8 * n) = Bf16::from_f32(x);
                            *out.get_unchecked_mut(at + 8 * n + 1) = Bf16::from_f32(y);
                        }
                        n += 1;
                    }
                }
                h += 1;
            }
            i += 1;
        }
    }
}
