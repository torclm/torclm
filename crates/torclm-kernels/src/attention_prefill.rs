//! The tiled prefill attention: causal grouped-query attention for prompt rows, in FP32, with an
//! online softmax over key tiles aligned to absolute positions.
//!
//! It computes what the reference kernel ([`crate::attention`]) computes, for each prompt row at
//! position `p` and query head `h`:
//!
//! ```text
//! score[j] = (q . k[j]) * scale        for j = 0..=p
//! out      = sum_j exp(score[j] - max) * v[j]  /  sum_j exp(score[j] - max)
//! ```
//!
//! but a block takes a tile of up to [`ROW_TILE`] consecutive rows of one request (the
//! [`PrefillRows`] tiles) and one head, and walks the request's keys in tiles of [`KEY_TILE`]
//! positions, `0..64`, `64..128`, ..., aligned to absolute positions, each key tile read once from
//! the pool for the 64 rows. For each key tile, each row keeps a running maximum `m` and running
//! sum `l` in FP32 (the online softmax):
//!
//! ```text
//! m_new = max(m, max of the tile's scores)
//! alpha = exp(m - m_new)              (exactly 1 when the maximum did not grow)
//! p[j]  = exp(score[j] - m_new)       (0 for a key past the row's position)
//! l     = l * alpha + sum of the tile's p      o = o * alpha + sum of the tile's p[j] v[j]
//! ```
//!
//! and the output is `o / l`, rounded to BF16 once. `p` is never rounded to BF16.
//!
//! **Why absolute tiles.** A row's arithmetic depends only on its own position and keys: the
//! key tiles it walks are the same whichever chunk of the prompt it came in, and so are the
//! order of every sum. A key tile past the row's position (the block walks to its latest row) is
//! fully masked: its maximum is `-inf`, so `m` does not grow, `alpha` is 1, every `p` is 0, and
//! the state is left bit for bit as it was (no `-inf - -inf` is ever formed). So a row gets the
//! same bits whether the prompt was prefilled in one step or in chunks starting anywhere
//! (`attention_prefill_chunk_start_invariance`).
//!
//! **The block.** 256 threads as 16 x 16; thread `(ty, tx)` owns rows `ty + 16 i` (`i < 4`) of the
//! tile: their scores against keys `tx + 16 j` (`j < 4`) of each key tile, and their outputs in
//! dimensions `2 (tx + 16 e)` and the next (`e < 4`). Three 16 KiB arrays of shared memory hold
//! the query tile, the key tile then the value tile (each key and value read from the pool once
//! by the block, into registers a phase ahead), and the tile's `p`, FP32. Their rows are 64 words
//! of 32 bits (two BF16 values, or one FP32 `p`); the query and key rows are stored with word `w`
//! at `w ^ (row % 32)`, and `p` with column `j` at `j ^ (16 (row % 2))` (XOR swizzles), so the
//! reads of the inner loops fall in distinct banks.
//!
//! Depth of a score, for `bounds::attention`: [`SCORE_DEPTH`] (each thread accumulates its dot
//! product serially, one FMA per dimension, in increasing order, then multiplies by `scale`).
//! Rescales a weight can go through: [`rescales`].

use cuda_device::vector::U32x4;
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, launch_contract, thread, warp};

use crate::Bf16;
use crate::attention::HEAD_DIM;
use crate::paged::BLOCK_SIZE;
use crate::registry::ModuleInfo;

mod launch;
pub(crate) mod rows;
mod tiles;

use rows::{store_row, tile_row};

pub use launch::AttentionPrefillKernels;
pub(crate) use launch::{check_launch, check_rows};
pub use tiles::{PrefillRows, plan_tiles};

/// Rows of a tile: the most consecutive prompt rows of one request a block takes.
pub const ROW_TILE: usize = 64;

/// Keys of a key tile; key tile `t` holds positions `64 t .. 64 t + 64`.
pub const KEY_TILE: usize = 64;

/// Threads in a block; the kernel's `block = (256, 1, 1)`, kept equal by hand.
pub const THREADS: u32 = 256;

/// The longest chain of rounded FP32 operations in one score: one FMA per dimension, serially
/// (the first is a rounded product), then the multiplication by `scale`.
pub const SCORE_DEPTH: usize = HEAD_DIM + 1;

/// The most times a weight is rescaled after it is computed, at a context of `context` keys:
/// once per later key tile whose scores raise the running maximum, at most one per later tile.
pub fn rescales(context: usize) -> usize {
    context.div_ceil(KEY_TILE).saturating_sub(1)
}

/// 32-bit words of a 128-value BF16 row.
const ROW_WORDS: usize = HEAD_DIM / 2;
/// Words of a 64-row shared array.
const TILE_WORDS: usize = ROW_TILE * ROW_WORDS;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "attention_prefill",
    kernels: &["attention_prefill_tiled"],
};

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

    /// The pool and where one request's keys are in it.
    struct Keys<'a> {
        tables: &'a [u32],
        /// The request's first table entry in `tables`.
        first: usize,
        kv_heads: usize,
        kv: usize,
        /// One past the latest position any valid row of the tile sees.
        end: usize,
    }

    /// Thread `tid`'s share of key tile `kt` of `cache` (`k_cache` or `v_cache`): 16 bytes of
    /// keys `tid / 16 + 16 i`, values `8 (tid % 16) ..`. A key at or past `keys.end` is zeros, never
    /// read.
    ///
    /// # Safety
    /// Every table entry `first .. first + (end - 1) / 16` is inside `tables` and below the pool's
    /// blocks, `cache` holds the pool (`blocks * 16 * kv_heads * 128` values) and starts 16-byte
    /// aligned, and `kv < kv_heads`.
    #[inline(always)]
    unsafe fn load_tile(cache: &[Bf16], keys: &Keys, kt: usize, tid: usize) -> [[u32; 4]; 4] {
        let mut words = [[0u32; 4]; 4];
        let mut i = 0usize;
        while i < 4 {
            let position = kt * KEY_TILE + tid / 16 + 16 * i;
            if position < keys.end {
                // SAFETY: position < end, so the entry is one the caller vouches for; the slot is
                // below blocks * 16, so the 16 bytes at (slot * kv_heads + kv) * 128 + 8 (tid % 16)
                // are inside the pool, and 16-byte aligned (the cache is, the offset is a multiple
                // of 8 values).
                unsafe {
                    let entry = *keys
                        .tables
                        .get_unchecked(keys.first + position / BLOCK_SIZE);
                    let slot = entry as usize * BLOCK_SIZE + position % BLOCK_SIZE;
                    let at = (slot * keys.kv_heads + keys.kv) * HEAD_DIM + 8 * (tid % 16);
                    words[i] = (*cache.as_ptr().add(at).cast::<U32x4>()).to_array();
                }
            }
            i += 1;
        }
        words
    }

    /// Block `b` is head `b % heads` of tile `tiles.len() / 2 - 1 - b / heads` (the latest tiles,
    /// the longest, first). Tile `t` is entries `tiles[2 t] .. + tiles[2 t + 1]` of `rows`, at most
    /// 64 rows of one sequence: the sequence of its first row. Row `r` of the launch is at
    /// `positions[r]` of sequence `seq[r]`, with its keys through the table matrix as in
    /// [`crate::paged`]; `q` and `out` are `[row][head][128]`. Writes the tile's rows of `out` for
    /// head `b % heads`, each value once, rounded to BF16.
    ///
    /// Writes nothing for a row that is not a row of the launch, has another sequence than the
    /// tile's first row, or a position past its table's width; and nothing for the whole tile
    /// when its first row is not a row of the launch, its sequence has no table, or a table entry
    /// a row of the tile reads is not a block of the pool. All of it is checked before the key
    /// loop, by every thread alike.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            q.len() >= n_rows * heads * head_dim,
            k_cache.len() >= pool_blocks * 16 * kv_heads * head_dim,
            v_cache.len() >= pool_blocks * 16 * kv_heads * head_dim,
            out.len() >= n_rows * heads * head_dim
        )
    )]
    pub fn attention_prefill_tiled(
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
        /// The query tile, `[row][word ^ (row % 32)]`.
        static mut Q_S: SharedArray<u32, TILE_WORDS, 16> = SharedArray::UNINIT;
        /// The key tile `[key][word ^ (key % 32)]`, then the value tile `[key][word]`.
        static mut KV_S: SharedArray<u32, TILE_WORDS, 16> = SharedArray::UNINIT;
        /// The tile's weights, `[row][key ^ (16 (row % 2))]`; before the loop, one flag a warp.
        static mut P_S: SharedArray<f32, TILE_WORDS, 16> = SharedArray::UNINIT;

        let (n_rows, heads, kv_heads) = (n_rows as usize, heads as usize, kv_heads as usize);
        let width = table_width as usize;
        if head_dim != 128 || heads == 0 || kv_heads == 0 || heads % kv_heads != 0 || width == 0 {
            return;
        }
        let tid = thread::threadIdx_x() as usize;
        let (ty, tx) = (tid / 16, tid % 16);
        let block = thread::blockIdx_x() as usize;
        let (order, head) = (block / heads, block % heads);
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
        // The tile's sequence is its first row's; its table is entries first..first + width.
        let Some(&row0) = rows.get(start) else { return };
        let Some(&sequence) = seq.get(row0 as usize) else {
            return;
        };
        if row0 as usize >= n_rows || sequence as usize >= tables.len() / width {
            return;
        }
        let first = sequence as usize * width;
        // One past the latest position of a valid row: every thread computes it alike.
        let mut end = 0usize;
        let mut r = 0usize;
        while r < count {
            if let Some((_, p)) = tile_row(rows, positions, seq, n_rows, start, r, sequence, width)
                && p + 1 > end
            {
                end = p + 1;
            }
            r += 1;
        }
        if end == 0 {
            return;
        }
        // Every table entry a row of the tile reads is a block of the pool (entries 0..=(end -
        // 1) / 16 < width), checked by the block together: one flag a warp in P_S.
        let entries = (end - 1) / BLOCK_SIZE + 1;
        let mut bad = false;
        let mut e = tid;
        while e < entries {
            // SAFETY: e < entries <= width, so first + e < first + width <= tables.len().
            bad |= u64::from(unsafe { *tables.get_unchecked(first + e) }) >= pool_blocks;
            e += THREADS as usize;
        }
        let any_bad = warp::ballot_sync(u32::MAX, bad) != 0;
        if warp::lane_id() == 0 {
            // SAFETY: tid / 32 < 8; one lane per warp writes its own slot, read after the barrier.
            unsafe { P_S[tid / 32] = if any_bad { 1.0 } else { 0.0 } };
        }
        thread::sync_threads();
        let mut w = 0usize;
        let mut refused = false;
        while w < 8 {
            // SAFETY: w < 8, written before the barrier above; the next write to P_S is after the
            // first barrier of the key loop, which every thread reaches after this read.
            refused |= unsafe { P_S[w] } != 0.0;
            w += 1;
        }
        if refused {
            return;
        }

        let kv = head / (heads / kv_heads);
        let keys = Keys {
            tables,
            first,
            kv_heads,
            kv,
            end,
        };
        // This thread's rows: their index in the launch and one past their position (0: none).
        // Each row is looked up by its own call with a constant index (not a loop), so the two
        // arrays stay in registers.
        let mine = |i: usize| -> (usize, usize) {
            let r = ty + 16 * i;
            if r < count
                && let Some((row, p)) =
                    tile_row(rows, positions, seq, n_rows, start, r, sequence, width)
            {
                (row, p + 1)
            } else {
                (0, 0)
            }
        };
        // One past each row's position, 32 bits (registers): positions are below u32::MAX.
        let seen = [
            mine(0).1 as u32,
            mine(1).1 as u32,
            mine(2).1 as u32,
            mine(3).1 as u32,
        ];
        // The query tile: thread tid stores row tid / 4, 16-byte chunks tid % 4 + 4 c.
        let qr = tid / 4;
        let q_row = if qr < count {
            tile_row(rows, positions, seq, n_rows, start, qr, sequence, width)
        } else {
            None
        };
        let mut c = tid % 4;
        while c < ROW_WORDS / 4 {
            let mut words = [0u32; 4];
            if let Some((row, _)) = q_row {
                // SAFETY: row < n_rows and head < heads, so the 16 bytes at (row * heads + head) *
                // 128 + 8 c are below n_rows * heads * 128 <= q.len() (launch contract), 16-byte
                // aligned (the host checks q's start; the offset is a multiple of 8 values).
                words = unsafe {
                    (*q.as_ptr()
                        .add((row * heads + head) * HEAD_DIM + 8 * c)
                        .cast::<U32x4>())
                    .to_array()
                };
            }
            let mut k = 0usize;
            while k < 4 {
                // SAFETY: qr < 64 and the swizzled word is below 64: inside Q_S; each (qr, word)
                // is stored by one thread, read only after the loop's first barrier.
                unsafe { Q_S[qr * ROW_WORDS + ((4 * c + k) ^ (qr % 32))] = words[k] };
                k += 1;
            }
            c += 4;
        }

        let mut m = [f32::NEG_INFINITY; 4];
        let mut l = [0.0f32; 4];
        let mut o = [[0.0f32; 8]; 4];
        let key_tiles = end.div_ceil(KEY_TILE);
        // SAFETY: entries 0..=(end - 1) / 16 of the table were checked above to be blocks of the
        // pool and are inside it (end - 1 is a valid row's position, below 16 width); the caches
        // hold the pool and are 16-byte aligned (launch contract, host check); kv < kv_heads.
        let mut held = unsafe { load_tile(k_cache, &keys, 0, tid) };
        let mut kt = 0usize;
        while kt < key_tiles {
            // Every read of the previous tile's KV_S and P_S is done.
            thread::sync_threads();
            let mut i = 0usize;
            while i < 4 {
                let key = tid / 16 + 16 * i;
                let mut k = 0usize;
                while k < 4 {
                    // SAFETY: key < 64, swizzled word < 64: inside KV_S; one thread a word.
                    unsafe {
                        KV_S[key * ROW_WORDS + ((4 * (tid % 16) + k) ^ (key % 32))] = held[i][k]
                    };
                    k += 1;
                }
                i += 1;
            }
            // SAFETY: as for the first key tile.
            held = unsafe { load_tile(v_cache, &keys, kt, tid) };
            thread::sync_threads();

            // Scores: dimension pairs in increasing order, one FMA each.
            let mut s = [[0.0f32; 4]; 4];
            let mut w = 0usize;
            while w < ROW_WORDS {
                let mut qw = [0u32; 4];
                let mut kw = [0u32; 4];
                let mut i = 0usize;
                while i < 4 {
                    let (r, key) = (ty + 16 * i, tx + 16 * i);
                    // SAFETY: r, key < 64 and the swizzled words < 64: inside Q_S and KV_S,
                    // written before the barrier above.
                    unsafe {
                        qw[i] = Q_S[r * ROW_WORDS + (w ^ (r % 32))];
                        kw[i] = KV_S[key * ROW_WORDS + (w ^ (key % 32))];
                    }
                    i += 1;
                }
                let mut i = 0usize;
                while i < 4 {
                    let mut j = 0usize;
                    while j < 4 {
                        s[i][j] = lo(qw[i]).mul_add(lo(kw[j]), s[i][j]);
                        s[i][j] = hi(qw[i]).mul_add(hi(kw[j]), s[i][j]);
                        j += 1;
                    }
                    i += 1;
                }
                w += 1;
            }

            // The online softmax, row by row; the 16 threads of a row are lanes of one warp.
            let mut i = 0usize;
            while i < 4 {
                let mut score = [f32::NEG_INFINITY; 4];
                let mut live = [false; 4];
                let mut top = f32::NEG_INFINITY;
                let mut j = 0usize;
                while j < 4 {
                    live[j] = ((kt * KEY_TILE + tx + 16 * j) as u32) < seen[i];
                    if live[j] {
                        score[j] = s[i][j] * scale;
                    }
                    if score[j] > top {
                        top = score[j];
                    }
                    j += 1;
                }
                let mut lanes = 8u32;
                while lanes > 0 {
                    let other = warp::shuffle_xor_f32(top, lanes);
                    if other > top {
                        top = other;
                    }
                    lanes /= 2;
                }
                let grows = top > m[i];
                let m_new = if grows { top } else { m[i] };
                let alpha = if grows { (m[i] - m_new).exp() } else { 1.0 };
                let mut p = [0.0f32; 4];
                let mut j = 0usize;
                while j < 4 {
                    if live[j] {
                        p[j] = (score[j] - m_new).exp();
                    }
                    j += 1;
                }
                let mut sum = ((p[0] + p[1]) + p[2]) + p[3];
                let mut lanes = 8u32;
                while lanes > 0 {
                    sum += warp::shuffle_xor_f32(sum, lanes);
                    lanes /= 2;
                }
                l[i] = l[i].mul_add(alpha, sum);
                m[i] = m_new;
                let r = ty + 16 * i;
                let mut j = 0usize;
                while j < 4 {
                    // SAFETY: r < 64 and the swizzled column < 64: inside P_S; one thread a slot.
                    unsafe { P_S[r * KEY_TILE + ((tx + 16 * j) ^ (16 * (r % 2)))] = p[j] };
                    j += 1;
                }
                let mut d = 0usize;
                while d < 8 {
                    o[i][d] *= alpha;
                    d += 1;
                }
                i += 1;
            }
            // Every read of the key tile is done, and every p is stored.
            thread::sync_threads();
            let mut i = 0usize;
            while i < 4 {
                let key = tid / 16 + 16 * i;
                let mut k = 0usize;
                while k < 4 {
                    // SAFETY: key < 64, word < 64: inside KV_S; one thread a word.
                    unsafe { KV_S[key * ROW_WORDS + 4 * (tid % 16) + k] = held[i][k] };
                    k += 1;
                }
                i += 1;
            }
            if kt + 1 < key_tiles {
                // SAFETY: as for the first key tile.
                held = unsafe { load_tile(k_cache, &keys, kt + 1, tid) };
            }
            thread::sync_threads();

            // Weighted values, keys in increasing order; a key past every row's position has
            // p = 0 for all of them and is skipped.
            let live = if end - kt * KEY_TILE < KEY_TILE {
                end - kt * KEY_TILE
            } else {
                KEY_TILE
            };
            let mut j = 0usize;
            while j < live {
                let mut pr = [0.0f32; 4];
                let mut vw = [0u32; 4];
                let mut i = 0usize;
                while i < 4 {
                    let r = ty + 16 * i;
                    // SAFETY: r, j < 64, the swizzled column and the word < 64: inside P_S and
                    // KV_S, written before the barrier above.
                    unsafe {
                        pr[i] = P_S[r * KEY_TILE + (j ^ (16 * (r % 2)))];
                        vw[i] = KV_S[j * ROW_WORDS + tx + 16 * i];
                    }
                    i += 1;
                }
                let mut i = 0usize;
                while i < 4 {
                    let mut e = 0usize;
                    while e < 4 {
                        o[i][2 * e] = pr[i].mul_add(lo(vw[e]), o[i][2 * e]);
                        o[i][2 * e + 1] = pr[i].mul_add(hi(vw[e]), o[i][2 * e + 1]);
                        e += 1;
                    }
                    i += 1;
                }
                j += 1;
            }
            kt += 1;
        }

        // One call a row with a constant index (not a loop), so `o` stays in registers. The row's
        // index is looked up again here rather than kept through the key loop (registers).
        let (r0, r1, r2, r3) = (mine(0), mine(1), mine(2), mine(3));
        // SAFETY: for each call, the row is below n_rows when it is seen (tile_row), and head <
        // heads.
        unsafe {
            store_row(
                &mut out,
                (r0.0 * heads + head) * HEAD_DIM,
                tx,
                r0.1,
                o[0],
                l[0],
            );
            store_row(
                &mut out,
                (r1.0 * heads + head) * HEAD_DIM,
                tx,
                r1.1,
                o[1],
                l[1],
            );
            store_row(
                &mut out,
                (r2.0 * heads + head) * HEAD_DIM,
                tx,
                r2.1,
                o[2],
                l[2],
            );
            store_row(
                &mut out,
                (r3.0 * heads + head) * HEAD_DIM,
                tx,
                r3.1,
                o[3],
                l[3],
            );
        }
    }
}
