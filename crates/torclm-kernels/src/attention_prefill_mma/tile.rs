//! The device code the two tensor-core prefill kernels share (`attention_prefill_mma_flash` over
//! a BF16 pool, `attention_prefill_mma_flash_fp8` over an FP8 one): a block's prologue (its tile,
//! its key/value head, the table check), the copy of the group's queries, the scores, the online
//! softmax, the product with the values and the write of the output. Only how a key or value tile
//! reaches its BF16 array differs between the kernels, so every operation on the arrays, and the
//! order of every sum, is the same code. No kernel here.

use cuda_device::DisjointSlice;
use cuda_device::async_copy::cp_async_cg_zfill_16;
use cuda_device::wmma::{ldmatrix_x4_shared_u32, ldmatrix_x4_trans_shared_u32};
use cuda_device::{thread, warp};

use super::layout::*;
use crate::Bf16;
use crate::attention::HEAD_DIM;
use crate::attention_prefill::rows::tile_row;
use crate::attention_prefill::{KEY_TILE, ROW_TILE};
use crate::mma_tile;
use crate::paged::BLOCK_SIZE;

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
pub(super) unsafe fn scores(q: u32, k: u32, q_row: usize, lane: usize) -> [[f32; 4]; 8] {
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
pub(super) fn softmax(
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
pub(super) unsafe fn weighted(o: &mut [[f32; 4]; 16], a: &[[u32; 4]; 4], v: u32, lane: usize) {
    let mut kk = 0usize;
    while kk < KEY_TILE / mma_tile::MMA_K {
        let key = 16 * kk + lane % 8 + 8 * ((lane / 8) % 2);
        let mut dp = 0usize;
        while dp < 8 {
            // SAFETY: key < 64 and chunk < 16 are inside the value array; the caller's
            // contract for the rest.
            unsafe {
                let b = ldmatrix_x4_trans_shared_u32(v + chunk_at(key, 2 * dp + lane / 16) as u32);
                o[2 * dp] = mma_tile::mma(o[2 * dp], a[kk], [b[0], b[1]]);
                o[2 * dp + 1] = mma_tile::mma(o[2 * dp + 1], a[kk], [b[2], b[3]]);
            }
            dp += 1;
        }
        kk += 1;
    }
}

/// Where one request's keys are, and the block's share of the pool.
pub(super) struct Keys<'a> {
    pub(super) tables: &'a [u32],
    /// The request's first table entry in `tables`.
    pub(super) first: usize,
    pub(super) kv_heads: usize,
    pub(super) kv: usize,
    /// One past the latest position any valid row of the tile sees.
    pub(super) end: usize,
}

impl Keys<'_> {
    /// The pool row (`slot · kv_heads + kv`) of `position`, which must be below `end`.
    ///
    /// # Safety
    /// Every table entry `first .. first + (end - 1) / 16` is inside `tables` (the prologue's
    /// check, [`block_of`]).
    #[inline(always)]
    pub(super) unsafe fn row_of(&self, position: usize) -> usize {
        // SAFETY: position < end, so its entry is one the caller vouches for.
        let entry = unsafe {
            *self
                .tables
                .get_unchecked(self.first + position / BLOCK_SIZE)
        };
        (entry as usize * BLOCK_SIZE + position % BLOCK_SIZE) * self.kv_heads + self.kv
    }
}

/// A launch's row arrays, as both kernels take them: `positions`, `seq`, `tables`, `rows`,
/// `tiles`.
pub(super) type RowArrays<'a> = (&'a [u32], &'a [u32], &'a [u32], &'a [u32], &'a [u32]);

/// What a block works on, as its prologue ([`block_of`]) found it.
pub(super) struct Block {
    /// The key/value head.
    pub(super) kv: usize,
    /// The block's group of [`HEAD_GROUP`] query heads among the key/value head's.
    pub(super) quad: usize,
    /// Query heads a key/value head (`heads / kv_heads`).
    pub(super) group: usize,
    /// The request's first table entry in `tables`.
    pub(super) first: usize,
    /// One past the latest position any valid row of the tile sees (positive).
    pub(super) end: usize,
}

/// The prologue of both kernels, run by every thread of the block alike. Block `b` is key/value
/// head `(b / quads) % kv_heads`, head group `b % quads` (`quads` = `ceil(heads / kv_heads /
/// 4)`), of tile `tiles.len() / 2 - 1 - b / (kv_heads * quads)` (the latest tiles, the longest,
/// first). Writes the tile's rows (their launch row, `u32::MAX` when not one) and one past their
/// positions (0 when not one) into the shared arrays at `ROWS_AT` and `SEEN_AT` of `raw`, and
/// checks that every table entry a row reads is a block of the pool (a flag a warp at
/// `FLAGS_AT`). `None`, the same for every thread, when the block has nothing to write: a shape
/// the kernels do not serve, a tile past the launch's or malformed, a sequence without a table,
/// no valid row, or a table entry outside the pool.
///
/// # Safety
/// `raw` is the block's dynamic shared memory, of at least the BF16 kernel's
/// [`SHARED_BYTES`] bytes; every thread of the block calls this, converged.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
// `%` as in every kernel: device code keeps to the operators (`is_multiple_of` is host code's).
#[allow(clippy::manual_is_multiple_of)]
pub(super) unsafe fn block_of(
    raw: *mut u8,
    (positions, seq, tables, rows, tiles): RowArrays,
    n_rows: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: u64,
    width: usize,
    pool_blocks: u64,
) -> Option<Block> {
    if head_dim != 128 || heads == 0 || kv_heads == 0 || heads % kv_heads != 0 || width == 0 {
        return None;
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
        return None;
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
        return None;
    }
    let row0 = *rows.get(start)?;
    let sequence = *seq.get(row0 as usize)?;
    if row0 as usize >= n_rows || sequence as usize >= tables.len() / width {
        return None;
    }
    let first = sequence as usize * width;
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
        return None;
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
        return None;
    }
    Some(Block {
        kv,
        quad,
        group,
        first,
        end,
    })
}

/// Starts the copies of the group's query rows, head-major, into the query array of `raw`:
/// thread `tid` copies chunks `tid + 256 j` (zeros for a row that is not one or a head past the
/// group). Not committed: the first key tile's commit takes them into its group.
///
/// # Safety
/// After [`block_of`] returned `block` (the rows it wrote at `ROWS_AT` are read here); `q` holds
/// `n_rows · heads · 128` values (launch contract) and starts 16-byte aligned (host check);
/// nothing reads the query array before the copies are waited for and a barrier follows.
#[inline(always)]
pub(super) unsafe fn copy_queries(
    raw: *mut u8,
    q: &[Bf16],
    heads: usize,
    block: &Block,
    tid: usize,
) {
    let rows_s = raw.wrapping_add(ROWS_AT).cast::<u32>();
    let mut j = 0usize;
    while j < Q_ROWS * ROW_CHUNKS / THREADS as usize {
        let c = tid + THREADS as usize * j;
        let (qv, chunk) = (c / ROW_CHUNKS, c % ROW_CHUNKS);
        let in_group = block.quad * HEAD_GROUP + qv / ROW_TILE;
        // SAFETY: qv % 64 < 64 slots, written before the prologue's barriers.
        let row = unsafe { *rows_s.add(qv % ROW_TILE) };
        let valid = row != u32::MAX && in_group < block.group;
        // SAFETY: a valid row is below n_rows and its head below heads, so the 16 bytes at
        // (row * heads + head) * 128 + 8 chunk are inside q (launch contract) and 16-byte
        // aligned (host check); otherwise 0 bytes are read and zeros written. The destination
        // is inside the query array (qv < 256).
        unsafe {
            let from = if valid {
                q.as_ptr().add(
                    (row as usize * heads + block.kv * block.group + in_group) * HEAD_DIM
                        + 8 * chunk,
                )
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
}

/// A warp's share of the block: its query head (a head past the group sees nothing), its rows,
/// and the lane's place in the MMA tiles.
pub(super) struct WarpRows {
    /// The warp's head among the key/value head's query heads.
    pub(super) in_group: usize,
    /// The warp's first row of the tile (0 or 32).
    pub(super) row_base: usize,
    /// The lane's row group (`lane / 4`) and its place in it (`lane % 4`).
    pub(super) g: usize,
    pub(super) t: usize,
    /// One past the position of the lane's two rows (`g`, `g + 8`) of each MMA tile; 0 for a
    /// row that is not one, or a head past the group.
    pub(super) seen: [[u32; 2]; 2],
    /// One past the latest position of each MMA tile's rows, over the warp.
    pub(super) tile_end: [u32; 2],
}

/// Warp `w`'s rows: head `w / 2` of the group, rows `32 (w % 2) ..` of the tile, as two MMA tiles
/// of 16 rows.
///
/// # Safety
/// After [`block_of`] returned `block`; called by the whole warp, converged.
#[inline(always)]
pub(super) unsafe fn warp_rows(raw: *mut u8, block: &Block, w: usize, lane: usize) -> WarpRows {
    let seen_s = raw.wrapping_add(SEEN_AT).cast::<u32>();
    let in_group = block.quad * HEAD_GROUP + w / 2;
    let row_base = 32 * (w % 2);
    let (g, t) = (lane / 4, lane % 4);
    let seen_of = |i: usize| -> u32 {
        // SAFETY: i < 64, written before the prologue's barriers.
        let s = unsafe { *seen_s.add(row_base + i) };
        if in_group < block.group { s } else { 0 }
    };
    let seen = [
        [seen_of(g), seen_of(g + 8)],
        [seen_of(16 + g), seen_of(16 + g + 8)],
    ];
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
    WarpRows {
        in_group,
        row_base,
        g,
        t,
        seen,
        tile_end,
    }
}

/// Each row's sum over its four lanes, in one order for all of them, then the warp's output:
/// `o / l` rounded to BF16 once, for every valid row.
///
/// # Safety
/// After [`block_of`] returned `block` and [`warp_rows`] returned `wr` for this warp; called by
/// the whole warp, converged; `out` holds `n_rows · heads · 128` values (launch contract).
#[inline(always)]
pub(super) unsafe fn write_rows(
    out: &mut DisjointSlice<Bf16>,
    raw: *mut u8,
    heads: usize,
    block: &Block,
    wr: &WarpRows,
    l: &[[f32; 2]; 2],
    o: &[[[f32; 4]; 16]; 2],
) {
    let rows_s = raw.wrapping_add(ROWS_AT).cast::<u32>();
    let head = block.kv * block.group + wr.in_group;
    let mut i = 0usize;
    while i < 2 {
        let mut h = 0usize;
        while h < 2 {
            let mut sum = l[i][h] + warp::shuffle_xor_f32(l[i][h], 1);
            sum += warp::shuffle_xor_f32(sum, 2);
            let r = wr.row_base + 16 * i + wr.g + 8 * h;
            if wr.seen[i][h] > 0 {
                // SAFETY: r < 64, written before the prologue's barriers.
                let row = unsafe { *rows_s.add(r) } as usize;
                let at = (row * heads + head) * HEAD_DIM + 2 * wr.t;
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
