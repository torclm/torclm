//! The split-K paged decode attention: causal grouped-query attention for decode rows, in FP32,
//! the context cut into splits of [`SPLIT`] positions aligned to absolute positions, merged in
//! split order.
//!
//! It computes what the reference kernel ([`crate::attention`]) computes for a row at position
//! `p` (its context is `p + 1` keys), in two launches over a group of up to [`DECODE_GROUP`] rows:
//!
//! - `attention_decode_split`: one block per (row, key/value head, split `s`, 1 or
//!   [`HEADS_PER_BLOCK`] query heads of the group, [`heads_per_block`]): positions
//!   `512 s .. 512 s + 512` (those up to `p`). Each key and value is read once from the pool for
//!   the query heads of the block. For
//!   each head it writes, in FP32, the split's largest score `m_s`, its sum of weights
//!   `l_s = sum exp(score - m_s)` and its 128 weighted values `o_s = sum exp(score - m_s) v`.
//! - `attention_decode_merge`: one block per (row, head) takes the splits `0..=p / 512` in order:
//!   `m = max m_s`, `w_s = exp(m_s - m)` (exactly 1 for the split holding the maximum),
//!   `l = sum w_s l_s`, `o = sum w_s o_s`, and writes `o / l`, rounded to BF16 once.
//!
//! **Why absolute splits.** A row's splits are fixed by its position alone, and so is every sum's
//! order: the rows beside it in the step, their number and the group it fell in change nothing,
//! so a row gets the same bits alone or in a batch (`attention_decode_batch_invariance`). How
//! many heads a block takes does not change a head's arithmetic either.
//!
//! The partial results live in a scratch buffer of FP32 values, `[row of the group][head][split]
//! [130]` (`m_s`, `l_s`, then `o_s`), [`scratch_len`] long, reused by every group.
//!
//! Depth of a score, for `bounds::attention`: [`SCORE_DEPTH`] (lane `i` of a warp multiplies
//! dimensions `4 i .. 4 i + 4` serially, a butterfly over the 32 lanes adds them, then the
//! scale). Rescales a weight can go through: [`rescales`].

use cuda_device::vector::U32x2;
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, launch_contract, thread, warp};

use crate::Bf16;
use crate::attention::HEAD_DIM;
use crate::paged::BLOCK_SIZE;
use crate::registry::ModuleInfo;

mod fp8;
mod launch;

pub use launch::{AttentionDecodeKernels, ONE_HEAD_WORK, heads_per_block};

/// Positions of a split; split `s` holds positions `512 s .. 512 s + 512`.
pub const SPLIT: usize = 512;

/// Rows a pair of launches takes; the scratch holds this many rows' partial results.
pub const DECODE_GROUP: usize = 16;

/// The most query heads of one key/value head a split block computes together.
pub const HEADS_PER_BLOCK: usize = 4;

/// Threads of a split block; the kernel's `block = (256, 1, 1)`, kept equal by hand.
pub const SPLIT_THREADS: u32 = 256;

/// Threads of a merge block, one per dimension; `block = (128, 1, 1)`.
pub const MERGE_THREADS: u32 = 128;

/// FP32 values of one partial result: `m_s`, `l_s` and the 128 weighted values.
pub const PARTIAL: usize = HEAD_DIM + 2;

/// The longest chain of rounded FP32 operations in one score: the 4 products of a lane (a
/// product, then 3 FMAs), the 5 levels of the butterfly, the scale.
pub const SCORE_DEPTH: usize = 4 + 5 + 1;

/// The most times a weight is rescaled after it is computed, at a context of `context` keys:
/// once, by `w_s`, when there is more than one split.
pub fn rescales(context: usize) -> usize {
    usize::from(context > SPLIT)
}

/// The FP32 values of the scratch for `heads` query heads of `head_dim` and positions below
/// `max_positions`: `DECODE_GROUP x heads x ceil(max_positions / 512) x (head_dim + 2)`. `None`
/// when it overflows.
pub fn scratch_len(heads: usize, head_dim: usize, max_positions: usize) -> Option<usize> {
    DECODE_GROUP
        .checked_mul(heads)?
        .checked_mul(max_positions.div_ceil(SPLIT))?
        .checked_mul(head_dim.checked_add(2)?)
}

/// The value the split kernel writes as `l_s` for a row it must ignore: no sum of weights is
/// negative, so the merge recognises it and writes nothing.
const IGNORED: f32 = -1.0;

/// Keys of a split one quarter of the split block's threads weighs values over, in order.
const QUARTER: usize = SPLIT / 4;

/// Keys whose values a thread loads before it weighs them: the loads of a batch are in flight
/// together, the weighting keeps the keys' order.
const VALUE_BATCH: usize = 8;

/// Table entries of a split: warp 0 reads them, one a lane.
const ENTRIES: usize = SPLIT / BLOCK_SIZE;
const _: () = assert!(ENTRIES <= 32 && SPLIT.is_multiple_of(BLOCK_SIZE) && SPLIT.is_multiple_of(4));

/// Values of the split block's shared arrays.
const S_LEN: usize = HEADS_PER_BLOCK * SPLIT;
const PART_LEN: usize = 4 * HEADS_PER_BLOCK * HEAD_DIM;
const ML_LEN: usize = 2 * HEADS_PER_BLOCK + 1;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "attention_decode",
    kernels: &["attention_decode_split", "attention_decode_merge"],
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

    /// Group entry `g` (entry `first + g` of `rows`), if it is a row of the launch whose sequence
    /// has a table and whose position is inside it: its index in the launch, its position and
    /// its table's first entry.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn group_row(
        rows: &[u32],
        positions: &[u32],
        seq: &[u32],
        tables_len: usize,
        n_rows: usize,
        first: usize,
        g: usize,
        width: usize,
    ) -> Option<(usize, usize, usize)> {
        let row = *rows.get(first + g)? as usize;
        if row >= n_rows || width == 0 {
            return None;
        }
        let (position, s) = (*positions.get(row)? as usize, *seq.get(row)? as usize);
        if s >= tables_len / width || position / BLOCK_SIZE >= width {
            return None;
        }
        Some((row, position, s * width))
    }

    /// Block `b` is split `b % splits` of query heads `n c .. n c + n` (`n = heads_per_block`:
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
            scratch.len() >= 16 * heads * max_splits * (head_dim + 2)
        )
    )]
    pub fn attention_decode_split(
        q: &[Bf16],
        k_cache: &[Bf16],
        v_cache: &[Bf16],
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
        /// The scores, then the weights, `[head][key]`.
        static mut S: SharedArray<f32, S_LEN> = SharedArray::UNINIT;
        /// The four quarters' weighted values, `[quarter][head][dimension]`.
        static mut PART: SharedArray<f32, PART_LEN> = SharedArray::UNINIT;
        /// `m_s` and `l_s` of each head; then whether a table entry is outside the pool.
        static mut ML: SharedArray<f32, ML_LEN> = SharedArray::UNINIT;
        /// The split's table entries, entry `e` for positions `start + 16 e ..`.
        static mut TABLE: SharedArray<u32, ENTRIES> = SharedArray::UNINIT;

        let (n_rows, heads, kv_heads) = (n_rows as usize, heads as usize, kv_heads as usize);
        let (splits, max_splits) = (splits as usize, max_splits as usize);
        let hpb = heads_per_block as usize;
        if head_dim != 128
            || heads == 0
            || kv_heads == 0
            || heads % kv_heads != 0
            || splits == 0
            || hpb == 0
            || hpb > HEADS_PER_BLOCK
        {
            return;
        }
        let group = heads / kv_heads;
        let subgroups = group.div_ceil(hpb);
        let tid = thread::threadIdx_x() as usize;
        let (lane, warp_id) = (tid % 32, tid / 32);
        let mut b = thread::blockIdx_x() as usize;
        let split = b % splits;
        b /= splits;
        let sub = b % subgroups;
        b /= subgroups;
        let kv = b % kv_heads;
        let g = b / kv_heads;
        if g >= group_rows as usize || g >= DECODE_GROUP {
            return;
        }
        let h0 = kv * group + sub * hpb;
        let nh = if group - sub * hpb < hpb {
            group - sub * hpb
        } else {
            hpb
        };
        let width = table_width as usize;
        let row = rows.get(first as usize + g).map(|&r| r as usize);
        let Some(row) = row.filter(|&r| r < n_rows) else {
            return;
        };
        let Some(&position) = positions.get(row) else {
            return;
        };
        let position = position as usize;
        let start = split * SPLIT;
        if start > position || split >= max_splits {
            return;
        }
        // The partial result of head h0 + h starts at base(h).
        let base = |h: usize| ((g * heads + h0 + h) * max_splits + split) * PARTIAL;
        let found = group_row(
            rows,
            positions,
            seq,
            tables.len(),
            n_rows,
            first as usize,
            g,
            width,
        );
        let ok = found.is_some() && position / SPLIT < max_splits;
        let table = found.map_or(0, |(_, _, t)| t);
        let keys = if position + 1 - start < SPLIT {
            position + 1 - start
        } else {
            SPLIT
        };
        // The table entries of the split are blocks of the pool: warp 0 reads and checks the (at
        // most 32) entries, lane e entry start / 16 + e, and keeps them for the loops below.
        if warp_id == 0 {
            let entries = (start + keys - 1) / BLOCK_SIZE - start / BLOCK_SIZE + 1;
            let read = ok && lane < entries;
            let entry = if read {
                // SAFETY: ok means the row's position is inside its table (start / 16 + e <=
                // position / 16 < width), so table + start / 16 + e < tables.len().
                unsafe { *tables.get_unchecked(table + start / BLOCK_SIZE + lane) }
            } else {
                0
            };
            if read {
                // SAFETY: lane < entries <= 32 = ENTRIES (keys <= SPLIT); one writer a slot,
                // read after the barrier below.
                unsafe { TABLE[lane] = entry };
            }
            let bad = read && u64::from(entry) >= pool_blocks;
            let any_bad = warp::ballot_sync(u32::MAX, bad) != 0;
            if lane == 0 {
                // SAFETY: index 8 < 9; one writer, read after the barrier.
                unsafe { ML[2 * HEADS_PER_BLOCK] = if any_bad { 1.0 } else { 0.0 } };
            }
        }
        thread::sync_threads();
        // SAFETY: written before the barrier above; the next write to it is in another launch.
        let refused = !ok || unsafe { ML[2 * HEADS_PER_BLOCK] } != 0.0;
        if refused {
            if tid < nh {
                // SAFETY: base(tid) + 1 is below 16 * heads * max_splits * 130 <= scratch.len()
                // (g < 16, h0 + tid < heads, split < max_splits; launch contract); one thread a
                // head writes it.
                unsafe { *scratch.get_unchecked_mut(base(tid) + 1) = IGNORED };
            }
            return;
        }

        // The slot of key j of the split. Each call has j < keys, so start + j <= position, whose
        // table entry warp 0 kept (entry j / 16, start being a multiple of 16) and checked to be
        // a block of the pool: the slot is below pool_blocks * 16.
        let slot = |j: usize| -> usize {
            // SAFETY: j / 16 < entries <= ENTRIES, written before the barrier above.
            let entry = unsafe { TABLE[j / BLOCK_SIZE] } as usize;
            entry * BLOCK_SIZE + j % BLOCK_SIZE
        };

        // The query: lane i holds dimensions 4 i .. 4 i + 4 of each head.
        let mut qf = [[0.0f32; 4]; HEADS_PER_BLOCK];
        let mut h = 0usize;
        while h < HEADS_PER_BLOCK {
            if h < nh {
                // SAFETY: row < n_rows, h0 + h < heads: the 8 bytes at (row * heads + h0 + h) *
                // 128 + 4 lane are below n_rows * heads * 128 <= q.len() (launch contract) and
                // 8-byte aligned (q starts 16-byte aligned, host check).
                let w = unsafe {
                    (*q.as_ptr()
                        .add((row * heads + h0 + h) * HEAD_DIM + 4 * lane)
                        .cast::<U32x2>())
                    .to_array()
                };
                qf[h] = [lo(w[0]), hi(w[0]), lo(w[1]), hi(w[1])];
            }
            h += 1;
        }

        // Scores: warp v takes keys `chunk v .. chunk (v + 1)`, four at a time, `chunk` the keys
        // rounded up to 32 over the 8 warps (64 for a whole split), so a short split spreads over
        // the warps. Each score is the same arithmetic whichever warp does it.
        let chunk = keys.div_ceil(32) * 4;
        let mut j0 = warp_id * chunk;
        while j0 < warp_id * chunk + chunk {
            let mut kw = [[0u32; 2]; 4];
            let mut u = 0usize;
            while u < 4 {
                if j0 + u < keys {
                    let at = (slot(j0 + u) * kv_heads + kv) * HEAD_DIM + 4 * lane;
                    // SAFETY: the slot is below pool_blocks * 16 and kv < kv_heads, so the 8
                    // bytes at `at` are inside k_cache (launch contract), 8-byte aligned.
                    kw[u] = unsafe { (*k_cache.as_ptr().add(at).cast::<U32x2>()).to_array() };
                }
                u += 1;
            }
            let mut u = 0usize;
            while u < 4 {
                if j0 + u < keys {
                    let k = [lo(kw[u][0]), hi(kw[u][0]), lo(kw[u][1]), hi(kw[u][1])];
                    let mut h = 0usize;
                    while h < HEADS_PER_BLOCK {
                        if h < nh {
                            let mut dot = qf[h][0] * k[0];
                            dot = qf[h][1].mul_add(k[1], dot);
                            dot = qf[h][2].mul_add(k[2], dot);
                            dot = qf[h][3].mul_add(k[3], dot);
                            let dot = warp::reduce_sum_f32(dot);
                            if lane == h {
                                // SAFETY: h < 4, j0 + u < keys <= 512: inside S; one writer a
                                // slot.
                                unsafe { S[h * SPLIT + j0 + u] = dot * scale };
                            }
                        }
                        h += 1;
                    }
                }
                u += 1;
            }
            j0 += 4;
        }
        thread::sync_threads();

        // Per head (warp h): the largest score, the weights, their sum.
        if warp_id < nh {
            let h = warp_id;
            let mut top = f32::NEG_INFINITY;
            let mut j = lane;
            while j < keys {
                // SAFETY: h < 4, j < 512, written before the barrier above.
                let s = unsafe { S[h * SPLIT + j] };
                if s > top {
                    top = s;
                }
                j += 32;
            }
            let mut lanes = 16u32;
            while lanes > 0 {
                let other = warp::shuffle_xor_f32(top, lanes);
                if other > top {
                    top = other;
                }
                lanes /= 2;
            }
            let mut sum = 0.0f32;
            let mut j = lane;
            while j < keys {
                // SAFETY: as above; this lane is the only reader and writer of slot j of head h
                // from here to the barrier below.
                unsafe {
                    let p = (S[h * SPLIT + j] - top).exp();
                    S[h * SPLIT + j] = p;
                    sum += p;
                }
                j += 32;
            }
            let sum = warp::reduce_sum_f32(sum);
            if lane == 0 {
                // SAFETY: 2 h + 1 < 8; one writer, read after the barrier below.
                unsafe {
                    ML[2 * h] = top;
                    ML[2 * h + 1] = sum;
                }
            }
        }
        thread::sync_threads();

        // Weighted values: thread t takes dimensions 2 (t % 64) and the next, over the keys of
        // quarter t / 64 (keys 128 (t / 64) ..), in increasing order; the values of 8 keys are
        // loaded together, then weighed one key after the other.
        let (quarter, pair) = (tid / 64, tid % 64);
        let mut acc = [[0.0f32; 2]; HEADS_PER_BLOCK];
        let end = if (quarter + 1) * QUARTER < keys {
            (quarter + 1) * QUARTER
        } else {
            keys
        };
        let mut j = quarter * QUARTER;
        while j < end {
            let mut vw = [0u32; VALUE_BATCH];
            let mut u = 0usize;
            while u < VALUE_BATCH {
                if j + u < end {
                    let at = (slot(j + u) * kv_heads + kv) * HEAD_DIM + 2 * pair;
                    // SAFETY: as for the keys, in v_cache, 4-byte aligned.
                    vw[u] = unsafe { *v_cache.as_ptr().add(at).cast::<u32>() };
                }
                u += 1;
            }
            let mut u = 0usize;
            while u < VALUE_BATCH {
                if j + u < end {
                    let (a, c) = (lo(vw[u]), hi(vw[u]));
                    let mut h = 0usize;
                    while h < HEADS_PER_BLOCK {
                        if h < nh {
                            // SAFETY: h < 4, j + u < keys <= 512: inside S, written before the
                            // barrier above.
                            let p = unsafe { S[h * SPLIT + j + u] };
                            acc[h][0] = p.mul_add(a, acc[h][0]);
                            acc[h][1] = p.mul_add(c, acc[h][1]);
                        }
                        h += 1;
                    }
                }
                u += 1;
            }
            j += VALUE_BATCH;
        }
        let mut h = 0usize;
        while h < HEADS_PER_BLOCK {
            // SAFETY: inside PART (quarter < 4, h < 4, 2 pair + 1 < 128); one writer a slot.
            unsafe {
                PART[(quarter * HEADS_PER_BLOCK + h) * HEAD_DIM + 2 * pair] = acc[h][0];
                PART[(quarter * HEADS_PER_BLOCK + h) * HEAD_DIM + 2 * pair + 1] = acc[h][1];
            }
            h += 1;
        }
        thread::sync_threads();

        // The four quarters added in order, and the partial result written.
        let mut idx = tid;
        while idx < HEADS_PER_BLOCK * HEAD_DIM {
            let (h, d) = (idx / HEAD_DIM, idx % HEAD_DIM);
            if h < nh {
                // SAFETY: indices inside PART and ML, written before the barriers above; the
                // scratch index base(h) + 2 + d < base(h) + 130 is below 16 * heads * max_splits
                // * 130 <= scratch.len() (launch contract), written by this thread alone (each
                // block owns its (row, head, split) results).
                unsafe {
                    let o = ((PART[h * HEAD_DIM + d] + PART[(HEADS_PER_BLOCK + h) * HEAD_DIM + d])
                        + PART[(2 * HEADS_PER_BLOCK + h) * HEAD_DIM + d])
                        + PART[(3 * HEADS_PER_BLOCK + h) * HEAD_DIM + d];
                    *scratch.get_unchecked_mut(base(h) + 2 + d) = o;
                    if d == 0 {
                        *scratch.get_unchecked_mut(base(h)) = ML[2 * h];
                        *scratch.get_unchecked_mut(base(h) + 1) = ML[2 * h + 1];
                    }
                }
            }
            idx += SPLIT_THREADS as usize;
        }
    }

    /// Block `b` merges head `b % heads` of group entry `g = b / heads` (entry `first + g` of
    /// `rows`, `g < group_rows`): its splits `0..=position / 512`, in order, from the scratch the
    /// split launch just wrote; thread `d` writes value `d` of the row's head, rounded to BF16.
    /// Writes nothing for a row that is not a row of the launch, past `max_splits` splits, or
    /// that the split launch marked as ignored.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            scratch.len() >= 16 * heads * max_splits * (head_dim + 2),
            out.len() >= n_rows * heads * head_dim
        )
    )]
    pub fn attention_decode_merge(
        positions: &[u32],
        rows: &[u32],
        first: u64,
        group_rows: u64,
        n_rows: u64,
        heads: u64,
        head_dim: u64,
        max_splits: u64,
        scratch: &[f32],
        mut out: DisjointSlice<Bf16>,
    ) {
        let (n_rows, heads, max_splits) = (n_rows as usize, heads as usize, max_splits as usize);
        if head_dim != 128 || heads == 0 {
            return;
        }
        let d = thread::threadIdx_x() as usize;
        let b = thread::blockIdx_x() as usize;
        let (g, head) = (b / heads, b % heads);
        if g >= group_rows as usize || g >= DECODE_GROUP {
            return;
        }
        let row = rows.get(first as usize + g).map(|&r| r as usize);
        let Some(row) = row.filter(|&r| r < n_rows) else {
            return;
        };
        let Some(&position) = positions.get(row) else {
            return;
        };
        let splits = position as usize / SPLIT + 1;
        if splits > max_splits {
            return;
        }
        let base = (g * heads + head) * max_splits * PARTIAL;
        let mut top = f32::NEG_INFINITY;
        let mut s = 0usize;
        while s < splits {
            // SAFETY: s < splits <= max_splits, g < 16, head < heads, so base + s * 130 + 2 + d <
            // 16 * heads * max_splits * 130 <= scratch.len() (launch contract); the same holds
            // for every scratch read below.
            let (m, l) = unsafe {
                (
                    *scratch.get_unchecked(base + s * PARTIAL),
                    *scratch.get_unchecked(base + s * PARTIAL + 1),
                )
            };
            if l == IGNORED {
                return;
            }
            if m > top {
                top = m;
            }
            s += 1;
        }
        let mut l = 0.0f32;
        let mut o = 0.0f32;
        let mut s = 0usize;
        while s < splits {
            // SAFETY: as above.
            let (m_s, l_s, o_s) = unsafe {
                (
                    *scratch.get_unchecked(base + s * PARTIAL),
                    *scratch.get_unchecked(base + s * PARTIAL + 1),
                    *scratch.get_unchecked(base + s * PARTIAL + 2 + d),
                )
            };
            let w = if m_s < top { (m_s - top).exp() } else { 1.0 };
            l = l_s.mul_add(w, l);
            o = o_s.mul_add(w, o);
            s += 1;
        }
        // SAFETY: row < n_rows, head < heads, d < 128: below n_rows * heads * 128 <= out.len()
        // (launch contract). The rows of a row set are distinct (`RowSet`) and a group's entries
        // are distinct entries, so this thread alone writes this value.
        unsafe {
            *out.get_unchecked_mut((row * heads + head) * HEAD_DIM + d) = Bf16::from_f32(o / l);
        }
    }
}
