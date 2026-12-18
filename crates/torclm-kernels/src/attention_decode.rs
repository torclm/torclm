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
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_contract,
    programmatic_dependent_launch, thread, warp,
};

use crate::Bf16;
use crate::attention::HEAD_DIM;
use crate::paged::BLOCK_SIZE;
use crate::registry::ModuleInfo;

mod fp8;
mod launch;
mod merge;
mod split;

pub use launch::{
    AttentionDecodeKernels, ONE_HEAD_WORK, check_decode_grid, heads_per_block, max_splits,
    split_bucket,
};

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
    kernels: &[
        "attention_decode_split",
        "attention_decode_merge",
        "attention_decode_split_fp8",
        "attention_decode_split_pdl",
        "attention_decode_merge_pdl",
        "attention_decode_split_fp8_pdl",
    ],
};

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

#[cuda_module]
mod kernels {
    use super::*;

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
        split::body(
            q,
            k_cache,
            v_cache,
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

    /// `attention_decode_split` launched with programmatic dependent launch: the same body.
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
    #[programmatic_dependent_launch]
    pub fn attention_decode_split_pdl(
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
        split::body(
            q,
            k_cache,
            v_cache,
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
        merge::body(
            positions, rows, first, group_rows, n_rows, heads, head_dim, max_splits, scratch,
            &mut out,
        );
    }

    /// `attention_decode_merge` launched with programmatic dependent launch: the same body.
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
    #[programmatic_dependent_launch]
    pub fn attention_decode_merge_pdl(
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
        merge::body(
            positions, rows, first, group_rows, n_rows, heads, head_dim, max_splits, scratch,
            &mut out,
        );
    }
}
