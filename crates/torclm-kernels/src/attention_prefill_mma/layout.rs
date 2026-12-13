//! The block of `attention_prefill_mma_flash` and `attention_prefill_mma_flash_fp8`: its
//! threads, its dynamic shared memory (where each array starts and how a row's 16-byte chunks are
//! swizzled; the FP8 kernel's staging of the codes and its scales), and the size of its grid, all
//! plain functions the CPU tests reach.

use crate::attention::HEAD_DIM;
use crate::attention_prefill::{KEY_TILE, ROW_TILE};

/// Query heads a block takes: the heads of one key/value head, four at a time (all of them for a
/// model of 32 heads over 8 key/value heads).
pub const HEAD_GROUP: usize = 4;

/// Threads in a block; the kernel's `block = (256, 1, 1)`, kept equal by hand.
pub const THREADS: u32 = 256;

/// Warps in a block: warp `w` computes head `w / 2` of the group, rows `32 (w % 2) ..` of the
/// tile, as two MMA tiles of 16 rows.
pub(super) const WARPS: usize = 8;

/// Bytes of one 128-value BF16 row (a query, key or value of one head), and its 16-byte chunks.
pub(super) const ROW_BYTES: usize = 2 * HEAD_DIM;
pub(super) const ROW_CHUNKS: usize = ROW_BYTES / 16;

/// Query rows of a block: the tile's rows for each head of the group, head-major.
pub(super) const Q_ROWS: usize = HEAD_GROUP * ROW_TILE;

/// Where each array of the dynamic shared memory starts, in bytes: the query rows, one key tile,
/// one value tile (each `[row][chunk ^ (row % 8)]`), the launch row of each tile row (`u32::MAX`
/// when it is not one), one past each tile row's position (0 when it is not one), and a flag a
/// warp for the block's table check.
pub(super) const Q_AT: usize = 0;
pub(super) const K_AT: usize = Q_AT + Q_ROWS * ROW_BYTES;
pub(super) const V_AT: usize = K_AT + KEY_TILE * ROW_BYTES;
pub(super) const ROWS_AT: usize = V_AT + KEY_TILE * ROW_BYTES;
pub(super) const SEEN_AT: usize = ROWS_AT + 4 * ROW_TILE;
pub(super) const FLAGS_AT: usize = SEEN_AT + 4 * ROW_TILE;

/// Bytes of dynamic shared memory a block takes (the kernel's `dynamic_shared`, a literal there,
/// kept equal by a test): above the 48 KiB a block gets without opting in, within the 99 KiB
/// the GB10 allows with it. The launch contract opts in when the kernel is prepared.
pub const SHARED_BYTES: usize = FLAGS_AT + 4 * WARPS;

// More than a block gets without opting in, within the GB10's opt-in limit (101,376 bytes).
const _: () = assert!(SHARED_BYTES > 48 * 1024 && SHARED_BYTES <= 101_376);

/// Bytes of one FP8 row of the pool's codes (one key or value of one head), and its 16-byte
/// chunks.
pub(super) const FP8_ROW_BYTES: usize = HEAD_DIM;
pub(super) const FP8_ROW_CHUNKS: usize = FP8_ROW_BYTES / 16;

/// Where the FP8 kernel stages a tile's codes, from the start of the tile's BF16 array: its
/// second half (BF16 rows 32 to 63), the 64 rows of 128 codes one after the other. The BF16
/// arrays and the query rows fill all but 2.5 KiB of what a block may have, so the codes have no
/// room of their own; the conversion reads every code of the tile into registers, writes BF16
/// rows 0 to 31 (below the staging), waits for the block, then writes rows 32 to 63 over it.
pub(super) const STAGE_AT: usize = KEY_TILE * ROW_BYTES / 2;

/// Where the FP8 kernel keeps the scales of its key tile and of its value tile (64 each, FP32),
/// after the arrays both kernels share.
pub(super) const K_SCALES_AT: usize = SHARED_BYTES;
pub(super) const V_SCALES_AT: usize = K_SCALES_AT + 4 * KEY_TILE;

/// Bytes of dynamic shared memory a block of the FP8 kernel takes (its `dynamic_shared`, a
/// literal there, kept equal by a test): the BF16 kernel's, then the two tiles' scales.
pub const SHARED_BYTES_FP8: usize = V_SCALES_AT + 4 * KEY_TILE;

const _: () = assert!(SHARED_BYTES_FP8 <= 101_376);
const _: () = assert!(STAGE_AT + KEY_TILE * FP8_ROW_BYTES == KEY_TILE * ROW_BYTES);

/// The byte where chunk `chunk` (`0..16`) of row `row` of a query, key or value array starts:
/// the XOR swizzle `chunk ^ (row % 8)`, so the eight rows one `ldmatrix` phase reads at one
/// chunk fall in eight different groups of four banks.
#[inline(always)]
pub(super) const fn chunk_at(row: usize, chunk: usize) -> usize {
    row * ROW_BYTES + (chunk ^ (row & 7)) * 16
}

/// Blocks of a launch: `tiles` row tiles, each for every key/value head and every group of
/// [`HEAD_GROUP`] of its `heads / kv_heads` query heads; `None` past 32 bits. Assumes `kv_heads`
/// divides `heads` (the launch checks it first).
pub fn grid(tiles: usize, heads: usize, kv_heads: usize) -> Option<u32> {
    let quads = (heads / kv_heads.max(1)).div_ceil(HEAD_GROUP);
    tiles
        .checked_mul(kv_heads)
        .and_then(|b| b.checked_mul(quads))
        .and_then(|b| u32::try_from(b).ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shared_memory_fits_with_opt_in_and_matches_the_contract() {
        // The kernel's launch contract says `dynamic_shared = 98848`.
        assert_eq!(SHARED_BYTES, 98_848);
        for at in [Q_AT, K_AT, V_AT, ROWS_AT, SEEN_AT, FLAGS_AT] {
            assert_eq!(at % 16, 0);
        }
        assert_eq!(WARPS * 32, THREADS as usize);
        assert_eq!(WARPS * 32, Q_ROWS, "two MMA tiles of 16 rows a warp");
    }

    #[test]
    fn the_fp8_kernel_stages_in_place_and_fits() {
        // The FP8 kernel's launch contract says `dynamic_shared = 99360`.
        assert_eq!(SHARED_BYTES_FP8, 99_360);
        assert_eq!(K_SCALES_AT % 16, 0);
        assert_eq!(V_SCALES_AT % 16, 0);
        // The staged codes fill the second half of a BF16 array exactly; BF16 rows 0 to 31 lie
        // below them, so the first half of the conversion's writes never touches a code.
        assert_eq!(STAGE_AT, 32 * ROW_BYTES);
        for row in 0..32 {
            for chunk in 0..ROW_CHUNKS {
                assert!(chunk_at(row, chunk) + 16 <= STAGE_AT);
            }
        }
        assert_eq!(
            FP8_ROW_CHUNKS * 32,
            THREADS as usize,
            "a pass of the block stages 32 rows"
        );
    }

    #[test]
    fn eight_rows_at_one_chunk_fall_in_eight_bank_groups() {
        // A phase of `ldmatrix` reads eight 16-byte rows; non-transposed (`q`, `k`: rows r..r+8
        // at one chunk) and transposed (`v`: keys k..k+8 at one chunk) alike.
        for first in [0usize, 8, 16, 56, 248] {
            for chunk in 0..ROW_CHUNKS {
                let mut groups: Vec<usize> = (first..first + 8)
                    .map(|r| (chunk_at(r, chunk) % 128) / 16)
                    .collect();
                groups.sort_unstable();
                groups.dedup();
                assert_eq!(groups.len(), 8, "rows {first}.., chunk {chunk}");
            }
        }
        // And it permutes the chunks of a row.
        for r in 0..16 {
            let mut at: Vec<usize> = (0..ROW_CHUNKS)
                .map(|c| chunk_at(r, c) - r * ROW_BYTES)
                .collect();
            at.sort_unstable();
            assert_eq!(at, (0..ROW_CHUNKS).map(|c| 16 * c).collect::<Vec<_>>());
        }
    }

    #[test]
    fn the_grid_covers_every_head_group() {
        assert_eq!(grid(64, 32, 8), Some(64 * 8));
        // 40 heads over 8 key/value heads: 5 heads a key/value head, two groups.
        assert_eq!(grid(3, 40, 8), Some(3 * 8 * 2));
        // 16 heads over 8: 2 heads a key/value head, one group with half its warps idle.
        assert_eq!(grid(1, 16, 8), Some(8));
        assert_eq!(grid(0, 32, 8), Some(0));
        assert_eq!(grid(usize::MAX / 2, 32, 8), None);
    }
}
