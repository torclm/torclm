//! The tiling of `gemm_mma`: the sizes of its tiles, stages and rings, the order of the large
//! configuration's blocks, the swizzle of a stage, and the launch checks, all plain functions the
//! CPU tests reach.

use crate::mma_tile::{MMA_M, MMA_N};

/// Values of `k` a stage holds, and what `k` must be a multiple of.
pub const K_TILE: usize = 32;
/// The most rows `gemm_mma_small` takes; more go to `gemm_mma_large`.
pub const SMALL_MAX_ROWS: usize = MMA_M;
/// Most rows of `y` one launch computes (the reference GEMM's limit, so `linear` can use either).
pub const MAX_ROWS: usize = crate::gemm::MAX_ROWS;

/// Threads in a block of `gemm_mma_small` (`block = (128, 1, 1)`, kept equal by hand).
pub const SMALL_THREADS: u32 = 128;
/// Columns of `y` a block of `gemm_mma_small` computes.
pub const SMALL_TILE_N: usize = 32;
/// Stages in `gemm_mma_small`'s ring.
pub const SMALL_STAGES: usize = 4;

/// Threads in a block of `gemm_mma_large` (`block = (256, 1, 1)`, kept equal by hand).
pub const LARGE_THREADS: u32 = 256;
/// Rows of the tile of `y` a block of `gemm_mma_large` computes.
pub const LARGE_TILE_M: usize = 128;
/// Columns of that tile.
pub const LARGE_TILE_N: usize = 128;
/// Stages in `gemm_mma_large`'s ring.
pub const LARGE_STAGES: usize = 3;
/// Row tiles in a group of `gemm_mma_large`'s block order ([`large_tile`]).
pub const GROUP_M: usize = 8;

/// Words in a stage row (32 BF16 values), and 16-byte chunks in one.
pub(super) const ROW_WORDS: usize = K_TILE / 2;
pub(super) const ROW_CHUNKS: usize = 4;
pub(super) const CHUNK_WORDS: usize = 4;

/// Words of one stage of each operand, and of each ring.
pub(super) const SMALL_A_STAGE: usize = SMALL_MAX_ROWS * ROW_WORDS;
pub(super) const SMALL_B_STAGE: usize = SMALL_TILE_N * ROW_WORDS;
pub(super) const SMALL_A_RING: usize = SMALL_STAGES * SMALL_A_STAGE;
pub(super) const SMALL_B_RING: usize = SMALL_STAGES * SMALL_B_STAGE;
pub(super) const LARGE_A_STAGE: usize = LARGE_TILE_M * ROW_WORDS;
pub(super) const LARGE_B_STAGE: usize = LARGE_TILE_N * ROW_WORDS;
pub(super) const LARGE_A_RING: usize = LARGE_STAGES * LARGE_A_STAGE;
pub(super) const LARGE_B_RING: usize = LARGE_STAGES * LARGE_B_STAGE;

/// Bytes of dynamic shared memory a block of `gemm_mma_large` takes: its two rings (the
/// kernel's `dynamic_shared`, a literal there, kept equal by a test). Within the 99 KiB the
/// GB10 allows a block when the launch opts in (the launch contract does, when the kernel is
/// prepared), so a deeper ring or a wider tile is a change of these constants. At 48 KiB a
/// multiprocessor holds two blocks, which measured faster than one block of a deeper ring or a
/// wider tile (`docs/kernels.md`).
pub const LARGE_SHARED_BYTES: usize = 4 * (LARGE_A_RING + LARGE_B_RING);
const _: () = assert!(LARGE_SHARED_BYTES <= 101_376);

/// 16-byte chunks of `A` and of `B` each thread of `gemm_mma_large` copies per stage.
pub(super) const LARGE_A_COPIES: usize = LARGE_TILE_M * ROW_CHUNKS / LARGE_THREADS as usize;
pub(super) const LARGE_B_COPIES: usize = LARGE_TILE_N * ROW_CHUNKS / LARGE_THREADS as usize;
const _: () = assert!(LARGE_A_COPIES * LARGE_THREADS as usize == LARGE_TILE_M * ROW_CHUNKS);
const _: () = assert!(LARGE_B_COPIES * LARGE_THREADS as usize == LARGE_TILE_N * ROW_CHUNKS);

/// Groups of copies `cp.async.wait_group` may leave pending when the oldest stage must have
/// landed: the stages in flight ahead of it.
pub(super) const SMALL_PENDING: u32 = SMALL_STAGES as u32 - 2;
pub(super) const LARGE_PENDING: u32 = LARGE_STAGES as u32 - 2;

/// Warps of `gemm_mma_large` along columns (2 x 4), and the piece of the tile each computes.
pub(super) const LARGE_WARPS_N: usize = 4;
pub(super) const WARP_M: usize = 64;
pub(super) const WARP_N: usize = 32;
const _: () = assert!(
    (LARGE_TILE_M / WARP_M) * (LARGE_TILE_N / WARP_N) * 32 == LARGE_THREADS as usize
        && LARGE_TILE_N / WARP_N == LARGE_WARPS_N
);
/// MMA tiles of a warp's piece: 4 of 16 rows, 4 of 8 columns.
pub(super) const WARP_TILES_M: usize = WARP_M / MMA_M;
pub(super) const WARP_TILES_N: usize = WARP_N / MMA_N;

/// Which tile of `y` block `block` of `gemm_mma_large` computes, as `(row tile, column tile)`.
/// Blocks run in groups of [`GROUP_M`] row tiles: within a group the row tile moves fastest, so
/// the blocks running at once cover a few row tiles by a few column tiles, and the rows of `x`
/// and of `w` they read are shared in the L2 instead of streamed again by each.
pub const fn large_tile(block: usize, m: usize, n: usize) -> (usize, usize) {
    let tiles_m = m.div_ceil(LARGE_TILE_M);
    let tiles_n = n.div_ceil(LARGE_TILE_N);
    let group_blocks = GROUP_M * tiles_n;
    let group = block / group_blocks;
    let first = group * GROUP_M;
    let rows = if tiles_m - first < GROUP_M {
        tiles_m - first
    } else {
        GROUP_M
    };
    let within = block % group_blocks;
    (first + within % rows, within / rows)
}

/// The word of a stage where chunk `q` (`0..4`) of row `row` starts: the XOR swizzle.
#[inline(always)]
pub(super) const fn chunk_word(row: usize, q: usize) -> usize {
    row * ROW_WORDS + (q ^ ((row >> 1) & 3)) * CHUNK_WORDS
}

/// Checks the sizes of a launch (`lens` are `x`, `w` and `y`'s lengths) and returns its number
/// of blocks: `None` when `m` or `n` is zero (nothing to compute).
pub(super) fn grid(
    m: usize,
    n: usize,
    k: usize,
    (x_len, w_len, y_len): (usize, usize, usize),
) -> Result<Option<u32>, String> {
    if k == 0 || !k.is_multiple_of(K_TILE) {
        return Err(format!(
            "k is {k}; it must be a non-zero multiple of {K_TILE}"
        ));
    }
    if m > MAX_ROWS {
        return Err(format!("{m} rows; a launch computes at most {MAX_ROWS}"));
    }
    let size = |a: usize, b: usize| {
        a.checked_mul(b)
            .ok_or_else(|| format!("{a} x {b} values overflow"))
    };
    for (name, have, need) in [
        ("x", x_len, size(m, k)?),
        ("w", w_len, size(n, k)?),
        ("y", y_len, size(m, n)?),
    ] {
        if have < need {
            return Err(format!("{name} holds {have} values; it needs {need}"));
        }
    }
    if m == 0 || n == 0 {
        return Ok(None);
    }
    let blocks = if m <= SMALL_MAX_ROWS {
        n.div_ceil(SMALL_TILE_N)
    } else {
        m.div_ceil(LARGE_TILE_M)
            .saturating_mul(n.div_ceil(LARGE_TILE_N))
    };
    u32::try_from(blocks)
        .map(Some)
        .map_err(|_| format!("{blocks} blocks do not fit one grid"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_large_order_visits_every_tile_once() {
        for (m, n) in [
            (17usize, 200usize),
            (1143, 4096),
            (4096, 1024),
            (2048, 151_936),
            (129, 1),
        ] {
            let (tiles_m, tiles_n) = (m.div_ceil(LARGE_TILE_M), n.div_ceil(LARGE_TILE_N));
            let mut seen = vec![false; tiles_m * tiles_n];
            for block in 0..tiles_m * tiles_n {
                let (i, j) = large_tile(block, m, n);
                assert!(i < tiles_m && j < tiles_n, "m {m} n {n} block {block}");
                assert!(!std::mem::replace(&mut seen[i * tiles_n + j], true));
            }
        }
        // Within a group the row tile moves fastest.
        assert_eq!(large_tile(0, 4096, 4096), (0, 0));
        assert_eq!(large_tile(1, 4096, 4096), (1, 0));
        assert_eq!(large_tile(8, 4096, 4096), (0, 1));
        // The fused widths: q/k/v (6,144 columns) and gate/up (24,576).
        for (m, n) in [(2048usize, 6144usize), (4096, 24_576), (300, 6144)] {
            let (tiles_m, tiles_n) = (m.div_ceil(LARGE_TILE_M), n.div_ceil(LARGE_TILE_N));
            let mut seen = vec![false; tiles_m * tiles_n];
            for block in 0..tiles_m * tiles_n {
                let (i, j) = large_tile(block, m, n);
                assert!(!std::mem::replace(&mut seen[i * tiles_n + j], true));
            }
        }
    }

    #[test]
    fn the_swizzle_spreads_eight_rows_over_the_banks() {
        // The eight rows an ldmatrix phase reads, at each chunk: eight distinct groups of four
        // banks (a 128-byte line holds two rows of four chunks).
        for first in [0usize, 8, 16, 120] {
            for q in 0..ROW_CHUNKS {
                let mut groups: Vec<usize> = (first..first + 8)
                    .map(|r| (chunk_word(r, q) % 32) / CHUNK_WORDS)
                    .collect();
                groups.sort_unstable();
                groups.dedup();
                assert_eq!(groups.len(), 8, "rows {first}.., chunk {q}");
            }
        }
        // And it permutes the chunks of a row.
        for r in 0..8 {
            let mut words: Vec<usize> = (0..4).map(|q| chunk_word(r, q) - r * ROW_WORDS).collect();
            words.sort_unstable();
            assert_eq!(words, [0, 4, 8, 12]);
        }
    }

    #[test]
    fn launches_are_refused_or_sized() {
        let lens = |m: usize, n: usize, k: usize| (m * k, n * k, m * n);
        assert!(
            grid(17, 33, 4104, lens(17, 33, 4104))
                .unwrap_err()
                .contains("multiple of 32")
        );
        assert!(grid(17, 33, 0, lens(17, 33, 0)).is_err());
        assert!(grid(MAX_ROWS + 1, 1, 32, (usize::MAX, 32, usize::MAX)).is_err());
        let (x, w, y) = lens(2, 4, 32);
        assert!(
            grid(2, 4, 32, (x - 1, w, y))
                .unwrap_err()
                .contains("x holds")
        );
        assert!(
            grid(2, 4, 32, (x, w - 1, y))
                .unwrap_err()
                .contains("w holds")
        );
        assert!(
            grid(2, 4, 32, (x, w, y - 1))
                .unwrap_err()
                .contains("y holds")
        );
        assert!(grid(1, usize::MAX / 16, 32, (32, usize::MAX, usize::MAX)).is_err());
        assert_eq!(grid(0, 4, 32, lens(0, 4, 32)), Ok(None));
        assert_eq!(grid(16, 4096, 4096, lens(16, 4096, 4096)), Ok(Some(128)));
        assert_eq!(grid(17, 4096, 4096, lens(17, 4096, 4096)), Ok(Some(32)));
        assert_eq!(
            grid(1143, 4096, 4096, lens(1143, 4096, 4096)),
            Ok(Some(9 * 32))
        );
        assert_eq!(
            grid(2048, 6144, 4096, lens(2048, 6144, 4096)),
            Ok(Some(16 * 48))
        );
        // The shared memory of each configuration: the small ring is static, 12 KiB; the large
        // one is the dynamic 48 KiB of three stages of a 128 x 128 tile, 32 values deep.
        assert_eq!(4 * (SMALL_A_RING + SMALL_B_RING), 12 * 1024);
        assert_eq!(LARGE_SHARED_BYTES, 3 * (128 + 128) * 64);
        // The kernel's launch contract says `dynamic_shared = 49152`.
        assert_eq!(LARGE_SHARED_BYTES, 49_152);
    }
}
