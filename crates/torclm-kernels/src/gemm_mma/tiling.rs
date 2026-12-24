//! The tiling of `gemm_mma`: the sizes of its tiles, stages and rings, which configuration a
//! launch takes, the order of the prompt configurations' blocks, the swizzle of a stage, and the
//! launch checks, all plain functions the CPU tests reach.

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
pub(crate) const ROW_WORDS: usize = K_TILE / 2;
pub(crate) const ROW_CHUNKS: usize = 4;
pub(crate) const CHUNK_WORDS: usize = 4;

/// Words of one stage of each operand, and of each ring.
pub(crate) const SMALL_A_STAGE: usize = SMALL_MAX_ROWS * ROW_WORDS;
pub(crate) const SMALL_B_STAGE: usize = SMALL_TILE_N * ROW_WORDS;
pub(crate) const SMALL_A_RING: usize = SMALL_STAGES * SMALL_A_STAGE;
pub(crate) const SMALL_B_RING: usize = SMALL_STAGES * SMALL_B_STAGE;
pub(crate) const LARGE_A_STAGE: usize = LARGE_TILE_M * ROW_WORDS;
pub(crate) const LARGE_B_STAGE: usize = LARGE_TILE_N * ROW_WORDS;
pub(crate) const LARGE_A_RING: usize = LARGE_STAGES * LARGE_A_STAGE;
pub(crate) const LARGE_B_RING: usize = LARGE_STAGES * LARGE_B_STAGE;

/// Bytes of dynamic shared memory a block of `gemm_mma_large` takes: its two rings (the
/// kernel's `dynamic_shared`, a literal there, kept equal by a test). Within the 99 KiB the
/// GB10 allows a block when the launch opts in (the launch contract does, when the kernel is
/// prepared), so a deeper ring or a wider tile is a change of these constants. At 48 KiB a
/// multiprocessor holds two blocks, which measured faster than one block of a deeper ring or a
/// wider tile on every served shape but the down projection, which has [`Config::Deep`]
/// (`docs/kernels.md`).
pub const LARGE_SHARED_BYTES: usize = 4 * (LARGE_A_RING + LARGE_B_RING);
const _: () = assert!(LARGE_SHARED_BYTES <= 101_376);

// The copies: 256 threads take 64 rows of four chunks a round, so every tile's rows are a
// multiple of 64.
const _: () = assert!(
    LARGE_TILE_M.is_multiple_of(64)
        && LARGE_TILE_N.is_multiple_of(64)
        && LARGE_THREADS as usize / ROW_CHUNKS == 64
);

/// Groups of copies `cp.async.wait_group` may leave pending when the oldest stage must have
/// landed: the stages in flight ahead of it.
pub(crate) const SMALL_PENDING: u32 = SMALL_STAGES as u32 - 2;
pub(crate) const LARGE_PENDING: u32 = LARGE_STAGES as u32 - 2;

/// Warps of `gemm_mma_large` along columns (2 x 4), and the piece of the tile each computes.
pub(crate) const LARGE_WARPS_N: usize = 4;
pub(crate) const WARP_M: usize = 64;
pub(crate) const WARP_N: usize = 32;
const _: () = assert!(
    (LARGE_TILE_M / WARP_M) * (LARGE_TILE_N / WARP_N) * 32 == LARGE_THREADS as usize
        && LARGE_TILE_N / WARP_N == LARGE_WARPS_N
);
/// MMA tiles of a warp's piece: 4 of 16 rows, 4 of 8 columns.
pub(crate) const WARP_TILES_M: usize = WARP_M / MMA_M;
pub(crate) const WARP_TILES_N: usize = WARP_N / MMA_N;

/// `gemm_mma_deep`, the configuration of a deep product (`k` more than [`DEEP_K_OVER_N_ABOVE`]
/// times `n`, a projection back from the feed-forward width) of at least [`DEEP_MIN_ROWS`]
/// rows: a 256 x 128 tile of `y` (8 warps as 4 x 2, each a 64 x 64 piece, 4 x 8 MMA tiles),
/// 4 stages, 96 KiB of dynamic shared memory, one block a multiprocessor. Each block reads
/// twice as many rows of `x` against each row of `w` as `gemm_mma_large`.
pub const DEEP_TILE_M: usize = 256;
/// Columns of that tile.
pub const DEEP_TILE_N: usize = 128;
/// Stages in `gemm_mma_deep`'s ring.
pub const DEEP_STAGES: usize = 4;
/// The fewest rows a launch has for `gemm_mma_deep`: below, its 256-row tiles leave too few
/// blocks for 48 multiprocessors (measured slower at 512 rows).
pub const DEEP_MIN_ROWS: usize = 1024;
/// The ratio `k / n` a product must be strictly above for `gemm_mma_deep` (`k > 2 n`): of the
/// served checkpoints' projections only `down` passes (`k` 3 to 5 times `n`); the smallest
/// checkpoint's attention output projection, whose `k` is exactly twice `n` (2,048 x 1,024),
/// stays on `gemm_mma_large`, where it was never measured against the deep tile.
pub const DEEP_K_OVER_N_ABOVE: usize = 2;
pub(crate) const DEEP_A_STAGE: usize = DEEP_TILE_M * ROW_WORDS;
pub(crate) const DEEP_B_STAGE: usize = DEEP_TILE_N * ROW_WORDS;
pub(crate) const DEEP_A_RING: usize = DEEP_STAGES * DEEP_A_STAGE;
/// Bytes of dynamic shared memory a block of `gemm_mma_deep` takes (its `dynamic_shared`,
/// kept equal by a test): the opt-in the launch contract makes is needed here.
pub const DEEP_SHARED_BYTES: usize = 4 * (DEEP_A_RING + DEEP_STAGES * DEEP_B_STAGE);
const _: () = assert!(DEEP_SHARED_BYTES <= 101_376);
const _: () = assert!(DEEP_TILE_M.is_multiple_of(64) && DEEP_TILE_N.is_multiple_of(64));
pub(crate) const DEEP_PENDING: u32 = DEEP_STAGES as u32 - 2;
/// Warps of `gemm_mma_deep` along columns (4 x 2), and the piece of the tile each computes.
pub(crate) const DEEP_WARPS_N: usize = 2;
pub(crate) const DEEP_WARP_N: usize = 64;
pub(crate) const DEEP_WARP_TILES_N: usize = DEEP_WARP_N / MMA_N;
const _: () = assert!(
    (DEEP_TILE_M / WARP_M) * (DEEP_TILE_N / DEEP_WARP_N) * 32 == LARGE_THREADS as usize
        && DEEP_TILE_N / DEEP_WARP_N == DEEP_WARPS_N
);

/// The kernel a launch of `m` rows, `n` columns and depth `k` runs on. Every configuration
/// gives an output the same bits (one accumulator, `k` ascending in steps of 16).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Config {
    /// `gemm_mma_small`: at most 16 rows.
    Small,
    /// `gemm_mma_large`: a prompt.
    Large,
    /// `gemm_mma_deep`: a prompt of at least [`DEEP_MIN_ROWS`] rows through a deep product.
    Deep,
}

/// Which configuration `m x n x k` runs on.
pub const fn config(m: usize, n: usize, k: usize) -> Config {
    if m <= SMALL_MAX_ROWS {
        Config::Small
    } else if m >= DEEP_MIN_ROWS && k > DEEP_K_OVER_N_ABOVE * n {
        Config::Deep
    } else {
        Config::Large
    }
}

/// Which tile of `y` block `block` of `gemm_mma_large` computes, as `(row tile, column tile)`.
/// Blocks run in groups of [`GROUP_M`] row tiles: within a group the row tile moves fastest, so
/// the blocks running at once cover a few row tiles by a few column tiles, and the rows of `x`
/// and of `w` they read are shared in the L2 instead of streamed again by each.
pub const fn large_tile(block: usize, m: usize, n: usize) -> (usize, usize) {
    tile_in_groups(block, m.div_ceil(LARGE_TILE_M), n.div_ceil(LARGE_TILE_N))
}

/// [`large_tile`] for `gemm_mma_deep`'s 256 x 128 tiles.
pub const fn deep_tile(block: usize, m: usize, n: usize) -> (usize, usize) {
    tile_in_groups(block, m.div_ceil(DEEP_TILE_M), n.div_ceil(DEEP_TILE_N))
}

/// Block `block`'s `(row tile, column tile)` of a `tiles_m x tiles_n` grid, in groups of
/// [`GROUP_M`] row tiles, the row tile moving fastest within a group.
pub(crate) const fn tile_in_groups(block: usize, tiles_m: usize, tiles_n: usize) -> (usize, usize) {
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
pub(crate) const fn chunk_word(row: usize, q: usize) -> usize {
    row * ROW_WORDS + (q ^ ((row >> 1) & 3)) * CHUNK_WORDS
}

/// Checks the sizes of a launch (`lens` are `x`, `w` and `y`'s lengths) and returns its number
/// of blocks: `None` when `m` or `n` is zero (nothing to compute).
pub(crate) fn grid(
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
    let blocks = match config(m, n, k) {
        Config::Small => n.div_ceil(SMALL_TILE_N),
        Config::Large => m
            .div_ceil(LARGE_TILE_M)
            .saturating_mul(n.div_ceil(LARGE_TILE_N)),
        Config::Deep => m
            .div_ceil(DEEP_TILE_M)
            .saturating_mul(n.div_ceil(DEEP_TILE_N)),
    };
    u32::try_from(blocks)
        .map(Some)
        .map_err(|_| format!("{blocks} blocks do not fit one grid"))
}

/// Activation columns of the tile of `gemm_mma_large_swiglu` (0.7.0 V4b): a block's 128 stage
/// rows of `w` are 64 gate rows and the 64 matching up rows, so its 128 x 128 tile of the
/// `gate_up` product is a 128 x 64 tile of the activation.
pub const SWIGLU_TILE_N: usize = LARGE_TILE_N / 2;

/// The row of the stacked gate/up weight (`2 inter` rows: the gate rows, then the up rows) that
/// stage row `r` (`< 128`) of `gemm_mma_large_swiglu`'s block at activation column `col0` holds:
/// warp column `wc = r / 32` owns activation columns `col0 + 16 wc .. + 16`; its first 16 stage
/// rows are their gate rows, the next 16 their up rows. So warp column `wc`'s MMA tiles 0 and 1
/// (columns `32 wc .. + 16` of the tile) accumulate the gate values and tiles 2 and 3 the up
/// values of the same 16 activation columns, and a thread holds both accumulators of each
/// output it writes.
pub const fn swiglu_weight_row(r: usize, col0: usize, inter: usize) -> usize {
    let (wc, within) = (r / WARP_N, r % WARP_N);
    let col = col0 + 16 * wc + within % 16;
    if within < 16 { col } else { inter + col }
}

/// Which tile of the activation block `block` of `gemm_mma_large_swiglu` computes, as `(row tile,
/// column tile)` of 128 x 64 tiles: [`large_tile`]'s grouped order.
pub const fn swiglu_tile(block: usize, m: usize, inter: usize) -> (usize, usize) {
    tile_in_groups(block, m.div_ceil(LARGE_TILE_M), inter / SWIGLU_TILE_N)
}

/// The host checks of `gemm_mma_large_swiglu` (`lens`: `x`, the stacked weight `w`, `y`), in
/// order: `k`, `inter`, `m`, the sizes, the lengths; its number of blocks, `None` when `m` is
/// zero.
pub(crate) fn swiglu_grid(
    m: usize,
    inter: usize,
    k: usize,
    (x_len, w_len, y_len): (usize, usize, usize),
) -> Result<Option<u32>, String> {
    if k == 0 || !k.is_multiple_of(K_TILE) {
        return Err(format!(
            "k is {k}; it must be a non-zero multiple of {K_TILE}"
        ));
    }
    if inter == 0 || !inter.is_multiple_of(SWIGLU_TILE_N) {
        return Err(format!(
            "inter is {inter}; it must be a non-zero multiple of {SWIGLU_TILE_N}"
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
        ("w", w_len, size(size(2, inter)?, k)?),
        ("y", y_len, size(m, inter)?),
    ] {
        if have < need {
            return Err(format!("{name} holds {have} values; it needs {need}"));
        }
    }
    if m == 0 {
        return Ok(None);
    }
    let blocks = m
        .div_ceil(LARGE_TILE_M)
        .saturating_mul(inter / SWIGLU_TILE_N);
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
        // gemm_mma_deep's says `dynamic_shared = 98304`: 4 stages of 256 + 128 rows.
        assert_eq!(DEEP_SHARED_BYTES, 4 * (256 + 128) * 64);
        assert_eq!(DEEP_SHARED_BYTES, 98_304);
        assert_eq!(
            grid(2048, 4096, 12_288, lens(2048, 4096, 12_288)),
            Ok(Some(8 * 32))
        );
    }

    #[test]
    fn the_deep_configuration_takes_long_deep_products_only() {
        // The tuned model's shapes: only `down` (4,096 x 12,288) of 1,024 rows or more. The
        // smallest served checkpoint's attention output (1,024 x 2,048: `k` exactly twice `n`)
        // is not deep; its `down` (1,024 x 3,072) is.
        for (n, k) in [
            (6144, 4096),
            (4096, 4096),
            (24_576, 4096),
            (151_936, 4096),
            (1024, 2048),
        ] {
            for m in [17, 1024, 2048, 4096] {
                assert_eq!(config(m, n, k), Config::Large, "{m} x {n} x {k}");
            }
        }
        assert_eq!(config(1023, 4096, 12_288), Config::Large);
        assert_eq!(config(1024, 4096, 12_288), Config::Deep);
        assert_eq!(config(4096, 4096, 12_288), Config::Deep);
        assert_eq!(config(16, 4096, 12_288), Config::Small);
        assert_eq!(config(1024, 1024, 3072), Config::Deep);
        // The next depth a launch takes (a multiple of 32) past twice `n`.
        assert_eq!(config(1024, 1024, 2080), Config::Deep);
        for (m, n) in [(1024usize, 4096usize), (2048, 4096), (1500, 300)] {
            let (tiles_m, tiles_n) = (m.div_ceil(DEEP_TILE_M), n.div_ceil(DEEP_TILE_N));
            let mut seen = vec![false; tiles_m * tiles_n];
            for block in 0..tiles_m * tiles_n {
                let (i, j) = deep_tile(block, m, n);
                assert!(!std::mem::replace(&mut seen[i * tiles_n + j], true));
            }
        }
    }

    #[test]
    fn swiglu_stage_rows_pair_gate_and_up() {
        let inter = 12_288;
        for col0 in [0, 64, inter - 64] {
            let rows: Vec<usize> = (0..LARGE_TILE_N)
                .map(|r| swiglu_weight_row(r, col0, inter))
                .collect();
            // Every gate row of the tile's 64 columns once, and every up row once.
            let mut sorted = rows.clone();
            sorted.sort_unstable();
            let want: Vec<usize> = (col0..col0 + 64)
                .chain(inter + col0..inter + col0 + 64)
                .collect();
            assert_eq!(sorted, want);
            // MMA tiles 0-1 and 2-3 of a warp column: gate and up of the same columns.
            for r in 0..LARGE_TILE_N {
                let (wc, within) = (r / WARP_N, r % WARP_N);
                if within < 16 {
                    assert_eq!(rows[r] + inter, rows[wc * WARP_N + within + 16]);
                    assert_eq!(rows[r], col0 + 16 * wc + within);
                }
            }
        }
    }

    #[test]
    fn swiglu_grid_sizes_and_refusals() {
        let (m, inter, k) = (4096, 12_288, 4096);
        let ok = (m * k, 2 * inter * k, m * inter);
        assert_eq!(swiglu_grid(m, inter, k, ok), Ok(Some((32 * 192) as u32)));
        assert_eq!(swiglu_grid(0, inter, k, (0, ok.1, 0)), Ok(None));
        let refused = |r: Result<Option<u32>, String>, why: &str| {
            let err = r.unwrap_err();
            assert!(err.contains(why), "{why}: {err}");
        };
        refused(swiglu_grid(m, inter, 48, ok), "multiple of 32");
        refused(swiglu_grid(m, 96, k, ok), "multiple of 64");
        refused(swiglu_grid(MAX_ROWS + 1, inter, k, ok), "at most");
        refused(swiglu_grid(m, inter, k, (ok.0 - 1, ok.1, ok.2)), "x holds");
        refused(swiglu_grid(m, inter, k, (ok.0, ok.1 - 1, ok.2)), "w holds");
        refused(swiglu_grid(m, inter, k, (ok.0, ok.1, ok.2 - 1)), "y holds");
        // Every tile once, in the grouped order.
        let (m, inter) = (1300usize, 384usize);
        let (tm, tn) = (m.div_ceil(LARGE_TILE_M), inter / SWIGLU_TILE_N);
        let mut seen = vec![false; tm * tn];
        for b in 0..tm * tn {
            let (r, c) = swiglu_tile(b, m, inter);
            assert!(!seen[r * tn + c]);
            seen[r * tn + c] = true;
        }
    }
}
