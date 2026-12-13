//! The W8A8 GEMM (0.4.0): FP8 activations times FP8 weights on the FP8 tensor cores, with the
//! checkpoint's scales as shipped. `y = a · w^T` with `a` the `[m][k]` e4m3 codes of the
//! activations and their FP32 scales `[m][k / 128]` (one per row and 128-wide block of `k`), `w`
//! the `[n][k]` e4m3 codes of the weight with its FP32 grid `[n / 128][k / 128]`, and `y` BF16
//! (`m x n`).
//!
//! - `gemm_w8a8_quantize` makes `a` from the BF16 input `x`: each row's every block of 128 values
//!   by the rounding of `torclm_reference::fp8_rows` (`amax / 448`, a division per value,
//!   `cvt.rn.satfinite.e4m3`), one warp a block, as `kv_fp8_quantize` does a KV row.
//! - `gemm_w8a8_small`, `gemm_w8a8_large`, `gemm_w8a8_deep`, chosen by `gemm_mma`'s [`config`]
//!   for the shape (so W8A8 applies to every row the GEMM route takes, the reproducible mode's
//!   small steps included), multiply on `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`.
//! - `gemm_w8a8_reference`, the readable kernel: one warp a `16 x 8` tile of `y`, its fragments
//!   read straight from global memory, the same instruction and the same rule. The three
//!   configurations must give its bits, and it must give the CPU model's
//!   (`torclm_reference::w8a8`).
//!
//! **The output rule** (the plan's). For each output and each 128-wide block `kb` of `k` in
//! ascending order: `p` = the block's partial, four MMAs of 32 chained through `C` from zero in
//! the tensor core (`Promote::PerBlock`: the GB10 accumulates as `truncated:26`, 0.4.0 K5a); `t =
//! p · a_scale[r][kb]` in FP32; `acc = fma(t, grid[c / 128][kb], acc)`, one rounding, `acc`
//! starting at 0; then `y = bf16_rne(acc)`. No split-K, `k` ascending, one rule per output in
//! every kernel: a row's bits depend only on its codes and scales, never on `m`, the tile or the
//! configuration.
//!
//! **Fragments.** For 8-bit types the `m16n8k32` fragments are the BF16 `m16n8k16` ones with each
//! 32-bit register holding four e4m3 bytes instead of two BF16 values (lane `l`, `g = l / 4`,
//! `t = l % 4`: `a[0]` row `g`, bytes `4t .. 4t + 4` of the 32 values; `a[1]` row `g + 8`; `a[2]`,
//! `a[3]` the same rows at bytes `16 + 4t`; `b[0]`, `b[1]` column `g` at `4t` and `16 + 4t`). So a
//! stage row of 128 bytes read by `ldmatrix` 16 bytes at a time gives them as it gives BF16
//! fragments: K-major bytes, no transpose, no conversion.
//!
//! **The prompt configurations** (`large`, `deep`): a block of 8 warps computes a 128 x 128 tile
//! of `y` (`gemm_mma`'s [`large_tile`] order), the warps as 2 x 4, each a 64 x 32 piece (4 x 4
//! MMA tiles). A stage is one 128-wide block of `k`: 128 rows of `a` and 128 of `w`, 128 bytes
//! each (32 KiB), chunk `q` of row `r` stored at chunk `q ^ (r % 8)` so the eight rows an
//! `ldmatrix` phase reads fall in eight different 16-byte bank groups. Each thread holds 64
//! partials (the block's four MMAs) beside its 64 accumulators, which is why the tile is not
//! larger: `gemm_mma_deep`'s 256 x 128 tile would need 256 registers a thread for them. `large`
//! keeps [`LARGE_STAGES`] stages in flight, `deep` (the down projection from 1,024 rows)
//! [`DEEP_STAGES`].
//!
//! **`small`** (at most 16 rows): a block of 4 warps computes 32 columns of every row, one MMA
//! tile a warp, through [`SMALL_STAGES`] stages of 16 rows of `a` and 32 of `w`.
//!
//! Error bound against float64: `bounds::dot_w8a8_output(want, k, sum_abs)` (`dot_mma_output` at
//! depth `128 + 1 + k / 128`, over the products of the dequantized operands), derived in
//! `torclm_reference::compare`.

use crate::fp8::BLOCK;
use crate::registry::ModuleInfo;

pub use crate::gemm_mma::{Config, MAX_ROWS, config, large_tile};

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "gemm_w8a8",
    kernels: &[
        "gemm_w8a8_quantize",
        "gemm_w8a8_reference",
        "gemm_w8a8_small",
        "gemm_w8a8_large",
        "gemm_w8a8_deep",
    ],
};

/// Values of `k` a stage holds: one block of the scales, four FP8 MMAs.
pub const STAGE_K: usize = BLOCK;
/// Words of a stage row (128 bytes), and its 16-byte chunks.
pub(crate) const ROW_WORDS: usize = STAGE_K / 4;
pub(crate) const ROW_CHUNKS: usize = 8;
/// `k` of one FP8 MMA, and the MMAs of a stage.
#[allow(dead_code)] // RED: the kernels arrive in step 2
pub(crate) const MMA_K: usize = 32;
#[allow(dead_code)] // RED: the kernels arrive in step 2
pub(crate) const STAGE_MMAS: usize = STAGE_K / MMA_K;

/// Threads of a block of `gemm_w8a8_quantize` (one warp a block of 128 values).
pub const QUANTIZE_THREADS: u32 = 256;
/// Threads of a block of `gemm_w8a8_reference` (one warp a `16 x 8` tile, 4 tiles side by side).
pub const REFERENCE_THREADS: u32 = 128;
/// Columns of `y` a block of `gemm_w8a8_reference` computes.
pub const REFERENCE_TILE_N: usize = 32;

/// Threads of a block of `gemm_w8a8_small`.
pub const SMALL_THREADS: u32 = 128;
/// Rows a launch on `gemm_w8a8_small` takes at most, and the rows of its `a` stage.
pub const SMALL_MAX_ROWS: usize = 16;
/// Columns of `y` a block of `gemm_w8a8_small` computes.
pub const SMALL_TILE_N: usize = 32;
/// Stages in `gemm_w8a8_small`'s ring.
pub const SMALL_STAGES: usize = 4;
pub(crate) const SMALL_A_STAGE: usize = SMALL_MAX_ROWS * ROW_WORDS;
pub(crate) const SMALL_B_STAGE: usize = SMALL_TILE_N * ROW_WORDS;
pub(crate) const SMALL_A_RING: usize = SMALL_STAGES * SMALL_A_STAGE;
pub(crate) const SMALL_B_RING: usize = SMALL_STAGES * SMALL_B_STAGE;
/// Bytes of static shared memory a block of `gemm_w8a8_small` takes.
pub const SMALL_SHARED_BYTES: usize = 4 * (SMALL_A_RING + SMALL_B_RING);

/// Threads of a block of `gemm_w8a8_large` and `gemm_w8a8_deep`.
pub const TILE_THREADS: u32 = 256;
/// The tile of `y` a block of either prompt configuration computes.
pub const TILE_M: usize = 128;
/// Columns of that tile.
pub const TILE_N: usize = 128;
/// Words of one stage: `TILE_M` rows of `a`, then `TILE_N` rows of `w`.
#[allow(dead_code)] // RED: the kernels arrive in step 2
pub(crate) const TILE_A_STAGE: usize = TILE_M * ROW_WORDS;
pub(crate) const TILE_STAGE: usize = (TILE_M + TILE_N) * ROW_WORDS;
/// Stages in `gemm_w8a8_large`'s ring.
pub const LARGE_STAGES: usize = 2;
/// Stages in `gemm_w8a8_deep`'s ring.
pub const DEEP_STAGES: usize = 3;
/// Bytes of dynamic shared memory a block of `gemm_w8a8_large` takes (its `dynamic_shared`,
/// kept equal by a test).
pub const LARGE_SHARED_BYTES: usize = 4 * LARGE_STAGES * TILE_STAGE;
/// Bytes of dynamic shared memory a block of `gemm_w8a8_deep` takes (the launch opts in).
pub const DEEP_SHARED_BYTES: usize = 4 * DEEP_STAGES * TILE_STAGE;
const _: () = assert!(DEEP_SHARED_BYTES <= 101_376 && LARGE_SHARED_BYTES <= 101_376);
/// Warps of a prompt tile along columns (2 x 4), the piece each computes, and its MMA tiles.
pub(crate) const WARPS_N: usize = 4;
pub(crate) const WARP_M: usize = 64;
pub(crate) const WARP_N: usize = 32;
#[allow(dead_code)] // RED: the kernels arrive in step 2
pub(crate) const WARP_TILES_M: usize = WARP_M / 16;
#[allow(dead_code)] // RED: the kernels arrive in step 2
pub(crate) const WARP_TILES_N: usize = WARP_N / 8;
const _: () = assert!(
    (TILE_M / WARP_M) * (TILE_N / WARP_N) * 32 == TILE_THREADS as usize
        && TILE_N / WARP_N == WARPS_N
        && TILE_N == BLOCK
        && BLOCK.is_multiple_of(SMALL_TILE_N)
);
// The copies: 256 threads take 32 rows of 8 chunks a round (the prompt tiles' 128 + 128 rows in
// 8 rounds); 128 threads take the small stage's 16 rows of `a` (one chunk each) and 32 of `w`
// (two each).
const _: () = assert!(
    TILE_M.is_multiple_of(32)
        && TILE_N.is_multiple_of(32)
        && SMALL_MAX_ROWS * ROW_CHUNKS == SMALL_THREADS as usize
        && SMALL_TILE_N * ROW_CHUNKS == 2 * SMALL_THREADS as usize
);

mod launch;
pub use launch::{GemmW8a8Kernels, kernel_name};
