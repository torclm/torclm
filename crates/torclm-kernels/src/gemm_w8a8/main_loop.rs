//! The main loop `gemm_w8a8_large` and `gemm_w8a8_deep` share (0.9.0 W3): the ring of copies,
//! the warp's MMAs over `k` and the promotion of each block, for a tile of `TILE_M` rows. A device
//! helper, no kernel (like `ring`). 0.8.0 had it written out in each kernel; W3 made it generic
//! in the tile so `gemm_w8a8_large` could take a 64-row tile and two blocks an SM.
//!
//! **Same bits at every tile.** Each block's partial is its four MMAs chained through `C` from
//! zero, steps ascending, and each output's promotions run in ascending `k` (the module
//! documentation's rule); the tile decides which outputs a warp holds, never their order.

use cuda_device::async_copy::cp_async_wait_group;
use cuda_device::thread;
use cuda_device::wmma::{ldmatrix_x4_shared_u32, mma_m16n8k32_fp8_f32_e4m3_e4m3};

use super::ring::{Operands, a_scale, issue_tile, promote, x4_address};
use super::{ROW_WORDS, STAGE_MMAS, WARP_TILES_N, stage_words};
use crate::mma_tile::{MMA_M, MMA_N};

/// The accumulators of a warp's piece: `TM` MMA tiles along rows, [`WARP_TILES_N`] along columns.
pub(crate) type Tiles<const TM: usize> = [[[f32; 4]; WARP_TILES_N]; TM];

/// One MMA step's fragments for a warp: `TM` `A` fragments, and the `B` fragments of
/// [`WARP_TILES_N`] tiles as pairs (one `ldmatrix .x4` gives two tiles').
type Fragments<const TM: usize> = ([[u32; 4]; TM], [[u32; 4]; WARP_TILES_N / 2]);

/// The warp's fragments of MMA step `step` of the stage at `a_stage` (`TILE_M` rows of `a`, then
/// the 128 rows of `w`).
///
/// # Safety
/// The whole warp, converged; the stage's rows `warp_row .. + 16 TM` and `w` rows `warp_col ..
/// + 32` copied, waited for and made visible by a barrier; `step < 4`.
#[inline(always)]
unsafe fn fragments<const TILE_M: usize, const TM: usize>(
    a_stage: *const u32,
    (warp_row, warp_col): (usize, usize),
    step: usize,
    lane: usize,
) -> Fragments<TM> {
    let b_stage = a_stage.wrapping_add(TILE_M * ROW_WORDS);
    let mut fa = [[0u32; 4]; TM];
    let mut i = 0usize;
    while i < TM {
        crate::pdl::unroll!();
        // SAFETY: the caller's contract; rows warp_row + 16 i .. + 16 < TILE_M.
        fa[i] = unsafe {
            ldmatrix_x4_shared_u32(x4_address(a_stage, warp_row + i * MMA_M, step, lane))
        };
        i += 1;
    }
    let mut fb = [[0u32; 4]; WARP_TILES_N / 2];
    let mut p = 0usize;
    while p < WARP_TILES_N / 2 {
        crate::pdl::unroll!();
        // SAFETY: the caller's contract; rows warp_col + 16 p .. + 16 < 128 of w.
        fb[p] = unsafe {
            ldmatrix_x4_shared_u32(x4_address(b_stage, warp_col + p * 2 * MMA_N, step, lane))
        };
        p += 1;
    }
    (fa, fb)
}

/// One MMA step of the warp's piece: every tile's partial times the step's fragments.
#[inline(always)]
fn mma_step<const TM: usize>(mut part: Tiles<TM>, (fa, fb): Fragments<TM>) -> Tiles<TM> {
    let mut i = 0usize;
    while i < TM {
        crate::pdl::unroll!();
        let mut j = 0usize;
        while j < WARP_TILES_N {
            crate::pdl::unroll!();
            let pair = fb[j / 2];
            let b = if j.is_multiple_of(2) {
                [pair[0], pair[2]]
            } else {
                [pair[1], pair[3]]
            };
            // SAFETY: the whole warp, converged (every caller's loop bound is one value for all
            // threads), fragments in the m16n8k32 layout.
            part[i][j] = unsafe { mma_m16n8k32_fp8_f32_e4m3_e4m3(part[i][j], fa[i], b) };
            j += 1;
        }
        i += 1;
    }
    part
}

/// Waits for this thread's copies of the block `STAGES - 2` groups behind the newest (a literal:
/// `cp.async.wait_group` takes an immediate).
///
/// # Safety
/// As `cp_async_wait_group`.
#[inline(always)]
unsafe fn wait_block<const STAGES: usize>() {
    const { assert!(STAGES == 2 || STAGES == 3) };
    // SAFETY: the caller's.
    unsafe {
        if STAGES == 2 {
            cp_async_wait_group(0)
        } else {
            cp_async_wait_group(1)
        }
    }
}

/// The main loop of a prompt configuration with tiles of `TILE_M` rows, warps of `TM` MMA tiles
/// along rows (`16 TM` rows, two warp rows a tile) and `STAGES` stages in its ring (the launch's
/// dynamic shared memory at `ring`): every block of `k` in ascending order, its partials promoted
/// into the returned accumulators by the rule. `cells` is the tile's block row of the weight's
/// grid, `tiles` the blocks of `k`.
///
/// # Safety
/// `tid < 256` (the block: 8 warps as 2 x 4), called by every thread of the block with the same
/// `tiles` (the barriers); `ring` the 16-byte aligned dynamic shared memory of
/// `STAGES · stage_words(TILE_M)` words; `a_scales` holds `m · tiles` values, `cells` `tiles`
/// cells; the operands as [`issue_tile`] requires.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn prompt_main_loop<const TILE_M: usize, const TM: usize, const STAGES: usize>(
    tid: usize,
    (row0, col0): (usize, usize),
    (warp_row, warp_col): (usize, usize),
    tiles: usize,
    a_scales: &[f32],
    cells: *const f32,
    ring: *mut u32,
    ops: &Operands,
) -> Tiles<TM> {
    const { assert!(2 * 16 * TM == TILE_M && STAGE_MMAS == 4) };
    let lane = tid % 32;
    let stage_of = |t: usize| ring.wrapping_add((t % STAGES) * stage_words(TILE_M)) as *const u32;
    let mut acc: Tiles<TM> = [[[0.0f32; 4]; WARP_TILES_N]; TM];
    let mut t = 0usize;
    while t < STAGES - 1 {
        // SAFETY: tid < 256, the kernel's ring, the launch contract and host checks on ops;
        // blocks 0 .. STAGES - 1, before any read.
        unsafe { issue_tile::<TILE_M, STAGES>(t, tiles, tid, (row0, col0), ring, ops) };
        t += 1;
    }
    t = 0;
    while t < tiles {
        // This block's scales, read before the wait so their loads overlap it: the cell of the
        // tile's columns, and the activation scale of each of the lane's 2 TM rows.
        // SAFETY: t < tiles, a cell of the block row.
        let cell = unsafe { *cells.add(t) };
        let mut scales = [[0.0f32; 2]; TM];
        let mut i = 0usize;
        while i < TM {
            crate::pdl::unroll!();
            let mut h = 0usize;
            while h < 2 {
                crate::pdl::unroll!();
                let row = row0 + warp_row + i * MMA_M + lane / 4 + h * 8;
                // SAFETY: a_scales holds m · tiles values (the contract), t < tiles.
                scales[i][h] = unsafe { a_scale(a_scales, row, ops.m, tiles, t) };
                h += 1;
            }
            i += 1;
        }
        // SAFETY: waits for this thread's own groups (block t's is STAGES - 2 behind the newest).
        // The barrier makes every thread's copies of block t visible and ends the reads of block
        // t - 1's stage, which the issue below overwrites.
        unsafe { wait_block::<STAGES>() };
        thread::sync_threads();
        // SAFETY: as above; the stage it fills is block t - 1's.
        unsafe {
            issue_tile::<TILE_M, STAGES>(t + STAGES - 1, tiles, tid, (row0, col0), ring, ops)
        };
        let stage = stage_of(t);
        let mut part: Tiles<TM> = [[[0.0f32; 4]; WARP_TILES_N]; TM];
        let mut step = 0usize;
        while step < STAGE_MMAS {
            crate::pdl::unroll!();
            // SAFETY: the whole warp, converged (tiles is one value for all threads); block t's
            // stage, visible since the barrier above; step < 4.
            let cur = unsafe { fragments::<TILE_M, TM>(stage, (warp_row, warp_col), step, lane) };
            part = mma_step::<TM>(part, cur);
            step += 1;
        }
        let mut i = 0usize;
        while i < TM {
            crate::pdl::unroll!();
            let mut j = 0usize;
            while j < WARP_TILES_N {
                crate::pdl::unroll!();
                let mut e = 0usize;
                while e < 4 {
                    crate::pdl::unroll!();
                    acc[i][j][e] = promote(acc[i][j][e], part[i][j][e], scales[i][e / 2], cell);
                    e += 1;
                }
                j += 1;
            }
            i += 1;
        }
        t += 1;
    }
    acc
}
