//! The device helpers the `gemm_w8a8` kernels share: the layout of a stage (rows of 128 bytes, one
//! block of `k`), a chunk's asynchronous copy into it, the `ldmatrix` addresses of the FP8
//! fragments, the copies of one block of `k` into each configuration's ring, and the promotion of
//! a block's partial. No kernel here (like `gemm_mma`'s `ring`).

use cuda_device::async_copy::{cp_async_cg_zfill_16, cp_async_commit_group};
use cuda_device::shared::cvta_generic_to_shared_u32;

use super::{
    ROW_CHUNKS, ROW_WORDS, SMALL_A_STAGE, SMALL_B_STAGE, SMALL_MAX_ROWS, SMALL_STAGES, STAGE_K,
    TILE_N, TILE_THREADS, stage_words,
};

/// Words of a 16-byte chunk.
const CHUNK_WORDS: usize = 4;

/// The word of a stage where chunk `q` (`0..8`, bytes `16 q ..`) of row `row` starts: chunk `q` is
/// stored at `q ^ (row % 8)`, so the eight rows an `ldmatrix` phase reads (eight consecutive rows
/// from a multiple of 8, at one chunk) fall on the eight 16-byte bank groups of a 128-byte line.
#[inline(always)]
pub(crate) const fn chunk_word(row: usize, q: usize) -> usize {
    row * ROW_WORDS + (q ^ (row % 8)) * CHUNK_WORDS
}

/// A launch's operands: the activations' codes `a` (`m x k`) and the weight's `w` (`n x k`).
pub(crate) struct Operands<'a> {
    pub(crate) a: &'a [u8],
    pub(crate) w: &'a [u8],
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
}

/// Starts the copy of chunk `q` of stage row `row` from row `src_row` of `src` (rows of `k`
/// codes, the stage's first value `k0`) into the stage at `stage`, or fills it with zeros when
/// `src_row` is not below `rows` (zero codes: a product of zero, which no output keeps).
///
/// # Safety
/// `src` holds at least `rows * k` bytes and starts 16-byte aligned, `k` and `k0` are multiples of
/// 128 with `k0 + 128 <= k`, `q < 8`, and `stage` is a stage of a 16-byte aligned shared ring
/// holding row `row`; nothing reads that chunk before the copy is waited for and a barrier
/// follows.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn copy_chunk(
    stage: *mut u32,
    row: usize,
    q: usize,
    src: &[u8],
    src_row: usize,
    rows: usize,
    k: usize,
    k0: usize,
) {
    let valid = src_row < rows;
    // SAFETY: a valid row's chunk is bytes k0 + 16 q .. + 16 of row src_row < rows: inside src
    // (rows * k <= src.len()) and 16-byte aligned (src is; k, k0 and 16 q are multiples of 16). A
    // row past the end copies 0 bytes from src's start, which is aligned and live, and fills the
    // 16 bytes with zeros. The destination is inside the stage (chunk_word < rows of the stage x
    // 32 words) and 16-byte aligned (the ring is, and chunk_word is a multiple of 4 words); the
    // caller orders the reads after it.
    unsafe {
        let from = if valid {
            src.as_ptr().add(src_row * k + k0 + q * 16)
        } else {
            src.as_ptr()
        };
        cp_async_cg_zfill_16(
            stage.add(chunk_word(row, q)),
            from,
            if valid { 16 } else { 0 },
        );
    }
}

/// The `.shared` address lane `lane` gives `ldmatrix .x4` for 16 rows of a stage from `row0`,
/// MMA step `step` (bytes `32 step ..`): row `row0 + lane % 16`, chunk `2 step + lane / 16`. On
/// rows of `a` this is the `A` fragment of an `m16n8k32` (registers: rows 0-7 at bytes 0-15 of the
/// step, rows 8-15 there, rows 0-7 at 16-31, rows 8-15 there); on rows of `w`, the `B` fragments
/// of two MMA tiles: registers 0 and 2 for rows `row0 .. + 8`, 1 and 3 for `row0 + 8 ..`.
///
/// # Safety
/// `stage` points into a shared array holding rows `row0 .. row0 + 16` of the stage; `step < 4`.
#[inline(always)]
pub(crate) unsafe fn x4_address(stage: *const u32, row0: usize, step: usize, lane: usize) -> u32 {
    let row = row0 + lane % 16;
    // SAFETY: the caller's contract: the row is inside the shared array, the chunk below 8.
    unsafe {
        cvta_generic_to_shared_u32(
            stage
                .add(chunk_word(row, 2 * step + lane / 16))
                .cast::<u8>(),
        )
    }
}

/// The `.shared` address lane `lane` gives `ldmatrix .x2` for the `B` fragment of 8 rows of `w`
/// from `row0`, step `step`: row `row0 + lane % 8`, chunk `2 step + (lane / 8) % 2` (lanes 16 to
/// 31 repeat lanes 0 to 15, valid addresses in every lane).
///
/// # Safety
/// `stage` points into a shared array holding rows `row0 .. row0 + 8` of the stage; `step < 4`.
#[inline(always)]
pub(crate) unsafe fn x2_address(stage: *const u32, row0: usize, step: usize, lane: usize) -> u32 {
    let row = row0 + lane % 8;
    // SAFETY: the caller's contract.
    unsafe {
        cvta_generic_to_shared_u32(
            stage
                .add(chunk_word(row, 2 * step + (lane / 8) % 2))
                .cast::<u8>(),
        )
    }
}

/// The copies of block `t` of `k` into its stage of a prompt configuration's ring (`STAGES`
/// stages of `stage_words(ROWS_A)` words: `ROWS_A` rows of `a`, then 128 of `w`), then a commit (an empty group
/// past the last block, so there is one group a block). Thread `tid` copies chunk `tid % 8` of rows
/// `tid / 8 + 32 c` of each.
///
/// # Safety
/// `tid < 256`; `ring` the kernel's ring; `a` and `w` hold `m · k` and `n · k` bytes (launch
/// contract), both 16-byte aligned with `k` a multiple of 128 (host checks); issued in the
/// iteration of block `t - (STAGES - 1)`, after its barrier, which follows every read of the
/// stage (block `t - STAGES`'s).
#[inline(always)]
pub(crate) unsafe fn issue_tile<const ROWS_A: usize, const STAGES: usize>(
    t: usize,
    tiles: usize,
    tid: usize,
    (row0, col0): (usize, usize),
    ring: *mut u32,
    ops: &Operands,
) {
    if t < tiles {
        let stage = ring.wrapping_add((t % STAGES) * stage_words(ROWS_A));
        let b_stage = stage.wrapping_add(ROWS_A * ROW_WORDS);
        let (q, k0) = (tid % ROW_CHUNKS, t * STAGE_K);
        let step = TILE_THREADS as usize / ROW_CHUNKS;
        let mut c = 0usize;
        while c < ROWS_A / step {
            let r = tid / ROW_CHUNKS + c * step;
            // SAFETY: r < ROWS_A, a row of the stage's a part; as the contract says for a.
            unsafe { copy_chunk(stage, r, q, ops.a, row0 + r, ops.m, ops.k, k0) };
            c += 1;
        }
        let mut c = 0usize;
        while c < TILE_N / step {
            let r = tid / ROW_CHUNKS + c * step;
            // SAFETY: r < 128, a row of the stage's w part; as the contract says for w.
            unsafe { copy_chunk(b_stage, r, q, ops.w, col0 + r, ops.n, ops.k, k0) };
            c += 1;
        }
    }
    // SAFETY: commits this thread's own copies only.
    unsafe { cp_async_commit_group() };
}

/// `gemm_w8a8_small`'s copies of block `t` into its stages, then a commit: thread `tid` copies
/// chunk `tid % 8` of row `tid / 8` of `a` (16 rows) and of rows `tid / 8` and `tid / 8 + 16` of
/// `w` (32 rows from `col0`).
///
/// # Safety
/// As [`issue_tile`], for `tid < 128`, the rings `gemm_w8a8_small`'s and `m <= 16`.
#[inline(always)]
pub(crate) unsafe fn issue_small(
    t: usize,
    tiles: usize,
    tid: usize,
    col0: usize,
    (a_ring, b_ring): (*mut u32, *mut u32),
    ops: &Operands,
) {
    if t < tiles {
        let stage = t % SMALL_STAGES;
        let (row, q, k0) = (tid / ROW_CHUNKS, tid % ROW_CHUNKS, t * STAGE_K);
        let a_stage = a_ring.wrapping_add(stage * SMALL_A_STAGE);
        let b_stage = b_ring.wrapping_add(stage * SMALL_B_STAGE);
        // SAFETY: row < 16, a row of the a stage; row and row + 16 < 32, rows of the w stage; as
        // issue_tile's contract for the operands.
        unsafe {
            copy_chunk(a_stage, row, q, ops.a, row, ops.m, ops.k, k0);
            copy_chunk(b_stage, row, q, ops.w, col0 + row, ops.n, ops.k, k0);
            copy_chunk(
                b_stage,
                row + SMALL_MAX_ROWS,
                q,
                ops.w,
                col0 + row + SMALL_MAX_ROWS,
                ops.n,
                ops.k,
                k0,
            );
        }
    }
    // SAFETY: commits this thread's own copies only.
    unsafe { cp_async_commit_group() };
}

/// The activation scale of row `row` for block `t` (`blocks` a row), or 0 for a row past `m`
/// (whose codes are zeros and whose outputs are not written).
///
/// # Safety
/// `a_scales` holds `m · blocks` values (launch contract and host checks) and `t < blocks`.
#[inline(always)]
pub(crate) unsafe fn a_scale(
    a_scales: &[f32],
    row: usize,
    m: usize,
    blocks: usize,
    t: usize,
) -> f32 {
    if row < m {
        // SAFETY: row < m and t < blocks, so the index is below m · blocks <= a_scales.len().
        unsafe { *a_scales.get_unchecked(row * blocks + t) }
    } else {
        0.0
    }
}

/// One block's promotion of a partial `p` (the four MMAs' `D`) into the output accumulator: `t =
/// p · a_scale` in FP32, then `fma(t, cell, acc)`, one rounding.
#[inline(always)]
pub(crate) fn promote(acc: f32, p: f32, a_scale: f32, cell: f32) -> f32 {
    (p * a_scale).mul_add(cell, acc)
}
