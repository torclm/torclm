//! The device helpers the `gemm_mma` kernels share: a stage chunk's asynchronous copy (zero
//! fill past the operand), the `ldmatrix` address of a 16-row block of a stage, and the copies
//! of one tile of `k` into a prompt configuration's rings. No kernel here (like `mma_tile`).

use cuda_device::async_copy::{cp_async_cg_zfill_16, cp_async_commit_group};
use cuda_device::shared::cvta_generic_to_shared_u32;

use super::tiling::{
    K_TILE, LARGE_STAGES, LARGE_THREADS, LARGE_TILE_M, LARGE_TILE_N, ROW_CHUNKS, ROW_WORDS,
    chunk_word, swiglu_weight_row,
};
use crate::Bf16;

/// Starts the copy of chunk `q` of stage row `row` from row `src_row` of `src` (rows of `k`
/// values, the stage's first value `k0`) into the stage at `stage`, or fills it with zeros
/// when `src_row` is not below `rows`.
///
/// # Safety
/// `src` holds at least `rows * k` values and starts 16-byte aligned, `k` and `k0` are
/// multiples of 32 with `k0 + 32 <= k`, `q < 4`, and `stage` is a stage of a 16-byte aligned
/// shared ring holding row `row`; nothing reads that chunk before the copy is waited for and
/// a barrier follows.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn copy_chunk(
    stage: *mut u32,
    row: usize,
    q: usize,
    src: &[Bf16],
    src_row: usize,
    rows: usize,
    k: usize,
    k0: usize,
) {
    let valid = src_row < rows;
    // SAFETY: a valid row's chunk is values k0 + 8 q .. + 8 of row src_row < rows: inside
    // src (rows * k <= src.len()) and 16-byte aligned (src is, k, k0 and 8 q are multiples
    // of 8 values). A row past the end copies 0 bytes from src's start, which is aligned
    // and live, and fills the 16 bytes with zeros. The destination is inside the stage
    // (chunk_word < rows of the stage x 16 words) and 16-byte aligned (the ring is, and
    // chunk_word is a multiple of 4 words); the caller orders the reads after it.
    unsafe {
        let from = if valid {
            src.as_ptr().add(src_row * k + k0 + q * 8)
        } else {
            src.as_ptr()
        };
        cp_async_cg_zfill_16(
            stage.add(chunk_word(row, q)),
            from.cast::<u8>(),
            if valid { 16 } else { 0 },
        );
    }
}

/// The `.shared` address lane `lane` gives `ldmatrix` for a 16-row block of a stage starting
/// at row `row0`, step `sub` (values `16 sub ..`): row `row0 + lane % 16`, chunk
/// `2 sub + lane / 16`. With `ldmatrix .x4` this is the `A` fragment of rows `row0 ..`
/// (`mma_tile::load_a`'s order); on rows of `w` it is the `B` fragments of two MMA tiles:
/// registers 0 and 2 for rows `row0 .. + 8`, 1 and 3 for `row0 + 8 ..`.
///
/// # Safety
/// `stage` points into a shared array holding rows `row0 .. row0 + 16` of the stage.
#[inline(always)]
pub(crate) unsafe fn x4_address(stage: *const u32, row0: usize, sub: usize, lane: usize) -> u32 {
    let row = row0 + lane % 16;
    // SAFETY: the caller's contract: the row is inside the shared array.
    unsafe {
        cvta_generic_to_shared_u32(stage.add(chunk_word(row, 2 * sub + lane / 16)).cast::<u8>())
    }
}

/// A launch's operands: `x` (`m x k`) and `w` (`n x k`).
pub(crate) struct Operands<'a> {
    pub(crate) x: &'a [Bf16],
    pub(crate) w: &'a [Bf16],
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
}

/// The copies of tile `t` into its stage of a prompt configuration's rings (`ROWS_A` rows of
/// `x` and `ROWS_B` rows of `w` a stage, `STAGES` stages), then a commit (as
/// `issue_small`). Thread `tid` copies chunks `tid + 256 c` of `A` and of `B`: rows
/// `tid / 4 + 64 c`, chunk `tid % 4`.
///
/// # Safety
/// As `issue_small`, for `tid < 256`, `ROWS_A` and `ROWS_B` multiples of 64 and the rings
/// the kernel's, issued in the iteration of tile `t - (STAGES - 1)`, after its barrier,
/// which follows every read of the stage (tile `t - STAGES`'s).
#[inline(always)]
pub(crate) unsafe fn issue_ring<const ROWS_A: usize, const ROWS_B: usize, const STAGES: usize>(
    t: usize,
    tiles: usize,
    tid: usize,
    (row0, col0): (usize, usize),
    (a_ring, b_ring): (*mut u32, *mut u32),
    ops: &Operands,
) {
    if t < tiles {
        let stage = t % STAGES;
        let (row, q, k0) = (tid / ROW_CHUNKS, tid % ROW_CHUNKS, t * K_TILE);
        let step = LARGE_THREADS as usize / ROW_CHUNKS;
        let a_stage = a_ring.wrapping_add(stage * ROWS_A * ROW_WORDS);
        let b_stage = b_ring.wrapping_add(stage * ROWS_B * ROW_WORDS);
        let (x, w, m, n, k) = (ops.x, ops.w, ops.m, ops.n, ops.k);
        // A fixed number of copies a thread (ROWS / 64, a constant of the instance), so the
        // loops unroll; a bound on the row itself would depend on the thread and stay a loop.
        let mut c = 0usize;
        while c < ROWS_A / 64 {
            let r = row + c * step;
            // SAFETY: r < ROWS_A, a row of the A stage, inside the ring; x holds m * k values
            // (launch contract), 16-byte aligned with k a multiple of 32 (host checks),
            // k0 + 32 <= k.
            unsafe { copy_chunk(a_stage, r, q, x, row0 + r, m, k, k0) };
            c += 1;
        }
        let mut c = 0usize;
        while c < ROWS_B / 64 {
            let r = row + c * step;
            // SAFETY: r < ROWS_B, a row of the B stage, inside the ring; as above for w.
            unsafe { copy_chunk(b_stage, r, q, w, col0 + r, n, k, k0) };
            c += 1;
        }
    }
    // SAFETY: commits this thread's own copies only.
    unsafe { cp_async_commit_group() };
}

/// [`issue_ring`] for `gemm_mma_large_swiglu` (`gemm_mma_large`'s rings): the same copies of `x`;
/// stage row `r` of `w` is row [`swiglu_weight_row`] of the stacked gate/up weight (`ops.n` is
/// `2 inter`), so the block's 128 stage rows are the gate and up rows of its 64 activation
/// columns, from `col0`.
///
/// # Safety
/// As [`issue_ring`] for `gemm_mma_large`'s instance, with `col0 + 64 <= inter` and `w` holding
/// `2 inter` rows.
#[inline(always)]
pub(crate) unsafe fn issue_ring_swiglu(
    t: usize,
    tiles: usize,
    tid: usize,
    (row0, col0): (usize, usize),
    (a_ring, b_ring): (*mut u32, *mut u32),
    ops: &Operands,
) {
    if t < tiles {
        let stage = t % LARGE_STAGES;
        let (row, q, k0) = (tid / ROW_CHUNKS, tid % ROW_CHUNKS, t * K_TILE);
        let step = LARGE_THREADS as usize / ROW_CHUNKS;
        let a_stage = a_ring.wrapping_add(stage * LARGE_TILE_M * ROW_WORDS);
        let b_stage = b_ring.wrapping_add(stage * LARGE_TILE_N * ROW_WORDS);
        let (x, w, m, n, k) = (ops.x, ops.w, ops.m, ops.n, ops.k);
        let inter = n / 2;
        let mut c = 0usize;
        while c < LARGE_TILE_M / 64 {
            let r = row + c * step;
            // SAFETY: as in `issue_ring`.
            unsafe { copy_chunk(a_stage, r, q, x, row0 + r, m, k, k0) };
            c += 1;
        }
        let mut c = 0usize;
        while c < LARGE_TILE_N / 64 {
            let r = row + c * step;
            // SAFETY: r < 128, a row of the B stage; the weight row is below 2 inter = n (the
            // caller's col0 + 64 <= inter), inside w (n * k values, launch contract).
            unsafe {
                copy_chunk(
                    b_stage,
                    r,
                    q,
                    w,
                    swiglu_weight_row(r, col0, inter),
                    n,
                    k,
                    k0,
                )
            };
            c += 1;
        }
    }
    // SAFETY: commits this thread's own copies only.
    unsafe { cp_async_commit_group() };
}
