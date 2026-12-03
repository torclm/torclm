//! Device helpers for BF16 tensor-core tiles: one `mma.sync.aligned.m16n8k16.row.col.f32.bf16`
//! step and the loads that feed it. No kernel here: `mma_probe` proves them on the device, and
//! the tensor-core GEMM is built from them, so the probe's checks test the GEMM's fragment code.
//!
//! One step of 16 along `k`, for one warp:
//!
//! 1. **Global to shared**, [`copy_step_chunk`]: a `rows x 16` BF16 piece (32 bytes a row, two
//!    16-byte chunks) is copied with `cp.async.cg` (16 bytes a thread, straight to shared memory,
//!    not through registers). The caller commits the group (`cp_async_commit_group`), waits for
//!    it (`cp_async_wait_group`) and puts a barrier before any thread reads what another copied.
//! 2. **Shared to registers**, [`load_a`] and [`load_b`]: `ldmatrix` hands each lane its
//!    fragment. `A` (`16 x 16`, row-major: rows of `x`) is four 8 x 8 matrices (`ldmatrix .x4`);
//!    `B` (`8` outputs of `16` values: rows of a weight stored `[out][in]`, which is `B`
//!    column-major, the `.col` operand as it is) is two (`ldmatrix .x2`). No transpose anywhere.
//! 3. **The MMA**, [`mma`]: `D = A · B + C` with `C` the lane's four FP32 accumulators.
//! 4. **The store**, [`acc_coords`]: where each of the lane's four accumulators sits in the
//!    `16 x 8` output tile (cuda-oxide's `mma_frag`, derived once there and not redone here).
//!
//! The fragment layouts, as PTX gives them for lane `l`, `g = l / 4`, `t = l % 4` (register `j`
//! holds two BF16 values, the lower index in the low half):
//!
//! ```text
//! A  a[0]: row g,     k 2t, 2t+1        a[1]: row g + 8, k 2t, 2t+1
//!    a[2]: row g,     k 2t+8, 2t+9      a[3]: row g + 8, k 2t+8, 2t+9
//! B  b[0]: column g,  k 2t, 2t+1        b[1]: column g,  k 2t+8, 2t+9
//! D  d[0], d[1]: row g, columns 2t, 2t+1    d[2], d[3]: row g + 8, columns 2t, 2t+1
//! ```
//!
//! `ldmatrix` gives lane `l` the values `(l / 4, 2 (l % 4))` and `(l / 4, 2 (l % 4) + 1)` of each
//! 8 x 8 matrix it loads, in matrix order, from the row addresses lanes `8 i .. 8 i + 7` supply
//! for matrix `i`. So the matrices are ordered as the registers above: for `A`, rows 0-7 and
//! `k` 0-7, rows 8-15 and `k` 0-7, rows 0-7 and `k` 8-15, rows 8-15 and `k` 8-15; for `B`,
//! `k` 0-7 then `k` 8-15 of the 8 columns. The `mma_fragment_layout` check confirms it on the
//! device, value by value.

use cuda_device::async_copy::cp_async_cg_16;
use cuda_device::mma_frag;
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::wmma::{ldmatrix_x2_shared_u32, ldmatrix_x4_shared_u32, mma_m16n8k16_f32_bf16};

use crate::Bf16;

/// Rows of the `A` tile and of the output tile.
pub const MMA_M: usize = 16;
/// Columns of the output tile: rows of `B`, the weight.
pub const MMA_N: usize = 8;
/// The `k` of one step.
pub const MMA_K: usize = 16;
/// 32-bit words in one row of a step (16 BF16 values, 32 bytes).
pub const STEP_ROW_WORDS: usize = MMA_K / 2;
/// 16-byte chunks in one row of a step.
pub const CHUNKS_PER_ROW: usize = 2;
/// 32-bit words in a 16-byte chunk.
const CHUNK_WORDS: usize = 4;

/// Starts the `cp.async.cg` copy of chunk `chunk` (16 bytes) of a `rows x 16` step tile: row
/// `chunk / 2`, values `8 (chunk % 2) ..` of it. `src` is value `(0, 0)` of the tile in global
/// memory, its rows `src_stride` values apart; `dst` is word 0 of the tile in shared memory, its
/// rows `dst_stride_words` words apart.
///
/// # Safety
/// `chunk < rows * 2`; the 16 source bytes are inside one live global buffer and 16-byte
/// aligned (the buffer is, `src_stride` and the tile's first column are multiples of 8); the 16
/// destination bytes are inside one shared array and 16-byte aligned (`dst` is, and
/// `dst_stride_words` is a multiple of 4); no thread touches them until the copy has been
/// committed, waited for and followed by a barrier.
#[inline(always)]
pub unsafe fn copy_step_chunk(
    dst: *mut u32,
    dst_stride_words: usize,
    src: *const Bf16,
    src_stride: usize,
    chunk: usize,
) {
    let (row, half) = (chunk / CHUNKS_PER_ROW, chunk % CHUNKS_PER_ROW);
    // SAFETY: the caller's contract: both addresses stay in their buffers and are aligned.
    unsafe {
        cp_async_cg_16(
            dst.add(row * dst_stride_words + half * CHUNK_WORDS),
            src.add(row * src_stride + half * 8).cast::<u32>(),
        );
    }
}

/// The shared-memory address (`.shared` state space) of the 16-byte half `half` of row `row` of
/// a step tile.
///
/// # Safety
/// `tile` points into a shared array that holds that row and half.
#[inline(always)]
unsafe fn row_address(tile: *const u32, stride_words: usize, row: usize, half: usize) -> u32 {
    // SAFETY: the caller's contract: the row and half are inside the shared array.
    unsafe {
        cvta_generic_to_shared_u32(
            tile.add(row * stride_words + half * CHUNK_WORDS)
                .cast::<u8>(),
        )
    }
}

/// The lane's `A` fragment of a `16 x 16` step tile in shared memory (`ldmatrix .x4`): lane `l`
/// supplies row `l % 16`, values `8 (l / 16) ..`, so lanes 0-7, 8-15, 16-23 and 24-31 address the
/// four matrices in register order.
///
/// # Safety
/// Called by all 32 lanes of the warp together, outside divergent code; `tile` holds 16 rows of
/// `stride_words` words (a multiple of 4) in a 16-byte aligned shared array; the copies that
/// wrote it have completed and a barrier separates them from this read.
#[inline(always)]
pub unsafe fn load_a(tile: *const u32, stride_words: usize, lane: usize) -> [u32; 4] {
    // SAFETY: lane % 16 < 16 rows and half < 2, inside the tile (caller's contract), and the
    // whole warp executes this call together.
    unsafe {
        ldmatrix_x4_shared_u32(row_address(
            tile,
            stride_words,
            lane % MMA_M,
            (lane / MMA_M) % 2,
        ))
    }
}

/// The lane's `B` fragment of an `8 x 16` step tile (8 outputs, 16 values of `k` each) in shared
/// memory (`ldmatrix .x2`): lane `l` supplies row `l % 8`, values `8 ((l / 8) % 2) ..`; lanes
/// 0-15 address the two matrices and lanes 16-31 repeat them (valid addresses in every lane).
///
/// # Safety
/// As [`load_a`], for 8 rows.
#[inline(always)]
pub unsafe fn load_b(tile: *const u32, stride_words: usize, lane: usize) -> [u32; 2] {
    // SAFETY: lane % 8 < 8 rows and half < 2, inside the tile (caller's contract), and the whole
    // warp executes this call together.
    unsafe {
        ldmatrix_x2_shared_u32(row_address(
            tile,
            stride_words,
            lane % MMA_N,
            (lane / MMA_N) % 2,
        ))
    }
}

/// One step: `acc + A · B`, FP32 accumulation, the lane's four accumulators in and out.
///
/// # Safety
/// Called by all 32 lanes of the warp together, outside divergent code, with fragments loaded by
/// [`load_a`] and [`load_b`] (or laid out as they are).
#[inline(always)]
pub unsafe fn mma(acc: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
    // SAFETY: the caller's contract: the whole warp, converged, with fragments in the layout of
    // the instruction.
    unsafe { mma_m16n8k16_f32_bf16(acc, a, b) }
}

/// Row and column in the `16 x 8` output tile of the lane's accumulator `j` (`0..4`).
#[inline(always)]
pub fn acc_coords(lane: usize, j: usize) -> (usize, usize) {
    mma_frag::acc_coords(lane, j)
}
