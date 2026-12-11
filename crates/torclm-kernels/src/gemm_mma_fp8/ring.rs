//! The device helpers the `gemm_mma_fp8` kernels share: the layout of an FP8 stage, a chunk's
//! asynchronous copy into it, the copies of one tile of `k` into a prompt configuration's rings,
//! and a lane's `B` fragment built from the stage. No kernel here (like `gemm_mma`'s `ring`).

use cuda_device::async_copy::{cp_async_cg_zfill_16, cp_async_commit_group};
use cuda_device::vector::U32x4;

use crate::Bf16;
use crate::fp8;
use crate::gemm_mma::ring::copy_chunk;
use crate::gemm_mma::tiling::{
    CHUNK_WORDS, K_TILE, LARGE_THREADS, ROW_CHUNKS, ROW_WORDS, chunk_word,
};

/// Words in an FP8 stage row (32 values, 32 bytes), and 16-byte chunks in one.
pub(crate) const B_ROW_WORDS: usize = K_TILE / 4;
pub(crate) const B_ROW_CHUNKS: usize = 2;

/// The word of an FP8 stage where chunk `q` (`0..2`, values `16 q ..`) of row `row` starts: the
/// chunks of rows 4 to 7 of every 8 are swapped (an XOR swizzle), so the eight rows a fragment
/// read touches (rows `8 j .. 8 j + 8`, at one chunk) fall on eight different pairs of banks.
#[inline(always)]
pub(crate) const fn b_chunk_word(row: usize, q: usize) -> usize {
    row * B_ROW_WORDS + (q ^ ((row >> 2) & 1)) * CHUNK_WORDS
}

/// Starts the copy of chunk `q` of FP8 stage row `row` from row `src_row` of `w` (rows of `k`
/// bytes, the stage's first value `k0`) into the stage at `stage`, or fills it with zeros when
/// `src_row` is not below `rows`.
///
/// # Safety
/// `w` holds at least `rows * k` bytes and starts 16-byte aligned, `k` and `k0` are multiples of
/// 32 with `k0 + 32 <= k`, `q < 2`, and `stage` is a stage of a 16-byte aligned shared ring
/// holding row `row`; nothing reads that chunk before the copy is waited for and a barrier
/// follows.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn copy_b_chunk(
    stage: *mut u32,
    row: usize,
    q: usize,
    w: &[u8],
    src_row: usize,
    rows: usize,
    k: usize,
    k0: usize,
) {
    let valid = src_row < rows;
    // SAFETY: a valid row's chunk is bytes k0 + 16 q .. + 16 of row src_row < rows: inside w
    // (rows * k <= w.len()) and 16-byte aligned (w is; k, k0 and 16 q are multiples of 16). A
    // row past the end copies 0 bytes from w's start, which is aligned and live, and fills the
    // 16 bytes with zeros. The destination is inside the stage (b_chunk_word < rows of the stage
    // x 8 words) and 16-byte aligned (the ring is, and b_chunk_word is a multiple of 4 words);
    // the caller orders the reads after it.
    unsafe {
        let from = if valid {
            w.as_ptr().add(src_row * k + k0 + q * 16)
        } else {
            w.as_ptr()
        };
        cp_async_cg_zfill_16(
            stage.add(b_chunk_word(row, q)),
            from,
            if valid { 16 } else { 0 },
        );
    }
}

/// A launch's operands: `x` (`m x k` BF16) and `w` (`n x k` FP8).
pub(crate) struct Fp8Operands<'a> {
    pub(crate) x: &'a [Bf16],
    pub(crate) w: &'a [u8],
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
}

/// The copies of tile `t` into its stage of a prompt configuration's rings (`ROWS_A` rows of
/// `x`, `ROWS_B` FP8 rows of `w` a stage, `STAGES` stages), then a commit: `gemm_mma`'s
/// `issue_ring` with an FP8 `B` ring. Thread `tid` copies chunks `tid + 256 c` of `A` (rows
/// `tid / 4 + 64 c`, chunk `tid % 4`) and of `B` (rows `tid / 2 + 128 c`, chunk `tid % 2`).
///
/// # Safety
/// As `issue_ring`, for `tid < 256`, `ROWS_A` a multiple of 64, `ROWS_B` a multiple of 128 and
/// the rings the kernel's, issued in the iteration of tile `t - (STAGES - 1)`, after its
/// barrier, which follows every read of the stage (tile `t - STAGES`'s).
#[inline(always)]
pub(crate) unsafe fn issue_fp8<const ROWS_A: usize, const ROWS_B: usize, const STAGES: usize>(
    t: usize,
    tiles: usize,
    tid: usize,
    (row0, col0): (usize, usize),
    (a_ring, b_ring): (*mut u32, *mut u32),
    ops: &Fp8Operands,
) {
    if t < tiles {
        let stage = t % STAGES;
        let k0 = t * K_TILE;
        let a_stage = a_ring.wrapping_add(stage * ROWS_A * ROW_WORDS);
        let b_stage = b_ring.wrapping_add(stage * ROWS_B * B_ROW_WORDS);
        let (x, w, m, n, k) = (ops.x, ops.w, ops.m, ops.n, ops.k);
        let threads = LARGE_THREADS as usize;
        let mut c = 0usize;
        while c < ROWS_A / 64 {
            let r = tid / ROW_CHUNKS + c * (threads / ROW_CHUNKS);
            // SAFETY: r < ROWS_A, a row of the A stage, inside the ring; x holds m * k values
            // (launch contract), 16-byte aligned with k a multiple of 32 (host checks),
            // k0 + 32 <= k.
            unsafe { copy_chunk(a_stage, r, tid % ROW_CHUNKS, x, row0 + r, m, k, k0) };
            c += 1;
        }
        let mut c = 0usize;
        while c < ROWS_B / 128 {
            let r = tid / B_ROW_CHUNKS + c * (threads / B_ROW_CHUNKS);
            // SAFETY: r < ROWS_B, a row of the B stage, inside the ring; w holds n * k bytes
            // (launch contract), 16-byte aligned with k a multiple of 128 (host checks).
            unsafe { copy_b_chunk(b_stage, r, tid % B_ROW_CHUNKS, w, col0 + r, n, k, k0) };
            c += 1;
        }
    }
    // SAFETY: commits this thread's own copies only.
    unsafe { cp_async_commit_group() };
}

/// The two FP8 values of `pair` dequantized by `fp8::dequant` and packed as an MMA operand
/// register: two BF16 values, the low byte's in the low half. `dequant` returns BF16 values
/// widened to FP32, so the top half of each is its bits.
#[inline(always)]
fn packed(pair: u16, scale: f32) -> u32 {
    let (lo, hi) = fp8::dequant(pair, scale);
    (lo.to_bits() >> 16) | (hi.to_bits() & 0xffff_0000)
}

/// Thread `tid`'s share of an FP8 stage of `ROWS` rows dequantized into a BF16 stage laid out as
/// `gemm_mma`'s (rows of 32 values, its XOR swizzle), so `gemm_mma`'s `ldmatrix` reads give the
/// `B` fragments: chunk `tid % 2` of rows `tid / 2 + 128 c` (16 FP8 values, values `16 (tid % 2)
/// ..`), each pair by `fp8::dequant` with `scale`, written as BF16 chunks `2 (tid % 2)` and
/// `2 (tid % 2) + 1` of the row.
///
/// # Safety
/// `tid < 256`; `fp8` is an FP8 stage of `ROWS` rows in shared memory, copied, waited for and
/// followed by a barrier; `bf16` a BF16 stage of `ROWS` rows (16-byte aligned) that no thread
/// reads until a barrier follows these writes.
#[inline(always)]
pub(crate) unsafe fn dequantize_stage<const ROWS: usize>(
    fp8: *const u32,
    bf16: *mut u32,
    tid: usize,
    scale: f32,
) {
    let threads = LARGE_THREADS as usize;
    let mut c = 0usize;
    while c < ROWS / 128 {
        let (row, q) = (
            tid / B_ROW_CHUNKS + c * (threads / B_ROW_CHUNKS),
            tid % B_ROW_CHUNKS,
        );
        // SAFETY: row < ROWS, a row of both stages; chunk q of the FP8 row and chunks 2 q and
        // 2 q + 1 of the BF16 row are 16-byte aligned (the stages are, the chunk words are
        // multiples of 4) and written by this thread alone (a bijection of tid and c onto rows
        // and chunks).
        unsafe {
            let w = (*fp8.add(b_chunk_word(row, q)).cast::<U32x4>()).to_array();
            *bf16.add(chunk_word(row, 2 * q)).cast::<U32x4>() = U32x4::new([
                packed(w[0] as u16, scale),
                packed((w[0] >> 16) as u16, scale),
                packed(w[1] as u16, scale),
                packed((w[1] >> 16) as u16, scale),
            ]);
            *bf16.add(chunk_word(row, 2 * q + 1)).cast::<U32x4>() = U32x4::new([
                packed(w[2] as u16, scale),
                packed((w[2] >> 16) as u16, scale),
                packed(w[3] as u16, scale),
                packed((w[3] >> 16) as u16, scale),
            ]);
        }
        c += 1;
    }
}

/// The lane's `B` fragment for step `sub` (values `16 sub .. 16 sub + 16` of the stage) of
/// stage row `row` (the weight row of the lane's MMA column, `lane / 4` of its 8): the registers
/// `ldmatrix` gives `gemm_mma` from a BF16 stage (`mma_tile`'s layout: `b[0]` holds values
/// `2 t, 2 t + 1`, `b[1]` values `2 t + 8, 2 t + 9`, `t = lane % 4`), built here from the FP8
/// stage by two 2-byte reads, each pair dequantized with `scale`.
///
/// # Safety
/// `stage` points to an FP8 stage in shared memory holding row `row`, copied, waited for and
/// followed by a barrier; `sub < 2`.
#[inline(always)]
pub(crate) unsafe fn b_fragment(
    stage: *const u32,
    row: usize,
    sub: usize,
    lane: usize,
    scale: f32,
) -> [u32; 2] {
    let t = lane % 4;
    // SAFETY: chunk `sub` of the row is inside the stage (caller's contract); bytes 2 t .. 2 t +
    // 10 of its 16 are inside it and 2-byte aligned (the chunk is 16-byte aligned).
    let (lo, hi) = unsafe {
        let chunk = stage.add(b_chunk_word(row, sub)).cast::<u8>();
        (
            *chunk.add(2 * t).cast::<u16>(),
            *chunk.add(2 * t + 8).cast::<u16>(),
        )
    };
    [packed(lo, scale), packed(hi, scale)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fp8_swizzle_spreads_eight_rows_over_the_banks() {
        // The eight rows a fragment read touches (8 j .. 8 j + 8), at each chunk: the words the
        // lanes read (t / 2 and 2 + t / 2 of the chunk) fall in 16 distinct banks.
        for first in [0usize, 8, 16, 120] {
            for q in 0..B_ROW_CHUNKS {
                for offset in [0usize, 2] {
                    let mut banks: Vec<usize> = (first..first + 8)
                        .flat_map(|r| (0..2).map(move |h| (b_chunk_word(r, q) + offset + h) % 32))
                        .collect();
                    banks.sort_unstable();
                    banks.dedup();
                    assert_eq!(
                        banks.len(),
                        16,
                        "rows {first}.., chunk {q}, offset {offset}"
                    );
                }
            }
        }
        // It permutes the chunks of a row.
        for r in 0..8 {
            let mut words: Vec<usize> = (0..2)
                .map(|q| b_chunk_word(r, q) - r * B_ROW_WORDS)
                .collect();
            words.sort_unstable();
            assert_eq!(words, [0, 4]);
        }
    }
}
