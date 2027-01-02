//! The device helpers the `gemm_mma_nvfp4` kernels share: the layout of a packed stage, a row's
//! asynchronous copy into it, the copies of one tile of `k` into a prompt configuration's rings,
//! a row's block-scale byte, and a packed stage dequantized into a BF16 tile laid out as
//! `gemm_mma`'s stage. No kernel here (like `gemm_mma`'s `ring`).

use cuda_device::async_copy::{cp_async_cg_zfill_16, cp_async_commit_group};
use cuda_device::vector::{U32x2, U32x4};

use cuda_device::convert::{cvt_bf16x2_f32, cvt_f32x2_f16x2};

use crate::Bf16;
use crate::fp4mma::cvt_f16x2_e2m1x4;
use crate::gemm_mma::ring::copy_chunk;
use crate::gemm_mma::tiling::*;
use crate::gemv_nvfp4::{BLOCK_VALUES, block_scale};

/// Words in a packed stage row: 32 E2M1 values of `k`, 16 bytes, one 16-byte chunk.
pub(crate) const P_ROW_WORDS: usize = K_TILE / 8;
/// Block scales a stage row spans (32 values, two blocks of 16): one per half row.
pub(crate) const STAGE_BLOCKS: usize = K_TILE / BLOCK_VALUES;
const _: () = assert!(STAGE_BLOCKS == 2 && P_ROW_WORDS == 4);

/// Starts the copy of packed stage row `row` from row `src_row` of `packed` (rows of `k / 2`
/// bytes, the stage's first value `k0`) into the stage at `stage`, or fills it with zeros when
/// `src_row` is not below `rows` (zero codes: zero values, whatever the scale).
///
/// # Safety
/// `packed` holds at least `rows * k / 2` bytes and starts 16-byte aligned, `k` and `k0` are
/// multiples of 32 with `k0 + 32 <= k`, and `stage` is a stage of a 16-byte aligned shared ring
/// holding row `row`; nothing reads that row before the copy is waited for and a barrier follows.
#[inline(always)]
pub(crate) unsafe fn copy_packed_row(
    stage: *mut u32,
    row: usize,
    packed: &[u8],
    src_row: usize,
    rows: usize,
    k: usize,
    k0: usize,
) {
    let valid = src_row < rows;
    // SAFETY: a valid row's 16 bytes are bytes k0 / 2 .. + 16 of row src_row < rows: inside
    // packed (rows * k / 2 <= packed.len()) and 16-byte aligned (packed is; k / 2 and k0 / 2 are
    // multiples of 16). A row past the end copies 0 bytes from packed's start, which is aligned
    // and live, and fills the 16 bytes with zeros. The destination row is inside the stage and
    // 16-byte aligned (the ring is, rows are 4 words); the caller orders the reads after it.
    unsafe {
        let from = if valid {
            packed.as_ptr().add(src_row * (k / 2) + k0 / 2)
        } else {
            packed.as_ptr()
        };
        cp_async_cg_zfill_16(
            stage.add(row * P_ROW_WORDS),
            from,
            if valid { 16 } else { 0 },
        );
    }
}

/// A launch's operands: `x` (`m x k` BF16) and the packed codes of `w` (`[n][k / 2]`).
pub(crate) struct Nvfp4Operands<'a> {
    pub(crate) x: &'a [Bf16],
    pub(crate) packed: &'a [u8],
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
}

/// The copies of tile `t` into its stage of a prompt configuration's rings (`ROWS_A` rows of `x`
/// as `gemm_mma` lays them out, `ROWS_B` packed rows of `w`, `STAGES` stages), then a commit.
/// Thread `tid` copies chunks `tid + 256 c` of `A` (rows `tid / 4 + 64 c`, chunk `tid % 4`) and,
/// for `tid < ROWS_B`, packed row `tid`.
///
/// # Safety
/// As `gemm_mma`'s `issue_ring`, for `tid < 256`, `ROWS_A` a multiple of 64, `ROWS_B <= 256` and
/// the rings the kernel's, issued in the iteration of tile `t - (STAGES - 1)`, after its barrier,
/// which follows every read of the stage (tile `t - STAGES`'s).
#[inline(always)]
pub(crate) unsafe fn issue_nvfp4<const ROWS_A: usize, const ROWS_B: usize, const STAGES: usize>(
    t: usize,
    tiles: usize,
    tid: usize,
    (row0, col0): (usize, usize),
    (a_ring, p_ring): (*mut u32, *mut u32),
    ops: &Nvfp4Operands,
) {
    if t < tiles {
        let stage = t % STAGES;
        let k0 = t * K_TILE;
        let a_stage = a_ring.wrapping_add(stage * ROWS_A * ROW_WORDS);
        let p_stage = p_ring.wrapping_add(stage * ROWS_B * P_ROW_WORDS);
        let (x, m, n, k) = (ops.x, ops.m, ops.n, ops.k);
        let step = LARGE_THREADS as usize / ROW_CHUNKS;
        let mut c = 0usize;
        while c < ROWS_A / 64 {
            let r = tid / ROW_CHUNKS + c * step;
            // SAFETY: r < ROWS_A, a row of the A stage, inside the ring; x holds m * k values
            // (launch contract), 16-byte aligned with k a multiple of 32 (host checks),
            // k0 + 32 <= k.
            unsafe { copy_chunk(a_stage, r, tid % ROW_CHUNKS, x, row0 + r, m, k, k0) };
            c += 1;
        }
        if tid < ROWS_B {
            // SAFETY: tid < ROWS_B, a row of the packed stage, inside the ring; packed holds
            // n * k / 2 bytes (launch contract), 16-byte aligned with k a multiple of 32 (host
            // checks).
            unsafe { copy_packed_row(p_stage, tid, ops.packed, col0 + tid, n, k, k0) };
        }
    }
    // SAFETY: commits this thread's own copies only.
    unsafe { cp_async_commit_group() };
}

/// The block-scale byte of half `half` (values `16 half ..`) of tile `t` of weight row `w_row`, or
/// 0 for a row past `n` (whose packed row is zeros).
///
/// # Safety
/// `scales` holds at least `n * k / 16` bytes, `k` is a multiple of 32, `t < k / 32` and
/// `half < 2`.
#[inline(always)]
pub(crate) unsafe fn scale_byte(
    scales: &[u8],
    w_row: usize,
    n: usize,
    k: usize,
    t: usize,
    half: usize,
) -> u8 {
    if w_row < n {
        // SAFETY: w_row < n and t * 2 + half < k / 16, so the index is below n * k / 16.
        unsafe {
            *scales
                .as_ptr()
                .add(w_row * (k / BLOCK_VALUES) + t * STAGE_BLOCKS + half)
        }
    } else {
        0
    }
}

/// `word` (eight E2M1 codes, value `j` in nibble `j`) with every code 8 (`-0`) made code 0 (`+0`),
/// as ModelOpt's table reads it, and every other code kept. `(word & 0x7777_7777) + 0x7777_7777`
/// sets bit 3 of a nibble exactly when its magnitude is not zero (a nibble's sum is at most 14, so
/// nothing carries into the next): those nibbles keep their sign bit.
#[inline(always)]
pub(crate) const fn plus_zero_codes(word: u32) -> u32 {
    let nonzero = ((word & 0x7777_7777) + 0x7777_7777) & 0x8888_8888;
    word & (nonzero | 0x7777_7777)
}

/// The eight values of `word` (value `j` in nibble `j`) dequantized with the block scale `scaled`
/// ([`block_scale`]) as four words of two BF16 values, value order: the codes to FP16 pairs by the
/// native pair conversion ([`cvt_f16x2_e2m1x4`], exact, code 8 read as `+0` by
/// [`plus_zero_codes`]), widened to FP32 (exact), each product rounded once in FP32, then to BF16
/// (to nearest even). The bits of `gemv_nvfp4`'s `dequant_byte_bf16x2` on each byte (the FP16
/// values are the same, and the route factor of its lookup route is 1), checked on every code and
/// scale by `nvfp4_pair_conversion_equals_scalar_all_codes_and_scales`.
#[inline(always)]
pub(crate) fn dequant_word_bf16x4(word: u32, scaled: f32) -> U32x4 {
    let pairs = cvt_f16x2_e2m1x4(plus_zero_codes(word));
    let bf16 = |pair: u32| {
        let (lo, hi) = cvt_f32x2_f16x2(pair);
        cvt_bf16x2_f32(lo * scaled, hi * scaled)
    };
    U32x4::new([
        bf16(pairs[0]),
        bf16(pairs[1]),
        bf16(pairs[2]),
        bf16(pairs[3]),
    ])
}

/// Thread `tid`'s share of a packed stage of `ROWS` rows dequantized into a BF16 tile laid out as
/// `gemm_mma`'s stage (rows of 32 values, its XOR swizzle), so `gemm_mma`'s own `ldmatrix` reads
/// give the `B` fragments: half `tid % 2` (8 bytes, values `16 (tid % 2) ..`, one block) of row
/// `tid / 2`, for `tid < 2 ROWS`, each word by [`dequant_word_bf16x4`] with the block's scale
/// `scale` (its E4M3 byte) and `global`, written as BF16 chunks `2 (tid % 2)` and
/// `2 (tid % 2) + 1` of the row.
///
/// # Safety
/// `tid < 2 ROWS`; `packed` is a packed stage of `ROWS` rows in shared memory, copied, waited for
/// and followed by a barrier; `bf16` a BF16 tile of `ROWS` rows (16-byte aligned) that no thread
/// reads until a barrier follows these writes.
#[inline(always)]
pub(crate) unsafe fn dequantize_half(
    packed: *const u32,
    bf16: *mut u32,
    tid: usize,
    scale: u8,
    global: f32,
) {
    let (row, half) = (tid / 2, tid % 2);
    let scaled = block_scale(scale, global);
    // SAFETY: row < ROWS, a row of both tiles; words 2 half, 2 half + 1 of the packed row (8-byte
    // aligned) and chunks 2 half, 2 half + 1 of the BF16 row (16-byte aligned: the tile is, the
    // chunk words are multiples of 4) are written by this thread alone (tid maps one to one onto
    // rows and halves).
    unsafe {
        let [lo, hi] = (*packed.add(row * P_ROW_WORDS + 2 * half).cast::<U32x2>()).to_array();
        *bf16.add(chunk_word(row, 2 * half)).cast::<U32x4>() = dequant_word_bf16x4(lo, scaled);
        *bf16.add(chunk_word(row, 2 * half + 1)).cast::<U32x4>() = dequant_word_bf16x4(hi, scaled);
    }
}

/// Words of one packed stage, and of each configuration's packed rings.
pub(crate) const SMALL_P_STAGE: usize = SMALL_TILE_N * P_ROW_WORDS;
pub(crate) const SMALL_P_RING: usize = SMALL_STAGES * SMALL_P_STAGE;
pub(crate) const LARGE_P_STAGE: usize = LARGE_TILE_N * P_ROW_WORDS;
pub(crate) const DEEP_P_STAGE: usize = DEEP_TILE_N * P_ROW_WORDS;

/// Bytes of static shared memory a block of `gemm_mma_nvfp4_small` takes: `gemm_mma_small`'s `A`
/// ring (4 KiB), the packed ring (4 stages of 32 rows of 16 bytes, 2 KiB) and the BF16 tile (32
/// rows, 2 KiB).
pub const SMALL_SHARED_BYTES: usize = 4 * (SMALL_A_RING + SMALL_P_RING + SMALL_B_STAGE);
/// Bytes of dynamic shared memory a block of `gemm_mma_nvfp4_large` takes: `gemm_mma_large`'s `A`
/// ring (24 KiB), the packed ring (3 stages of 128 rows, 6 KiB), then the BF16 tile (128 rows,
/// 8 KiB). The kernel's `dynamic_shared`, kept equal by a test.
pub const LARGE_SHARED_BYTES: usize =
    4 * (LARGE_A_RING + LARGE_STAGES * LARGE_P_STAGE + LARGE_B_STAGE);
/// Bytes of dynamic shared memory a block of `gemm_mma_nvfp4_deep` takes: `gemm_mma_deep`'s `A`
/// ring (64 KiB), the packed ring (4 stages of 128 rows, 8 KiB), then the BF16 tile (8 KiB); the
/// launch opts in.
pub const DEEP_SHARED_BYTES: usize = 4 * (DEEP_A_RING + DEEP_STAGES * DEEP_P_STAGE + DEEP_B_STAGE);
const _: () = assert!(LARGE_SHARED_BYTES <= 101_376 && DEEP_SHARED_BYTES <= 101_376);

// The dequantization: 256 threads take the 128 rows of a large or deep tile in halves, one each;
// gemm_mma_nvfp4_small's first 64 threads its 32 rows. Its copies: threads 0 to 31 one packed
// row each, threads 64 to 127 one chunk of its 16 rows of x each.
const _: () = assert!(
    2 * LARGE_TILE_N == LARGE_THREADS as usize
        && 2 * DEEP_TILE_N == LARGE_THREADS as usize
        && 2 * SMALL_TILE_N == 64
        && SMALL_MAX_ROWS * ROW_CHUNKS == 64
        && SMALL_THREADS == 128
        && STAGE_BLOCKS == 2
);

/// `gemm_mma_nvfp4_small`'s copies of tile `t` into its stage, then a commit (an empty group
/// past the last tile). Threads 0 to 31 copy packed row `tid`, threads 64 to 127 chunk
/// `tid - 64` of `A` (16 rows x 4).
///
/// # Safety
/// As `gemm_mma`'s `issue_small`, for `tid < 128`, `rings` the kernel's rings, and the launch
/// contract and host checks on `ops`.
#[inline(always)]
pub(crate) unsafe fn issue_small(
    t: usize,
    tiles: usize,
    tid: usize,
    col0: usize,
    (a_ring, p_ring): (*mut u32, *mut u32),
    ops: &Nvfp4Operands,
) {
    if t < tiles {
        let stage = t % SMALL_STAGES;
        let k0 = t * K_TILE;
        // SAFETY: a packed row tid < 32 of the stage, or an A row (tid - 64) / 4 < 16 of its
        // stage; packed holds n * k / 2 bytes and x m * k values (launch contract), both
        // 16-byte aligned with k a multiple of 32 (host checks), k0 + 32 <= k; the stages are
        // inside the rings.
        unsafe {
            if tid < SMALL_TILE_N {
                let p_stage = p_ring.add(stage * SMALL_P_STAGE);
                copy_packed_row(p_stage, tid, ops.packed, col0 + tid, ops.n, ops.k, k0);
            } else if tid >= 64 {
                let a_stage = a_ring.add(stage * SMALL_A_STAGE);
                let i = tid - 64;
                let (row, q) = (i / ROW_CHUNKS, i % ROW_CHUNKS);
                copy_chunk(a_stage, row, q, ops.x, row, ops.m, ops.k, k0);
            }
        }
    }
    // SAFETY: commits this thread's own copies only.
    unsafe { cp_async_commit_group() };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_8_becomes_code_0_and_nothing_else_changes() {
        // Every code in every nibble: code 8 (-0) goes to 0, the other fifteen stay.
        for code in 0u32..16 {
            for nibble in 0..8 {
                let filler = 0x1234_5679u32 & !(0xf << (4 * nibble));
                let word = filler | (code << (4 * nibble));
                let want = if code == 8 { filler } else { word };
                assert_eq!(plus_zero_codes(word), want, "code {code} nibble {nibble}");
            }
        }
        assert_eq!(plus_zero_codes(0x8888_8888), 0);
        assert_eq!(plus_zero_codes(0xffff_ffff), 0xffff_ffff);
    }

    #[test]
    fn a_half_row_is_one_block_and_two_bf16_chunks() {
        // 16 values: 8 packed bytes (two words), one block scale, two 16-byte BF16 chunks of 8.
        assert_eq!(BLOCK_VALUES, 16);
        assert_eq!(2 * P_ROW_WORDS, K_TILE / 4);
        assert_eq!(ROW_CHUNKS, 2 * STAGE_BLOCKS);
        // The two chunks of each half of a row are distinct and cover the row.
        for row in 0..8 {
            let mut words: Vec<usize> = (0..4)
                .map(|q| chunk_word(row, q) - row * ROW_WORDS)
                .collect();
            words.sort_unstable();
            assert_eq!(words, [0, 4, 8, 12]);
        }
    }
}
