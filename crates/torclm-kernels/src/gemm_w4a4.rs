//! W4A4 (0.6.0 N6, `--gemm-a fp4`): the GEMM route of an NVFP4 checkpoint with FP4 activations.
//! Two kernels, the rule of `oracle/w4a4.py` (the third reference's) bit for bit:
//!
//! - **`gemm_w4a4_quantize`**: a BF16 input `x` (`m x k`) to NVFP4 codes, as ModelOpt's
//!   `NVFP4QTensor.quantize` with the projection's static `input_scale` as the global scale. For
//!   each block of 16 values of a row: `amax = max |x|`; `s = amax / fp32(6 · input_scale)` (an
//!   FP32 division), `1` when it is 0, clamped to `[2^-9, 448]` and rounded to E4M3 (to nearest,
//!   ties to even: `cvt.rn.satfinite.e4m3x2`); `inv = 1 / fp32(s_e4m3 · input_scale)` (a correctly
//!   rounded FP32 division, clamped to FP32's largest value); each `x · inv` in FP32 to E2M1 (to
//!   nearest, ties to the even code, saturated at 6: `fp4mma::cvt_e2m1x2_f32`), the sign kept
//!   (`-0` is code 8). Output: `packed` `[m][k / 2]` (two codes a byte, the first in the low
//!   nibble, as the weights) and `scales` `[m][k / 16]` (E4M3 bytes).
//! - **`gemm_w4a4_mma`**: `y = bf16(fp32(acc · alpha))`, `acc` the FP32 accumulator of the
//!   `mxf4nvf4` MMA (`fp4mma::mma_m16n8k64_nvf4`) over `k` in steps of 64, ascending, from `+0`,
//!   `alpha = fp32(input_scale · weight_scale_2)`; `a` the activations' codes and scales, `b` the
//!   checkpoint's NVFP4 weight (`[n][k / 2]`, `[n][k / 16]`), as stored. The GB10 adds each MMA's
//!   64 scaled products, summed exactly, to the accumulator with one rounding toward zero (`rz`,
//!   measured by the `fp4mma_accumulation` check); `torclm_reference::w4a4` is that model on the
//!   CPU, and the kit compares every output with it bit for bit (`gemm_w4a4_equals_reference`),
//!   which also measures how the accumulator carried from one MMA to the next is added.
//!
//! **Tiles.** A block of 256 threads computes a 128 x 128 tile of `y` (`m` rows guarded, `n` a
//! multiple of 128); its eight warps 32 rows x 64 columns each (2 x 8 MMA tiles). `k` goes in
//! stages of 128 values (two MMAs), through two shared stages filled by `cp.async` (0.9.0 W4):
//! each thread copies two 16-byte chunks of `a`, two of `b` and one scale word of each for the
//! next stage while the current one is multiplied (rows of `a` past `m` zero-filled). A row of a
//! stage is 16 words; word `w` of row `r` is stored at word `w ^ (4 · ((r / 2) % 4))` of it, so a
//! 16-byte chunk stays whole and the fragments, read by `ldmatrix.x4` (one for an A tile of 16
//! rows, one for two B tiles of 8 columns), touch eight different bank groups in each phase.
//! Blocks take their tiles in the grouped order of the other prompt GEMMs ([`tile_of`]: groups of
//! eight row tiles, the row tile moving fastest), so the weight tiles are shared in the L2.
//! A row of `y` gets the same bits whatever `m` and the tile it falls in: each output is its own
//! chain of MMAs over `k`, and no split of `k` exists.

use cuda_device::async_copy::{
    cp_async_ca_4, cp_async_ca_zfill_4, cp_async_cg_16, cp_async_cg_zfill_16,
    cp_async_commit_group, cp_async_wait_group,
};
use cuda_device::convert::cvt_rn_satfinite_e4m3x2_f32;
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::vector::{U32x2, U32x4};
use cuda_device::wmma::ldmatrix_x4_shared_u32;
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, launch_contract, thread};

use crate::Bf16;
use crate::fp4mma;
use crate::mma_tile;
use crate::registry::ModuleInfo;

/// Values that share one block scale.
pub const GROUP: usize = 16;
/// Rows, columns and `k` of a block's tile and stage; `n` and `k` are multiples of it.
pub const TILE: usize = 128;
/// Threads in a block of `gemm_w4a4_mma` (`block = (256, 1, 1)`, kept equal by hand).
pub const THREADS: u32 = 256;
/// Threads in a block of `gemm_w4a4_quantize` (`block = (256, 1, 1)`), one a block of 16 values.
pub const QUANTIZE_THREADS: u32 = 256;
/// The smallest block scale ModelOpt's quantization keeps (`2^-9`, E4M3's smallest subnormal).
pub const MIN_SCALE: f32 = 1.0 / 512.0;
/// The largest E4M3 value.
pub const E4M3_MAX: f32 = 448.0;
/// The largest E2M1 magnitude.
pub const E2M1_MAX: f32 = 6.0;

/// Words of a stage row: 128 E2M1 values.
const ROW_WORDS: usize = TILE / 8;
/// Words of a stage of `a` or `b`: 128 rows.
const STAGE_WORDS: usize = TILE * ROW_WORDS;
/// Scale words of a stage: 128 rows of two (four scales an MMA).
const SCALE_WORDS: usize = TILE * 2;
/// Warps along the rows of a tile; the other two along its columns.
const WARPS_M: usize = 4;
/// Rows and columns of a warp's piece.
const WARP_M: usize = TILE / WARPS_M;
const WARP_N: usize = TILE / 2;
/// MMA tiles of a warp's piece: rows (16 each) and columns (8 each).
const MT: usize = WARP_M / 16;
const NT: usize = WARP_N / 8;

// Each thread copies two chunks of `a` and two of `b` (128 rows of four 16-byte chunks) and one
// scale word of each (128 rows of two) a stage.
const _: () = assert!(
    TILE * 4 == 2 * THREADS as usize
        && SCALE_WORDS == THREADS as usize
        && WARPS_M * 2 * 32 == THREADS as usize
        && NT.is_multiple_of(2)
);

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "gemm_w4a4",
    kernels: &["gemm_w4a4_quantize", "gemm_w4a4_mma"],
};

/// The value of a positive E4M3 byte (sign bit clear, not NaN), exactly.
#[inline(always)]
pub fn ue4m3_to_f32(b: u8) -> f32 {
    let (e, m) = (u32::from((b >> 3) & 0xf), u32::from(b & 7));
    if e == 0 {
        // Subnormal: m · 2^-9, exact.
        m as f32 * MIN_SCALE
    } else {
        f32::from_bits(((e + 120) << 23) | (m << 20))
    }
}

/// The block scale of a block whose largest magnitude is `amax`, before its rounding to E4M3:
/// `amax / fp32(6 · input_scale)`, `1` when that is 0, clamped to `[2^-9, 448]`.
// Two comparisons rather than `f32::clamp`, whose assertion would put a panic path in the kernel.
#[allow(clippy::manual_clamp)]
#[inline(always)]
pub fn block_scale(amax: f32, input_scale: f32) -> f32 {
    let mut s = amax / (E2M1_MAX * input_scale);
    if s == 0.0 {
        s = 1.0;
    }
    if s < MIN_SCALE {
        s = MIN_SCALE;
    }
    if s > E4M3_MAX {
        s = E4M3_MAX;
    }
    s
}

/// The multiplier of a block's values: `1 / fp32(scale · input_scale)`, clamped to FP32's
/// largest value.
#[inline(always)]
pub fn block_inverse(scale: f32, input_scale: f32) -> f32 {
    let inv = 1.0 / (scale * input_scale);
    if inv > f32::MAX { f32::MAX } else { inv }
}

/// The byte of the E2M1 codes of `lo` (low nibble) and `hi`, each with its sign bit as the
/// value's (ModelOpt's `_cast_fp4` keeps the sign of a value that rounds to zero).
#[inline(always)]
fn e2m1_pair(lo: f32, hi: f32) -> u32 {
    let byte = u32::from(fp4mma::cvt_e2m1x2_f32(lo, hi));
    byte | ((lo.to_bits() >> 31) << 3) | ((hi.to_bits() >> 31) << 7)
}

/// Word `w` of row `r` of a stage, swizzled (the module documentation).
#[inline(always)]
const fn swizzled(r: usize, w: usize) -> usize {
    r * ROW_WORDS + (w ^ (((r >> 1) & 3) << 2))
}

/// One block of 16 BF16 values (as 8 words, two values a word, the first in the low half) to
/// NVFP4 by the module documentation's rule: the packed codes (8 bytes, as two words) and the E4M3
/// scale byte. `gemm_w4a4_quantize`'s body, and the fused quantizers' (`add_rmsnorm_rows_a4`,
/// `swiglu_apply_a4`): one function, so the same bits on the same values.
#[inline(always)]
pub fn quantize_block16(words: [u32; 8], input_scale: f32) -> ([u32; 2], u8) {
    let mut v = [0.0f32; 16];
    let mut amax = 0.0f32;
    let mut j = 0usize;
    while j < 8 {
        v[2 * j] = f32::from_bits(words[j] << 16);
        v[2 * j + 1] = f32::from_bits(words[j] & 0xffff_0000);
        j += 1;
    }
    j = 0;
    while j < 16 {
        let a = f32::from_bits(v[j].to_bits() & 0x7fff_ffff);
        if a > amax {
            amax = a;
        }
        j += 1;
    }
    let s = block_scale(amax, input_scale);
    let byte = cvt_rn_satfinite_e4m3x2_f32(s, s) as u8;
    let inv = block_inverse(ue4m3_to_f32(byte), input_scale);
    let mut out = [0u32; 2];
    j = 0;
    while j < 8 {
        let pair = e2m1_pair(v[2 * j] * inv, v[2 * j + 1] * inv);
        out[j / 4] |= pair << (8 * (j % 4));
        j += 1;
    }
    (out, byte)
}

/// Which 128 x 128 tile of `y` block `block` of `gemm_w4a4_mma` computes, as `(row tile, column
/// tile)`: blocks run in groups of `gemm_mma::GROUP_M` row tiles, the row tile moving fastest
/// within a group (`gemm_mma::tile_in_groups`, the order of `gemm_mma` and `gemm_w8a8`), so the
/// blocks in flight share their weight tiles in the L2 instead of streaming the weight again for
/// every row tile (0.7.0 V4b). Only the order of the blocks changes: each output is the same chain
/// of MMAs, so the same bits.
pub const fn tile_of(block: usize, m: usize, n: usize) -> (usize, usize) {
    crate::gemm_mma::tile_in_groups(block, m.div_ceil(TILE), n / TILE)
}

/// Thread `tid`'s fixed place in every stage it copies (the copies' sources as byte offsets of
/// stage 0, 32-bit: the host refuses operands of 4 GiB or more): chunks `tid + 256 i` (row
/// `tid / 4 + 64 i`, chunk `tid % 4`) of `a` and `b`, and scale word `tid` (row `tid / 2`, word
/// `tid % 2`) of each. A row of `a` at or past `m` copies nothing and fills with zeros (source
/// size 0, the address read is `a`'s first byte, valid as `m >= 1`).
struct Copies {
    /// Row `tid / 4` of `a` and `b` (row `+ 64` is `64 · k / 2` bytes on).
    a: u32,
    b: u32,
    /// Rows `tid / 4` and `tid / 4 + 64` of `a` inside `m`.
    a_in: [bool; 2],
    sa: u32,
    sa_in: bool,
    sb: u32,
}

/// Rows between a thread's two chunks of a stage.
const CHUNK_ROWS: usize = THREADS as usize / 4;

#[inline(always)]
fn copies(tid: usize, (row0, col0, m): (usize, usize, usize), k: usize) -> Copies {
    let (row_bytes, scale_bytes) = (k / 2, k / GROUP);
    let (r, p) = (tid / 4, tid % 4);
    let (s_row, s_word) = (tid / 2, tid % 2);
    Copies {
        a: ((row0 + r) * row_bytes + 16 * p) as u32,
        b: ((col0 + r) * row_bytes + 16 * p) as u32,
        a_in: [row0 + r < m, row0 + r + CHUNK_ROWS < m],
        sa: ((row0 + s_row) * scale_bytes + 4 * s_word) as u32,
        sa_in: row0 + s_row < m,
        sb: ((col0 + s_row) * scale_bytes + 4 * s_word) as u32,
    }
}

/// Thread `tid`'s share of stage `kt` copied into buffer `buf` of the shared stages by
/// `cp.async` (no staging registers), at the places [`copies`] gave.
///
/// # Safety
/// Inside `gemm_w4a4_mma` under its launch contract and host checks; `shared` are its four
/// shared arrays of two stages each; no thread reads buffer `buf` until the group holding these
/// copies has been waited for and a barrier follows.
#[inline(always)]
unsafe fn copy_stage(
    shared: (*mut u32, *mut u32, *mut u32, *mut u32),
    src: (&[u8], &[u8], &[u8], &[u8]),
    at: &Copies,
    row_bytes: u32,
    tid: usize,
    kt: usize,
    buf: usize,
) {
    let (a_s, b_s, sa_s, sb_s) = shared;
    let (a, a_scales, b, b_scales) = src;
    let (off, soff) = ((kt * (TILE / 2)) as u32, (kt * (TILE / GROUP)) as u32);
    let mut i = 0usize;
    while i < 2 {
        let rows = (CHUNK_ROWS * i) as u32 * row_bytes;
        let dst = STAGE_WORDS * buf + swizzled(tid / 4 + CHUNK_ROWS * i, 4 * (tid % 4));
        let (a_src, a_size) = if at.a_in[i] {
            (at.a + rows + off, 16)
        } else {
            (0, 0)
        };
        // SAFETY: the sources are inside `a` (a row < m, off + 16 <= k / 2) or `a`'s first
        // byte with nothing read, and inside `b` (row col0 + r < n); 16-byte aligned (host
        // checks, k a multiple of 128); the destination a whole chunk of buffer `buf`, one
        // writer each.
        unsafe {
            cp_async_cg_zfill_16(a_s.add(dst), a.as_ptr().add(a_src as usize), a_size);
            cp_async_cg_16(
                b_s.add(dst),
                b.as_ptr().add((at.b + rows + off) as usize).cast::<u32>(),
            );
        }
        i += 1;
    }
    let (sa_src, sa_size) = if at.sa_in { (at.sa + soff, 4) } else { (0, 0) };
    // SAFETY: as above, for the scales: 4-byte aligned (host check, k / 16 a multiple of 8);
    // one writer each.
    unsafe {
        cp_async_ca_zfill_4(
            sa_s.add(SCALE_WORDS * buf + tid),
            a_scales.as_ptr().add(sa_src as usize),
            sa_size,
        );
        cp_async_ca_4(
            sb_s.add(SCALE_WORDS * buf + tid),
            b_scales.as_ptr().add((at.sb + soff) as usize).cast::<u32>(),
        );
    }
}

#[cuda_module]
mod kernels {
    use super::*;

    /// Thread `q` quantizes block `q` of 16 values of `x` (row `q / (k / 16)`): writes its eight
    /// bytes of codes to `packed[8 q ..]` and its scale to `scales[q]`. `x` and `packed` start on
    /// a 16-byte boundary (host checks).
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (x.len() >= blocks * 16, packed.len() >= blocks * 8, scales.len() >= blocks)
    )]
    pub fn gemm_w4a4_quantize(
        x: &[Bf16],
        input_scale: f32,
        blocks: u64,
        mut packed: DisjointSlice<u8>,
        mut scales: DisjointSlice<u8>,
    ) {
        let q = thread::index_1d().get();
        if q >= blocks as usize {
            return;
        }
        // SAFETY: q < blocks, so values 16 q .. 16 q + 16 are inside x (launch contract); x
        // starts on a 16-byte boundary and 16 q values are 32 q bytes, so both chunks are aligned.
        let words = unsafe {
            let at = x.as_ptr().add(16 * q).cast::<U32x4>();
            let (lo, hi) = ((*at).to_array(), (*at.add(1)).to_array());
            [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
        };
        let (out, byte) = quantize_block16(words, input_scale);
        // SAFETY: 8 q + 8 <= 8 blocks <= packed.len() and q < scales.len() (launch contract);
        // packed starts on a 16-byte boundary, so 8 q bytes in is 8-byte aligned; one thread a
        // block, so no two writes share a byte.
        unsafe {
            *packed.as_mut_ptr().add(8 * q).cast::<U32x2>() = U32x2::new(out);
            *scales.get_unchecked_mut(q) = byte;
        }
    }

    /// Block `blk` computes the 128 x 128 tile of `y` that [`tile_of`] gives: the grouped tile
    /// order of the other prompt GEMMs (the module documentation). The host checks that `n` and `k` are
    /// non-zero multiples of 128, that `a` and `b` start on a 16-byte boundary and the scales on a
    /// 4-byte one.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            a.len() * 2 >= m * k,
            a_scales.len() * 16 >= m * k,
            b.len() * 2 >= n * k,
            b_scales.len() * 16 >= n * k,
            y.len() >= m * n
        )
    )]
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_w4a4_mma(
        a: &[u8],
        a_scales: &[u8],
        b: &[u8],
        b_scales: &[u8],
        alpha: f32,
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        static mut A_S: SharedArray<u32, { 2 * STAGE_WORDS }, 16> = SharedArray::UNINIT;
        static mut B_S: SharedArray<u32, { 2 * STAGE_WORDS }, 16> = SharedArray::UNINIT;
        static mut SA_S: SharedArray<u32, { 2 * SCALE_WORDS }, 16> = SharedArray::UNINIT;
        static mut SB_S: SharedArray<u32, { 2 * SCALE_WORDS }, 16> = SharedArray::UNINIT;

        let tid = thread::threadIdx_x() as usize;
        let (lane, warp) = (tid % 32, tid / 32);
        let (g, t) = (lane / 4, lane % 4);
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let blk = thread::blockIdx_x() as usize;
        let (row_tile, col_tile) = tile_of(blk, m, n);
        let (row0, col0) = (row_tile * TILE, col_tile * TILE);
        let (wm, wn) = (warp % WARPS_M, warp / WARPS_M);
        let tiles = k / TILE;
        let a_s = core::ptr::addr_of_mut!(A_S) as *mut u32;
        let b_s = core::ptr::addr_of_mut!(B_S) as *mut u32;
        let sa_s = core::ptr::addr_of_mut!(SA_S) as *mut u32;
        let sb_s = core::ptr::addr_of_mut!(SB_S) as *mut u32;

        let mut acc = [[0.0f32; 4]; MT * NT];
        let (at, src) = (copies(tid, (row0, col0, m), k), (a, a_scales, b, b_scales));
        // SAFETY: stage 0 into buffer 0, which no thread reads yet (copy_stage's contract).
        unsafe {
            copy_stage((a_s, b_s, sa_s, sb_s), src, &at, (k / 2) as u32, tid, 0, 0);
            cp_async_commit_group();
        }
        let mut kt = 0usize;
        while kt < tiles {
            let buf = kt % 2;
            // SAFETY: stage kt + 1 goes to the other buffer, whose last reads (stage kt - 1)
            // ended at the barrier closing the previous round. An empty group is committed on
            // the last stage, so waiting for all but one always leaves stage kt complete.
            unsafe {
                if kt + 1 < tiles {
                    copy_stage(
                        (a_s, b_s, sa_s, sb_s),
                        src,
                        &at,
                        (k / 2) as u32,
                        tid,
                        kt + 1,
                        1 - buf,
                    );
                }
                cp_async_commit_group();
                cp_async_wait_group(1);
            }
            thread::sync_threads();
            {
                // The scale words of both MMAs of the stage for this lane's two A rows: words
                // 2 r and 2 r + 1 (one 8-byte read a row tile).
                let mut sfa2 = [[0u32; 2]; MT];
                let mut mi = 0usize;
                while mi < MT {
                    let r = wm * WARP_M + mi * 16 + g + if t & 1 == 0 { 0 } else { 8 };
                    // SAFETY: 2 r + 1 < 256 = SCALE_WORDS, stored before the barrier above; 2 r
                    // is even and the array 16-byte aligned, so the pair is 8-byte aligned.
                    sfa2[mi] = unsafe {
                        (*sa_s.add(SCALE_WORDS * buf + 2 * r).cast::<U32x2>()).to_array()
                    };
                    mi += 1;
                }
                let mut kk = 0usize;
                while kk < 2 {
                    let mut fa = [[0u32; 4]; MT];
                    let mut mi = 0usize;
                    while mi < MT {
                        // ldmatrix .x4: lanes 8 j .. 8 j + 7 address matrix j, rows `8 (j % 2)`
                        // on, chunk `2 kk + j / 2` (words `8 kk + 4 (j / 2) ..`), so register j
                        // holds fp4mma's `a[j]` (the module documentation).
                        let r = wm * WARP_M + mi * 16 + (lane % 8) + 8 * ((lane / 8) % 2);
                        // SAFETY: r < 128 and the chunk < 4: inside the stage, 16-byte aligned
                        // (swizzled keeps chunks whole), stored before the barrier above; the
                        // whole warp, converged.
                        fa[mi] = unsafe {
                            ldmatrix_x4_shared_u32(cvta_generic_to_shared_u32(
                                a_s.add(STAGE_WORDS * buf + swizzled(r, 8 * kk + 4 * (lane / 16)))
                                    .cast::<u8>(),
                            ))
                        };
                        mi += 1;
                    }
                    let mut ni = 0usize;
                    while ni < NT {
                        // ldmatrix .x4 over two MMA tiles of columns: matrix j is columns of
                        // tile `ni + j / 2`, chunk `2 kk + j % 2`: registers 0-1 are `b` of tile
                        // ni, 2-3 of tile ni + 1.
                        let c = wn * WARP_N + (ni + lane / 16) * 8 + (lane % 8);
                        // SAFETY: c < 128: as above.
                        let fb4 = unsafe {
                            ldmatrix_x4_shared_u32(cvta_generic_to_shared_u32(
                                b_s.add(
                                    STAGE_WORDS * buf + swizzled(c, 8 * kk + 4 * ((lane / 8) % 2)),
                                )
                                .cast::<u8>(),
                            ))
                        };
                        let mut h = 0usize;
                        while h < 2 {
                            let cc = wn * WARP_N + (ni + h) * 8 + g;
                            // SAFETY: 2 cc + kk < 256: as above.
                            let sfb = unsafe { *sb_s.add(SCALE_WORDS * buf + 2 * cc + kk) };
                            let fb = [fb4[2 * h], fb4[2 * h + 1]];
                            let mut mi = 0usize;
                            while mi < MT {
                                // SAFETY: the whole warp, converged (`tiles` is one value for
                                // the block); operands in fp4mma's layout.
                                acc[mi * NT + ni + h] = unsafe {
                                    fp4mma::mma_m16n8k64_nvf4(
                                        fa[mi],
                                        fb,
                                        sfa2[mi][kk],
                                        sfb,
                                        acc[mi * NT + ni + h],
                                    )
                                };
                                mi += 1;
                            }
                            h += 1;
                        }
                        ni += 2;
                    }
                    kk += 1;
                }
            }
            // Every read of buffer `buf` ends before the round after next copies over it.
            thread::sync_threads();
            kt += 1;
        }

        let mut mi = 0usize;
        while mi < MT {
            let mut ni = 0usize;
            while ni < NT {
                let mut j = 0usize;
                while j < 4 {
                    let (r, c) = mma_tile::acc_coords(lane, j);
                    let row = row0 + wm * WARP_M + mi * 16 + r;
                    let col = col0 + wn * WARP_N + ni * 8 + c;
                    if row < m {
                        // SAFETY: row < m and col < n, so row · n + col < m · n <= y.len()
                        // (launch contract); (lane, j) to (r, c) is a bijection and warps and
                        // blocks own disjoint pieces of y.
                        unsafe {
                            *y.get_unchecked_mut(row * n + col) =
                                Bf16::from_f32(acc[mi * NT + ni][j] * alpha)
                        };
                    }
                    j += 1;
                }
                ni += 1;
            }
            mi += 1;
        }
    }
}

mod launch;

pub use launch::{GemmW4a4Kernels, matmul_grid, quantize_grid};

#[cfg(test)]
mod tests;
