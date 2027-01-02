//! The W8A8 GEMM (0.4.0): FP8 activations times FP8 weights on the FP8 tensor cores, with the
//! checkpoint's scales as shipped. `y = a · w^T` with `a` the `[m][k]` e4m3 codes of the
//! activations and their FP32 scales `[m][k / 128]` (one per row and 128-wide block of `k`), `w`
//! the `[n][k]` e4m3 codes of the weight with its FP32 grid `[n / 128][k / 128]`, and `y` BF16
//! (`m x n`).
//!
//! - `gemm_w8a8_quantize` makes `a` from the BF16 input `x`: each row's every block of 128 values
//!   by the rounding of `torclm_reference::fp8_rows` (`amax / 448`, a division per value,
//!   `cvt.rn.satfinite.e4m3`), one warp a block, as `kv_fp8_quantize` does a KV row. The engine
//!   runs it for the `o` projection's input and for a layer range's first input only; the other
//!   inputs are quantized by the kernel that writes them, by the same rule ([`quantize_four`]:
//!   `add_rmsnorm_rows_a8`, `swiglu_apply_a8`, 0.4.0 K6).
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
//! **The prompt configurations** (`large`, `deep`): a block of 8 warps computes a tile of `y`
//! 128 columns wide (`gemm_mma`'s [`large_tile`] order), the warps as 2 x 4. `deep` (the down
//! projection from 1,024 rows) takes 128 rows, each warp a 64 x 32 piece (4 x 4 MMA tiles), with
//! [`DEEP_STAGES`] stages in flight: each thread holds 64 partials (the block's four MMAs) beside
//! its 64 accumulators, 226 registers, one block a multiprocessor. `large` takes 64 rows, each
//! warp 32 x 32 (2 x 4 MMA tiles), [`LARGE_STAGES`] stages, under `launch_bounds(256, 2)`: 32
//! partials and 32 accumulators a thread, at most 128 registers, so two blocks share a
//! multiprocessor and one block's MMAs run while the other waits on its own (0.9.0 W3: at 128
//! rows the kernel waited on its MMAs' latency, one block of 8 warps a multiprocessor). A stage is
//! one 128-wide block of `k`: the tile's rows of `a` and 128 of `w`, 128 bytes each, chunk `q` of
//! row `r` stored at chunk `q ^ (r % 8)` so the eight rows an `ldmatrix` phase reads fall in eight
//! different 16-byte bank groups. Both run `main_loop`'s loop, generic in the tile.
//!
//! **`small`** (at most 16 rows): a block of 4 warps computes 32 columns of every row, one MMA
//! tile a warp, through [`SMALL_STAGES`] stages of 16 rows of `a` and 32 of `w`.
//!
//! Error bound against float64: `bounds::dot_w8a8_output(want, k, sum_abs)` (`dot_mma_output` at
//! depth `128 + 1 + k / 128`, over the products of the dequantized operands), derived in
//! `torclm_reference::compare`.

use cuda_device::async_copy::cp_async_wait_group;
use cuda_device::vector::U32x2;
use cuda_device::wmma::{
    ldmatrix_x2_shared_u32, ldmatrix_x4_shared_u32, mma_m16n8k32_fp8_f32_e4m3_e4m3,
};
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, launch_contract, thread};

use crate::Bf16;
use crate::fp8::BLOCK;
use crate::kv_fp8::{encode_pair, magnitude, row_scale, warp_max};
use crate::mma_tile::{self, MMA_M, MMA_N};
use crate::registry::ModuleInfo;
use ring::{Operands, a_scale, issue_small, promote, x2_address, x4_address};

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
pub(crate) const MMA_K: usize = 32;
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
// The W8A8 and BF16 GEMMs change configuration at the same row count, so the decode route and
// its row buckets (`torclm_model::ROW_BUCKETS`) see one boundary.
const _: () = assert!(SMALL_MAX_ROWS == crate::gemm_mma::SMALL_MAX_ROWS);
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
/// Rows of the tile of `y` a block of `gemm_w8a8_large` computes (two blocks a multiprocessor).
pub const LARGE_TILE_M: usize = 64;
/// Rows of the tile of `y` a block of `gemm_w8a8_deep` computes.
pub const DEEP_TILE_M: usize = 128;
/// Columns of the tile of either prompt configuration: one block row of the weight's grid.
pub const TILE_N: usize = 128;
/// Words of one stage of a prompt configuration of `rows_a` rows of `a`: those rows, then
/// `TILE_N` rows of `w`.
pub(crate) const fn stage_words(rows_a: usize) -> usize {
    (rows_a + TILE_N) * ROW_WORDS
}
/// Stages in `gemm_w8a8_large`'s ring.
pub const LARGE_STAGES: usize = 2;
/// Stages in `gemm_w8a8_deep`'s ring.
pub const DEEP_STAGES: usize = 3;
/// Bytes of dynamic shared memory a block of `gemm_w8a8_large` takes (its `dynamic_shared`,
/// kept equal by a test).
pub const LARGE_SHARED_BYTES: usize = 4 * LARGE_STAGES * stage_words(LARGE_TILE_M);
/// Bytes of dynamic shared memory a block of `gemm_w8a8_deep` takes (the launch opts in).
pub const DEEP_SHARED_BYTES: usize = 4 * DEEP_STAGES * stage_words(DEEP_TILE_M);
const _: () = assert!(DEEP_SHARED_BYTES <= 101_376 && LARGE_SHARED_BYTES <= 101_376);
// Two `gemm_w8a8_large` blocks fit a multiprocessor's 100 KiB of shared memory, with the 1 KiB
// the hardware reserves for each block.
const _: () = assert!(2 * (LARGE_SHARED_BYTES + 1024) <= 102_400);
/// Warps of a prompt tile along columns (2 x 4), the piece each computes, and its MMA tiles:
/// 32 x 32 in `large`, 64 x 32 in `deep`.
pub(crate) const WARPS_N: usize = 4;
pub(crate) const LARGE_WARP_M: usize = 32;
pub(crate) const DEEP_WARP_M: usize = 64;
pub(crate) const WARP_N: usize = 32;
pub(crate) const LARGE_WARP_TILES_M: usize = LARGE_WARP_M / 16;
pub(crate) const DEEP_WARP_TILES_M: usize = DEEP_WARP_M / 16;
pub(crate) const WARP_TILES_N: usize = WARP_N / 8;
const _: () = assert!(
    (LARGE_TILE_M / LARGE_WARP_M) * (TILE_N / WARP_N) * 32 == TILE_THREADS as usize
        && (DEEP_TILE_M / DEEP_WARP_M) * (TILE_N / WARP_N) * 32 == TILE_THREADS as usize
        && TILE_N / WARP_N == WARPS_N
        && TILE_N == BLOCK
        && BLOCK.is_multiple_of(SMALL_TILE_N)
);

/// Which tile of `y` block `block` of a prompt configuration with tiles of `tile_m` rows
/// computes, as `(row tile, column tile)`: `gemm_mma`'s grouped order ([`large_tile`]).
pub const fn prompt_tile(block: usize, m: usize, n: usize, tile_m: usize) -> (usize, usize) {
    crate::gemm_mma::tile_in_groups(block, m.div_ceil(tile_m), n.div_ceil(TILE_N))
}
// The copies: 256 threads take 32 rows of 8 chunks a round (the prompt tiles' 128 + 128 rows in
// 8 rounds); 128 threads take the small stage's 16 rows of `a` (one chunk each) and 32 of `w`
// (two each).
const _: () = assert!(
    LARGE_TILE_M.is_multiple_of(32)
        && DEEP_TILE_M.is_multiple_of(32)
        && TILE_N.is_multiple_of(32)
        && SMALL_MAX_ROWS * ROW_CHUNKS == SMALL_THREADS as usize
        && SMALL_TILE_N * ROW_CHUNKS == 2 * SMALL_THREADS as usize
);

/// The four BF16 values of two words (the lower half of each first, little endian), widened
/// exactly to `f32`.
#[inline(always)]
pub fn widen_four(w: [u32; 2]) -> [f32; 4] {
    [
        f32::from_bits(w[0] << 16),
        f32::from_bits(w[0] & 0xffff_0000),
        f32::from_bits(w[1] << 16),
        f32::from_bits(w[1] & 0xffff_0000),
    ]
}

/// One block of 128 activations quantized by `gemm_w8a8_quantize`'s rule, lane `l` of the warp
/// holding values `4 l .. 4 l + 4` (BF16 values widened exactly): the block's largest magnitude
/// over the warp ([`warp_max`]), its scale ([`row_scale`]), and the lane's four codes as two
/// pairs, the lower value in the low byte ([`encode_pair`]). The kernels that write a
/// projection's input and quantize it as they go (`add_rmsnorm_rows_a8`, `swiglu_apply_a8`) call
/// it, so their codes and scales are bit for bit the quantizer's. Every lane of the warp must call
/// it (the butterfly).
#[inline(always)]
pub fn quantize_four(v: [f32; 4]) -> ([u16; 2], f32) {
    let mut largest = 0.0f32;
    let mut j = 0usize;
    while j < 4 {
        let a = magnitude(v[j]);
        if a > largest {
            largest = a;
        }
        j += 1;
    }
    let scale = row_scale(warp_max(largest));
    (
        [
            encode_pair(v[0], v[1], scale),
            encode_pair(v[2], v[3], scale),
        ],
        scale,
    )
}

mod launch;
mod main_loop;
mod prompt;
mod ring;

pub use launch::{GemmW8a8Kernels, kernel_name};

#[cuda_module]
mod kernels {
    use super::*;

    /// The first BF16 value of a word (the lower half, little endian), as `f32`.
    #[inline(always)]
    fn lo(w: u32) -> f32 {
        f32::from_bits(w << 16)
    }

    /// The second BF16 value of a word, as `f32`.
    #[inline(always)]
    fn hi(w: u32) -> f32 {
        f32::from_bits(w & 0xffff_0000)
    }

    /// Warp `v` of block `b` quantizes block `q = 8 b + v` of `x`, flattened (row `q / (k / 128)`,
    /// values `128 (q % (k / 128)) ..` of it: the `[m][k / 128]` order of `scales`), as
    /// `kv_fp8_quantize` does a KV row: lane `l` reads values `4 l .. 4 l + 4`, the warp takes the
    /// block's largest magnitude, and lane `l` writes the four codes of its values, lane 0 the
    /// scale to `scales[q]`.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            x.len() >= blocks * 128,
            codes.len() >= blocks * 128,
            scales.len() >= blocks
        )
    )]
    pub fn gemm_w8a8_quantize(
        x: &[Bf16],
        blocks: u64,
        mut codes: DisjointSlice<u8>,
        mut scales: DisjointSlice<f32>,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let block = thread::blockIdx_x() as usize * (QUANTIZE_THREADS as usize / 32) + tid / 32;
        // The return depends on the warp only: a warp that reaches the butterfly has 32 lanes.
        if block >= blocks as usize {
            return;
        }
        let lane = tid % 32;
        let at = block * BLOCK + 4 * lane;
        // SAFETY: block < blocks, so at + 4 <= blocks * 128 <= x.len() (launch contract); `x`
        // starts on a 16-byte boundary (host check) and `at` is a multiple of 4 values, so the 8
        // bytes are aligned.
        let w = unsafe { (*x.as_ptr().add(at).cast::<U32x2>()).to_array() };
        let v = [lo(w[0]), hi(w[0]), lo(w[1]), hi(w[1])];
        let mut largest = 0.0f32;
        let mut j = 0usize;
        #[unroll]
        while j < 4 {
            let a = magnitude(v[j]);
            if a > largest {
                largest = a;
            }
            j += 1;
        }
        let scale = row_scale(warp_max(largest));
        let (p0, p1) = (
            encode_pair(v[0], v[1], scale),
            encode_pair(v[2], v[3], scale),
        );
        // SAFETY: at + 3 < blocks * 128 <= codes.len() and block < blocks <= scales.len() (launch
        // contract); each code has one writer (its lane), the scale one (lane 0 of the warp).
        unsafe {
            *codes.get_unchecked_mut(at) = p0 as u8;
            *codes.get_unchecked_mut(at + 1) = (p0 >> 8) as u8;
            *codes.get_unchecked_mut(at + 2) = p1 as u8;
            *codes.get_unchecked_mut(at + 3) = (p1 >> 8) as u8;
            if lane == 0 {
                *scales.get_unchecked_mut(block) = scale;
            }
        }
    }

    /// The four bytes of `src` at `row`, `at` as one fragment register (the lowest `k` in the
    /// lowest byte), or 0 for a row past `rows`.
    ///
    /// # Safety
    /// `src` holds `rows · k` bytes and starts 16-byte aligned; `at + 4 <= k` and `at` is a
    /// multiple of 4.
    #[inline(always)]
    unsafe fn word(src: &[u8], row: usize, rows: usize, k: usize, at: usize) -> u32 {
        if row < rows {
            // SAFETY: row < rows and at + 4 <= k: inside src; 4-byte aligned (src is 16-byte
            // aligned, k and at are multiples of 4).
            unsafe { *src.as_ptr().add(row * k + at).cast::<u32>() }
        } else {
            0
        }
    }

    /// `gemm_w8a8_reference`: the readable W8A8 kernel. Block `b` computes rows `16 (b / (n /
    /// 32))` to `+ 16` and columns `32 (b % (n / 32))` to `+ 32` of `y`; warp `v` the `16 x 8`
    /// MMA tile at columns `+ 8 v`, its fragments read straight from global memory (the module
    /// documentation gives the layout), each 128-wide block of `k` four MMAs chained from zero,
    /// then the rule's two scale steps. The host checks as `gemm_w8a8_large`'s.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            a.len() >= m * k,
            a_scales.len() * 128 >= m * k,
            w.len() >= n * k,
            grid.len() * 16384 >= n * k,
            y.len() >= m * n
        )
    )]
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_w8a8_reference(
        a: &[u8],
        a_scales: &[f32],
        w: &[u8],
        grid: &[f32],
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let (lane, warp) = (tid % 32, tid / 32);
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let block = thread::blockIdx_x() as usize;
        let column_blocks = n / REFERENCE_TILE_N;
        let row0 = (block / column_blocks) * MMA_M;
        let col0 = (block % column_blocks) * REFERENCE_TILE_N + warp * MMA_N;
        let (g, t4) = (lane / 4, lane % 4);
        let blocks = k / BLOCK;
        let mut acc = [0.0f32; 4];
        let mut kb = 0usize;
        while kb < blocks {
            let mut part = [0.0f32; 4];
            let mut step = 0usize;
            #[unroll]
            while step < STAGE_MMAS {
                let k0 = kb * BLOCK + step * MMA_K;
                // SAFETY: the operands hold m · k and n · k bytes (launch contract), 16-byte
                // aligned (host checks); k0 + 16 + 4 t4 + 4 <= k0 + 32 <= k; col0 + g < n.
                let (fa, fb) = unsafe {
                    (
                        [
                            word(a, row0 + g, m, k, k0 + 4 * t4),
                            word(a, row0 + g + 8, m, k, k0 + 4 * t4),
                            word(a, row0 + g, m, k, k0 + 16 + 4 * t4),
                            word(a, row0 + g + 8, m, k, k0 + 16 + 4 * t4),
                        ],
                        [
                            word(w, col0 + g, n, k, k0 + 4 * t4),
                            word(w, col0 + g, n, k, k0 + 16 + 4 * t4),
                        ],
                    )
                };
                // SAFETY: the whole warp, converged (k is one value for all threads), fragments
                // in the m16n8k32 layout.
                part = unsafe { mma_m16n8k32_fp8_f32_e4m3_e4m3(part, fa, fb) };
                step += 1;
            }
            // SAFETY: col0 < n, so the cell (col0 / 128) blocks + kb < (n / 128) (k / 128) <=
            // grid.len() (launch contract).
            let cell = unsafe { *grid.get_unchecked((col0 / BLOCK) * blocks + kb) };
            let mut e = 0usize;
            #[unroll]
            while e < 4 {
                let (r, _) = mma_tile::acc_coords(lane, e);
                // SAFETY: a_scales holds m · blocks values (launch contract), kb < blocks.
                let s = unsafe { a_scale(a_scales, row0 + r, m, blocks, kb) };
                acc[e] = promote(acc[e], part[e], s, cell);
                e += 1;
            }
            kb += 1;
        }
        let mut e = 0usize;
        #[unroll]
        while e < 4 {
            let (r, c) = mma_tile::acc_coords(lane, e);
            let (row, col) = (row0 + r, col0 + c);
            if row < m && col < n {
                // SAFETY: row < m and col < n, so the index is below m · n <= y.len() (launch
                // contract); (lane, e) to (r, c) is a bijection, and warps and blocks own disjoint
                // tiles.
                unsafe { *y.get_unchecked_mut(row * n + col) = Bf16::from_f32(acc[e]) };
            }
            e += 1;
        }
    }

    /// `gemm_w8a8_small`: block `b` computes columns `32 b .. 32 b + 32` of all `m <= 16` rows of
    /// `y`; warp `v` columns `32 b + 8 v ..` as one MMA tile, through [`SMALL_STAGES`] stages of
    /// one block of `k` each. The host checks as `gemm_w8a8_large`'s.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            a.len() >= m * k,
            a_scales.len() * 128 >= m * k,
            w.len() >= n * k,
            grid.len() * 16384 >= n * k,
            y.len() >= m * n
        )
    )]
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_w8a8_small(
        a: &[u8],
        a_scales: &[f32],
        w: &[u8],
        grid: &[f32],
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        static mut A_RING: SharedArray<u32, SMALL_A_RING, 16> = SharedArray::UNINIT;
        static mut B_RING: SharedArray<u32, SMALL_B_RING, 16> = SharedArray::UNINIT;

        let tid = thread::threadIdx_x() as usize;
        let (lane, warp) = (tid % 32, tid / 32);
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let col0 = thread::blockIdx_x() as usize * SMALL_TILE_N;
        let a_ring = core::ptr::addr_of_mut!(A_RING) as *mut u32;
        let b_ring = core::ptr::addr_of_mut!(B_RING) as *mut u32;
        let tiles = k / STAGE_K;
        let ops = Operands { a, w, m, n, k };
        // SAFETY: col0 < n (the grid has n / 32 blocks), so the block row of the grid starts at
        // cell (col0 / 128) tiles < (n / 128) (k / 128) <= grid.len() (launch contract).
        let cells = unsafe { grid.as_ptr().add((col0 / BLOCK) * tiles) };

        let mut acc = [0.0f32; 4];
        let mut t = 0usize;
        while t < SMALL_STAGES - 1 {
            // SAFETY: tid < 128, the kernel's rings, the launch contract and host checks on ops;
            // blocks 0..3, before any read.
            unsafe { issue_small(t, tiles, tid, col0, (a_ring, b_ring), &ops) };
            t += 1;
        }
        t = 0;
        while t < tiles {
            // SAFETY: t < tiles, a cell of the block row; a_scales holds m · tiles values.
            let (cell, scales) = unsafe {
                (
                    *cells.add(t),
                    [
                        a_scale(a_scales, lane / 4, m, tiles, t),
                        a_scale(a_scales, lane / 4 + 8, m, tiles, t),
                    ],
                )
            };
            // SAFETY: waits for this thread's own groups (SMALL_STAGES - 2 = 2 left pending);
            // the barrier makes every thread's copies of block t visible and ends the reads of
            // block t - 1's stage, which the issue below overwrites.
            unsafe { cp_async_wait_group(2) };
            thread::sync_threads();
            // SAFETY: as above.
            unsafe {
                issue_small(
                    t + SMALL_STAGES - 1,
                    tiles,
                    tid,
                    col0,
                    (a_ring, b_ring),
                    &ops,
                )
            };
            let stage = t % SMALL_STAGES;
            let a_stage = a_ring.wrapping_add(stage * SMALL_A_STAGE) as *const u32;
            let b_stage = b_ring.wrapping_add(stage * SMALL_B_STAGE) as *const u32;
            let mut part = [0.0f32; 4];
            let mut step = 0usize;
            #[unroll]
            while step < STAGE_MMAS {
                // SAFETY: the whole warp, converged; rows 0..16 of the a stage and 8 warp + 0..8
                // of the w stage, copied and waited for before the barrier above; step < 4.
                unsafe {
                    let fa = ldmatrix_x4_shared_u32(x4_address(a_stage, 0, step, lane));
                    let fb = ldmatrix_x2_shared_u32(x2_address(b_stage, warp * MMA_N, step, lane));
                    part = mma_m16n8k32_fp8_f32_e4m3_e4m3(part, fa, fb);
                }
                step += 1;
            }
            let mut e = 0usize;
            #[unroll]
            while e < 4 {
                acc[e] = promote(acc[e], part[e], scales[e / 2], cell);
                e += 1;
            }
            t += 1;
        }
        let mut e = 0usize;
        #[unroll]
        while e < 4 {
            let (r, c) = mma_tile::acc_coords(lane, e);
            let col = col0 + warp * MMA_N + c;
            if r < m && col < n {
                // SAFETY: r < m and col < n, so r · n + col < m · n <= y.len() (launch
                // contract); (lane, e) to (r, c) is a bijection and warps and blocks own disjoint
                // columns, so no two writes share a slot.
                unsafe { *y.get_unchecked_mut(r * n + col) = Bf16::from_f32(acc[e]) };
            }
            e += 1;
        }
    }
}
