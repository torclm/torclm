//! The tensor-core GEMM on FP8 weights (W8A16): `y = x . w^T` with `x` BF16 (`m x k`), `w` an
//! `[n][k]` e4m3 matrix (one byte a value, row-major, as the checkpoint stores it) with its FP32
//! scale grid (one scale per 128 × 128 block, `[n / 128][k / 128]`), and `y` BF16 (`m x n`).
//!
//! `gemm_mma`'s three configurations (`small`, `large`, `deep`), chosen by the same
//! [`config`], with the same tiles, block order, `A` rings and MMA instruction
//! (`mma.sync.m16n8k16` BF16, FP32 accumulation). Only the weight's way into the tensor cores
//! changes:
//!
//! - **The `B` ring holds FP8.** A stage row is 32 values of `k` in 32 bytes (two 16-byte
//!   chunks, the chunks of rows 4 to 7 of every 8 swapped so a fragment read has no bank
//!   conflict), copied by `cp.async` as `gemm_mma` copies BF16: half its bytes, so the large
//!   configuration's rings take 36 KiB instead of 48 and the deep one's 80 KiB instead of 96.
//! - **`small` and `large` build the `B` fragments from the FP8 stage** (no `ldmatrix` on FP8):
//!   each lane reads the two byte pairs its fragment holds (`mma_tile`'s layout) and
//!   dequantizes each pair with `fp8::dequant`, the rule of [`fp8`](crate::fp8) (widened to
//!   FP32, times the block's scale in FP32, rounded once to BF16), then packs the two BF16
//!   values as `ldmatrix` would have.
//! - **`deep` dequantizes each stage once** (design §10): after the stage lands, each thread
//!   turns one 16-byte chunk of it into BF16 by the same `fp8::dequant`, into one BF16 tile laid
//!   out as `gemm_mma`'s stage (8 KiB more, 88 KiB in all); a second barrier, then `gemm_mma`'s
//!   own `ldmatrix` reads. Its four warp rows would otherwise convert every value four times
//!   with only 8 warps a multiprocessor to hide it: measured 16 to 20 % slower than BF16 on
//!   `down`, 8 to 10 % this way. In `large` the staging measured 1 to 2 % slower than the
//!   fragments, so `large` keeps them.
//! - **One scale a stage.** A block's tile of `y` covers 128 columns (`large`, `deep`) or 32
//!   (`small`) starting on a multiple of their width, so all its weight rows lie in one 128-row
//!   block of the grid, and a 32-deep stage lies in one 128-wide block: every thread reads the
//!   one scale of the stage before its barrier.
//!
//! So the MMAs see the BF16 values `gemm_mma` sees on the dequantized matrix, in the same
//! fragment places, `k` ascending in steps of 16 in one accumulator, no split-K: an output has
//! the bits `gemm_mma` gives on the matrix `fp8_dequantize` makes (the
//! `gemm_mma_fp8_equals_bf16_on_dequantized` check), and a row's bits do not depend on `m`, the
//! tile or the configuration. Error bound: `bounds::dot_mma_output(want, k, sum_abs)` over the
//! dequantized weights, `gemm_mma`'s.
//!
//! Both ways give the MMAs the same values in the same places. `docs/kernels.md` has the
//! measurements.

use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::wmma::ldmatrix_x4_shared_u32;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SharedArray, cuda_module, kernel, launch_contract, thread,
};

use crate::Bf16;
use crate::fp8::BLOCK;
use crate::gemm_mma;
use crate::gemm_mma::ring::{copy_chunk, x4_address};
use crate::gemm_mma::tiling::*;
use crate::mma_tile::{self, MMA_K, MMA_M, MMA_N};
use crate::registry::ModuleInfo;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "gemm_mma_fp8",
    kernels: &[
        "gemm_mma_fp8_small",
        "gemm_mma_fp8_large",
        "gemm_mma_fp8_deep",
    ],
};

/// The configuration a launch of `m x n x k` runs on: `gemm_mma`'s, for the same shape.
pub use gemm_mma::{Config, config};

mod ring;

use ring::{
    B_ROW_CHUNKS, B_ROW_WORDS, Fp8Operands, b_fragment, copy_b_chunk, dequantize_stage, issue_fp8,
};

/// Words of one FP8 `B` stage, and of each configuration's rings.
const SMALL_FP8_B_STAGE: usize = SMALL_TILE_N * B_ROW_WORDS;
const SMALL_FP8_B_RING: usize = SMALL_STAGES * SMALL_FP8_B_STAGE;
const LARGE_FP8_B_STAGE: usize = LARGE_TILE_N * B_ROW_WORDS;
const DEEP_FP8_B_STAGE: usize = DEEP_TILE_N * B_ROW_WORDS;

/// Bytes of static shared memory a block of `gemm_mma_fp8_small` takes: `gemm_mma_small`'s `A`
/// ring and the FP8 `B` ring (4 + 4 KiB).
pub const SMALL_SHARED_BYTES: usize = 4 * (SMALL_A_RING + SMALL_FP8_B_RING);
/// Bytes of dynamic shared memory a block of `gemm_mma_fp8_large` takes: `gemm_mma_large`'s `A`
/// ring (24 KiB), then the FP8 `B` ring (3 stages of 128 rows of 32 bytes, 12 KiB). The
/// kernel's `dynamic_shared`, kept equal by a test.
pub const LARGE_SHARED_BYTES: usize = 4 * (LARGE_A_RING + LARGE_STAGES * LARGE_FP8_B_STAGE);
/// Bytes of dynamic shared memory a block of `gemm_mma_fp8_deep` takes: `gemm_mma_deep`'s `A`
/// ring (64 KiB), the FP8 `B` ring (4 stages of 128 rows, 16 KiB), then the BF16 tile the stage
/// is dequantized into (128 rows, 8 KiB); the launch opts in.
pub const DEEP_SHARED_BYTES: usize =
    4 * (DEEP_A_RING + DEEP_STAGES * DEEP_FP8_B_STAGE + DEEP_B_STAGE);
const _: () = assert!(DEEP_SHARED_BYTES <= 101_376);

// One scale a stage: every block's columns lie in one 128-row block of the grid, and every
// stage in one 128-wide block of `k`.
const _: () = assert!(
    LARGE_TILE_N == BLOCK
        && DEEP_TILE_N == BLOCK
        && BLOCK.is_multiple_of(SMALL_TILE_N)
        && BLOCK.is_multiple_of(K_TILE)
);
// The copies: 256 threads take 128 FP8 rows of two chunks a round; gemm_mma_fp8_small's 128
// threads take its 32 FP8 rows (64 chunks) and its 16 rows of x (64 chunks), one chunk each.
const _: () = assert!(
    LARGE_TILE_N.is_multiple_of(128)
        && DEEP_TILE_N.is_multiple_of(128)
        && LARGE_THREADS as usize / B_ROW_CHUNKS == 128
        && SMALL_TILE_N * B_ROW_CHUNKS == 64
        && SMALL_MAX_ROWS * ROW_CHUNKS == 64
        && SMALL_THREADS == 128
);

#[cuda_module]
mod kernels {
    use super::*;

    /// `gemm_mma_fp8_small`'s copies of tile `t` into its stage, then a commit (an empty group
    /// past the last tile). Threads 0 to 63 copy chunk `tid` of `B` (32 FP8 rows x 2 chunks),
    /// threads 64 to 127 chunk `tid - 64` of `A` (16 rows x 4).
    ///
    /// # Safety
    /// As `gemm_mma`'s `issue_small`, for `tid < 128`, `rings` the kernel's rings, and the launch
    /// contract and host checks on `ops`.
    #[inline(always)]
    unsafe fn issue_small(
        t: usize,
        tiles: usize,
        tid: usize,
        col0: usize,
        (a_ring, b_ring): (*mut u32, *mut u32),
        ops: &Fp8Operands,
    ) {
        if t < tiles {
            let stage = t % SMALL_STAGES;
            let k0 = t * K_TILE;
            // SAFETY: a B row tid / 2 < 32 of the stage, or an A row (tid - 64) / 4 < 16 of its
            // stage; w holds n * k bytes and x m * k values (launch contract), both 16-byte
            // aligned with k a multiple of 128 (host checks), k0 + 32 <= k; the stages are inside
            // the rings.
            unsafe {
                if tid < SMALL_TILE_N * B_ROW_CHUNKS {
                    let b_stage = b_ring.add(stage * SMALL_FP8_B_STAGE);
                    let (row, q) = (tid / B_ROW_CHUNKS, tid % B_ROW_CHUNKS);
                    copy_b_chunk(b_stage, row, q, ops.w, col0 + row, ops.n, ops.k, k0);
                } else {
                    let a_stage = a_ring.add(stage * SMALL_A_STAGE);
                    let i = tid - SMALL_TILE_N * B_ROW_CHUNKS;
                    let (row, q) = (i / ROW_CHUNKS, i % ROW_CHUNKS);
                    copy_chunk(a_stage, row, q, ops.x, row, ops.m, ops.k, k0);
                }
            }
        }
        // SAFETY: commits this thread's own copies only.
        unsafe { cp_async_commit_group() };
    }

    /// `gemm_mma_fp8_small`: `gemm_mma_small` on FP8 weights. Block `b` computes columns
    /// `32 b .. 32 b + 32` of all `m <= 16` rows of `y`; warp `v` columns `32 b + 8 v ..` as one
    /// MMA tile. The host checks that `n` and `k` are non-zero multiples of 128, that the grid
    /// has one scale per block, `m <= 16`, and that `x` and `w` start 16-byte aligned.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            x.len() >= m * k,
            w.len() >= n * k,
            scales.len() * 16384 >= n * k,
            y.len() >= m * n
        )
    )]
    pub fn gemm_mma_fp8_small(
        x: &[Bf16],
        w: &[u8],
        scales: &[f32],
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        static mut A_RING: SharedArray<u32, SMALL_A_RING, 16> = SharedArray::UNINIT;
        static mut B_RING: SharedArray<u32, SMALL_FP8_B_RING, 16> = SharedArray::UNINIT;

        let tid = thread::threadIdx_x() as usize;
        let (lane, warp) = (tid % 32, tid / 32);
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let col0 = thread::blockIdx_x() as usize * SMALL_TILE_N;
        let a_ring = core::ptr::addr_of_mut!(A_RING) as *mut u32;
        let b_ring = core::ptr::addr_of_mut!(B_RING) as *mut u32;
        let tiles = k / K_TILE;
        let ops = Fp8Operands { x, w, m, n, k };
        // SAFETY: col0 < n (the grid has n / 32 blocks), so the block's 128-row block of the
        // grid starts at cell (col0 / 128) (k / 128) < (n / 128) (k / 128) <= scales.len()
        // (launch contract, n and k multiples of 128); its cells t * 32 / 128 < k / 128 below.
        let row_scales = unsafe { scales.as_ptr().add((col0 / BLOCK) * (k / BLOCK)) };

        let mut acc = [0.0f32; 4];
        let mut t = 0usize;
        while t < SMALL_STAGES - 1 {
            // SAFETY: tid < 128 (the block), the kernel's rings, the launch contract and host
            // checks on ops; tiles 0..3, before any read.
            unsafe { issue_small(t, tiles, tid, col0, (a_ring, b_ring), &ops) };
            t += 1;
        }
        t = 0;
        while t < tiles {
            // SAFETY: t < tiles = k / 32, so cell t * 32 / 128 < k / 128 of the block's row.
            let scale = unsafe { *row_scales.add(t * K_TILE / BLOCK) };
            // SAFETY: waits for this thread's own groups; SMALL_PENDING is a constant. The
            // barrier makes every thread's copies of tile t visible and ends the reads of tile
            // t - 1's stage, which the issue below overwrites.
            unsafe { cp_async_wait_group(SMALL_PENDING) };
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
            let b_stage = b_ring.wrapping_add(stage * SMALL_FP8_B_STAGE) as *const u32;
            let mut sub = 0usize;
            while sub < K_TILE / MMA_K {
                // SAFETY: the whole warp, converged (tiles is one value for all threads); A rows
                // 0..16 and B row 8 warp + lane / 4 < 32 are inside the stages, copied and
                // waited for before the barrier above; sub < 2.
                unsafe {
                    let a = ldmatrix_x4_shared_u32(x4_address(a_stage, 0, sub, lane));
                    let b = b_fragment(b_stage, warp * MMA_N + lane / 4, sub, lane, scale);
                    acc = mma_tile::mma(acc, a, b);
                }
                sub += 1;
            }
            t += 1;
        }

        let mut j = 0usize;
        while j < 4 {
            let (r, c) = mma_tile::acc_coords(lane, j);
            let col = col0 + warp * MMA_N + c;
            if r < m && col < n {
                // SAFETY: r < m and col < n, so r * n + col < m * n <= y.len() (launch
                // contract); (lane, j) to (r, c) is a bijection (mma_frag) and warps and blocks
                // own disjoint columns, so no two writes share a slot.
                unsafe { *y.get_unchecked_mut(r * n + col) = Bf16::from_f32(acc[j]) };
            }
            j += 1;
        }
    }

    /// `gemm_mma_fp8_large`: `gemm_mma_large` on FP8 weights. Block `b` computes the 128 x 128
    /// tile of `y` given by [`large_tile`]; warp `v` the 64 x 32 piece at rows `64 (v / 4)`,
    /// columns `32 (v % 4)` of it. Launched with [`LARGE_SHARED_BYTES`] of dynamic shared
    /// memory: the `A` ring, then the FP8 `B` ring. The host checks as `gemm_mma_fp8_small`'s.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        dynamic_shared = 36864,
        requires = (
            x.len() >= m * k,
            w.len() >= n * k,
            scales.len() * 16384 >= n * k,
            y.len() >= m * n
        )
    )]
    pub fn gemm_mma_fp8_large(
        x: &[Bf16],
        w: &[u8],
        scales: &[f32],
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let (lane, warp) = (tid % 32, tid / 32);
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let (tile_m, tile_n) = large_tile(thread::blockIdx_x() as usize, m, n);
        let (row0, col0) = (tile_m * LARGE_TILE_M, tile_n * LARGE_TILE_N);
        let piece = (
            (warp / LARGE_WARPS_N) * WARP_M,
            (warp % LARGE_WARPS_N) * WARP_N,
        );
        let a_ring = DynamicSharedArray::<u32, 16>::get();
        let b_ring = a_ring.wrapping_add(LARGE_A_RING);
        let tiles = k / K_TILE;
        let ops = Fp8Operands { x, w, m, n, k };
        // SAFETY: col0 < n (large_tile maps blocks onto tiles of y), so the tile's 128-row block
        // of the grid starts at cell (col0 / 128) (k / 128) < (n / 128) (k / 128) <=
        // scales.len() (launch contract, n and k multiples of 128).
        let row_scales = unsafe { scales.as_ptr().add((col0 / BLOCK) * (k / BLOCK)) };

        let mut acc = [[0.0f32; 4]; WARP_TILES_M * WARP_TILES_N];
        let mut t = 0usize;
        while t < LARGE_STAGES - 1 {
            // SAFETY: tid < 256 (the block), the kernel's rings, the launch contract and host
            // checks on ops; tiles 0..LARGE_STAGES - 1, before any read.
            unsafe {
                issue_fp8::<LARGE_TILE_M, LARGE_TILE_N, LARGE_STAGES>(
                    t,
                    tiles,
                    tid,
                    (row0, col0),
                    (a_ring, b_ring),
                    &ops,
                )
            };
            t += 1;
        }
        t = 0;
        while t < tiles {
            // SAFETY: t < tiles = k / 32, so cell t * 32 / 128 < k / 128 of the block's row.
            let scale = unsafe { *row_scales.add(t * K_TILE / BLOCK) };
            // SAFETY: waits for this thread's own groups; LARGE_PENDING is a constant. The barrier
            // makes every thread's copies of tile t visible and ends the reads of tile t - 1's
            // stage, which the issue below overwrites.
            unsafe { cp_async_wait_group(LARGE_PENDING) };
            thread::sync_threads();
            // SAFETY: as above; the stage it fills is tile t - 1's.
            unsafe {
                issue_fp8::<LARGE_TILE_M, LARGE_TILE_N, LARGE_STAGES>(
                    t + LARGE_STAGES - 1,
                    tiles,
                    tid,
                    (row0, col0),
                    (a_ring, b_ring),
                    &ops,
                )
            };
            let stage = t % LARGE_STAGES;
            let (a_stage, b_stage) = (
                a_ring.wrapping_add(stage * LARGE_A_STAGE) as *const u32,
                b_ring.wrapping_add(stage * LARGE_FP8_B_STAGE) as *const u32,
            );
            let mut sub = 0usize;
            #[unroll]
            while sub < K_TILE / MMA_K {
                let mut a = [[0u32; 4]; WARP_TILES_M];
                let mut i = 0usize;
                #[unroll]
                while i < WARP_TILES_M {
                    // SAFETY: the whole warp, converged (tiles is one value for all threads);
                    // rows piece.0 + 16 i + 15 are inside the A stage, copied and waited for
                    // before the barrier above.
                    a[i] = unsafe {
                        ldmatrix_x4_shared_u32(x4_address(a_stage, piece.0 + i * MMA_M, sub, lane))
                    };
                    i += 1;
                }
                let mut b = [[0u32; 2]; WARP_TILES_N];
                let mut j = 0usize;
                #[unroll]
                while j < WARP_TILES_N {
                    // SAFETY: row piece.1 + 8 j + lane / 4 is inside the B stage, copied and
                    // waited for before the barrier above; sub < 2.
                    b[j] = unsafe {
                        b_fragment(b_stage, piece.1 + j * MMA_N + lane / 4, sub, lane, scale)
                    };
                    j += 1;
                }
                let mut i = 0usize;
                #[unroll]
                while i < WARP_TILES_M {
                    let mut j = 0usize;
                    #[unroll]
                    while j < WARP_TILES_N {
                        let at = i * WARP_TILES_N + j;
                        // SAFETY: the whole warp, converged, fragments in the instruction's
                        // layout.
                        acc[at] = unsafe { mma_tile::mma(acc[at], a[i], b[j]) };
                        j += 1;
                    }
                    i += 1;
                }
                sub += 1;
            }
            t += 1;
        }
        let mut i = 0usize;
        #[unroll]
        while i < WARP_TILES_M {
            let mut j = 0usize;
            #[unroll]
            while j < WARP_TILES_N {
                let mut e = 0usize;
                #[unroll]
                while e < 4 {
                    let (r, c) = mma_tile::acc_coords(lane, e);
                    let row = row0 + piece.0 + i * MMA_M + r;
                    let col = col0 + piece.1 + j * MMA_N + c;
                    if row < m && col < n {
                        // SAFETY: row < m and col < n, so row * n + col < m * n <= y.len()
                        // (launch contract); (lane, e) to (r, c) is a bijection (mma_frag), and
                        // MMA tiles, warps and blocks own disjoint pieces of y (large_tile maps
                        // blocks one to one onto tiles), so no two writes share a slot.
                        unsafe {
                            *y.get_unchecked_mut(row * n + col) =
                                Bf16::from_f32(acc[i * WARP_TILES_N + j][e]);
                        }
                    }
                    e += 1;
                }
                j += 1;
            }
            i += 1;
        }
    }

    /// `gemm_mma_fp8_deep`: `gemm_mma_deep` on FP8 weights. A 256 x 128 tile ([`deep_tile`]),
    /// warp `v` the 64 x 64 piece at rows `64 (v / 2)`, columns `64 (v % 2)`, and
    /// [`DEEP_SHARED_BYTES`] of dynamic shared memory: the `A` ring (4 stages of 256 rows), the
    /// FP8 `B` ring (4 stages of 128 rows), then the BF16 tile each stage is dequantized into
    /// once, which `gemm_mma_deep`'s `ldmatrix` reads. The same arithmetic per output; the same
    /// host checks.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        dynamic_shared = 90112,
        requires = (
            x.len() >= m * k,
            w.len() >= n * k,
            scales.len() * 16384 >= n * k,
            y.len() >= m * n
        )
    )]
    pub fn gemm_mma_fp8_deep(
        x: &[Bf16],
        w: &[u8],
        scales: &[f32],
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let (lane, warp) = (tid % 32, tid / 32);
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let (tile_m, tile_n) = deep_tile(thread::blockIdx_x() as usize, m, n);
        let (row0, col0) = (tile_m * DEEP_TILE_M, tile_n * DEEP_TILE_N);
        let piece = (
            (warp / DEEP_WARPS_N) * WARP_M,
            (warp % DEEP_WARPS_N) * DEEP_WARP_N,
        );
        let a_ring = DynamicSharedArray::<u32, 16>::get();
        let b_ring = a_ring.wrapping_add(DEEP_A_RING);
        let b_tile = b_ring.wrapping_add(DEEP_STAGES * DEEP_FP8_B_STAGE);
        let tiles = k / K_TILE;
        let ops = Fp8Operands { x, w, m, n, k };
        // SAFETY: as gemm_mma_fp8_large's (deep_tile maps blocks onto tiles of y).
        let row_scales = unsafe { scales.as_ptr().add((col0 / BLOCK) * (k / BLOCK)) };

        let mut acc = [[0.0f32; 4]; WARP_TILES_M * DEEP_WARP_TILES_N];
        let mut t = 0usize;
        while t < DEEP_STAGES - 1 {
            // SAFETY: as gemm_mma_fp8_large's, with the deep rings.
            unsafe {
                issue_fp8::<DEEP_TILE_M, DEEP_TILE_N, DEEP_STAGES>(
                    t,
                    tiles,
                    tid,
                    (row0, col0),
                    (a_ring, b_ring),
                    &ops,
                )
            };
            t += 1;
        }
        t = 0;
        while t < tiles {
            // SAFETY: t < tiles = k / 32, so cell t * 32 / 128 < k / 128 of the block's row.
            let scale = unsafe { *row_scales.add(t * K_TILE / BLOCK) };
            // SAFETY: as gemm_mma_fp8_large's, with DEEP_PENDING.
            unsafe { cp_async_wait_group(DEEP_PENDING) };
            thread::sync_threads();
            // SAFETY: as above; the stage it fills is tile t - 1's.
            unsafe {
                issue_fp8::<DEEP_TILE_M, DEEP_TILE_N, DEEP_STAGES>(
                    t + DEEP_STAGES - 1,
                    tiles,
                    tid,
                    (row0, col0),
                    (a_ring, b_ring),
                    &ops,
                )
            };
            let stage = t % DEEP_STAGES;
            let (a_stage, fp8_stage) = (
                a_ring.wrapping_add(stage * DEEP_A_STAGE) as *const u32,
                b_ring.wrapping_add(stage * DEEP_FP8_B_STAGE) as *const u32,
            );
            // SAFETY: tid < 256; the FP8 stage of tile t was copied and waited for before the
            // barrier above, which also ended every read of b_tile (tile t - 1's); the barrier
            // below orders these writes before the reads.
            unsafe { dequantize_stage::<DEEP_TILE_N>(fp8_stage, b_tile, tid, scale) };
            thread::sync_threads();
            let b_stage = b_tile as *const u32;
            let mut sub = 0usize;
            #[unroll]
            while sub < K_TILE / MMA_K {
                // SAFETY: the whole warp, converged (tiles is one value for all threads); rows
                // piece.0 + 16 i + 15 of the A stage and piece.1 + 16 p + 15 of the BF16 B tile
                // are inside them, written and followed by a barrier.
                let (a, b) = unsafe {
                    let mut a = [[0u32; 4]; WARP_TILES_M];
                    let mut i = 0usize;
                    #[unroll]
                    while i < WARP_TILES_M {
                        a[i] = ldmatrix_x4_shared_u32(x4_address(
                            a_stage,
                            piece.0 + i * MMA_M,
                            sub,
                            lane,
                        ));
                        i += 1;
                    }
                    let mut b = [[0u32; 4]; DEEP_WARP_TILES_N / 2];
                    let mut p = 0usize;
                    #[unroll]
                    while p < DEEP_WARP_TILES_N / 2 {
                        b[p] = ldmatrix_x4_shared_u32(x4_address(
                            b_stage,
                            piece.1 + p * 2 * MMA_N,
                            sub,
                            lane,
                        ));
                        p += 1;
                    }
                    (a, b)
                };
                let mut i = 0usize;
                #[unroll]
                while i < WARP_TILES_M {
                    let mut j = 0usize;
                    #[unroll]
                    while j < DEEP_WARP_TILES_N {
                        let pair = b[j / 2];
                        let frag = if j.is_multiple_of(2) {
                            [pair[0], pair[2]]
                        } else {
                            [pair[1], pair[3]]
                        };
                        let at = i * DEEP_WARP_TILES_N + j;
                        // SAFETY: the whole warp, converged, fragments in ldmatrix's layout.
                        acc[at] = unsafe { mma_tile::mma(acc[at], a[i], frag) };
                        j += 1;
                    }
                    i += 1;
                }
                sub += 1;
            }
            t += 1;
        }
        let mut i = 0usize;
        #[unroll]
        while i < WARP_TILES_M {
            let mut j = 0usize;
            #[unroll]
            while j < DEEP_WARP_TILES_N {
                let mut e = 0usize;
                #[unroll]
                while e < 4 {
                    let (r, c) = mma_tile::acc_coords(lane, e);
                    let row = row0 + piece.0 + i * MMA_M + r;
                    let col = col0 + piece.1 + j * MMA_N + c;
                    if row < m && col < n {
                        // SAFETY: row < m and col < n, so row * n + col < m * n <= y.len()
                        // (launch contract); (lane, e) to (r, c) is a bijection (mma_frag), and
                        // MMA tiles, warps and blocks own disjoint pieces of y (deep_tile maps
                        // blocks one to one onto tiles), so no two writes share a slot.
                        unsafe {
                            *y.get_unchecked_mut(row * n + col) =
                                Bf16::from_f32(acc[i * DEEP_WARP_TILES_N + j][e]);
                        }
                    }
                    e += 1;
                }
                j += 1;
            }
            i += 1;
        }
    }
}

mod launch;
pub use launch::GemmMmaFp8Kernels;
