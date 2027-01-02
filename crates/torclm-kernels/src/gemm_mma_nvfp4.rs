//! The tensor-core GEMM on NVFP4 weights (W4A16): `y = x . w^T` with `x` BF16 (`m x k`), `w` an
//! `[n][k]` NVFP4 matrix as ModelOpt stores it (`packed`: two E2M1 values a byte, the first in the
//! low nibble, `[n][k / 2]`; `scales`: one E4M3 block scale per 16 values of a row, `[n][k / 16]`;
//! `global`: the matrix's FP32 global scale, [`Nvfp4Weight`]) and `y` BF16 (`m x n`).
//!
//! `gemm_mma`'s three configurations (`small`, `large`, `deep`), chosen by the same [`config`],
//! with the same tiles, block order, `A` rings, MMA instruction (`mma.sync.m16n8k16` BF16, FP32
//! accumulation) and `ldmatrix` reads. Only the weight's way into the tensor cores changes:
//!
//! - **The ring holds the packed codes.** A stage row is the 32 values of `k` in 16 bytes, one
//!   16-byte chunk copied by `cp.async` (a quarter of `gemm_mma`'s bytes). In `large` and `deep`
//!   the packed ring has one stage more than `A`'s (8 KiB for the large configuration's four, 10
//!   KiB for the deep one's five), since a packed tile is copied and converted an iteration ahead.
//! - **Each stage is dequantized once, into a BF16 tile laid out as `gemm_mma`'s stage** (its
//!   rows of 32 values and its XOR swizzle): each thread dequantizes half a row (8 bytes, 16
//!   values, exactly one block scale) by ModelOpt's rule, `bf16(e2m1 × fp32(fp32(scale) ×
//!   global))` (`gemv_nvfp4`'s decoding, with code 8 read as `+0` as ModelOpt reads it; the codes
//!   to FP16 pairs by the native `cvt.rn.f16x2.e2m1x2`, 0.9.0 W5), and writes two BF16 chunks;
//!   then `gemm_mma`'s own `ldmatrix` and MMA loop on the tile. In `large` and `deep` (0.9.0 W5)
//!   the BF16 tile is double-buffered: iteration `t` converts packed tile `t + 1` into one buffer
//!   while its MMAs read tile `t` from the other, one barrier an iteration, so the conversion is
//!   off the MMAs' critical path (the warps' conversion and MMA instructions interleave). `small`
//!   keeps one tile and two barriers. The FP8 GEMM builds fragments in `large` and stages in
//!   `deep`; here the staging is the one way for all three: a 4-bit fragment would need its two
//!   bytes, a scale byte and the scale's product per lane and per MMA column, repeated by every
//!   warp row sharing the column (design §9 names the staging as the way if the fragments are
//!   slow; `docs/kernels.md` has the measurements).
//! - **The block scales are read from memory ahead**: the thread that dequantizes a half row loads
//!   its scale byte for the tile it converts next while this one is computed.
//!
//! So the MMAs see exactly the BF16 values `gemm_mma` sees on the dequantized matrix, in the same
//! fragment places, `k` ascending in steps of 16 in one accumulator, no split-K: an output has the
//! bits `gemm_mma` gives on the matrix `torclm_model::nvfp4::dequantize_reference` makes (the
//! `gemm_mma_nvfp4_equals_bf16_on_dequantized` check), and a row's bits do not depend on `m`, the
//! tile or the configuration. Error bound: `bounds::dot_mma_output(want, k, sum_abs)` over the
//! dequantized weights, `gemm_mma`'s.

use cuda_device::async_copy::cp_async_wait_group;
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::wmma::{ldmatrix_x2_shared_u32, ldmatrix_x4_shared_u32};
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SharedArray, cuda_module, kernel, launch_contract, thread,
};

use crate::Bf16;
use crate::gemm_mma;
use crate::gemm_mma::ring::x4_address;
use crate::gemm_mma::tiling::*;
pub use crate::gemv_nvfp4::Nvfp4Weight;
use crate::mma_tile::{self, MMA_K, MMA_M, MMA_N};
use crate::registry::ModuleInfo;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "gemm_mma_nvfp4",
    kernels: &[
        "gemm_mma_nvfp4_small",
        "gemm_mma_nvfp4_large",
        "gemm_mma_nvfp4_deep",
    ],
};

/// The configuration a launch of `m x n x k` runs on: `gemm_mma`'s, for the same shape.
pub use gemm_mma::{Config, config};

mod ring;

use ring::{
    DEEP_P_STAGE, DEEP_P_STAGES, LARGE_P_STAGE, LARGE_P_STAGES, Nvfp4Operands, SMALL_P_RING,
    SMALL_P_STAGE, dequantize_half, issue_nvfp4, issue_small, scale_byte, store_piece,
};
pub use ring::{DEEP_SHARED_BYTES, LARGE_SHARED_BYTES, SMALL_SHARED_BYTES};

#[cuda_module]
mod kernels {
    use super::*;

    /// `gemm_mma_nvfp4_small`: `gemm_mma_small` on NVFP4 weights. Block `b` computes columns
    /// `32 b .. 32 b + 32` of all `m <= 16` rows of `y`; warp `v` columns `32 b + 8 v ..` as one
    /// MMA tile. The host checks the matrix (`gemv_nvfp4::check_matrix`), that `k` is a multiple
    /// of 32, `m <= 16`, and that `x` and `packed` start 16-byte aligned.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            x.len() >= m * k,
            packed.len() * 2 >= n * k,
            scales.len() * 16 >= n * k,
            y.len() >= m * n
        )
    )]
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_mma_nvfp4_small(
        x: &[Bf16],
        packed: &[u8],
        scales: &[u8],
        global: f32,
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        static mut A_RING: SharedArray<u32, SMALL_A_RING, 16> = SharedArray::UNINIT;
        static mut P_RING: SharedArray<u32, SMALL_P_RING, 16> = SharedArray::UNINIT;
        static mut B_TILE: SharedArray<u32, SMALL_B_STAGE, 16> = SharedArray::UNINIT;

        let tid = thread::threadIdx_x() as usize;
        let (lane, warp) = (tid % 32, tid / 32);
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let col0 = thread::blockIdx_x() as usize * SMALL_TILE_N;
        let a_ring = core::ptr::addr_of_mut!(A_RING) as *mut u32;
        let p_ring = core::ptr::addr_of_mut!(P_RING) as *mut u32;
        let b_tile = core::ptr::addr_of_mut!(B_TILE) as *mut u32;
        let tiles = k / K_TILE;
        let ops = Nvfp4Operands { x, packed, m, n, k };
        // The dequantizing threads (0 to 63): weight row col0 + tid / 2, half tid % 2.
        let dequantizes = tid < 2 * SMALL_TILE_N;
        let w_row = col0 + tid / 2;
        // SAFETY: scales holds n * k / 16 bytes (launch contract), k a multiple of 32 (host
        // checks), tile 0 < tiles (k > 0), half < 2.
        let mut next = unsafe { scale_byte(scales, w_row, n, k, 0, tid % 2) };

        let mut acc = [0.0f32; 4];
        let mut t = 0usize;
        while t < SMALL_STAGES - 1 {
            // SAFETY: tid < 128 (the block), the kernel's rings, the launch contract and host
            // checks on ops; tiles 0..3, before any read.
            unsafe { issue_small(t, tiles, tid, col0, (a_ring, p_ring), &ops) };
            t += 1;
        }
        t = 0;
        while t < tiles {
            let scale = next;
            if t + 1 < tiles {
                // SAFETY: as above, tile t + 1 < tiles.
                next = unsafe { scale_byte(scales, w_row, n, k, t + 1, tid % 2) };
            }
            // SAFETY: waits for this thread's own groups; SMALL_PENDING is a constant. The
            // barrier makes every thread's copies of tile t visible, and ends the reads of tile
            // t - 1's stage (which the issue below overwrites) and of the BF16 tile.
            unsafe { cp_async_wait_group(SMALL_PENDING) };
            thread::sync_threads();
            // SAFETY: as above.
            unsafe {
                issue_small(
                    t + SMALL_STAGES - 1,
                    tiles,
                    tid,
                    col0,
                    (a_ring, p_ring),
                    &ops,
                )
            };
            let stage = t % SMALL_STAGES;
            if dequantizes {
                // SAFETY: tid < 64 = 2 x 32 rows; the packed stage of tile t was copied and
                // waited for before the barrier above, which also ended every read of b_tile;
                // the barrier below orders these writes before the reads.
                unsafe {
                    dequantize_half(
                        p_ring.wrapping_add(stage * SMALL_P_STAGE) as *const u32,
                        b_tile,
                        tid,
                        scale,
                        global,
                    )
                };
            }
            thread::sync_threads();

            let a_stage = a_ring.wrapping_add(stage * SMALL_A_STAGE) as *const u32;
            let b_stage = b_tile as *const u32;
            let mut sub = 0usize;
            while sub < K_TILE / MMA_K {
                // SAFETY: the whole warp, converged (tiles is one value for all threads); A rows
                // 0..16 and B rows 8 warp + lane % 8 < 32 are inside the stage and the tile,
                // copied or written before a barrier above; B: gemm_mma_small's addresses.
                unsafe {
                    let a = ldmatrix_x4_shared_u32(x4_address(a_stage, 0, sub, lane));
                    let b_row = warp * MMA_N + lane % MMA_N;
                    let b = ldmatrix_x2_shared_u32(cvta_generic_to_shared_u32(
                        b_stage
                            .add(chunk_word(b_row, 2 * sub + (lane / MMA_N) % 2))
                            .cast::<u8>(),
                    ));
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

    /// `gemm_mma_nvfp4_large`: `gemm_mma_large` on NVFP4 weights. Block `b` computes the
    /// 128 x 128 tile of `y` given by [`large_tile`]; warp `v` the 64 x 32 piece at rows
    /// `64 (v / 4)`, columns `32 (v % 4)` of it. Launched with [`LARGE_SHARED_BYTES`] of dynamic
    /// shared memory: the `A` ring, the packed ring, then the two BF16 tiles. The host checks as
    /// `gemm_mma_nvfp4_small`'s.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        dynamic_shared = 49152,
        requires = (
            x.len() >= m * k,
            packed.len() * 2 >= n * k,
            scales.len() * 16 >= n * k,
            y.len() >= m * n
        )
    )]
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_mma_nvfp4_large(
        x: &[Bf16],
        packed: &[u8],
        scales: &[u8],
        global: f32,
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
        // The dynamic shared memory of the launch (LARGE_SHARED_BYTES, 16-byte aligned): A's
        // ring, the packed ring, the two BF16 tiles.
        let a_ring = DynamicSharedArray::<u32, 16>::get();
        let p_ring = a_ring.wrapping_add(LARGE_A_RING);
        let b_tiles = p_ring.wrapping_add(LARGE_P_STAGES * LARGE_P_STAGE);
        let tiles = k / K_TILE;
        let ops = Nvfp4Operands { x, packed, m, n, k };
        let w_row = col0 + tid / 2;
        // SAFETY: as gemm_mma_nvfp4_small's.
        let first = unsafe { scale_byte(scales, w_row, n, k, 0, tid % 2) };
        let mut next = if tiles > 1 {
            // SAFETY: as above, tile 1 < tiles.
            unsafe { scale_byte(scales, w_row, n, k, 1, tid % 2) }
        } else {
            0
        };

        let mut acc = [[0.0f32; 4]; WARP_TILES_M * WARP_TILES_N];
        let mut t = 0usize;
        while t < LARGE_STAGES - 1 {
            // SAFETY: tid < 256 (the block), the kernel's rings, the launch contract and host
            // checks on ops; iterations 0..LARGE_STAGES - 1, before any read.
            unsafe {
                issue_nvfp4::<LARGE_TILE_M, LARGE_TILE_N, LARGE_STAGES>(
                    t,
                    tiles,
                    tid,
                    (row0, col0),
                    (a_ring, p_ring),
                    &ops,
                )
            };
            t += 1;
        }
        // Packed tile 0 (in the first group) converted into BF16 tile 0 before the loop.
        // SAFETY: waits for this thread's own groups; the barrier makes every thread's copies of
        // the first group visible; tid < 256 = 2 x 128 rows; nothing reads BF16 tile 0 before the
        // barrier at the top of the loop.
        unsafe {
            cp_async_wait_group(LARGE_PENDING);
            thread::sync_threads();
            dequantize_half(p_ring as *const u32, b_tiles, tid, first, global);
        }
        t = 0;
        while t < tiles {
            let scale = next;
            if t + 2 < tiles {
                // SAFETY: as gemm_mma_nvfp4_small's, tile t + 2 < tiles.
                next = unsafe { scale_byte(scales, w_row, n, k, t + 2, tid % 2) };
            }
            // SAFETY: waits for this thread's own groups; LARGE_PENDING is a constant, and the
            // group committed t-th holds A's tile t and the packed tile t + 1. The barrier makes
            // every thread's copies of them visible and the BF16 tile t written in the iteration
            // before, and ends the reads of tile t - 1's A stage (which the issue below
            // overwrites), of the packed stage converted in the iteration before, and of BF16
            // tile t - 1 (which the conversion below overwrites).
            unsafe { cp_async_wait_group(LARGE_PENDING) };
            thread::sync_threads();
            // SAFETY: as above; the A stage it fills is tile t - 1's, the packed stage tile
            // t - 1's.
            unsafe {
                issue_nvfp4::<LARGE_TILE_M, LARGE_TILE_N, LARGE_STAGES>(
                    t + LARGE_STAGES - 1,
                    tiles,
                    tid,
                    (row0, col0),
                    (a_ring, p_ring),
                    &ops,
                )
            };
            if t + 1 < tiles {
                // The next tile's conversion, beside this one's MMAs: no barrier between them.
                let p_stage = (t + 1) % LARGE_P_STAGES;
                // SAFETY: tid < 256 = 2 x 128 rows; the packed tile t + 1 was copied and waited
                // for before the barrier above, which also ended every read of BF16 tile t - 1,
                // the one written here; the next iteration's barrier orders these writes before
                // its reads.
                unsafe {
                    dequantize_half(
                        p_ring.wrapping_add(p_stage * LARGE_P_STAGE) as *const u32,
                        b_tiles.wrapping_add(((t + 1) % 2) * LARGE_B_STAGE),
                        tid,
                        scale,
                        global,
                    )
                };
            }
            let stage = t % LARGE_STAGES;
            let a_stage = a_ring.wrapping_add(stage * LARGE_A_STAGE) as *const u32;
            let b_stage = b_tiles.wrapping_add((t % 2) * LARGE_B_STAGE) as *const u32;
            let mut sub = 0usize;
            #[unroll]
            while sub < K_TILE / MMA_K {
                // SAFETY: the whole warp, converged (tiles is one value for all threads); rows
                // piece.0 + 16 i + 15 of the A stage and piece.1 + 16 p + 15 of the BF16 tile are
                // inside them, written and followed by a barrier.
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
                    let mut b = [[0u32; 4]; WARP_TILES_N / 2];
                    let mut p = 0usize;
                    #[unroll]
                    while p < WARP_TILES_N / 2 {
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
                    while j < WARP_TILES_N {
                        let pair = b[j / 2];
                        let frag = if j.is_multiple_of(2) {
                            [pair[0], pair[2]]
                        } else {
                            [pair[1], pair[3]]
                        };
                        let at = i * WARP_TILES_N + j;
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
        // SAFETY: (row0, col0) + piece is this warp's piece of this block's tile (large_tile maps
        // blocks one to one onto tiles), the launch contract's y.len() >= m * n.
        unsafe {
            store_piece::<WARP_TILES_N, { WARP_TILES_M * WARP_TILES_N }>(
                &mut y,
                &acc,
                (row0 + piece.0, col0 + piece.1),
                (m, n),
                lane,
            )
        };
    }

    /// `gemm_mma_nvfp4_deep`: `gemm_mma_deep` on NVFP4 weights. A 256 x 128 tile
    /// ([`deep_tile`]), warp `v` the 64 x 64 piece at rows `64 (v / 2)`, columns `64 (v % 2)`, and
    /// [`DEEP_SHARED_BYTES`] of dynamic shared memory: the `A` ring (4 stages of 256 rows), the
    /// packed ring (5 stages of 128 rows), then the two BF16 tiles. The same arithmetic per output; the
    /// same host checks.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        dynamic_shared = 92160,
        requires = (
            x.len() >= m * k,
            packed.len() * 2 >= n * k,
            scales.len() * 16 >= n * k,
            y.len() >= m * n
        )
    )]
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_mma_nvfp4_deep(
        x: &[Bf16],
        packed: &[u8],
        scales: &[u8],
        global: f32,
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
        let p_ring = a_ring.wrapping_add(DEEP_A_RING);
        let b_tiles = p_ring.wrapping_add(DEEP_P_STAGES * DEEP_P_STAGE);
        let tiles = k / K_TILE;
        let ops = Nvfp4Operands { x, packed, m, n, k };
        let w_row = col0 + tid / 2;
        // SAFETY: as gemm_mma_nvfp4_small's.
        let first = unsafe { scale_byte(scales, w_row, n, k, 0, tid % 2) };
        let mut next = if tiles > 1 {
            // SAFETY: as above, tile 1 < tiles.
            unsafe { scale_byte(scales, w_row, n, k, 1, tid % 2) }
        } else {
            0
        };

        let mut acc = [[0.0f32; 4]; WARP_TILES_M * DEEP_WARP_TILES_N];
        let mut t = 0usize;
        while t < DEEP_STAGES - 1 {
            // SAFETY: tid < 256 (the block), the kernel's rings, the launch contract and host
            // checks on ops; iterations 0..DEEP_STAGES - 1, before any read.
            unsafe {
                issue_nvfp4::<DEEP_TILE_M, DEEP_TILE_N, DEEP_STAGES>(
                    t,
                    tiles,
                    tid,
                    (row0, col0),
                    (a_ring, p_ring),
                    &ops,
                )
            };
            t += 1;
        }
        // Packed tile 0 (in the first group) converted into BF16 tile 0 before the loop.
        // SAFETY: waits for this thread's own groups; the barrier makes every thread's copies of
        // the first group visible; tid < 256 = 2 x 128 rows; nothing reads BF16 tile 0 before the
        // barrier at the top of the loop.
        unsafe {
            cp_async_wait_group(DEEP_PENDING);
            thread::sync_threads();
            dequantize_half(p_ring as *const u32, b_tiles, tid, first, global);
        }
        t = 0;
        while t < tiles {
            let scale = next;
            if t + 2 < tiles {
                // SAFETY: as gemm_mma_nvfp4_small's, tile t + 2 < tiles.
                next = unsafe { scale_byte(scales, w_row, n, k, t + 2, tid % 2) };
            }
            // SAFETY: waits for this thread's own groups; DEEP_PENDING is a constant, and the
            // group committed t-th holds A's tile t and the packed tile t + 1. The barrier makes
            // every thread's copies of them visible and the BF16 tile t written in the iteration
            // before, and ends the reads of tile t - 1's A stage (which the issue below
            // overwrites), of the packed stage converted in the iteration before, and of BF16
            // tile t - 1 (which the conversion below overwrites).
            unsafe { cp_async_wait_group(DEEP_PENDING) };
            thread::sync_threads();
            // SAFETY: as above; the A stage it fills is tile t - 1's, the packed stage tile
            // t - 1's.
            unsafe {
                issue_nvfp4::<DEEP_TILE_M, DEEP_TILE_N, DEEP_STAGES>(
                    t + DEEP_STAGES - 1,
                    tiles,
                    tid,
                    (row0, col0),
                    (a_ring, p_ring),
                    &ops,
                )
            };
            if t + 1 < tiles {
                // The next tile's conversion, beside this one's MMAs: no barrier between them.
                let p_stage = (t + 1) % DEEP_P_STAGES;
                // SAFETY: tid < 256 = 2 x 128 rows; the packed tile t + 1 was copied and waited
                // for before the barrier above, which also ended every read of BF16 tile t - 1,
                // the one written here; the next iteration's barrier orders these writes before
                // its reads.
                unsafe {
                    dequantize_half(
                        p_ring.wrapping_add(p_stage * DEEP_P_STAGE) as *const u32,
                        b_tiles.wrapping_add(((t + 1) % 2) * DEEP_B_STAGE),
                        tid,
                        scale,
                        global,
                    )
                };
            }
            let stage = t % DEEP_STAGES;
            let a_stage = a_ring.wrapping_add(stage * DEEP_A_STAGE) as *const u32;
            let b_stage = b_tiles.wrapping_add((t % 2) * DEEP_B_STAGE) as *const u32;
            let mut sub = 0usize;
            #[unroll]
            while sub < K_TILE / MMA_K {
                // SAFETY: the whole warp, converged (tiles is one value for all threads); rows
                // piece.0 + 16 i + 15 of the A stage and piece.1 + 16 p + 15 of the BF16 tile are
                // inside them, written and followed by a barrier.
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
        // SAFETY: (row0, col0) + piece is this warp's piece of this block's tile (deep_tile maps
        // blocks one to one onto tiles), the launch contract's y.len() >= m * n.
        unsafe {
            store_piece::<DEEP_WARP_TILES_N, { WARP_TILES_M * DEEP_WARP_TILES_N }>(
                &mut y,
                &acc,
                (row0 + piece.0, col0 + piece.1),
                (m, n),
                lane,
            )
        };
    }
}

mod launch;
pub use launch::GemmMmaNvfp4Kernels;
