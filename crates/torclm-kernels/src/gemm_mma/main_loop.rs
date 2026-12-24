//! The main loop `gemm_mma_large` and `gemm_mma_large_swiglu` share: the ring of copies and the
//! warp's MMAs over `k`. A device helper, no kernel (like `ring`).

use cuda_device::DynamicSharedArray;
use cuda_device::async_copy::cp_async_wait_group;
use cuda_device::thread;
use cuda_device::wmma::ldmatrix_x4_shared_u32;

use super::ring::{Operands, issue_ring, issue_ring_swiglu, x4_address};
use super::tiling::*;
use crate::mma_tile::{self, MMA_K, MMA_M, MMA_N};

/// `gemm_mma_large`'s copies of tile `t`: [`issue_ring`] on its rings, or, for
/// `gemm_mma_large_swiglu` (`SWIGLU`), [`issue_ring_swiglu`].
///
/// # Safety
/// As [`issue_ring`] (and [`issue_ring_swiglu`] when `SWIGLU`).
#[inline(always)]
pub(crate) unsafe fn issue_large<const SWIGLU: bool>(
    t: usize,
    tiles: usize,
    tid: usize,
    at: (usize, usize),
    rings: (*mut u32, *mut u32),
    ops: &Operands,
) {
    // SAFETY: the caller's contract.
    unsafe {
        if SWIGLU {
            issue_ring_swiglu(t, tiles, tid, at, rings, ops)
        } else {
            issue_ring::<LARGE_TILE_M, LARGE_TILE_N, LARGE_STAGES>(t, tiles, tid, at, rings, ops)
        }
    }
}

/// The main loop of `gemm_mma_large` and `gemm_mma_large_swiglu` (`SWIGLU`, its `B` rows
/// mapped by [`issue_ring_swiglu`]): the ring of [`LARGE_STAGES`] stages and the warp's MMAs
/// over `k`, ascending. Returns the warp's accumulators. The rings are the launch's dynamic
/// shared memory, as `gemm_mma_large` documents.
#[inline(always)]
pub(crate) fn large_main_loop<const SWIGLU: bool>(
    tid: usize,
    (row0, col0): (usize, usize),
    (warp_row, warp_col): (usize, usize),
    tiles: usize,
    ops: &Operands,
) -> [[f32; 4]; WARP_TILES_M * WARP_TILES_N] {
    let lane = tid % 32;
    // The rings, in the dynamic shared memory of the launch (LARGE_SHARED_BYTES, 16-byte
    // aligned): A's LARGE_A_RING words, then B's.
    let a_ring = DynamicSharedArray::<u32, 16>::get();
    let b_ring = a_ring.wrapping_add(LARGE_A_RING);
    let mut acc = [[0.0f32; 4]; WARP_TILES_M * WARP_TILES_N];
    let mut t = 0usize;
    while t < LARGE_STAGES - 1 {
        // SAFETY: tid < 256 (the block), the kernel's rings, the launch contract and host
        // checks on ops; tiles 0..LARGE_STAGES - 1, before any read.
        unsafe { issue_large::<SWIGLU>(t, tiles, tid, (row0, col0), (a_ring, b_ring), ops) };
        t += 1;
    }
    t = 0;
    while t < tiles {
        // SAFETY: waits for this thread's own groups; LARGE_PENDING is a constant. The barrier
        // makes every thread's copies of tile t visible and ends the reads of tile t - 1's
        // stage, which the issue below overwrites.
        unsafe { cp_async_wait_group(LARGE_PENDING) };
        thread::sync_threads();
        let ring = (a_ring, b_ring);
        // SAFETY: as above; the stage it fills is tile t - 1's, whose reads the barrier above
        // ended.
        unsafe { issue_large::<SWIGLU>(t + LARGE_STAGES - 1, tiles, tid, (row0, col0), ring, ops) };

        let stage = t % LARGE_STAGES;
        let a_stage = a_ring.wrapping_add(stage * LARGE_A_STAGE) as *const u32;
        let b_stage = b_ring.wrapping_add(stage * LARGE_B_STAGE) as *const u32;
        let mut sub = 0usize;
        while sub < K_TILE / MMA_K {
            crate::pdl::unroll!();
            // SAFETY: the whole warp, converged (tiles is one value for all
            // threads); rows warp_row + 16 i + 15 < 128 and warp_col + 16 p + 15 < 128 are
            // inside the stages, copied and waited for before the barrier above.
            let (a, b) = unsafe {
                let mut a = [[0u32; 4]; WARP_TILES_M];
                let mut i = 0usize;
                while i < WARP_TILES_M {
                    crate::pdl::unroll!();
                    a[i] = ldmatrix_x4_shared_u32(x4_address(
                        a_stage,
                        warp_row + i * MMA_M,
                        sub,
                        lane,
                    ));
                    i += 1;
                }
                let mut b = [[0u32; 4]; WARP_TILES_N / 2];
                let mut p = 0usize;
                while p < WARP_TILES_N / 2 {
                    crate::pdl::unroll!();
                    b[p] = ldmatrix_x4_shared_u32(x4_address(
                        b_stage,
                        warp_col + p * 2 * MMA_N,
                        sub,
                        lane,
                    ));
                    p += 1;
                }
                (a, b)
            };
            let mut i = 0usize;
            while i < WARP_TILES_M {
                crate::pdl::unroll!();
                let mut j = 0usize;
                while j < WARP_TILES_N {
                    crate::pdl::unroll!();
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

    acc
}
