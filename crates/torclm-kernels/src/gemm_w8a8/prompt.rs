//! The prompt configurations of the W8A8 GEMM, `gemm_w8a8_large` and `gemm_w8a8_deep`: one kernel
//! twice, with [`LARGE_STAGES`] and [`DEEP_STAGES`] stages in its ring (the module documentation
//! of [`gemm_w8a8`](super) gives the tile, the stage and the rule).

use std::sync::Arc;

use cuda_core::CudaContext;
use cuda_device::async_copy::cp_async_wait_group;
use cuda_device::wmma::{ldmatrix_x4_shared_u32, mma_m16n8k32_fp8_f32_e4m3_e4m3};
use cuda_device::{
    DisjointSlice, DynamicSharedArray, cuda_module, kernel, launch_contract, thread,
};
use torclm_gpu::GpuError;

use super::ring::{Operands, a_scale, issue_tile, promote, x4_address};
use super::{
    DEEP_STAGES, DEEP_TILE_M, DEEP_WARP_M, DEEP_WARP_TILES_M, LARGE_STAGES, LARGE_TILE_M,
    LARGE_WARP_M, LARGE_WARP_TILES_M, ROW_WORDS, STAGE_K, STAGE_MMAS, TILE_N, WARP_N, WARP_TILES_N,
    WARPS_N, prompt_tile, stage_words,
};
use crate::Bf16;
use crate::fp8::BLOCK;
use crate::mma_tile::{self, MMA_M, MMA_N};

// The waits below are literals: `cp.async.wait_group` takes an immediate.
const _: () = assert!(LARGE_STAGES == 2 && DEEP_STAGES == 3);

#[cuda_module]
pub(super) mod kernels {
    use super::*;

    /// `gemm_w8a8_large`: block `b` computes the 128 x 128 tile of `y` given by [`prompt_tile`];
    /// warp `v` the 64 x 32 piece at rows `64 (v / 4)`, columns `32 (v % 4)` of it. One stage a
    /// block of `k` ([`LARGE_STAGES`] in the ring, [`super::super::LARGE_SHARED_BYTES`] of dynamic
    /// shared memory). The host checks that `n` and `k` are non-zero multiples of 128, the scales'
    /// lengths, `m <= MAX_ROWS`, and that `a` and `w` start 16-byte aligned.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        dynamic_shared = 65536,
        requires = (
            a.len() >= m * k,
            a_scales.len() * 128 >= m * k,
            w.len() >= n * k,
            grid.len() * 16384 >= n * k,
            y.len() >= m * n
        )
    )]
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_w8a8_large(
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
        let (tile_m, tile_n) = prompt_tile(thread::blockIdx_x() as usize, m, n, LARGE_TILE_M);
        let (row0, col0) = (tile_m * LARGE_TILE_M, tile_n * TILE_N);
        let (warp_row, warp_col) = ((warp / WARPS_N) * LARGE_WARP_M, (warp % WARPS_N) * WARP_N);
        let ring = DynamicSharedArray::<u32, 16>::get();
        let tiles = k / STAGE_K;
        let ops = Operands { a, w, m, n, k };
        // SAFETY: col0 < n (prompt_tile maps blocks onto tiles of y), so the tile's block row of
        // the grid starts at cell (col0 / 128) tiles < (n / 128) (k / 128) <= grid.len() (launch
        // contract, n and k multiples of 128); its cells t < tiles below.
        let cells = unsafe { grid.as_ptr().add((col0 / BLOCK) * tiles) };

        let mut acc = [[0.0f32; 4]; LARGE_WARP_TILES_M * WARP_TILES_N];
        let mut t = 0usize;
        while t < LARGE_STAGES - 1 {
            // SAFETY: tid < 256, the kernel's ring, the launch contract and host checks on ops;
            // blocks 0 .. STAGES - 1, before any read.
            unsafe {
                issue_tile::<LARGE_TILE_M, LARGE_STAGES>(t, tiles, tid, (row0, col0), ring, &ops);
            }
            t += 1;
        }
        t = 0;
        while t < tiles {
            // This block's scales, read before the wait so their loads overlap it: the cell of
            // the tile's columns, and the activation scale of each of the lane's 8 rows.
            // SAFETY: t < tiles, a cell of the block row.
            let cell = unsafe { *cells.add(t) };
            let mut scales = [0.0f32; 2 * LARGE_WARP_TILES_M];
            let mut h = 0usize;
            #[unroll]
            while h < 2 * LARGE_WARP_TILES_M {
                let row = row0 + warp_row + (h / 2) * MMA_M + lane / 4 + (h % 2) * 8;
                // SAFETY: a_scales holds m · tiles values (launch contract), t < tiles.
                scales[h] = unsafe { a_scale(a_scales, row, m, tiles, t) };
                h += 1;
            }
            // SAFETY: waits for this thread's own groups (all but the newest STAGES - 2). The
            // barrier makes every thread's copies of block t visible and ends the reads of block
            // t - 1's stage, which the issue below overwrites.
            unsafe { cp_async_wait_group(0) };
            thread::sync_threads();
            // SAFETY: as above; the stage it fills is block t - 1's.
            unsafe {
                issue_tile::<LARGE_TILE_M, LARGE_STAGES>(
                    t + LARGE_STAGES - 1,
                    tiles,
                    tid,
                    (row0, col0),
                    ring,
                    &ops,
                );
            }
            let a_stage =
                ring.wrapping_add((t % LARGE_STAGES) * stage_words(LARGE_TILE_M)) as *const u32;
            let b_stage = a_stage.wrapping_add(LARGE_TILE_M * ROW_WORDS);
            let mut part = [[0.0f32; 4]; LARGE_WARP_TILES_M * WARP_TILES_N];
            let mut step = 0usize;
            #[unroll]
            while step < STAGE_MMAS {
                // SAFETY: the whole warp, converged (tiles is one value for all threads); rows
                // warp_row + 16 i + 15 < 128 and warp_col + 16 p + 15 < 128 are inside the
                // stage, copied and waited for before the barrier above; step < 4.
                let (fa, fb) = unsafe {
                    let mut fa = [[0u32; 4]; LARGE_WARP_TILES_M];
                    let mut i = 0usize;
                    #[unroll]
                    while i < LARGE_WARP_TILES_M {
                        fa[i] = ldmatrix_x4_shared_u32(x4_address(
                            a_stage,
                            warp_row + i * MMA_M,
                            step,
                            lane,
                        ));
                        i += 1;
                    }
                    let mut fb = [[0u32; 4]; WARP_TILES_N / 2];
                    let mut p = 0usize;
                    #[unroll]
                    while p < WARP_TILES_N / 2 {
                        fb[p] = ldmatrix_x4_shared_u32(x4_address(
                            b_stage,
                            warp_col + p * 2 * MMA_N,
                            step,
                            lane,
                        ));
                        p += 1;
                    }
                    (fa, fb)
                };
                let mut i = 0usize;
                #[unroll]
                while i < LARGE_WARP_TILES_M {
                    let mut j = 0usize;
                    #[unroll]
                    while j < WARP_TILES_N {
                        let pair = fb[j / 2];
                        let b = if j.is_multiple_of(2) {
                            [pair[0], pair[2]]
                        } else {
                            [pair[1], pair[3]]
                        };
                        let at = i * WARP_TILES_N + j;
                        // SAFETY: the whole warp, converged, fragments in the m16n8k32 layout.
                        part[at] = unsafe { mma_m16n8k32_fp8_f32_e4m3_e4m3(part[at], fa[i], b) };
                        j += 1;
                    }
                    i += 1;
                }
                step += 1;
            }
            let mut at = 0usize;
            #[unroll]
            while at < LARGE_WARP_TILES_M * WARP_TILES_N {
                let mut e = 0usize;
                #[unroll]
                while e < 4 {
                    let s = scales[2 * (at / WARP_TILES_N) + e / 2];
                    acc[at][e] = promote(acc[at][e], part[at][e], s, cell);
                    e += 1;
                }
                at += 1;
            }
            t += 1;
        }
        let mut at = 0usize;
        #[unroll]
        while at < LARGE_WARP_TILES_M * WARP_TILES_N {
            let mut e = 0usize;
            #[unroll]
            while e < 4 {
                let (r, c) = mma_tile::acc_coords(lane, e);
                let row = row0 + warp_row + (at / WARP_TILES_N) * MMA_M + r;
                let col = col0 + warp_col + (at % WARP_TILES_N) * MMA_N + c;
                if row < m && col < n {
                    // SAFETY: row < m and col < n, so the index is below m · n <= y.len()
                    // (launch contract); (lane, e) to (r, c) is a bijection (mma_frag), and MMA
                    // tiles, warps and blocks own disjoint pieces of y (prompt_tile maps blocks one
                    // to one onto tiles), so no two writes share a slot.
                    unsafe { *y.get_unchecked_mut(row * n + col) = Bf16::from_f32(acc[at][e]) };
                }
                e += 1;
            }
            at += 1;
        }
    }

    /// `gemm_w8a8_deep`: `gemm_w8a8_large` with [`DEEP_STAGES`] stages in its ring
    /// ([`super::super::DEEP_SHARED_BYTES`] of dynamic shared memory; the launch opts in), for
    /// `down` from 1,024 rows. The same tile, rule and host checks.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        dynamic_shared = 98304,
        requires = (
            a.len() >= m * k,
            a_scales.len() * 128 >= m * k,
            w.len() >= n * k,
            grid.len() * 16384 >= n * k,
            y.len() >= m * n
        )
    )]
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_w8a8_deep(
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
        let (tile_m, tile_n) = prompt_tile(thread::blockIdx_x() as usize, m, n, DEEP_TILE_M);
        let (row0, col0) = (tile_m * DEEP_TILE_M, tile_n * TILE_N);
        let (warp_row, warp_col) = ((warp / WARPS_N) * DEEP_WARP_M, (warp % WARPS_N) * WARP_N);
        let ring = DynamicSharedArray::<u32, 16>::get();
        let tiles = k / STAGE_K;
        let ops = Operands { a, w, m, n, k };
        // SAFETY: as gemm_w8a8_large's.
        let cells = unsafe { grid.as_ptr().add((col0 / BLOCK) * tiles) };

        let mut acc = [[0.0f32; 4]; DEEP_WARP_TILES_M * WARP_TILES_N];
        let mut t = 0usize;
        while t < DEEP_STAGES - 1 {
            // SAFETY: as gemm_w8a8_large's, with the deep ring.
            unsafe {
                issue_tile::<DEEP_TILE_M, DEEP_STAGES>(t, tiles, tid, (row0, col0), ring, &ops);
            }
            t += 1;
        }
        t = 0;
        while t < tiles {
            // SAFETY: as gemm_w8a8_large's.
            let cell = unsafe { *cells.add(t) };
            let mut scales = [0.0f32; 2 * DEEP_WARP_TILES_M];
            let mut h = 0usize;
            #[unroll]
            while h < 2 * DEEP_WARP_TILES_M {
                let row = row0 + warp_row + (h / 2) * MMA_M + lane / 4 + (h % 2) * 8;
                // SAFETY: as gemm_w8a8_large's.
                scales[h] = unsafe { a_scale(a_scales, row, m, tiles, t) };
                h += 1;
            }
            // SAFETY: as gemm_w8a8_large's, DEEP_STAGES - 2 = 1 group left pending.
            unsafe { cp_async_wait_group(1) };
            thread::sync_threads();
            // SAFETY: as gemm_w8a8_large's.
            unsafe {
                issue_tile::<DEEP_TILE_M, DEEP_STAGES>(
                    t + DEEP_STAGES - 1,
                    tiles,
                    tid,
                    (row0, col0),
                    ring,
                    &ops,
                );
            }
            let a_stage =
                ring.wrapping_add((t % DEEP_STAGES) * stage_words(DEEP_TILE_M)) as *const u32;
            let b_stage = a_stage.wrapping_add(DEEP_TILE_M * ROW_WORDS);
            let mut part = [[0.0f32; 4]; DEEP_WARP_TILES_M * WARP_TILES_N];
            let mut step = 0usize;
            #[unroll]
            while step < STAGE_MMAS {
                // SAFETY: as gemm_w8a8_large's.
                let (fa, fb) = unsafe {
                    let mut fa = [[0u32; 4]; DEEP_WARP_TILES_M];
                    let mut i = 0usize;
                    #[unroll]
                    while i < DEEP_WARP_TILES_M {
                        fa[i] = ldmatrix_x4_shared_u32(x4_address(
                            a_stage,
                            warp_row + i * MMA_M,
                            step,
                            lane,
                        ));
                        i += 1;
                    }
                    let mut fb = [[0u32; 4]; WARP_TILES_N / 2];
                    let mut p = 0usize;
                    #[unroll]
                    while p < WARP_TILES_N / 2 {
                        fb[p] = ldmatrix_x4_shared_u32(x4_address(
                            b_stage,
                            warp_col + p * 2 * MMA_N,
                            step,
                            lane,
                        ));
                        p += 1;
                    }
                    (fa, fb)
                };
                let mut i = 0usize;
                #[unroll]
                while i < DEEP_WARP_TILES_M {
                    let mut j = 0usize;
                    #[unroll]
                    while j < WARP_TILES_N {
                        let pair = fb[j / 2];
                        let b = if j.is_multiple_of(2) {
                            [pair[0], pair[2]]
                        } else {
                            [pair[1], pair[3]]
                        };
                        let at = i * WARP_TILES_N + j;
                        // SAFETY: the whole warp, converged, fragments in the m16n8k32 layout.
                        part[at] = unsafe { mma_m16n8k32_fp8_f32_e4m3_e4m3(part[at], fa[i], b) };
                        j += 1;
                    }
                    i += 1;
                }
                step += 1;
            }
            let mut at = 0usize;
            #[unroll]
            while at < DEEP_WARP_TILES_M * WARP_TILES_N {
                let mut e = 0usize;
                #[unroll]
                while e < 4 {
                    let s = scales[2 * (at / WARP_TILES_N) + e / 2];
                    acc[at][e] = promote(acc[at][e], part[at][e], s, cell);
                    e += 1;
                }
                at += 1;
            }
            t += 1;
        }
        let mut at = 0usize;
        #[unroll]
        while at < DEEP_WARP_TILES_M * WARP_TILES_N {
            let mut e = 0usize;
            #[unroll]
            while e < 4 {
                let (r, c) = mma_tile::acc_coords(lane, e);
                let row = row0 + warp_row + (at / WARP_TILES_N) * MMA_M + r;
                let col = col0 + warp_col + (at % WARP_TILES_N) * MMA_N + c;
                if row < m && col < n {
                    // SAFETY: row < m and col < n, so the index is below m · n <= y.len()
                    // (launch contract); (lane, e) to (r, c) is a bijection (mma_frag), and MMA
                    // tiles, warps and blocks own disjoint pieces of y (prompt_tile maps blocks one
                    // to one onto tiles), so no two writes share a slot.
                    unsafe { *y.get_unchecked_mut(row * n + col) = Bf16::from_f32(acc[at][e]) };
                }
                e += 1;
            }
            at += 1;
        }
    }
}

/// The prompt configurations, loaded on a device.
pub(super) struct PromptModule {
    pub(super) module: kernels::LoadedModule,
}

impl PromptModule {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub(super) fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }
}
