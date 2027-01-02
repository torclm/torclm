//! The prompt configurations of the W8A8 GEMM, `gemm_w8a8_large` and `gemm_w8a8_deep`: one kernel
//! twice, with [`LARGE_STAGES`] and [`DEEP_STAGES`] stages in its ring (the module documentation
//! of [`gemm_w8a8`](super) gives the tile, the stage and the rule).

use std::sync::Arc;

use cuda_core::CudaContext;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread,
};
use torclm_gpu::GpuError;

use super::main_loop::{Tiles, prompt_main_loop};
use super::ring::Operands;
use super::{
    DEEP_STAGES, DEEP_TILE_M, DEEP_WARP_M, DEEP_WARP_TILES_M, LARGE_STAGES, LARGE_TILE_M,
    LARGE_WARP_M, LARGE_WARP_TILES_M, STAGE_K, TILE_N, WARP_N, WARP_TILES_N, WARPS_N, prompt_tile,
};
use crate::Bf16;
use crate::fp8::BLOCK;
use crate::mma_tile::{self, MMA_M, MMA_N};

/// Writes a warp's accumulators to `y` as BF16, its piece's first output at `(row, col)` (rows
/// past `m` and columns past `n` skipped).
///
/// # Safety
/// `y` holds `m · n` values; the piece is this warp's, disjoint from every other warp's and
/// block's.
#[inline(always)]
unsafe fn store<const TM: usize>(
    acc: &Tiles<TM>,
    y: &mut DisjointSlice<Bf16>,
    (row, col): (usize, usize),
    (m, n): (usize, usize),
    lane: usize,
) {
    let mut i = 0usize;
    while i < TM {
        crate::pdl::unroll!();
        let mut j = 0usize;
        while j < WARP_TILES_N {
            crate::pdl::unroll!();
            let mut e = 0usize;
            while e < 4 {
                crate::pdl::unroll!();
                let (r, c) = mma_tile::acc_coords(lane, e);
                let (row, col) = (row + i * MMA_M + r, col + j * MMA_N + c);
                if row < m && col < n {
                    // SAFETY: row < m and col < n, so the index is below m · n <= y.len() (the
                    // contract); (lane, e) to (r, c) is a bijection (mma_frag), and MMA tiles,
                    // warps and blocks own disjoint pieces of y, so no two writes share a slot.
                    unsafe { *y.get_unchecked_mut(row * n + col) = Bf16::from_f32(acc[i][j][e]) };
                }
                e += 1;
            }
            j += 1;
        }
        i += 1;
    }
}

#[cuda_module]
pub(super) mod kernels {
    use super::*;

    /// `gemm_w8a8_large`: block `b` computes the tile of `LARGE_TILE_M` x 128 of `y` given by
    /// [`prompt_tile`]; warp `v` the `LARGE_WARP_M` x 32 piece at rows `LARGE_WARP_M (v / 4)`,
    /// columns `32 (v % 4)` of it, through [`prompt_main_loop`]. One stage a block of `k`
    /// ([`LARGE_STAGES`] in the ring, [`super::super::LARGE_SHARED_BYTES`] of dynamic shared
    /// memory). The host checks that `n` and `k` are non-zero multiples of 128, the scales'
    /// lengths, `m <= MAX_ROWS`, and that `a` and `w` start 16-byte aligned.
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        dynamic_shared = 49152,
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
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let (tile_m, tile_n) = prompt_tile(thread::blockIdx_x() as usize, m, n, LARGE_TILE_M);
        let (row0, col0) = (tile_m * LARGE_TILE_M, tile_n * TILE_N);
        let warp = tid / 32;
        let (warp_row, warp_col) = ((warp / WARPS_N) * LARGE_WARP_M, (warp % WARPS_N) * WARP_N);
        let tiles = k / STAGE_K;
        let ops = Operands { a, w, m, n, k };
        // SAFETY: col0 < n (prompt_tile maps blocks onto tiles of y), so the tile's block row of
        // the grid starts at cell (col0 / 128) tiles < (n / 128) (k / 128) <= grid.len() (launch
        // contract, n and k multiples of 128); the loop reads its cells t < tiles.
        let cells = unsafe { grid.as_ptr().add((col0 / BLOCK) * tiles) };
        // SAFETY: tid < 256, every thread with the same tiles; the launch's dynamic shared memory
        // (LARGE_SHARED_BYTES, 16-byte aligned); a_scales and the operands as the launch
        // contract and host checks give them.
        let acc = unsafe {
            prompt_main_loop::<LARGE_TILE_M, LARGE_WARP_TILES_M, LARGE_STAGES>(
                tid,
                (row0, col0),
                (warp_row, warp_col),
                tiles,
                a_scales,
                cells,
                DynamicSharedArray::<u32, 16>::get(),
                &ops,
            )
        };
        // SAFETY: y holds m · n values (launch contract); the warp's piece of the block's tile.
        unsafe {
            store(
                &acc,
                &mut y,
                (row0 + warp_row, col0 + warp_col),
                (m, n),
                tid % 32,
            )
        };
    }

    /// `gemm_w8a8_deep`: `gemm_w8a8_large` with tiles of `DEEP_TILE_M` rows and [`DEEP_STAGES`]
    /// stages in its ring ([`super::super::DEEP_SHARED_BYTES`] of dynamic shared memory; the
    /// launch opts in), for `down` from 1,024 rows. The same rule and host checks.
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        dynamic_shared = 49152,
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
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let (tile_m, tile_n) = prompt_tile(thread::blockIdx_x() as usize, m, n, DEEP_TILE_M);
        let (row0, col0) = (tile_m * DEEP_TILE_M, tile_n * TILE_N);
        let warp = tid / 32;
        let (warp_row, warp_col) = ((warp / WARPS_N) * DEEP_WARP_M, (warp % WARPS_N) * WARP_N);
        let tiles = k / STAGE_K;
        let ops = Operands { a, w, m, n, k };
        // SAFETY: as gemm_w8a8_large's.
        let cells = unsafe { grid.as_ptr().add((col0 / BLOCK) * tiles) };
        // SAFETY: as gemm_w8a8_large's, with the deep ring (DEEP_SHARED_BYTES).
        let acc = unsafe {
            prompt_main_loop::<DEEP_TILE_M, DEEP_WARP_TILES_M, DEEP_STAGES>(
                tid,
                (row0, col0),
                (warp_row, warp_col),
                tiles,
                a_scales,
                cells,
                DynamicSharedArray::<u32, 16>::get(),
                &ops,
            )
        };
        // SAFETY: as gemm_w8a8_large's.
        unsafe {
            store(
                &acc,
                &mut y,
                (row0 + warp_row, col0 + warp_col),
                (m, n),
                tid % 32,
            )
        };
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
