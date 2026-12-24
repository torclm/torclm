//! The tensor-core GEMM: `y = x . w^T` with `x` of `m x k`, `w` of `n x k` (a weight stored
//! `[out, in]`, row-major) and `y` of `m x n`. BF16 in, FP32 accumulation in the tensor cores
//! (`mma.sync.m16n8k16`, through [`mma_tile`](crate::mma_tile)), BF16 out, one rounding per
//! output. This is the kernel every multi-row projection runs on (`blocks::linear`).
//!
//! Three configurations of one module, chosen by the shape alone ([`config`]):
//!
//! - `gemm_mma_small` (`m <= 16`, a decode batch): one 16-row tile of `x`, a block of 4 warps
//!   computes 32 columns of `y` (8 a warp, one MMA tile), so the weight, read once, is the cost:
//!   the kernel streams it with [`SMALL_STAGES`] stages of `cp.async` in flight.
//! - `gemm_mma_large` (`m > 16`, a prompt): a block of 8 warps computes a 128 x 128 tile of `y`,
//!   the warps as 2 x 4, each a 64 x 32 piece (4 x 4 MMA tiles, 64 FP32 accumulators a thread,
//!   the loops over them unrolled so they stay in registers); `k` advances 32 at a time through
//!   a ring of [`LARGE_STAGES`] (3) stages in dynamic shared memory ([`LARGE_SHARED_BYTES`],
//!   48 KiB, two blocks a multiprocessor; up to 99 KiB with the opt-in the launch makes),
//!   filled by `cp.async` two stages ahead of the MMAs. Blocks are ordered in groups of
//!   [`GROUP_M`] row tiles, so the tiles running at once share their rows of `x` and of `w` in
//!   the L2. Deeper rings and wider tiles (4 stages; 128 x 256 and 256 x 128 tiles, 96 KiB)
//!   measured no faster on the GB10 for every served shape but `down` (`docs/kernels.md`).
//! - `gemm_mma_deep` (at least [`DEEP_MIN_ROWS`] rows, `k` more than twice `n`: the down
//!   projection of a prompt chunk, the only such product of the served checkpoints):
//!   `gemm_mma_large` with a 256 x 128 tile (warps 4 x 2, each 64 x 64, 128 accumulators a
//!   thread) and 4 stages, 96 KiB of dynamic shared memory (the launch opts in), one block a
//!   multiprocessor. Each row of `w` loaded serves 256 rows of
//!   `x`; on the deep product that measured faster at 2,048 rows and more.
//!
//! - `gemm_mma_large_swiglu` (0.7.0 V4b, BF16 weights, a prompt's `gate_up`): `gemm_mma_large`
//!   on the stacked gate/up weight with SwiGLU in the epilogue: a block's `B` stages hold the gate
//!   and the up rows of 64 activation columns ([`swiglu_weight_row`]), so a thread holds both
//!   accumulators of each output and writes the activation (`inter` wide) instead of the
//!   `gate_up` product (twice as wide), which the separate `swiglu_apply` pass would read back.
//!   The bits of `gate_up` on any configuration then `swiglu_apply`
//!   (`gemm_mma_swiglu_equals_unfused`).
//!
//! In both, a stage holds rows of 32 values (64 bytes, four 16-byte chunks); chunk `q` of row
//! `r` is stored at chunk `q ^ ((r / 2) % 4)` of its row (an XOR swizzle), so the eight rows an
//! `ldmatrix` phase reads fall in eight different groups of four banks: no bank conflict, and
//! no padding. A row past `m` (or past `n`) is filled with zeros by `cp.async` itself (a source
//! size of 0), never read from memory, and its outputs are not written.
//!
//! **No split-K, `k` ascending.** Every output is one accumulator, starting at zero, to which
//! the MMAs add `k` in steps of 16 in increasing order, in both configurations. An output's bits
//! therefore depend only on its row of `x` and its row of `w`: never on `m`, on the tile it fell
//! in, or on the configuration (the `gemm_mma_rows_are_invariant` check). A split of `k` across
//! warps or blocks would buy speed for small grids and lose this.
//!
//! Error bound: `bounds::dot_mma_output(want, k, sum_abs)`, the tensor-core bound of
//! `docs/kernels.md` (the accumulation depth is `k`, whatever the hardware's block size).

use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::wmma::{ldmatrix_x2_shared_u32, ldmatrix_x4_shared_u32};
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SharedArray, cuda_module, kernel, launch_contract, thread,
};

use crate::Bf16;
use crate::mma_tile::{self, MMA_K, MMA_M, MMA_N};
use crate::registry::ModuleInfo;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "gemm_mma",
    kernels: &[
        "gemm_mma_small",
        "gemm_mma_large",
        "gemm_mma_deep",
        "gemm_mma_large_swiglu",
    ],
};

pub(crate) mod ring;
pub(crate) mod tiling;
pub(crate) use tiling::tile_in_groups;

use ring::{Operands, copy_chunk, issue_ring, issue_ring_swiglu, x4_address};

use tiling::*;
pub use tiling::{
    Config, DEEP_K_OVER_N_ABOVE, DEEP_MIN_ROWS, DEEP_SHARED_BYTES, DEEP_STAGES, DEEP_TILE_M,
    DEEP_TILE_N, GROUP_M, K_TILE, LARGE_SHARED_BYTES, LARGE_STAGES, LARGE_THREADS, LARGE_TILE_M,
    LARGE_TILE_N, MAX_ROWS, SMALL_MAX_ROWS, SMALL_STAGES, SMALL_THREADS, SMALL_TILE_N,
    SWIGLU_TILE_N, config, deep_tile, large_tile, swiglu_tile, swiglu_weight_row,
};

#[cuda_module]
mod kernels {
    use super::*;

    /// `gemm_mma_small`'s copies of tile `t` into its stage, then a commit (an empty group past
    /// the last tile, so there is always one group a tile). Thread `tid` copies chunk `tid` of
    /// `B` (32 rows x 4 chunks) and, for the first 64 threads, chunk `tid` of `A` (16 x 4).
    ///
    /// # Safety
    /// As [`copy_chunk`], for `tid < 128`, `rings` the kernel's rings, and the launch contract
    /// and host checks on `ops`; issued in the iteration of tile `t - 3`, after its barrier,
    /// which follows every read of the stage (tile `t - 4`'s).
    #[inline(always)]
    unsafe fn issue_small(
        t: usize,
        tiles: usize,
        tid: usize,
        col0: usize,
        (a_ring, b_ring): (*mut u32, *mut u32),
        ops: &Operands,
    ) {
        if t < tiles {
            let stage = t % SMALL_STAGES;
            let (row, q, k0) = (tid / ROW_CHUNKS, tid % ROW_CHUNKS, t * K_TILE);
            // SAFETY: row < 32 rows of a B stage, and < 16 of an A stage when tid < 64; x holds
            // m * k and w n * k values (launch contract), both 16-byte aligned with k a multiple
            // of 32 (host checks), k0 + 32 <= k; the stages are inside the rings.
            unsafe {
                let b_stage = b_ring.add(stage * SMALL_B_STAGE);
                copy_chunk(b_stage, row, q, ops.w, col0 + row, ops.n, ops.k, k0);
                if tid < SMALL_MAX_ROWS * ROW_CHUNKS {
                    let a_stage = a_ring.add(stage * SMALL_A_STAGE);
                    copy_chunk(a_stage, row, q, ops.x, row, ops.m, ops.k, k0);
                }
            }
        }
        // SAFETY: commits this thread's own copies only.
        unsafe { cp_async_commit_group() };
    }

    /// `gemm_mma_small`: block `b` computes columns `32 b .. 32 b + 32` of all `m <= 16` rows of
    /// `y`; warp `v` columns `32 b + 8 v ..` as one MMA tile. The host checks that `k` is a
    /// non-zero multiple of 32, `m <= 16`, and that `x` and `w` start 16-byte aligned.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (x.len() >= m * k, w.len() >= n * k, y.len() >= m * n)
    )]
    pub fn gemm_mma_small(
        x: &[Bf16],
        w: &[Bf16],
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
        let tiles = k / K_TILE;
        let ops = Operands { x, w, m, n, k };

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
            // Tile t's copies (this thread's) are done; the barrier makes every thread's visible,
            // and ends every read of the stage the next issue overwrites (tile t - 1's).
            // SAFETY: waits for this thread's own groups; SMALL_PENDING is a constant.
            unsafe { cp_async_wait_group(SMALL_PENDING) };
            thread::sync_threads();
            // SAFETY: as above; the stage it fills is tile t - 1's, whose reads the barrier above
            // ended.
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
            let mut sub = 0usize;
            while sub < K_TILE / MMA_K {
                // SAFETY: the whole warp, converged (tiles is one value for all threads); A rows
                // 0..16 and B rows 8 warp + lane % 8 < 32 are inside the stages, copied and
                // waited for before the barrier above; B: lane supplies row lane % 8, chunk
                // 2 sub + (lane / 8) % 2, mma_tile::load_b's order.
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

    /// `gemm_mma_large`: block `b` computes the 128 x 128 tile of `y` given by
    /// [`large_tile`]; warp `v` the 64 x 32 piece at rows `64 (v / 4)`, columns `32 (v % 4)` of
    /// it. The host checks that `k` is a non-zero multiple of 32, that `x` and `w` start 16-byte
    /// aligned, and launches one block per tile with [`LARGE_SHARED_BYTES`] of dynamic shared
    /// memory: the `A` ring (3 stages of 128 rows), then the `B` ring (3 stages of 128 rows).
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        dynamic_shared = 49152,
        requires = (x.len() >= m * k, w.len() >= n * k, y.len() >= m * n)
    )]
    pub fn gemm_mma_large(
        x: &[Bf16],
        w: &[Bf16],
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
        let (warp_row, warp_col) = (
            (warp / LARGE_WARPS_N) * WARP_M,
            (warp % LARGE_WARPS_N) * WARP_N,
        );
        // The rings, in the dynamic shared memory of the launch (LARGE_SHARED_BYTES, 16-byte
        // aligned): A's LARGE_A_RING words, then B's.
        let a_ring = DynamicSharedArray::<u32, 16>::get();
        let b_ring = a_ring.wrapping_add(LARGE_A_RING);
        let tiles = k / K_TILE;
        let ops = Operands { x, w, m, n, k };

        let mut acc = [[0.0f32; 4]; WARP_TILES_M * WARP_TILES_N];
        let mut t = 0usize;
        while t < LARGE_STAGES - 1 {
            // SAFETY: tid < 256 (the block), the kernel's rings, the launch contract and host
            // checks on ops; tiles 0..LARGE_STAGES - 1, before any read.
            unsafe {
                issue_ring::<LARGE_TILE_M, LARGE_TILE_N, LARGE_STAGES>(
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
            // SAFETY: waits for this thread's own groups; LARGE_PENDING is a constant. The barrier
            // makes every thread's copies of tile t visible and ends the reads of tile t - 1's
            // stage, which the issue below overwrites.
            unsafe { cp_async_wait_group(LARGE_PENDING) };
            thread::sync_threads();
            let ring = (a_ring, b_ring);
            // SAFETY: as above; the stage it fills is tile t - 1's, whose reads the barrier above
            // ended.
            unsafe {
                issue_ring::<LARGE_TILE_M, LARGE_TILE_N, LARGE_STAGES>(
                    t + LARGE_STAGES - 1,
                    tiles,
                    tid,
                    (row0, col0),
                    ring,
                    &ops,
                )
            };

            let stage = t % LARGE_STAGES;
            let a_stage = a_ring.wrapping_add(stage * LARGE_A_STAGE) as *const u32;
            let b_stage = b_ring.wrapping_add(stage * LARGE_B_STAGE) as *const u32;
            let mut sub = 0usize;
            #[unroll]
            while sub < K_TILE / MMA_K {
                // SAFETY: the whole warp, converged (tiles is one value for all
                // threads); rows warp_row + 16 i + 15 < 128 and warp_col + 16 p + 15 < 128 are
                // inside the stages, copied and waited for before the barrier above.
                let (a, b) = unsafe {
                    let mut a = [[0u32; 4]; WARP_TILES_M];
                    let mut i = 0usize;
                    #[unroll]
                    while i < WARP_TILES_M {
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
                    #[unroll]
                    while p < WARP_TILES_N / 2 {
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
                    let row = row0 + warp_row + i * MMA_M + r;
                    let col = col0 + warp_col + j * MMA_N + c;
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

    /// `gemm_mma_large_swiglu` (0.7.0 V4b): `gemm_mma_large` on the stacked gate/up weight `w`
    /// (`2 inter x k`) with SwiGLU in its epilogue. Block `b` computes the 128 x 64 tile of the
    /// activation `y` (`m x inter`) given by [`swiglu_tile`]; its `B` stages hold the gate and up
    /// rows of those 64 columns ([`swiglu_weight_row`]), so warp `v`'s MMA tiles 0-1 and 2-3 hold
    /// the gate and the up accumulators of the same 16 columns. Each accumulator is the one
    /// `gemm_mma_large` makes for that output of the `gate_up` product (the same MMAs, `k`
    /// ascending); the epilogue rounds both to BF16 (the product's rounding), then makes
    /// `round(round(silu(g)) * u)` as `swiglu_apply` does. The same host checks as
    /// `gemm_mma_large`, and `inter` a multiple of 64.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        dynamic_shared = 49152,
        requires = (x.len() >= m * k, w.len() >= inter * 2 * k, y.len() >= m * inter)
    )]
    pub fn gemm_mma_large_swiglu(
        x: &[Bf16],
        w: &[Bf16],
        m: u64,
        inter: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let (lane, warp) = (tid % 32, tid / 32);
        let (m, inter, k) = (m as usize, inter as usize, k as usize);
        let (tile_m, tile_n) = swiglu_tile(thread::blockIdx_x() as usize, m, inter);
        // `col0` is an activation column: the block's weight rows are 64 gate and 64 up rows.
        let (row0, col0) = (tile_m * LARGE_TILE_M, tile_n * SWIGLU_TILE_N);
        let (warp_row, warp_col) = (
            (warp / LARGE_WARPS_N) * WARP_M,
            (warp % LARGE_WARPS_N) * WARP_N,
        );
        // The rings, in the dynamic shared memory of the launch (LARGE_SHARED_BYTES, 16-byte
        // aligned): A's LARGE_A_RING words, then B's.
        let a_ring = DynamicSharedArray::<u32, 16>::get();
        let b_ring = a_ring.wrapping_add(LARGE_A_RING);
        let tiles = k / K_TILE;
        let ops = Operands {
            x,
            w,
            m,
            n: 2 * inter,
            k,
        };

        let mut acc = [[0.0f32; 4]; WARP_TILES_M * WARP_TILES_N];
        let mut t = 0usize;
        while t < LARGE_STAGES - 1 {
            // SAFETY: tid < 256 (the block), the kernel's rings, the launch contract and host
            // checks on ops; tiles 0..LARGE_STAGES - 1, before any read.
            unsafe { issue_ring_swiglu(t, tiles, tid, (row0, col0), (a_ring, b_ring), &ops) };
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
            unsafe {
                issue_ring_swiglu(t + LARGE_STAGES - 1, tiles, tid, (row0, col0), ring, &ops)
            };

            let stage = t % LARGE_STAGES;
            let a_stage = a_ring.wrapping_add(stage * LARGE_A_STAGE) as *const u32;
            let b_stage = b_ring.wrapping_add(stage * LARGE_B_STAGE) as *const u32;
            let mut sub = 0usize;
            #[unroll]
            while sub < K_TILE / MMA_K {
                // SAFETY: the whole warp, converged (tiles is one value for all
                // threads); rows warp_row + 16 i + 15 < 128 and warp_col + 16 p + 15 < 128 are
                // inside the stages, copied and waited for before the barrier above.
                let (a, b) = unsafe {
                    let mut a = [[0u32; 4]; WARP_TILES_M];
                    let mut i = 0usize;
                    #[unroll]
                    while i < WARP_TILES_M {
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
                    #[unroll]
                    while p < WARP_TILES_N / 2 {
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

        // The epilogue: MMA tile j (0, 1) of a warp holds the gate values and tile j + 2 the up
        // values of activation columns col0 + 16 wc + 8 j .. + 8 (wc the warp column).
        let wc = warp % LARGE_WARPS_N;
        let mut i = 0usize;
        #[unroll]
        while i < WARP_TILES_M {
            let mut j = 0usize;
            #[unroll]
            while j < WARP_TILES_N / 2 {
                let mut e = 0usize;
                #[unroll]
                while e < 4 {
                    let (r, c) = mma_tile::acc_coords(lane, e);
                    let row = row0 + warp_row + i * MMA_M + r;
                    let col = col0 + 16 * wc + j * MMA_N + c;
                    if row < m {
                        // The gate_up product's rounding, then `swiglu_apply`'s two roundings,
                        // the same operations in the same order.
                        let g = Bf16::from_f32(acc[i * WARP_TILES_N + j][e]).to_f32();
                        let u = Bf16::from_f32(acc[i * WARP_TILES_N + j + 2][e]).to_f32();
                        let silu = Bf16::from_f32(g / (1.0 + (-g).exp())).to_f32();
                        // SAFETY: row < m and col < col0 + 64 <= inter, so row * inter + col <
                        // m * inter <= y.len() (launch contract); (lane, e) to (r, c) is a
                        // bijection, warps own disjoint columns (16 a warp column) and rows, and
                        // blocks disjoint tiles (swiglu_tile is one to one), so no two writes
                        // share a slot.
                        unsafe {
                            *y.get_unchecked_mut(row * inter + col) = Bf16::from_f32(silu * u);
                        }
                    }
                    e += 1;
                }
                j += 1;
            }
            i += 1;
        }
    }

    /// `gemm_mma_deep`: `gemm_mma_large` with a 256 x 128 tile ([`deep_tile`]), warp `v` the
    /// 64 x 64 piece at rows `64 (v / 2)`, columns `64 (v % 2)`, and [`DEEP_SHARED_BYTES`] of
    /// dynamic shared memory: the `A` ring (4 stages of 256 rows), then the `B` ring (4 stages
    /// of 128 rows). The same arithmetic per output; the same host checks.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        dynamic_shared = 98304,
        requires = (x.len() >= m * k, w.len() >= n * k, y.len() >= m * n)
    )]
    pub fn gemm_mma_deep(
        x: &[Bf16],
        w: &[Bf16],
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
        let (warp_row, warp_col) = (
            (warp / DEEP_WARPS_N) * WARP_M,
            (warp % DEEP_WARPS_N) * DEEP_WARP_N,
        );
        // The rings, in the dynamic shared memory of the launch (DEEP_SHARED_BYTES, 16-byte
        // aligned): A's DEEP_A_RING words, then B's.
        let a_ring = DynamicSharedArray::<u32, 16>::get();
        let b_ring = a_ring.wrapping_add(DEEP_A_RING);
        let tiles = k / K_TILE;
        let ops = Operands { x, w, m, n, k };

        let mut acc = [[0.0f32; 4]; WARP_TILES_M * DEEP_WARP_TILES_N];
        let mut t = 0usize;
        while t < DEEP_STAGES - 1 {
            // SAFETY: tid < 256 (the block), the kernel's rings, the launch contract and host
            // checks on ops; tiles 0..DEEP_STAGES - 1, before any read.
            unsafe {
                issue_ring::<DEEP_TILE_M, DEEP_TILE_N, DEEP_STAGES>(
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
            // SAFETY: waits for this thread's own groups; DEEP_PENDING is a constant. The barrier
            // makes every thread's copies of tile t visible and ends the reads of tile t - 1's
            // stage, which the issue below overwrites.
            unsafe { cp_async_wait_group(DEEP_PENDING) };
            thread::sync_threads();
            let ring = (a_ring, b_ring);
            // SAFETY: as above; the stage it fills is tile t - 1's, whose reads the barrier above
            // ended.
            unsafe {
                issue_ring::<DEEP_TILE_M, DEEP_TILE_N, DEEP_STAGES>(
                    t + DEEP_STAGES - 1,
                    tiles,
                    tid,
                    (row0, col0),
                    ring,
                    &ops,
                )
            };

            let stage = t % DEEP_STAGES;
            let a_stage = a_ring.wrapping_add(stage * DEEP_A_STAGE) as *const u32;
            let b_stage = b_ring.wrapping_add(stage * DEEP_B_STAGE) as *const u32;
            let mut sub = 0usize;
            #[unroll]
            while sub < K_TILE / MMA_K {
                // SAFETY: the whole warp, converged (tiles is one value for all
                // threads); rows warp_row + 16 i + 15 < 256 and warp_col + 16 p + 15 < 128 are
                // inside the stages, copied and waited for before the barrier above.
                let (a, b) = unsafe {
                    let mut a = [[0u32; 4]; WARP_TILES_M];
                    let mut i = 0usize;
                    #[unroll]
                    while i < WARP_TILES_M {
                        a[i] = ldmatrix_x4_shared_u32(x4_address(
                            a_stage,
                            warp_row + i * MMA_M,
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
                            warp_col + p * 2 * MMA_N,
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
                    let row = row0 + warp_row + i * MMA_M + r;
                    let col = col0 + warp_col + j * MMA_N + c;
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
pub use launch::GemmMmaKernels;
