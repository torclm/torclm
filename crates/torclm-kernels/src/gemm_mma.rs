//! The tensor-core GEMM: `y = x . w^T` with `x` of `m x k`, `w` of `n x k` (a weight stored
//! `[out, in]`, row-major) and `y` of `m x n`. BF16 in, FP32 accumulation in the tensor cores
//! (`mma.sync.m16n8k16`, through [`mma_tile`](crate::mma_tile)), BF16 out, one rounding per
//! output. This is the kernel every multi-row projection runs on (`blocks::linear`).
//!
//! Two configurations of one module, chosen by `m` alone:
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
//!   measured no faster on the GB10 (`docs/kernels.md`).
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

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::async_copy::{cp_async_cg_zfill_16, cp_async_commit_group, cp_async_wait_group};
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::wmma::{ldmatrix_x2_shared_u32, ldmatrix_x4_shared_u32};
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SharedArray, cuda_module, kernel, launch_contract, thread,
};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::Bf16;
use crate::gemv::{ALIGNMENT, misaligned};
use crate::mma_tile::{self, MMA_K, MMA_M, MMA_N};
use crate::registry::ModuleInfo;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "gemm_mma",
    kernels: &["gemm_mma_small", "gemm_mma_large"],
};

mod tiling;

use tiling::*;
pub use tiling::{
    GROUP_M, K_TILE, LARGE_SHARED_BYTES, LARGE_STAGES, LARGE_THREADS, LARGE_TILE_M, LARGE_TILE_N,
    MAX_ROWS, SMALL_MAX_ROWS, SMALL_STAGES, SMALL_THREADS, SMALL_TILE_N, large_tile,
};

#[cuda_module]
mod kernels {
    use super::*;

    /// Starts the copy of chunk `q` of stage row `row` from row `src_row` of `src` (rows of `k`
    /// values, the stage's first value `k0`) into the stage at `stage`, or fills it with zeros
    /// when `src_row` is not below `rows`.
    ///
    /// # Safety
    /// `src` holds at least `rows * k` values and starts 16-byte aligned, `k` and `k0` are
    /// multiples of 32 with `k0 + 32 <= k`, `q < 4`, and `stage` is a stage of a 16-byte aligned
    /// shared ring holding row `row`; nothing reads that chunk before the copy is waited for and
    /// a barrier follows.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn copy_chunk(
        stage: *mut u32,
        row: usize,
        q: usize,
        src: &[Bf16],
        src_row: usize,
        rows: usize,
        k: usize,
        k0: usize,
    ) {
        let valid = src_row < rows;
        // SAFETY: a valid row's chunk is values k0 + 8 q .. + 8 of row src_row < rows: inside
        // src (rows * k <= src.len()) and 16-byte aligned (src is, k, k0 and 8 q are multiples
        // of 8 values). A row past the end copies 0 bytes from src's start, which is aligned
        // and live, and fills the 16 bytes with zeros. The destination is inside the stage
        // (chunk_word < rows of the stage x 16 words) and 16-byte aligned (the ring is, and
        // chunk_word is a multiple of 4 words); the caller orders the reads after it.
        unsafe {
            let from = if valid {
                src.as_ptr().add(src_row * k + k0 + q * 8)
            } else {
                src.as_ptr()
            };
            cp_async_cg_zfill_16(
                stage.add(chunk_word(row, q)),
                from.cast::<u8>(),
                if valid { 16 } else { 0 },
            );
        }
    }

    /// The `.shared` address lane `lane` gives `ldmatrix` for a 16-row block of a stage starting
    /// at row `row0`, step `sub` (values `16 sub ..`): row `row0 + lane % 16`, chunk
    /// `2 sub + lane / 16`. With `ldmatrix .x4` this is the `A` fragment of rows `row0 ..`
    /// (`mma_tile::load_a`'s order); on rows of `w` it is the `B` fragments of two MMA tiles:
    /// registers 0 and 2 for rows `row0 .. + 8`, 1 and 3 for `row0 + 8 ..`.
    ///
    /// # Safety
    /// `stage` points into a shared array holding rows `row0 .. row0 + 16` of the stage.
    #[inline(always)]
    unsafe fn x4_address(stage: *const u32, row0: usize, sub: usize, lane: usize) -> u32 {
        let row = row0 + lane % 16;
        // SAFETY: the caller's contract: the row is inside the shared array.
        unsafe {
            cvta_generic_to_shared_u32(stage.add(chunk_word(row, 2 * sub + lane / 16)).cast::<u8>())
        }
    }

    /// A launch's operands: `x` (`m x k`) and `w` (`n x k`).
    struct Operands<'a> {
        x: &'a [Bf16],
        w: &'a [Bf16],
        m: usize,
        n: usize,
        k: usize,
    }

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

    /// `gemm_mma_large`'s copies of tile `t` into its stage, then a commit (as
    /// [`issue_small`]). Thread `tid` copies chunks `tid + 256 c` of `A` and of `B` (128 rows x
    /// 4 chunks each, `c < 2`): rows `tid / 4 + 64 c`, chunk `tid % 4`.
    ///
    /// # Safety
    /// As [`issue_small`], for `tid < 256`, issued in the iteration of tile
    /// `t - (LARGE_STAGES - 1)`, after its barrier, which follows every read of the stage (tile
    /// `t - LARGE_STAGES`'s).
    #[inline(always)]
    unsafe fn issue_large(
        t: usize,
        tiles: usize,
        tid: usize,
        (row0, col0): (usize, usize),
        (a_ring, b_ring): (*mut u32, *mut u32),
        ops: &Operands,
    ) {
        if t < tiles {
            let stage = t % LARGE_STAGES;
            let (row, q, k0) = (tid / ROW_CHUNKS, tid % ROW_CHUNKS, t * K_TILE);
            let step = LARGE_THREADS as usize / ROW_CHUNKS;
            let a_stage = a_ring.wrapping_add(stage * LARGE_A_STAGE);
            let b_stage = b_ring.wrapping_add(stage * LARGE_B_STAGE);
            let (x, w, m, n, k) = (ops.x, ops.w, ops.m, ops.n, ops.k);
            let mut c = 0usize;
            while c < LARGE_A_COPIES {
                let r = row + c * step;
                // SAFETY: r < 128, a row of the A stage, inside the ring; x holds m * k values
                // (launch contract), 16-byte aligned with k a multiple of 32 (host checks),
                // k0 + 32 <= k.
                unsafe { copy_chunk(a_stage, r, q, x, row0 + r, m, k, k0) };
                c += 1;
            }
            let mut c = 0usize;
            while c < LARGE_B_COPIES {
                let r = row + c * step;
                // SAFETY: r < 128, a row of the B stage, inside the ring; as above for w (n * k).
                unsafe { copy_chunk(b_stage, r, q, w, col0 + r, n, k, k0) };
                c += 1;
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
            unsafe { issue_large(t, tiles, tid, (row0, col0), (a_ring, b_ring), &ops) };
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
            unsafe { issue_large(t + LARGE_STAGES - 1, tiles, tid, (row0, col0), ring, &ops) };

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
}

/// The tensor-core GEMM kernels, loaded on a device.
pub struct GemmMmaKernels {
    module: kernels::LoadedModule,
}

impl GemmMmaKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// `y = x . w^T`: `x` is `m x k`, `w` is `n x k` (one row per output), `y` is `m x n`, all
    /// row-major BF16, each output accumulated in FP32 by the tensor cores, `k` ascending, and
    /// rounded once. `m <= 16` runs `gemm_mma_small`, more rows `gemm_mma_large`; a row gets the
    /// same bits from both. Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, when `k` is zero or not a
    /// multiple of 32, `m` is above [`MAX_ROWS`], a buffer is shorter than it needs (`x`:
    /// `m * k`, `w`: `n * k`, `y`: `m * n`), `x` or `w` does not start on a 16-byte boundary
    /// (the kernels copy 16-byte chunks), or the grid does not fit 32 bits. With `m` or `n` zero
    /// there is nothing to compute and nothing is launched.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_t(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        w: &DeviceBuffer<Bf16>,
        m: usize,
        n: usize,
        k: usize,
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        let small = m <= SMALL_MAX_ROWS;
        let kernel = if small {
            "gemm_mma_small"
        } else {
            "gemm_mma_large"
        };
        let fail = |detail: String| GpuError::KernelLaunch { kernel, detail };
        let Some(blocks) = grid(m, n, k, (x.len(), w.len(), y.len())).map_err(fail)? else {
            return Ok(());
        };
        for (name, address) in [("x", x.cu_deviceptr()), ("w", w.cu_deviceptr())] {
            if misaligned(address) {
                return Err(fail(format!(
                    "{name} starts at an address that is not a multiple of {ALIGNMENT}"
                )));
            }
        }
        let (m, n, k) = (m as u64, n as u64, k as u64);
        if small {
            let config = LaunchConfig1D::new(blocks, SMALL_THREADS, 0);
            let prepared = self
                .module
                .prepare_gemm_mma_small(config)
                .map_err(|e| fail(e.to_string()))?;
            self.module
                .gemm_mma_small(stream, &prepared, x, w, m, n, k, y)
                .map_err(|e| fail(e.to_string()))
        } else {
            let config = LaunchConfig1D::new(blocks, LARGE_THREADS, LARGE_SHARED_BYTES as u32);
            let prepared = self
                .module
                .prepare_gemm_mma_large(config)
                .map_err(|e| fail(e.to_string()))?;
            self.module
                .gemm_mma_large(stream, &prepared, x, w, m, n, k, y)
                .map_err(|e| fail(e.to_string()))
        }
    }

    /// The registers, local memory and shared memory of each kernel, as [`INFO`].
    pub fn resources(&self) -> Result<Vec<(&'static str, KernelResources)>, GpuError> {
        INFO.kernels
            .iter()
            .copied()
            .map(|name| Ok((name, kernel_resources(self.module.as_cuda_module(), name)?)))
            .collect()
    }
}
