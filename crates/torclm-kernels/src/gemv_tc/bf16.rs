//! `gemv_tc_bf16`: the tensor-core decode kernel on BF16 weights (0.8.0 W7: BF16 projections and
//! `lm_head`), in the [order](super) every format shares. The weights are the A fragment as they
//! are stored, nothing to dequantize; the batch rows of `x` are the B fragment, read from memory,
//! exactly as `gemv_tc_nvfp4` and `gemv_tc_fp8` read them. The products, sums and their order are
//! theirs: an NVFP4 or FP8 matrix and its dequantized BF16 copy give the same bits on this route
//! (`gemv_tc_bf16_equals_nvfp4_on_dequantized`, `gemv_tc_bf16_equals_fp8_on_dequantized`).
//!
//! **Staging.** 0.7.0 V12 held the weights in registers (a lane's 64 bytes of two rows a
//! super-chunk) and read at 50-63 % of the ceiling: the compiler either sank the next loads to the
//! loop's end or, keeping them ahead, needed 124 registers. Here each warp stages its weights
//! through its own ring of [`STAGES`] half super-chunks in dynamic shared memory with `cp.async`
//! (16 bytes a copy, L2 only): a half is the 128 bytes of each of 16 rows that a warp's four MMA
//! steps of one half take (four 32-byte pieces a row, one a lane `t`). Eight lanes copy one row's
//! half, two to a 32-byte sector, and the copies land so that each lane reads its fragment words
//! back with four conflict-free 16-byte shared loads. Only the warp's own lanes touch its ring, so a
//! warp barrier (`bar.warp.sync`) orders copies and reads; the block meets once, for the
//! warps' partials, as before. A warp has one to six halves (k / (128 · 8 · S) super-chunks),
//! so the overlap comes mostly from the blocks resident on a multiprocessor (32 KiB each).

use cuda_device::async_copy::{cp_async_cg_16, cp_async_commit_group, cp_async_wait_group};
use cuda_device::vector::U32x4;
use cuda_device::wmma::mma_m16n8k16_f32_bf16;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, cluster_launch, cuda_module, kernel, launch_contract,
    programmatic_dependent_launch, thread, warp,
};

use super::{
    PLANT_NEIGHBOUR_B, PLANT_NONE, PLANT_RANK_ORDER, PLANT_WARP_ORDER, SUPER_VALUES, TILE_ROWS,
    WARPS,
};
use crate::Bf16;
use crate::gemv::MAX_ROWS;

mod launch;

pub(super) use launch::Bf16Tc;

/// Half super-chunks in a warp's ring: one read while the next is copied.
pub(crate) const STAGES: usize = 2;
// The wait below is a literal: `cp.async.wait_group` takes an immediate.
const _: () = assert!(STAGES == 2);

/// 32-bit words of one half super-chunk of a warp: 16 rows of 64 BF16 values (2,048 bytes).
const HALF_WORDS: usize = TILE_ROWS * (SUPER_VALUES / 2) / 2;
const _: () = assert!(HALF_WORDS == 512);

/// 32-bit words of one warp's ring, then of the block's dynamic shared memory.
const RING_WORDS: usize = STAGES * HALF_WORDS;
/// Bytes of dynamic shared memory a launch takes (the `dynamic_shared` of the entries).
pub(crate) const SHARED_BYTES: usize = 4 * WARPS * RING_WORDS;
const _: () = assert!(SHARED_BYTES == 32_768);

/// Floats of one warp's partials (two tiles of 16 × 8), written over its ring after its loop.
const RED_WORDS: usize = 2 * TILE_ROWS * 8;
// The partials and the ranks' sums (256 floats, after warp 0's partials) fit in a ring.
const _: () = assert!(2 * RED_WORDS <= RING_WORDS);

#[cuda_module]
mod kernels {
    use super::*;

    /// `y[r][16 b + i]` for every row `r < m` of `x` and the 16 weight rows of block `b`.
    #[allow(clippy::too_many_arguments)]
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        dynamic_shared = 32768,
        requires = (
            m <= 16,
            x.len() >= m * k,
            w.len() >= n * k,
            y.len() >= m * n
        )
    )]
    pub fn gemv_tc_bf16(
        x: &[Bf16],
        w: &[Bf16],
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        body(x, w, (m, n, k), &mut y, PLANT_NONE, 1);
    }

    /// `gemv_tc_bf16` launched with programmatic dependent launch: the same body.
    #[allow(clippy::too_many_arguments)]
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        dynamic_shared = 32768,
        requires = (
            m <= 16,
            x.len() >= m * k,
            w.len() >= n * k,
            y.len() >= m * n
        )
    )]
    #[programmatic_dependent_launch]
    pub fn gemv_tc_bf16_pdl(
        x: &[Bf16],
        w: &[Bf16],
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        body(x, w, (m, n, k), &mut y, PLANT_NONE, 1);
    }

    /// `gemv_tc_bf16` with a planted fault (`gemv_tc::Plant`), for the checks only.
    #[allow(clippy::too_many_arguments)]
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        dynamic_shared = 32768,
        requires = (
            m <= 16,
            x.len() >= m * k,
            w.len() >= n * k,
            y.len() >= m * n
        )
    )]
    pub fn gemv_tc_bf16_planted(
        x: &[Bf16],
        w: &[Bf16],
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
        plant: u32,
    ) {
        body(x, w, (m, n, k), &mut y, plant, 1);
    }

    /// `gemv_tc_bf16` with `k` split over a cluster of 2 blocks ([`splits`](super::splits)):
    /// block rank `r` takes the warps `8 r .. 8 r + 8` of the order, its partial sum goes through
    /// distributed shared memory to rank 0, which adds the ranks' sums in rank order.
    #[allow(clippy::too_many_arguments)]
    #[kernel]
    #[cluster_launch(2, 1, 1)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        dynamic_shared = 32768,
        requires = (
            m <= 16,
            x.len() >= m * k,
            w.len() >= n * k,
            y.len() >= m * n
        )
    )]
    pub fn gemv_tc_bf16_split2(
        x: &[Bf16],
        w: &[Bf16],
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        body(x, w, (m, n, k), &mut y, PLANT_NONE, 2);
    }

    /// `gemv_tc_bf16_split2` launched with programmatic dependent launch: the same body.
    #[allow(clippy::too_many_arguments)]
    #[kernel]
    #[cluster_launch(2, 1, 1)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        dynamic_shared = 32768,
        requires = (
            m <= 16,
            x.len() >= m * k,
            w.len() >= n * k,
            y.len() >= m * n
        )
    )]
    #[programmatic_dependent_launch]
    pub fn gemv_tc_bf16_split2_pdl(
        x: &[Bf16],
        w: &[Bf16],
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        body(x, w, (m, n, k), &mut y, PLANT_NONE, 2);
    }

    /// `gemv_tc_bf16` with `k` split over a cluster of 4 blocks, as `gemv_tc_bf16_split2`.
    #[allow(clippy::too_many_arguments)]
    #[kernel]
    #[cluster_launch(4, 1, 1)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        dynamic_shared = 32768,
        requires = (
            m <= 16,
            x.len() >= m * k,
            w.len() >= n * k,
            y.len() >= m * n
        )
    )]
    pub fn gemv_tc_bf16_split4(
        x: &[Bf16],
        w: &[Bf16],
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        body(x, w, (m, n, k), &mut y, PLANT_NONE, 4);
    }

    /// `gemv_tc_bf16_split4` launched with programmatic dependent launch: the same body.
    #[allow(clippy::too_many_arguments)]
    #[kernel]
    #[cluster_launch(4, 1, 1)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        dynamic_shared = 32768,
        requires = (
            m <= 16,
            x.len() >= m * k,
            w.len() >= n * k,
            y.len() >= m * n
        )
    )]
    #[programmatic_dependent_launch]
    pub fn gemv_tc_bf16_split4_pdl(
        x: &[Bf16],
        w: &[Bf16],
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        body(x, w, (m, n, k), &mut y, PLANT_NONE, 4);
    }

    /// `gemv_tc_bf16_split4` with a planted fault, for the checks only (the rank-order fault is
    /// seen only with more than two ranks).
    #[allow(clippy::too_many_arguments)]
    #[kernel]
    #[cluster_launch(4, 1, 1)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        dynamic_shared = 32768,
        requires = (
            m <= 16,
            x.len() >= m * k,
            w.len() >= n * k,
            y.len() >= m * n
        )
    )]
    pub fn gemv_tc_bf16_planted_split4(
        x: &[Bf16],
        w: &[Bf16],
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
        plant: u32,
    ) {
        body(x, w, (m, n, k), &mut y, plant, 4);
    }

    /// The word of a warp's ring stage where piece `c` of reading lane `l` starts: piece 0 and 1
    /// are values `0 .. 8` and `8 .. 16` of the lane's half in row `g`, pieces 2 and 3 the same
    /// of row `g + 8`. Piece `c` of the 32 lanes is 512 contiguous bytes (a lane's read hits
    /// every bank once a quarter warp); odd pieces turn by four lanes so that the two 16-byte
    /// copies of one 32-byte sector land in different banks.
    #[inline(always)]
    fn slot(c: usize, l: usize) -> usize {
        c * 128 + ((l + 4 * (c & 1)) % 32) * 4
    }

    /// Starts the copies of half `j` of the warp's halves (super-chunk `c0 + (j / 2) stride`,
    /// half `j % 2`) into stage `j % STAGES` of `ring`, when `j < halves`; then commits a group
    /// (empty past the last half, so every step waits for the same count). Copy `q` of lane
    /// `lane` is piece `p = 32 q + lane` of the half: row `p / 8`, lane `t = (p % 8) / 2`'s
    /// 32 bytes, 16-byte part `p % 2`.
    ///
    /// # Safety
    /// `w` points at value 0 of the block's row `n0` of a weight of `k` values a row with
    /// `n0 + 16` rows at least, 16-byte aligned (the host checks); `c0 + (j / 2) stride` is
    /// below `k / 128` when `j < halves`; `ring` is the warp's ring in dynamic shared memory, and
    /// no lane reads stage `j % STAGES` until the group is waited for and the warp meets.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn issue(
        ring: *mut u32,
        w: *const Bf16,
        k: usize,
        (c0, stride): (usize, usize),
        j: usize,
        halves: usize,
        lane: usize,
    ) {
        if j < halves {
            let (c, h) = (c0 + (j / 2) * stride, j % 2);
            let stage = ring.wrapping_add((j % STAGES) * HALF_WORDS);
            let mut q = 0usize;
            while q < 4 {
                crate::pdl::unroll!();
                let p = 32 * q + lane;
                let (r, t, part) = (p / 8, (p % 8) / 2, p % 2);
                let piece = (r / 8) * 2 + part;
                let reader = (r % 8) * 4 + t;
                // SAFETY: the caller's contract: row r < 16 of the block, values c · 128 + 32 t
                // + 16 h + 8 part .. + 8 of it are inside the row and 16-byte aligned (k is a
                // multiple of 128); the slot is inside the stage, 16-byte aligned.
                unsafe {
                    cp_async_cg_16(
                        stage.add(slot(piece, reader)),
                        w.add(r * k + c * SUPER_VALUES + 32 * t + 16 * h + 8 * part)
                            .cast::<u32>(),
                    );
                }
                q += 1;
            }
        }
        // SAFETY: commits this thread's copies above (or none).
        unsafe { cp_async_commit_group() };
    }

    /// The lane's weights of one half, as `(row g, row g + 8)`: 16 values each, two to a word,
    /// the first in the low half (word `e` holds values `2 e`, `2 e + 1` of the half).
    ///
    /// # Safety
    /// `stage` is a stage of the warp's ring whose copies were waited for, and the warp met
    /// since.
    #[inline(always)]
    unsafe fn read_half(stage: *const u32, lane: usize) -> ([u32; 8], [u32; 8]) {
        // SAFETY: the caller's contract; every slot is inside the stage, 16-byte aligned.
        let w = |c: usize| unsafe { (*stage.add(slot(c, lane)).cast::<U32x4>()).to_array() };
        let (a0, a1, b0, b1) = (w(0), w(1), w(2), w(3));
        (
            [a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]],
            [b0[0], b0[1], b0[2], b0[3], b1[0], b1[1], b1[2], b1[3]],
        )
    }

    /// The 16 values of half `h` of super-chunk `i` of batch row `r` (values `128 i + 32 t +
    /// 16 h ..` of the row), as 8 words of two BF16 values; zero for a row past `m`. `xp` is
    /// `x` as 16-byte words.
    #[inline(always)]
    fn load_x(xp: *const U32x4, (m, k): (usize, usize), r: usize, word: usize) -> [u32; 8] {
        if r < m {
            // SAFETY: r < m and word + 1 < k / 8 (body), so both 16-byte words are in row r of
            // `x`, which holds m · k values (launch contract).
            let (lo, hi) = unsafe {
                let base = r * (k / 8) + word;
                ((*xp.add(base)).to_array(), (*xp.add(base + 1)).to_array())
            };
            [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
        } else {
            [0u32; 8]
        }
    }

    /// One MMA step `s` of a half: the A fragment from words `2 s` (values `4 s, 4 s + 1` of the
    /// half, at columns `2 t, 2 t + 1`) and `2 s + 1` (values `4 s + 2, 4 s + 3`, at `2 t + 8,
    /// 2 t + 9`) of the lane's 16 values of rows `g` (`wa`) and `g + 8` (`wb`), the B fragment
    /// the same four values of `x`: the A fragment `gemv_tc_fp8` and `gemv_tc_nvfp4` dequantize,
    /// word for word.
    #[inline(always)]
    fn step(acc: [f32; 4], (wa, wb): (&[u32; 8], &[u32; 8]), s: usize, xw: &[u32; 8]) -> [f32; 4] {
        let a = [wa[2 * s], wb[2 * s], wa[2 * s + 1], wb[2 * s + 1]];
        // SAFETY: called by the whole warp, converged (no branch above depends on the lane).
        unsafe { mma_m16n8k16_f32_bf16(acc, a, [xw[2 * s], xw[2 * s + 1]]) }
    }

    /// Adds half `h` of super-chunk `i` (the lane's weights `w`) into the tiles: four MMA steps,
    /// the second tile (batch rows 8 to 15) only when `two`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn add_half(
        acc: ([f32; 4], [f32; 4]),
        w: &([u32; 8], [u32; 8]),
        xp: *const U32x4,
        (m, k): (usize, usize),
        (g, t): (usize, usize),
        (i, h): (usize, usize),
        two: bool,
        plant: u32,
    ) -> ([f32; 4], [f32; 4]) {
        let (mut acc0, mut acc1) = acc;
        // The B fragment's column: batch row g, or (planted) its neighbour.
        let (r0, r1) = if plant == PLANT_NEIGHBOUR_B && (g ^ 1) < m {
            (g ^ 1, (g + 8) ^ 1)
        } else {
            (g, g + 8)
        };
        let word = i * (SUPER_VALUES / 8) + 4 * t + 2 * h;
        let x0 = load_x(xp, (m, k), r0, word);
        let x1 = if two {
            load_x(xp, (m, k), r1, word)
        } else {
            [0u32; 8]
        };
        let mut s = 0usize;
        while s < 4 {
            crate::pdl::unroll!();
            acc0 = step(acc0, (&w.0, &w.1), s, &x0);
            if two {
                acc1 = step(acc1, (&w.0, &w.1), s, &x1);
            }
            s += 1;
        }
        (acc0, acc1)
    }

    /// The body of the eight entries: waits first ([PDL contract](crate::pdl)), lets the kernel
    /// after it start once its warps' MMAs are done, before the reduction and the stores.
    #[inline(always)]
    fn body(
        x: &[Bf16],
        w: &[Bf16],
        (m, n, k): (u64, u64, u64),
        y: &mut DisjointSlice<Bf16>,
        plant: u32,
        splits: usize,
    ) {
        crate::pdl::wait();
        let tid = thread::threadIdx_x() as usize;
        let (wid, lane) = (tid / 32, warp::lane_id() as usize);
        let (g, t) = (lane / 4, lane % 4);
        let (m, n, k) = (m as usize, n as usize, k as usize);
        // The same for every thread of the grid, so the barriers below are reached by all or
        // none.
        if m == 0 || m > MAX_ROWS {
            return;
        }
        let (n0, rank) = (
            thread::blockIdx_x() as usize / splits * TILE_ROWS,
            thread::blockIdx_x() as usize % splits,
        );
        let stride = WARPS * splits;
        let chunks = k / SUPER_VALUES;
        let two = m > 8;
        // The dynamic shared memory of the launch (SHARED_BYTES, 16-byte aligned): one ring a
        // warp.
        let shared = DynamicSharedArray::<u32, 16>::get();
        let ring = shared.wrapping_add(wid * RING_WORDS);
        // SAFETY: the host launcher refuses a shape `accepts` does not take (n a multiple of 16,
        // k of 128 and at least 1,024), a `w` or `x` off a 16-byte boundary and a grid of another
        // shape, and launches n / 16 · splits blocks, block b on tile b / splits; so rows n0 to
        // n0 + 15 are below n (launch contract: w holds n k values).
        let (wb, xp) = unsafe { (w.as_ptr().add(n0 * k), x.as_ptr().cast::<U32x4>()) };
        // Warp `wid` takes super-chunks c0, c0 + stride, ... below `chunks`, c0 = rank · 8 + wid
        // < chunks (`splits` gives every warp one at least): two halves each, in order.
        let c0 = rank * WARPS + wid;
        let halves = 2 * (chunks - c0).div_ceil(stride);
        let mut acc = ([0.0f32; 4], [0.0f32; 4]);
        // SAFETY: as above; the stage of half 0 is unread.
        unsafe { issue(ring, wb, k, (c0, stride), 0, halves, lane) };
        let mut j = 0usize;
        while j < halves {
            // SAFETY: half j's group is the oldest but one at most (STAGES == 2: none other
            // pending once it is done).
            unsafe { cp_async_wait_group(0) };
            // Every lane's copies of half j land before any lane reads them, and every lane's
            // reads of half j - 1 end before its stage is copied over below.
            warp::sync_mask(u32::MAX);
            // SAFETY: half j + 1 goes to stage (j + 1) % 2, half j - 1's, read before the
            // warp met above.
            unsafe { issue(ring, wb, k, (c0, stride), j + 1, halves, lane) };
            // SAFETY: stage j % 2 holds half j, waited for, the warp met since.
            let half = unsafe { read_half(ring.wrapping_add((j % STAGES) * HALF_WORDS), lane) };
            let c = c0 + (j / 2) * stride;
            acc = add_half(acc, &half, xp, (m, k), (g, t), (c, j % 2), two, plant);
            j += 1;
        }
        let (acc0, acc1) = acc;
        crate::pdl::trigger(crate::pdl::TRIGGER_GEMV);
        // SAFETY: the last group is empty; waits for nothing but keeps the count honest.
        unsafe { cp_async_wait_group(0) };
        // Every lane's reads of the ring end before its partials overwrite it.
        warp::sync_mask(u32::MAX);

        // red[w][tile][row 16][column 8], warp w's over the start of its ring. The accumulator
        // layout of m16n8: d0, d1 are row g, columns 2 t and 2 t + 1; d2, d3 the same columns
        // of row g + 8.
        let red = |v: usize| shared.wrapping_add(v * RING_WORDS) as *mut f32;
        let tile = TILE_ROWS * 8;
        // SAFETY: every index is below RED_WORDS inside warp wid's ring; each thread writes its
        // own eight entries, and the barrier below orders them before the reads.
        unsafe {
            let (b0, b1) = (red(wid), red(wid).add(tile));
            *b0.add(g * 8 + 2 * t) = acc0[0];
            *b0.add(g * 8 + 2 * t + 1) = acc0[1];
            *b0.add((g + 8) * 8 + 2 * t) = acc0[2];
            *b0.add((g + 8) * 8 + 2 * t + 1) = acc0[3];
            *b1.add(g * 8 + 2 * t) = acc1[0];
            *b1.add(g * 8 + 2 * t + 1) = acc1[1];
            *b1.add((g + 8) * 8 + 2 * t) = acc1[2];
            *b1.add((g + 8) * 8 + 2 * t + 1) = acc1[3];
        }
        thread::sync_threads();
        // Thread (i, j) sums output row i of the block for batch row j, warps in order 0 to 7.
        let (i, j) = (tid % TILE_ROWS, tid / TILE_ROWS);
        let at = (j / 8) * tile + i * 8 + j % 8;
        let mut sum = 0.0f32;
        let mut v = 0usize;
        while v < WARPS {
            crate::pdl::unroll!();
            let from = if plant == PLANT_WARP_ORDER {
                WARPS - 1 - v
            } else {
                v
            };
            // SAFETY: as above; read after the barrier.
            sum += unsafe { *red(from).add(at) };
            v += 1;
        }
        if splits == 1 {
            if j < m {
                // SAFETY: j < m and n0 + i < n, so j n + n0 + i < m n <= y.len() (launch
                // contract); one thread writes each output.
                unsafe { *y.get_unchecked_mut(j * n + n0 + i) = Bf16::from_f32(sum) };
            }
        } else {
            // The ranks' sums, after warp 0's partials in its ring (no thread reads there).
            let part = red(0).wrapping_add(RED_WORDS);
            // SAFETY: tid < 256 = RED_WORDS entries, inside warp 0's ring.
            unsafe { *part.add(tid) = sum };
            cuda_device::cluster::cluster_sync();
            if rank == 0 && j < m {
                let mut total = 0.0f32;
                let mut r = 0usize;
                while r < splits {
                    let from = if plant == PLANT_RANK_ORDER {
                        splits - 1 - r
                    } else {
                        r
                    };
                    // SAFETY: rank `from` of this live cluster wrote entry tid before the
                    // cluster barrier; it waits at the second barrier until this read is done.
                    total += unsafe {
                        *cuda_device::cluster::map_shared_rank(
                            part.add(tid) as *const f32,
                            from as u32,
                        )
                    };
                    r += 1;
                }
                // SAFETY: as in the unsplit case.
                unsafe { *y.get_unchecked_mut(j * n + n0 + i) = Bf16::from_f32(total) };
            }
            cuda_device::cluster::cluster_sync();
        }
    }
}
