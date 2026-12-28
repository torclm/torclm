//! `gemv_tc_bf16`: the tensor-core decode kernel on BF16 weights (0.7.0 V12: BF16 projections and
//! `lm_head`), in the [order](super) every format shares. The weights are the A fragment as they
//! are stored, nothing to dequantize; the batch rows of `x` are the B fragment, read from memory,
//! exactly as `gemv_tc_nvfp4` and `gemv_tc_fp8` read them. The products, sums and their order are
//! theirs: an NVFP4 or FP8 matrix and its dequantized BF16 copy give the same bits on this route
//! (`gemv_tc_bf16_equals_nvfp4_on_dequantized`, `gemv_tc_bf16_equals_fp8_on_dequantized`).
//!
//! Per super-chunk a lane reads 64 bytes of each of its two weight rows (its 32 values), so a warp
//! reads 256 contiguous bytes of each of 16 rows. A warp loads its next two super-chunks while it
//! computes the current two, as the FP8 kernel does (256 bytes a lane in flight).

use cuda_device::vector::U32x4;
use cuda_device::wmma::mma_m16n8k16_f32_bf16;
use cuda_device::{
    DisjointSlice, SharedArray, cluster_launch, cuda_module, kernel, launch_contract,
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

/// Floats of the shared partials: a tile of 16 × 8 outputs, two tiles, for every warp.
const RED_FLOATS: usize = WARPS * 2 * TILE_ROWS * 8;

/// 16-byte words of one lane's share of a super-chunk in one weight row: 32 BF16 values.
const LANE_WORDS: usize = 4;

#[cuda_module]
mod kernels {
    use super::*;

    /// `y[r][16 b + i]` for every row `r < m` of `x` and the 16 weight rows of block `b`.
    #[allow(clippy::too_many_arguments)]
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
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

    /// Super-chunk `i`, or the last one when `i` is past it (`chunks >= 8`).
    #[inline(always)]
    fn clamp(i: usize, chunks: usize) -> usize {
        if i < chunks { i } else { chunks - 1 }
    }

    /// The weights of one super-chunk for one lane: the 32 values `32 t .. 32 t + 32` of the
    /// super-chunk in row `g` and in row `g + 8`, two to a word, the first in the low half.
    type Chunk = ([u32; 16], [u32; 16]);

    /// Loads super-chunk `i` (clamped to the last) of the lane's rows. `pa`, `pb` point at the
    /// lane's 64 bytes of super-chunk 0 of rows `g` and `g + 8`.
    #[inline(always)]
    fn load_at(pa: *const U32x4, pb: *const U32x4, i: usize, chunks: usize) -> Chunk {
        let i = clamp(i, chunks);
        let mut a = [0u32; 16];
        let mut b = [0u32; 16];
        let mut q = 0usize;
        while q < LANE_WORDS {
            crate::pdl::unroll!();
            // SAFETY: the caller passes chunks = k / 128 and i < chunks after the clamp; a
            // super-chunk is 256 bytes of a row (sixteen 16-byte words, the lane's four at 4 t ..
            // 4 t + 4 from pa), inside the row (see body).
            let (wa, wb) = unsafe {
                (
                    (*pa.add(i * 16 + q)).to_array(),
                    (*pb.add(i * 16 + q)).to_array(),
                )
            };
            let mut e = 0usize;
            while e < 4 {
                crate::pdl::unroll!();
                a[4 * q + e] = wa[e];
                b[4 * q + e] = wb[e];
                e += 1;
            }
            q += 1;
        }
        (a, b)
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

    /// One MMA step `s` of half `h`: the A fragment from words `8 h + 2 s` (values `4 s, 4 s +
    /// 1` of the half, at columns `2 t, 2 t + 1`) and `8 h + 2 s + 1` (values `4 s + 2, 4 s + 3`,
    /// at `2 t + 8, 2 t + 9`) of the lane's 32 values of rows `g` (`wa`) and `g + 8` (`wb`), the
    /// B fragment the same four values of `x`: the A fragment `gemv_tc_fp8` and `gemv_tc_nvfp4`
    /// dequantize, word for word.
    #[inline(always)]
    fn step(
        acc: [f32; 4],
        (wa, wb): (&[u32; 16], &[u32; 16]),
        (h, s): (usize, usize),
        xw: &[u32; 8],
    ) -> [f32; 4] {
        let at = 8 * h + 2 * s;
        let a = [wa[at], wb[at], wa[at + 1], wb[at + 1]];
        // SAFETY: called by the whole warp, converged (no branch above depends on the lane).
        unsafe { mma_m16n8k16_f32_bf16(acc, a, [xw[2 * s], xw[2 * s + 1]]) }
    }

    /// Adds super-chunk `i` (its weights `w`) into the tiles: two halves of four MMA steps, the
    /// second tile (batch rows 8 to 15) only when `two`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn add_chunk(
        acc: ([f32; 4], [f32; 4]),
        w: &Chunk,
        xp: *const U32x4,
        (m, k): (usize, usize),
        (g, t): (usize, usize),
        i: usize,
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
        let mut h = 0usize;
        while h < 2 {
            crate::pdl::unroll!();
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
                acc0 = step(acc0, (&w.0, &w.1), (h, s), &x0);
                if two {
                    acc1 = step(acc1, (&w.0, &w.1), (h, s), &x1);
                }
                s += 1;
            }
            h += 1;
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
        static mut PART: SharedArray<f32, 256, 16> = SharedArray::UNINIT;
        static mut RED: SharedArray<f32, RED_FLOATS, 16> = SharedArray::UNINIT;

        crate::pdl::wait();
        let tid = thread::threadIdx_x() as usize;
        let (wid, lane) = (tid / 32, warp::lane_id() as usize);
        let (g, t) = (lane / 4, lane % 4);
        let (m, n, k) = (m as usize, n as usize, k as usize);
        // The same for every thread of the grid, so the barrier below is reached by all or none.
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
        // SAFETY: the host launcher refuses a shape `accepts` does not take (n a multiple of 16,
        // k of 128 and at least 1,024), a `w` or `x` off a 16-byte boundary and a grid of another
        // shape, and launches n / 16 · splits blocks, block b on tile b / splits; so rows n0 + g
        // and n0 + g + 8 are below n, and each row of `w` (2 k bytes, a multiple of 256) starts
        // on a 16-byte boundary. Lane t's values of super-chunk i are 128 i + 32 t .. + 32 of
        // the row, inside it for i < k / 128 (launch contract: w holds n k values).
        let (pa, pb, xp) = unsafe {
            let (ra, rb) = (n0 + g, n0 + g + 8);
            (
                w.as_ptr().add(ra * k + 32 * t).cast::<U32x4>(),
                w.as_ptr().add(rb * k + 32 * t).cast::<U32x4>(),
                x.as_ptr().cast::<U32x4>(),
            )
        };
        // Warp `wid` takes super-chunks wid, wid + 8, ... (of rank `rank`'s share): two an
        // iteration, the next iteration's two loaded before the current two are added (the FP8
        // kernel's loop: the second add is conditional, which keeps the loads ahead of the MMAs
        // in the compiled code). A load past the last super-chunk reads the last one again and
        // is never added.
        let mut acc = ([0.0f32; 4], [0.0f32; 4]);
        let mut c = rank * WARPS + wid;
        let mut w0 = load_at(pa, pb, c, chunks);
        let mut w1 = load_at(pa, pb, c + stride, chunks);
        while c < chunks {
            let next = c + 2 * stride;
            let n0w = load_at(pa, pb, next, chunks);
            let n1w = load_at(pa, pb, next + stride, chunks);
            acc = add_chunk(acc, &w0, xp, (m, k), (g, t), c, two, plant);
            if c + stride < chunks {
                acc = add_chunk(acc, &w1, xp, (m, k), (g, t), c + stride, two, plant);
            }
            w0 = n0w;
            w1 = n1w;
            c = next;
        }
        let (acc0, acc1) = acc;
        crate::pdl::trigger(crate::pdl::TRIGGER_GEMV);

        // red[w][tile][row 16][column 8]. The accumulator layout of m16n8: d0, d1 are row g,
        // columns 2 t and 2 t + 1; d2, d3 the same columns of row g + 8.
        let red = core::ptr::addr_of_mut!(RED) as *mut f32;
        let tile = TILE_ROWS * 8;
        // SAFETY: wid < 8, so every index is below 8 · 2 · 128 = RED_FLOATS; each thread writes
        // its own eight entries, and the barrier below orders them before the reads.
        unsafe {
            let b0 = wid * 2 * tile;
            let b1 = b0 + tile;
            *red.add(b0 + g * 8 + 2 * t) = acc0[0];
            *red.add(b0 + g * 8 + 2 * t + 1) = acc0[1];
            *red.add(b0 + (g + 8) * 8 + 2 * t) = acc0[2];
            *red.add(b0 + (g + 8) * 8 + 2 * t + 1) = acc0[3];
            *red.add(b1 + g * 8 + 2 * t) = acc1[0];
            *red.add(b1 + g * 8 + 2 * t + 1) = acc1[1];
            *red.add(b1 + (g + 8) * 8 + 2 * t) = acc1[2];
            *red.add(b1 + (g + 8) * 8 + 2 * t + 1) = acc1[3];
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
            sum += unsafe { *red.add(from * 2 * tile + at) };
            v += 1;
        }
        if splits == 1 {
            if j < m {
                // SAFETY: j < m and n0 + i < n, so j n + n0 + i < m n <= y.len() (launch
                // contract); one thread writes each output.
                unsafe { *y.get_unchecked_mut(j * n + n0 + i) = Bf16::from_f32(sum) };
            }
        } else {
            let part = core::ptr::addr_of_mut!(PART) as *mut f32;
            // SAFETY: tid < 256 entries.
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
