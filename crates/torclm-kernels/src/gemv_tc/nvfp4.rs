//! `gemv_tc_nvfp4`: the tensor-core decode kernel on NVFP4 weights (W4A16), in the
//! [order](super) every format shares. Each weight is dequantized by ModelOpt's rule (the
//! `gemv_nvfp4` helpers: `bf16(e2m1 × fp32(fp32(scale) × global))`) straight into the A
//! fragment; the batch rows of `x` are the B fragment, read from memory (they are small and stay
//! in the caches).
//!
//! Per super-chunk of 128 values a lane reads 16 bytes of each of its two weight rows (32 values,
//! two block scales read as one `u16`), so a warp reads 512 contiguous bytes of each of 16 rows.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::vector::U32x4;
use cuda_device::wmma::mma_m16n8k16_f32_bf16;
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_contract,
    programmatic_dependent_launch, thread, warp,
};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use super::{
    INFO, PLANT_NEIGHBOUR_B, PLANT_NEXT_SCALE, PLANT_NONE, PLANT_WARP_ORDER, SUPER_VALUES,
    TILE_ROWS, WARPS, accepts,
};
use crate::Bf16;
use crate::gemv::{BLOCK_THREADS, MAX_ROWS, misaligned};
use crate::gemv_nvfp4::{
    BLOCK_VALUES, Nvfp4Weight, block_scale, check_matrix, dequant_byte_bf16x2,
};

/// Floats of the shared partials: a tile of 16 × 8 outputs, two tiles, for every warp.
const RED_FLOATS: usize = WARPS * 2 * TILE_ROWS * 8;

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
            packed.len() * 2 >= n * k,
            scales.len() * 16 >= n * k,
            y.len() >= m * n
        )
    )]
    pub fn gemv_tc_nvfp4(
        x: &[Bf16],
        packed: &[u8],
        scales: &[u8],
        global: f32,
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        body(x, packed, scales, global, (m, n, k), &mut y, PLANT_NONE);
    }

    /// `gemv_tc_nvfp4` launched with programmatic dependent launch: the same body.
    #[allow(clippy::too_many_arguments)]
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            m <= 16,
            x.len() >= m * k,
            packed.len() * 2 >= n * k,
            scales.len() * 16 >= n * k,
            y.len() >= m * n
        )
    )]
    #[programmatic_dependent_launch]
    pub fn gemv_tc_nvfp4_pdl(
        x: &[Bf16],
        packed: &[u8],
        scales: &[u8],
        global: f32,
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        body(x, packed, scales, global, (m, n, k), &mut y, PLANT_NONE);
    }

    /// `gemv_tc_nvfp4` with a planted fault (`gemv_tc::Plant`), for the checks only.
    #[allow(clippy::too_many_arguments)]
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            m <= 16,
            x.len() >= m * k,
            packed.len() * 2 >= n * k,
            scales.len() * 16 >= n * k,
            y.len() >= m * n
        )
    )]
    pub fn gemv_tc_nvfp4_planted(
        x: &[Bf16],
        packed: &[u8],
        scales: &[u8],
        global: f32,
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
        plant: u32,
    ) {
        body(x, packed, scales, global, (m, n, k), &mut y, plant);
    }

    /// Super-chunk `i`, or the last one when `i` is past it (`chunks >= 8`).
    #[inline(always)]
    fn clamp(i: usize, chunks: usize) -> usize {
        if i < chunks { i } else { chunks - 1 }
    }

    /// The weights of one super-chunk for one lane: 16 bytes of row `g` and of row `g + 8`, and
    /// their two block scales each (blocks `2 t` and `2 t + 1` of the super-chunk, low byte
    /// first).
    type Chunk = ([u32; 4], [u32; 4], u32, u32);

    /// Loads super-chunk `i` of the lane's rows. `pa`, `pb` point at the lane's 16 bytes of
    /// super-chunk 0 of rows `g` and `g + 8`, `sa`, `sb` at its two scales.
    #[inline(always)]
    fn load_chunk(
        pa: *const U32x4,
        pb: *const U32x4,
        sa: *const u16,
        sb: *const u16,
        i: usize,
    ) -> Chunk {
        // SAFETY: the caller passes i < k / 128 (body); a super-chunk is 64 bytes and 8 scales
        // of a row, so the reads stay in the lane's rows (see body).
        unsafe {
            (
                (*pa.add(i * 4)).to_array(),
                (*pb.add(i * 4)).to_array(),
                u32::from(*sa.add(i * 4)),
                u32::from(*sb.add(i * 4)),
            )
        }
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

    /// One MMA step `s` of a half: the A fragment from bytes `2 s` and `2 s + 1` of the half's 8
    /// bytes of rows `g` (`wa`) and `g + 8` (`wb`), dequantized with their block's scale (values
    /// `4 s, 4 s + 1` at columns `2 t, 2 t + 1`, values `4 s + 2, 4 s + 3` at `2 t + 8, 2 t + 9`),
    /// the B fragment the same four values of `x`.
    #[inline(always)]
    fn step(
        acc: [f32; 4],
        (wa, wb): (u64, u64),
        (fa, fb): (f32, f32),
        xw: &[u32; 8],
        s: usize,
    ) -> [f32; 4] {
        let (lo, hi) = (16 * s as u32, 16 * s as u32 + 8);
        let a = [
            dequant_byte_bf16x2(((wa >> lo) & 0xff) as u32, fa),
            dequant_byte_bf16x2(((wb >> lo) & 0xff) as u32, fb),
            dequant_byte_bf16x2(((wa >> hi) & 0xff) as u32, fa),
            dequant_byte_bf16x2(((wb >> hi) & 0xff) as u32, fb),
        ];
        // SAFETY: called by the whole warp, converged (no branch above depends on the lane).
        unsafe { mma_m16n8k16_f32_bf16(acc, a, [xw[2 * s], xw[2 * s + 1]]) }
    }

    /// Adds super-chunk `i` (its weights `w`) into the tiles: two halves of four MMA steps, the
    /// second tile (batch rows 8 to 15) only when `two`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn add_chunk(
        acc: ([f32; 4], [f32; 4]),
        w: Chunk,
        xp: *const U32x4,
        (m, k): (usize, usize),
        (g, t): (usize, usize),
        i: usize,
        two: bool,
        global: f32,
        plant: u32,
    ) -> ([f32; 4], [f32; 4]) {
        let (mut acc0, mut acc1) = acc;
        let (wa, wb, sa, sb) = w;
        // The B fragment's column: batch row g, or (planted) its neighbour.
        let (r0, r1) = if plant == PLANT_NEIGHBOUR_B && (g ^ 1) < m {
            (g ^ 1, (g + 8) ^ 1)
        } else {
            (g, g + 8)
        };
        let mut h = 0usize;
        while h < 2 {
            crate::pdl::unroll!();
            let half = (
                u64::from(wa[2 * h]) | (u64::from(wa[2 * h + 1]) << 32),
                u64::from(wb[2 * h]) | (u64::from(wb[2 * h + 1]) << 32),
            );
            let sh = if plant == PLANT_NEXT_SCALE {
                8
            } else {
                8 * h as u32
            };
            let scale = (
                block_scale(((sa >> sh) & 0xff) as u8, global),
                block_scale(((sb >> sh) & 0xff) as u8, global),
            );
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
                acc0 = step(acc0, half, scale, &x0, s);
                if two {
                    acc1 = step(acc1, half, scale, &x1, s);
                }
                s += 1;
            }
            h += 1;
        }
        (acc0, acc1)
    }

    /// The body of the three entries: waits first ([PDL contract](crate::pdl)), lets the kernel
    /// after it start once its warps' MMAs are done, before the reduction and the stores.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn body(
        x: &[Bf16],
        packed: &[u8],
        scales: &[u8],
        global: f32,
        (m, n, k): (u64, u64, u64),
        y: &mut DisjointSlice<Bf16>,
        plant: u32,
    ) {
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
        let n0 = thread::blockIdx_x() as usize * TILE_ROWS;
        let chunks = k / SUPER_VALUES;
        let two = m > 8;
        // SAFETY: the host launcher refuses a shape `accepts` does not take (n a multiple of 16,
        // k of 128 and at least 1,024), a `packed` or `x` off a 16-byte boundary and `scales`
        // off a 2-byte one, and launches n / 16 blocks; so rows n0 + g and n0 + g + 8 are below
        // n, each row of `packed` (k / 2 bytes, a multiple of 64) starts on a 16-byte boundary
        // and each row of `scales` (k / 16 bytes, a multiple of 8) on a 2-byte one. Lane t's
        // bytes of super-chunk i are 64 i + 16 t .. + 16 of the row, its scales 8 i + 2 t .. + 2,
        // inside the row for i < k / 128 (launch contract: packed holds n k / 2 bytes, scales
        // n k / 16).
        let (pa, pb, sa, sb, xp) = unsafe {
            let (ra, rb) = (n0 + g, n0 + g + 8);
            (
                packed.as_ptr().add(ra * (k / 2) + 16 * t).cast::<U32x4>(),
                packed.as_ptr().add(rb * (k / 2) + 16 * t).cast::<U32x4>(),
                scales
                    .as_ptr()
                    .add(ra * (k / BLOCK_VALUES) + 2 * t)
                    .cast::<u16>(),
                scales
                    .as_ptr()
                    .add(rb * (k / BLOCK_VALUES) + 2 * t)
                    .cast::<u16>(),
                x.as_ptr().cast::<U32x4>(),
            )
        };
        // Warp `wid` takes super-chunks wid, wid + 8, ...: two an iteration, the next
        // iteration's two loaded before the current two are added. A load past the last
        // super-chunk reads the last one again (k >= 1,024 gives every warp at least one) and
        // is never added: a load on every path keeps the buffer in registers.
        let mut acc = ([0.0f32; 4], [0.0f32; 4]);
        let mut c = wid;
        let mut w0 = load_chunk(pa, pb, sa, sb, clamp(c, chunks));
        let mut w1 = load_chunk(pa, pb, sa, sb, clamp(c + WARPS, chunks));
        while c < chunks {
            let next = c + 2 * WARPS;
            let n0w = load_chunk(pa, pb, sa, sb, clamp(next, chunks));
            let n1w = load_chunk(pa, pb, sa, sb, clamp(next + WARPS, chunks));
            acc = add_chunk(acc, w0, xp, (m, k), (g, t), c, two, global, plant);
            if c + WARPS < chunks {
                acc = add_chunk(acc, w1, xp, (m, k), (g, t), c + WARPS, two, global, plant);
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
        if j < m {
            let at = (j / 8) * tile + i * 8 + j % 8;
            let mut sum = 0.0f32;
            let mut w = 0usize;
            while w < WARPS {
                crate::pdl::unroll!();
                let from = if plant == PLANT_WARP_ORDER {
                    WARPS - 1 - w
                } else {
                    w
                };
                // SAFETY: as above; read after the barrier.
                sum += unsafe { *red.add(from * 2 * tile + at) };
                w += 1;
            }
            // SAFETY: j < m and n0 + i < n, so j n + n0 + i < m n <= y.len() (launch contract);
            // one thread writes each output.
            unsafe { *y.get_unchecked_mut(j * n + n0 + i) = Bf16::from_f32(sum) };
        }
    }
}

/// The NVFP4 tensor-core kernels, loaded.
pub(super) struct Nvfp4Tc {
    module: kernels::LoadedModule,
}

impl Nvfp4Tc {
    /// Loads the kernels compiled into this program.
    pub(super) fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// Checks and launches: the plain or PDL entry when `plant` is [`PLANT_NONE`], else the
    /// planted entry (plain).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch(
        &self,
        stream: &CudaStream,
        pdl: bool,
        x: &DeviceBuffer<Bf16>,
        w: Nvfp4Weight<'_>,
        (m, n, k): (usize, usize, usize),
        y: &mut DeviceBuffer<Bf16>,
        plant: u32,
    ) -> Result<(), GpuError> {
        const KERNEL: &str = "gemv_tc_nvfp4";
        let config = launch_config(KERNEL, (x, m), w, (n, k), y)?;
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: KERNEL,
            detail,
        };
        let args = (m as u64, n as u64, k as u64);
        if plant != PLANT_NONE {
            let prepared = self
                .module
                .prepare_gemv_tc_nvfp4_planted(config)
                .map_err(|e| launch_error(e.to_string()))?;
            crate::launches::record();
            return self
                .module
                .gemv_tc_nvfp4_planted(
                    stream, &prepared, x, w.packed, w.scales, w.global, args.0, args.1, args.2, y,
                    plant,
                )
                .map_err(|e| launch_error(e.to_string()));
        }
        crate::pdl::launch_entry!(
            self.module,
            pdl,
            config,
            launch_error,
            [prepare_gemv_tc_nvfp4, gemv_tc_nvfp4],
            [prepare_gemv_tc_nvfp4_pdl, gemv_tc_nvfp4_pdl],
            stream,
            (x, w.packed, w.scales, w.global, args.0, args.1, args.2, y,)
        )
    }

    /// The registers, local memory and shared memory of each kernel, as [`INFO`].
    pub(super) fn resources(&self) -> Result<Vec<(&'static str, KernelResources)>, GpuError> {
        INFO.kernels
            .iter()
            .copied()
            .map(|name| Ok((name, kernel_resources(self.module.as_cuda_module(), name)?)))
            .collect()
    }
}

/// The host checks of a launch, in order: `m`, the shape ([`accepts`]), the matrix
/// (`check_matrix`), the alignments of `packed`, `scales` and `x`, then the lengths of `x` and
/// `y`. Returns `n / 16` blocks of 256 threads.
fn launch_config(
    kernel: &'static str,
    (x, m): (&DeviceBuffer<Bf16>, usize),
    w: Nvfp4Weight<'_>,
    (n, k): (usize, usize),
    y: &DeviceBuffer<Bf16>,
) -> Result<LaunchConfig1D, GpuError> {
    let launch_error = |detail: String| GpuError::KernelLaunch { kernel, detail };
    if m == 0 || m > MAX_ROWS {
        return Err(launch_error(format!(
            "m is {m}; it must be between 1 and {MAX_ROWS}"
        )));
    }
    if !accepts(n, k) {
        return Err(launch_error(format!(
            "{n} x {k} is not taken: n must be a non-zero multiple of {TILE_ROWS}, k a multiple \
             of {SUPER_VALUES} of at least {}",
            super::MIN_K
        )));
    }
    check_matrix(kernel, w, n, k)?;
    if misaligned(w.packed.cu_deviceptr()) {
        return Err(launch_error(
            "packed starts at an address that is not a multiple of 16".to_string(),
        ));
    }
    if !w.scales.cu_deviceptr().is_multiple_of(2) {
        return Err(launch_error(
            "scales starts at an address that is not a multiple of 2".to_string(),
        ));
    }
    if misaligned(x.cu_deviceptr()) {
        return Err(launch_error(
            "x starts at an address that is not a multiple of 16".to_string(),
        ));
    }
    // m <= 16 and n · k fits (check_matrix), so m · k and m · n fit too.
    for (name, have, need) in [("x", x.len(), m * k), ("y", y.len(), m * n)] {
        if have < need {
            return Err(launch_error(format!(
                "{name} holds {have} values; it needs {need}"
            )));
        }
    }
    let blocks = u32::try_from(n / TILE_ROWS)
        .map_err(|_| launch_error(format!("{n} rows do not fit one grid")))?;
    Ok(LaunchConfig1D::new(blocks, BLOCK_THREADS, 0))
}
