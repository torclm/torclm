//! The reference GEMM for prefill: `y = x . w^T` with `x` of `m x k`, `w` of `n x k` (a weight
//! stored `[out, in]`, row-major) and `y` of `m x n`. BF16 in, FP32 accumulation, BF16 out, one
//! rounding per output.
//!
//! Tiles in shared memory, on CUDA cores. A block of 16 x 16 threads computes a 16 x 16 tile of
//! `y`; thread `(ty, tx)` owns one output, the dot product of row `by * 16 + ty` of `x` with row
//! `bx * 16 + tx` of `w`. The loop walks `k` in steps of 16: the block loads a 16 x 16 piece of
//! `x` and of `w` into shared memory (each thread loads one value of each, so a global value is
//! read once per tile instead of once per thread), waits, every thread adds 16 products to its
//! own accumulator, waits again, and moves on. A load past the end of a row (`k` not a multiple
//! of 16) or past the last row (`m` or `n` not a multiple of 16) stores zero, which adds an exact
//! zero to the sum; every thread of the block takes part in every barrier whatever its output.
//!
//! This is the kernel that is read, not the fast one: no register tiling, no vector loads, no
//! tensor cores, one output per thread. A faster GEMM (M4) is checked against it. `k` must still
//! be a multiple of 8, as a faster kernel will need (16-byte loads of BF16 rows), so the
//! contract does not change when the kernel does.
//!
//! Accumulation depth, for the error bound of an output (`bounds::dot_output`): see
//! [`accumulation_depth`].

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig2D};
use cuda_device::convert::{cvt_f32_f16x2_lo, cvt_rn_f16x2_e4m3x2};
use cuda_device::thread::Runtime2DIndex;
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, launch_contract, thread};
use cuda_host::RowWidth;
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::Bf16;
use crate::fp8;
use crate::gemv_nvfp4::{self, Nvfp4Weight};
use crate::registry::ModuleInfo;

/// Side of the output tile, of the `k` step, and of the thread block (16 x 16 = 256 threads): the
/// kernel's `block = (16, 16, 1)`, kept equal by hand (the attribute takes literals).
pub const TILE: u32 = 16;

/// Shared-memory row length of a tile: one more than [`TILE`]. The products read `w`'s tile down
/// a column of the thread index (`tx * 17 + i`), and with a row of 16 every lane of a half warp
/// would hit the same pair of banks; one extra value spreads them over all banks.
const TILE_STRIDE: usize = TILE as usize + 1;

/// Values in a shared tile.
const TILE_VALUES: usize = TILE as usize * TILE_STRIDE;

/// Most rows of `y` one launch can compute: the grid's y dimension (65,535) times [`TILE`].
pub const MAX_ROWS: usize = 65_535 * TILE as usize;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "gemm",
    kernels: &[
        "gemm_reference",
        "gemm_fp8_reference",
        "gemm_nvfp4_reference",
    ],
};

/// The longest chain of rounded FP32 operations from a product to an output, for the bound
/// `bounds::dot_output`: the thread adds its `k` products one after the other in one
/// accumulator (a chain of `k`; a product of two BF16 values is exact in FP32, barring
/// underflow, and the zeros of a partial tile add exactly), and nothing is reduced across
/// threads. So the depth is `k`: a serial sum, the loosest of the orders `bounds::dot` allows, and the one this kernel does.
pub fn accumulation_depth(k: usize) -> usize {
    k
}

#[cuda_module]
mod kernels {
    use super::*;

    /// Block `(bx, by)` computes the tile of `y` at rows `by * 16 ..` and columns `bx * 16 ..`;
    /// thread `(tx, ty)` writes `y[by * 16 + ty][bx * 16 + tx]` (row width `n`, bound by the
    /// host to the output) as the sum over `j < k` of `x[row][j] * w[col][j]` in FP32, rounded
    /// to BF16 once. Outputs past `m` rows or `n` columns are not written.
    #[kernel]
    #[launch_contract(
        domain = 2,
        block = (16, 16, 1),
        requires = (x.len() >= m * k, w.len() >= n * k, y.len() >= m * n)
    )]
    pub fn gemm_reference(
        x: &[Bf16],
        w: &[Bf16],
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16, Runtime2DIndex>,
    ) {
        // The 16 x 16 piece of `x` and of `w` the block works on, as FP32, rows of TILE_STRIDE.
        static mut X_TILE: SharedArray<f32, TILE_VALUES> = SharedArray::UNINIT;
        static mut W_TILE: SharedArray<f32, TILE_VALUES> = SharedArray::UNINIT;

        let (tx, ty) = (
            thread::threadIdx_x() as usize,
            thread::threadIdx_y() as usize,
        );
        let tile = TILE as usize;
        let (m, n, k) = (m as usize, n as usize, k as usize);
        // The row of `x` this thread computes and loads, and the row of `w` it loads for the
        // block (its own column of `y` is `bx * 16 + tx`, a different row of `w`).
        let x_row = thread::blockIdx_y() as usize * tile + ty;
        let w_row = thread::blockIdx_x() as usize * tile + ty;

        let mut acc = 0.0f32;
        let mut k0 = 0usize;
        while k0 < k {
            // Each thread loads one value of each tile: value `k0 + tx` of its row, or zero
            // past the end of the row or the last row.
            let (mut xv, mut wv) = (0.0f32, 0.0f32);
            if k0 + tx < k {
                if x_row < m {
                    // SAFETY: x_row < m and k0 + tx < k, so the index is below m * k <= x.len()
                    // (launch contract).
                    xv = unsafe { x.get_unchecked(x_row * k + k0 + tx) }.to_f32();
                }
                if w_row < n {
                    // SAFETY: w_row < n and k0 + tx < k, so the index is below n * k <= w.len()
                    // (launch contract).
                    wv = unsafe { w.get_unchecked(w_row * k + k0 + tx) }.to_f32();
                }
            }
            // SAFETY: ty, tx < 16, so ty * 17 + tx < 16 * 17 = TILE_VALUES; each thread writes
            // its own slot, and the barrier below orders the writes before any read.
            unsafe {
                X_TILE[ty * TILE_STRIDE + tx] = xv;
                W_TILE[ty * TILE_STRIDE + tx] = wv;
            }
            thread::sync_threads();

            let mut i = 0usize;
            while i < tile {
                // SAFETY: ty, tx, i < 16, so both indices are below TILE_VALUES; every slot was
                // written before the barrier above, and none is written before the next one.
                acc += unsafe { X_TILE[ty * TILE_STRIDE + i] * W_TILE[tx * TILE_STRIDE + i] };
                i += 1;
            }
            // Every thread has finished reading before any overwrites the tile.
            thread::sync_threads();
            k0 += tile;
        }

        // `Some` only for a column below the row width, which the host bound to `n`.
        if let Some(idx) = thread::index_2d_runtime(&y)
            && idx.row() < m
            && let Some(cell) = y.get_mut(idx)
        {
            *cell = Bf16::from_f32(acc);
        }
    }
    /// `gemm_reference` on FP8 weights: `w` is `[n][k]` e4m3 bytes with its grid `scales`
    /// (`[n / 128][k / 128]` FP32). Each thread loads its value of `w`'s tile and dequantizes it
    /// by the rule of [`fp8`] (`fp8::dequant`: widened to FP32, times the scale of its 128 x 128
    /// block in FP32, rounded once to BF16), so the tile holds what `gemm_reference` loads from
    /// the dequantized matrix; the rest is `gemm_reference`. The host checks that `n` and `k` are
    /// multiples of 128 and that the grid has one scale per block.
    #[kernel]
    #[launch_contract(
        domain = 2,
        block = (16, 16, 1),
        requires = (
            x.len() >= m * k,
            w.len() >= n * k,
            scales.len() * 16384 >= n * k,
            y.len() >= m * n
        )
    )]
    pub fn gemm_fp8_reference(
        x: &[Bf16],
        w: &[u8],
        scales: &[f32],
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16, Runtime2DIndex>,
    ) {
        static mut X_TILE: SharedArray<f32, TILE_VALUES> = SharedArray::UNINIT;
        static mut W_TILE: SharedArray<f32, TILE_VALUES> = SharedArray::UNINIT;

        let (tx, ty) = (
            thread::threadIdx_x() as usize,
            thread::threadIdx_y() as usize,
        );
        let tile = TILE as usize;
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let x_row = thread::blockIdx_y() as usize * tile + ty;
        let w_row = thread::blockIdx_x() as usize * tile + ty;

        let mut acc = 0.0f32;
        let mut k0 = 0usize;
        while k0 < k {
            let (mut xv, mut wv) = (0.0f32, 0.0f32);
            let j = k0 + tx;
            if j < k {
                if x_row < m {
                    // SAFETY: x_row < m and j < k, so the index is below m * k <= x.len()
                    // (launch contract).
                    xv = unsafe { x.get_unchecked(x_row * k + j) }.to_f32();
                }
                if w_row < n {
                    // SAFETY: w_row < n and j < k: the byte is below n * k <= w.len(), and its
                    // cell (w_row / 128) (k / 128) + j / 128 below (n / 128) (k / 128) <=
                    // scales.len() (launch contract; the host checks n and k are multiples of
                    // 128).
                    let (byte, scale) = unsafe {
                        (
                            *w.get_unchecked(w_row * k + j),
                            *scales.get_unchecked((w_row / 128) * (k / 128) + j / 128),
                        )
                    };
                    wv = fp8::dequant(u16::from(byte), scale).0;
                }
            }
            // SAFETY: ty, tx < 16, so ty * 17 + tx < TILE_VALUES; each thread writes its own
            // slot, and the barrier below orders the writes before any read.
            unsafe {
                X_TILE[ty * TILE_STRIDE + tx] = xv;
                W_TILE[ty * TILE_STRIDE + tx] = wv;
            }
            thread::sync_threads();

            let mut i = 0usize;
            while i < tile {
                // SAFETY: ty, tx, i < 16, so both indices are below TILE_VALUES; every slot was
                // written before the barrier above, and none is written before the next one.
                acc += unsafe { X_TILE[ty * TILE_STRIDE + i] * W_TILE[tx * TILE_STRIDE + i] };
                i += 1;
            }
            thread::sync_threads();
            k0 += tile;
        }

        if let Some(idx) = thread::index_2d_runtime(&y)
            && idx.row() < m
            && let Some(cell) = y.get_mut(idx)
        {
            *cell = Bf16::from_f32(acc);
        }
    }

    /// `gemm_reference` on NVFP4 weights: `packed` is `[n][k / 2]` (two E2M1 codes a byte, the
    /// first in the low nibble), `scales` `[n][k / 16]` E4M3 block scales, `global` the FP32
    /// global scale. Each thread loads its value of `w`'s tile and dequantizes it by ModelOpt's
    /// rule, `bf16(e2m1 × fp32(fp32(scale) × global))`, written out plainly (the code's value
    /// from the format's definition, the scale widened exactly through FP16), so the tile holds
    /// what `gemm_reference` loads from the dequantized matrix; the rest is `gemm_reference`.
    /// The host checks that `k` is a multiple of 16 and the scales' count.
    #[kernel]
    #[launch_contract(
        domain = 2,
        block = (16, 16, 1),
        requires = (
            x.len() >= m * k,
            packed.len() * 2 >= n * k,
            scales.len() * 16 >= n * k,
            y.len() >= m * n
        )
    )]
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nvfp4_reference(
        x: &[Bf16],
        packed: &[u8],
        scales: &[u8],
        global: f32,
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16, Runtime2DIndex>,
    ) {
        static mut X_TILE: SharedArray<f32, TILE_VALUES> = SharedArray::UNINIT;
        static mut W_TILE: SharedArray<f32, TILE_VALUES> = SharedArray::UNINIT;

        let (tx, ty) = (
            thread::threadIdx_x() as usize,
            thread::threadIdx_y() as usize,
        );
        let tile = TILE as usize;
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let x_row = thread::blockIdx_y() as usize * tile + ty;
        let w_row = thread::blockIdx_x() as usize * tile + ty;

        let mut acc = 0.0f32;
        let mut k0 = 0usize;
        while k0 < k {
            let (mut xv, mut wv) = (0.0f32, 0.0f32);
            let j = k0 + tx;
            if j < k {
                if x_row < m {
                    // SAFETY: x_row < m and j < k, so the index is below m * k <= x.len()
                    // (launch contract).
                    xv = unsafe { x.get_unchecked(x_row * k + j) }.to_f32();
                }
                if w_row < n {
                    // SAFETY: w_row < n and j < k: value w_row * k + j < n * k, so its byte
                    // (half the index) is below n * k / 2 <= packed.len() and its block (a
                    // sixteenth, k a multiple of 16) below n * k / 16 <= scales.len() (launch
                    // contract).
                    let (byte, scale) = unsafe {
                        (
                            *packed.get_unchecked((w_row * k + j) / 2),
                            *scales.get_unchecked((w_row * k + j) / 16),
                        )
                    };
                    let code = (u32::from(byte) >> (4 * (j % 2))) & 0xf;
                    let widened = cvt_f32_f16x2_lo(cvt_rn_f16x2_e4m3x2(u16::from(scale)));
                    wv = Bf16::from_f32(gemv_nvfp4::e2m1_value(code) * (widened * global)).to_f32();
                }
            }
            // SAFETY: ty, tx < 16, so ty * 17 + tx < TILE_VALUES; each thread writes its own
            // slot, and the barrier below orders the writes before any read.
            unsafe {
                X_TILE[ty * TILE_STRIDE + tx] = xv;
                W_TILE[ty * TILE_STRIDE + tx] = wv;
            }
            thread::sync_threads();

            let mut i = 0usize;
            while i < tile {
                // SAFETY: ty, tx, i < 16, so both indices are below TILE_VALUES; every slot was
                // written before the barrier above, and none is written before the next one.
                acc += unsafe { X_TILE[ty * TILE_STRIDE + i] * W_TILE[tx * TILE_STRIDE + i] };
                i += 1;
            }
            thread::sync_threads();
            k0 += tile;
        }

        if let Some(idx) = thread::index_2d_runtime(&y)
            && idx.row() < m
            && let Some(cell) = y.get_mut(idx)
        {
            *cell = Bf16::from_f32(acc);
        }
    }
}

/// The GEMM kernel, loaded on a device.
pub struct GemmKernels {
    module: kernels::LoadedModule,
}

impl GemmKernels {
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
    /// row-major BF16, each output accumulated in FP32 and rounded once. Asynchronous: ordered
    /// on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]) when `k` is zero or not a multiple of 8, `m` is
    /// above [`MAX_ROWS`], `n` does not fit 32 bits, or a buffer is shorter than it needs
    /// (`x`: `m * k`, `w`: `n * k`, `y`: `m * n`). With `m` or `n` zero there is nothing to
    /// compute and nothing is launched.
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
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "gemm_reference",
            detail,
        };
        if k == 0 || !k.is_multiple_of(8) {
            return Err(launch_error(format!(
                "k is {k}; it must be a non-zero multiple of 8"
            )));
        }
        if m > MAX_ROWS {
            return Err(launch_error(format!(
                "{m} rows; a launch computes at most {MAX_ROWS}"
            )));
        }
        let columns = u32::try_from(n)
            .map_err(|_| launch_error(format!("{n} columns do not fit 32 bits")))?;
        // Sizes in values, checked against overflow: the kernel's contract compares them too.
        let size = |a: usize, b: usize| {
            a.checked_mul(b)
                .ok_or_else(|| launch_error(format!("{a} x {b} values overflow")))
        };
        for (name, have, need) in [
            ("x", x.len(), size(m, k)?),
            ("w", w.len(), size(n, k)?),
            ("y", y.len(), size(m, n)?),
        ] {
            if have < need {
                return Err(launch_error(format!(
                    "{name} holds {have} values; it needs {need}"
                )));
            }
        }
        if m == 0 || n == 0 {
            return Ok(());
        }
        let grid = (columns.div_ceil(TILE), (m as u32).div_ceil(TILE));
        let config = LaunchConfig2D::new(grid, (TILE, TILE), 0);
        let prepared = self
            .module
            .prepare_gemm_reference(config)
            .map_err(|e| launch_error(e.to_string()))?;
        crate::launches::record();
        self.module
            .gemm_reference(
                stream,
                &prepared,
                x,
                w,
                m as u64,
                n as u64,
                k as u64,
                RowWidth::new(y, columns),
            )
            .map_err(|e| launch_error(e.to_string()))
    }

    /// `y = x . w^T` on FP8 weights, the readable reference of `gemm_mma_fp8`: `x` is `m x k`
    /// BF16, `w` the `[n][k]` FP8 matrix with its grid `scales` (`[n / 128][k / 128]` FP32), `y`
    /// is `m x n` BF16. Each weight is dequantized by the rule of [`fp8`] as the tile is loaded,
    /// then the arithmetic of [`matmul_t`](Self::matmul_t), so an output has the bits
    /// `gemm_reference` gives on the dequantized matrix. Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, as `fp8::check_matrix`
    /// refuses the matrix and its grid (`n` or `k` zero or not a multiple of 128, a grid of
    /// another shape, a short or misaligned `w`), when `m` is above [`MAX_ROWS`], `n` does not
    /// fit 32 bits, or `x` holds fewer than `m * k` values or `y` fewer than `m * n`. With `m`
    /// zero there is nothing to compute and nothing is launched.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_t_fp8(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        w: &DeviceBuffer<u8>,
        scales: &DeviceBuffer<f32>,
        m: usize,
        n: usize,
        k: usize,
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        const KERNEL: &str = "gemm_fp8_reference";
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: KERNEL,
            detail,
        };
        fp8::check_matrix(KERNEL, w, scales, n, k)?;
        if m > MAX_ROWS {
            return Err(launch_error(format!(
                "{m} rows; a launch computes at most {MAX_ROWS}"
            )));
        }
        let columns = u32::try_from(n)
            .map_err(|_| launch_error(format!("{n} columns do not fit 32 bits")))?;
        let size = |a: usize, b: usize| {
            a.checked_mul(b)
                .ok_or_else(|| launch_error(format!("{a} x {b} values overflow")))
        };
        for (name, have, need) in [("x", x.len(), size(m, k)?), ("y", y.len(), size(m, n)?)] {
            if have < need {
                return Err(launch_error(format!(
                    "{name} holds {have} values; it needs {need}"
                )));
            }
        }
        if m == 0 {
            return Ok(());
        }
        let grid = (columns.div_ceil(TILE), (m as u32).div_ceil(TILE));
        let config = LaunchConfig2D::new(grid, (TILE, TILE), 0);
        let prepared = self
            .module
            .prepare_gemm_fp8_reference(config)
            .map_err(|e| launch_error(e.to_string()))?;
        crate::launches::record();
        self.module
            .gemm_fp8_reference(
                stream,
                &prepared,
                x,
                w,
                scales,
                m as u64,
                n as u64,
                k as u64,
                RowWidth::new(y, columns),
            )
            .map_err(|e| launch_error(e.to_string()))
    }

    /// `y = x . w^T` on NVFP4 weights, the readable reference of `gemm_mma_nvfp4`: `x` is `m x k`
    /// BF16, `w` the `[n][k]` NVFP4 matrix, `y` is `m x n` BF16. Each weight is dequantized by
    /// ModelOpt's rule as the tile is loaded, then the arithmetic of [`matmul_t`](Self::matmul_t),
    /// so an output has the bits `gemm_reference` gives on the dequantized matrix. Asynchronous:
    /// ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, as
    /// `gemv_nvfp4::check_matrix` refuses the matrix (`n` zero, `k` zero or not a multiple of 16,
    /// `n · k` overflowing, a short `packed`, block scales of another count, a global scale that
    /// is not positive, finite and below `2^100`), when `m` is above [`MAX_ROWS`], `n` does not
    /// fit 32 bits, or `x` holds fewer than `m * k` values or `y` fewer than `m * n`. With `m`
    /// zero there is nothing to compute and nothing is launched.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_t_nvfp4(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        w: Nvfp4Weight<'_>,
        m: usize,
        n: usize,
        k: usize,
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        const KERNEL: &str = "gemm_nvfp4_reference";
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: KERNEL,
            detail,
        };
        gemv_nvfp4::check_matrix(KERNEL, w, n, k)?;
        if m > MAX_ROWS {
            return Err(launch_error(format!(
                "{m} rows; a launch computes at most {MAX_ROWS}"
            )));
        }
        let columns = u32::try_from(n)
            .map_err(|_| launch_error(format!("{n} columns do not fit 32 bits")))?;
        let size = |a: usize, b: usize| {
            a.checked_mul(b)
                .ok_or_else(|| launch_error(format!("{a} x {b} values overflow")))
        };
        for (name, have, need) in [("x", x.len(), size(m, k)?), ("y", y.len(), size(m, n)?)] {
            if have < need {
                return Err(launch_error(format!(
                    "{name} holds {have} values; it needs {need}"
                )));
            }
        }
        if m == 0 {
            return Ok(());
        }
        let grid = (columns.div_ceil(TILE), (m as u32).div_ceil(TILE));
        let config = LaunchConfig2D::new(grid, (TILE, TILE), 0);
        let prepared = self
            .module
            .prepare_gemm_nvfp4_reference(config)
            .map_err(|e| launch_error(e.to_string()))?;
        crate::launches::record();
        self.module
            .gemm_nvfp4_reference(
                stream,
                &prepared,
                x,
                w.packed,
                w.scales,
                w.global,
                m as u64,
                n as u64,
                k as u64,
                RowWidth::new(y, columns),
            )
            .map_err(|e| launch_error(e.to_string()))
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
