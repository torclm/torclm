//! The decode GEMV on FP8 weights (W8A16): `y = w . x` with `w` an `[n][k]` e4m3 matrix (one byte
//! a value, row-major, as the checkpoint stores it) and its FP32 scale grid (one scale per
//! 128 × 128 block, `[n / 128][k / 128]`), `x` and `y` BF16. Each weight is dequantized to BF16 by
//! the rule of [`fp8`](crate::fp8) (`fp8::dequant`), then multiplied and added exactly as the BF16
//! GEMV does, **in the BF16 GEMV's order**, so the FP8 kernels give the bits the BF16 kernels give
//! on the dequantized matrix (`gemv_fp8_equals_bf16_on_dequantized`).
//!
//! [`gemv_fp8_reference`](GemvFp8Kernels::reference) is `gemv_reference`'s walk: one warp per
//! output row, eight rows a block; lane `l` takes the 8-value groups `l`, `l + 32`, `l + 64`, ... of
//! the row (8 bytes of FP8, and beside them the 16-byte word of `x` with the same 8 positions),
//! dequantizes the group with its block's scale (group `c` of weight row `r` takes cell
//! `(r / 128, c / 16)`), and adds the eight products to its accumulator in value order (where
//! `gemv_reference`'s `add_word` adds the eight products of a BF16 word); then the same butterfly
//! (`gemv::sum_over_warp`) and one rounding to BF16.
//!
//! [`gemv_fp8_rows`](GemvFp8Kernels::rows) is `gemv_rows`' structure for 1 to 16 rows of `x`: the
//! same walk per weight row, each group dequantized once and applied to every row of `x` in that
//! row's own accumulator, `x` staged through shared memory 64 words of each row at a time. Per row
//! the order is the reference's, so every row has the bits `gemv_fp8_reference` gives it alone.
//!
//! The bound of an output is the BF16 GEMV's, on the dequantized weights:
//! `bounds::dot_output(want, gemv::accumulation_depth(k), sum_abs)`. The dequantized weights are
//! BF16 values, so each product is a BF16 × BF16 product, exact in FP32, and the additions are
//! the BF16 GEMV's, the same depth.
//!
//! The PDL twins ask the L2 for the start of the block's weight rows before their wait, as the
//! BF16 GEMV's do ([`prefetch`](crate::prefetch)).

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::tma::TmaDescriptor;
use cuda_device::vector::{U32x2, U32x4};
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_contract,
    programmatic_dependent_launch, thread, warp,
};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::Bf16;
use crate::fp8::{self, BLOCK, GROUP_VALUES, GROUPS_PER_BLOCK};
use crate::gemv::{BLOCK_THREADS, MAX_ROWS, ROWS_PER_BLOCK, STAGE_U32, STAGE_WORDS, misaligned};
use crate::registry::ModuleInfo;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "gemv_fp8",
    kernels: &[
        "gemv_fp8_reference",
        "gemv_fp8_rows",
        "gemv_fp8_reference_pdl",
        "gemv_fp8_rows_pdl",
    ],
};

#[cuda_module]
mod kernels {
    use super::*;

    /// Adds the eight products of a dequantized group `w` and the `x` word beside it to `acc`, in
    /// value order: `gemv`'s `add_word` with the weights already widened (the low half of a
    /// 32-bit lane of `x` is the earlier BF16 value).
    #[inline(always)]
    fn add_group(mut acc: f32, w: &[f32; GROUP_VALUES], x: U32x4) -> f32 {
        let x = x.to_array();
        let mut j = 0usize;
        while j < 4 {
            acc += w[2 * j] * f32::from_bits(x[j] << 16);
            acc += w[2 * j + 1] * f32::from_bits(x[j] & 0xffff_0000);
            j += 1;
        }
        acc
    }

    /// `y[row]` for the row of the calling warp, one group at a time per lane.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            x.len() >= k,
            w.len() >= n * k,
            scales.len() * 16384 >= n * k,
            y.len() >= n
        )
    )]
    pub fn gemv_fp8_reference(
        x: &[Bf16],
        w: &[u8],
        scales: &[f32],
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        reference_body(x, w, scales, n, k, &mut y);
    }

    /// `gemv_fp8_reference` launched with programmatic dependent launch: the same body, after the
    /// L2 prefetch of the block's FP8 weight rows through `w_map`, the map of `w`
    /// ([`prefetch`](crate::prefetch)).
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            x.len() >= k,
            w.len() >= n * k,
            scales.len() * 16384 >= n * k,
            y.len() >= n
        )
    )]
    #[programmatic_dependent_launch]
    pub fn gemv_fp8_reference_pdl(
        #[grid_constant] w_map: &TmaDescriptor,
        x: &[Bf16],
        w: &[u8],
        scales: &[f32],
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        crate::prefetch::weight_rows(w_map);
        reference_body(x, w, scales, n, k, &mut y);
    }

    /// The body of `gemv_fp8_reference` and its twin: waits first ([PDL contract](crate::pdl)), lets the kernel after it start once its row's products are added.
    #[inline(always)]
    fn reference_body(
        x: &[Bf16],
        w: &[u8],
        scales: &[f32],
        n: u64,
        k: u64,
        y: &mut DisjointSlice<Bf16>,
    ) {
        crate::pdl::wait();
        let row =
            thread::blockIdx_x() as usize * ROWS_PER_BLOCK + thread::threadIdx_x() as usize / 32;
        let lane = warp::lane_id() as usize;
        let (n, k) = (n as usize, k as usize);
        if row >= n {
            return;
        }
        let groups = k / GROUP_VALUES;
        // SAFETY: the host launcher refuses an `x` off a 16-byte boundary, a `w` off an 8-byte
        // boundary and `n`, `k` that are not multiples of 128, so every 16-byte word of `x` and
        // every 8-byte group of `w` read below is aligned. Group `c < groups` of the row ends at
        // row k + 8 (c + 1) <= n k <= w.len(), and word `c` of `x` at 8 (c + 1) <= k <= x.len()
        // (launch contract). The row's cells start at (row / 128) (k / 128) and its last read
        // is cell (row / 128) (k / 128) + (groups - 1) / 16 < (n / 128) (k / 128) <= scales.len()
        // (launch contract).
        let (x_words, w_groups, row_scales) = unsafe {
            (
                x.as_ptr().cast::<U32x4>(),
                w.as_ptr().add(row * k).cast::<U32x2>(),
                scales.as_ptr().add((row / BLOCK) * (k / BLOCK)),
            )
        };
        let mut acc = 0.0f32;
        let mut c = lane;
        while c < groups {
            // SAFETY: c < groups, see above.
            let (wv, xv, scale) = unsafe {
                (
                    *w_groups.add(c),
                    *x_words.add(c),
                    *row_scales.add(c / GROUPS_PER_BLOCK),
                )
            };
            acc = add_group(acc, &fp8::dequant_group(wv, scale), xv);
            c += 32;
        }
        crate::pdl::trigger(crate::pdl::TRIGGER_GEMV);
        let sum = crate::gemv::sum_over_warp(acc);
        if lane == 0 {
            // SAFETY: row < n <= y.len() (launch contract); lane 0 of this row's warp is the
            // only thread that writes this row.
            unsafe { *y.get_unchecked_mut(row) = Bf16::from_f32(sum) };
        }
    }

    /// `y[r][row]` for every row `r < m` of `x` and the weight row of the calling warp: each
    /// group is loaded and dequantized once and added into the `m` accumulators, each with its
    /// row's `x` word, in `gemv_fp8_reference`'s order for every row. `x` comes through shared
    /// memory as in `gemv_rows` (a stage of [`STAGE_WORDS`] words of each row; a lane adds its
    /// groups `base + lane`, then `base + lane + 32`); a warp's two groups and their scales are
    /// loaded before the stage is copied, so their latency overlaps it. The loops over rows run
    /// to [`MAX_ROWS`] and skip the rows past `m`; a warp whose row is past `n` still copies and
    /// meets every barrier.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            m <= 16,
            x.len() >= m * k,
            w.len() >= n * k,
            scales.len() * 16384 >= n * k,
            y.len() >= m * n
        )
    )]
    pub fn gemv_fp8_rows(
        x: &[Bf16],
        w: &[u8],
        scales: &[f32],
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        rows_body(x, w, scales, m, n, k, &mut y);
    }

    /// `gemv_fp8_rows` launched with programmatic dependent launch: the same body, after the L2
    /// prefetch of the block's weight rows, as `gemv_fp8_reference_pdl`.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            m <= 16,
            x.len() >= m * k,
            w.len() >= n * k,
            scales.len() * 16384 >= n * k,
            y.len() >= m * n
        )
    )]
    #[programmatic_dependent_launch]
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_fp8_rows_pdl(
        #[grid_constant] w_map: &TmaDescriptor,
        x: &[Bf16],
        w: &[u8],
        scales: &[f32],
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        crate::prefetch::weight_rows(w_map);
        rows_body(x, w, scales, m, n, k, &mut y);
    }

    /// The body of `gemv_fp8_rows` and its twin: waits first ([PDL contract](crate::pdl)), lets the kernel after it start once every stage is added.
    #[inline(always)]
    fn rows_body(
        x: &[Bf16],
        w: &[u8],
        scales: &[f32],
        m: u64,
        n: u64,
        k: u64,
        y: &mut DisjointSlice<Bf16>,
    ) {
        static mut X_STAGE: SharedArray<u32, STAGE_U32, 16> = SharedArray::UNINIT;

        crate::pdl::wait();
        let tid = thread::threadIdx_x() as usize;
        let row = thread::blockIdx_x() as usize * ROWS_PER_BLOCK + tid / 32;
        let lane = tid % 32;
        let (m, n, k) = (m as usize, n as usize, k as usize);
        // The same for every thread of the grid, so every barrier below is reached by all.
        if m > MAX_ROWS {
            return;
        }
        let active = row < n;
        let groups = k / GROUP_VALUES;
        let stage = core::ptr::addr_of_mut!(X_STAGE) as *mut U32x4;
        // SAFETY: the host launcher refuses an `x` off a 16-byte boundary, a `w` off an 8-byte
        // boundary and `n`, `k` that are not multiples of 128, so every word and group read
        // below is aligned. Word `c < groups` of row `r < m` of `x` ends at r k + 8 (c + 1) <=
        // m k <= x.len(); for an active row, row k + k <= n k <= w.len() keeps its groups inside
        // `w`, and its cells (row / 128) (k / 128) + c / 16 are below (n / 128) (k / 128) <=
        // scales.len() (launch contract). A warp past `n` points at row 0 and its cells, inside
        // both too (the host refuses `n` 0), and never adds what it reads there.
        let (x_words, w_groups, row_scales) = unsafe {
            let first = if active { row } else { 0 };
            (
                x.as_ptr().cast::<U32x4>(),
                w.as_ptr().add(first * k).cast::<U32x2>(),
                scales.as_ptr().add((first / BLOCK) * (k / BLOCK)),
            )
        };
        let mut acc = [0.0f32; MAX_ROWS];
        let mut base = 0usize;
        while base < groups {
            let (c0, c1) = (base + lane, base + lane + 32);
            // A lane past the row's end (or a warp past `n`) loads group 0 of its row instead and
            // never adds it: a load on every path keeps the groups in registers.
            let (i0, i1) = (
                if c0 < groups { c0 } else { 0 },
                if c1 < groups { c1 } else { 0 },
            );
            // SAFETY: i0, i1 < groups, so the reads are inside `w` and `scales`, see above.
            let (w0, w1, s0, s1) = unsafe {
                (
                    *w_groups.add(i0),
                    *w_groups.add(i1),
                    *row_scales.add(i0 / GROUPS_PER_BLOCK),
                    *row_scales.add(i1 / GROUPS_PER_BLOCK),
                )
            };
            // Entry r * 64 + j of the stage is word base + j of row r.
            let mut i = tid;
            while i < m * STAGE_WORDS {
                let (r, j) = (i / STAGE_WORDS, i % STAGE_WORDS);
                if base + j < groups {
                    // SAFETY: i < m * 64 <= 16 * 64 entries of 16 bytes, the stage's size
                    // (STAGE_U32 words of 4 bytes, 16-byte aligned); r < m and base + j < groups
                    // keep the read inside `x`, see above. Each entry is written by one thread,
                    // and the barrier at the end of the previous stage ended every read of it.
                    unsafe { *stage.add(i) = *x_words.add(r * groups + base + j) };
                }
                i += BLOCK_THREADS as usize;
            }
            let (d0, d1) = (fp8::dequant_group(w0, s0), fp8::dequant_group(w1, s1));
            thread::sync_threads();
            if active {
                let mut r = 0usize;
                while r < MAX_ROWS {
                    if r < m {
                        if c0 < groups {
                            // SAFETY: r < m <= 16 and lane < 32, an entry of the stage, written
                            // (c0 < groups) before the barrier above.
                            let xv = unsafe { *stage.add(r * STAGE_WORDS + lane) };
                            acc[r] = add_group(acc[r], &d0, xv);
                        }
                        if c1 < groups {
                            // SAFETY: as above, with lane + 32 < 64.
                            let xv = unsafe { *stage.add(r * STAGE_WORDS + lane + 32) };
                            acc[r] = add_group(acc[r], &d1, xv);
                        }
                    }
                    r += 1;
                }
            }
            // Every read of this stage ends before the next copy overwrites it.
            thread::sync_threads();
            base += STAGE_WORDS;
        }
        crate::pdl::trigger(crate::pdl::TRIGGER_GEMV);
        if !active {
            return;
        }
        let mut r = 0usize;
        while r < MAX_ROWS {
            if r < m {
                let sum = crate::gemv::sum_over_warp(acc[r]);
                if lane == 0 {
                    // SAFETY: r < m and row < n, so r * n + row < m * n <= y.len() (launch
                    // contract); lane 0 of this row's warp is the only thread that writes
                    // column `row`, and it writes each row `r` once.
                    unsafe { *y.get_unchecked_mut(r * n + row) = Bf16::from_f32(sum) };
                }
            }
            r += 1;
        }
    }
}

/// The FP8 GEMV kernels, loaded on a device.
pub struct GemvFp8Kernels {
    module: kernels::LoadedModule,
    pdl: bool,
}

impl GemvFp8Kernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module, pdl: false })
    }

    /// Launches the PDL entries (`gemv_fp8_reference_pdl`, `gemv_fp8_rows_pdl`) from now on when `on`, the plain ones when off (the
    /// default).
    pub fn set_pdl(&mut self, on: bool) {
        self.pdl = on;
    }

    /// `y = w . x` for one row: `w` is the `[n][k]` FP8 matrix with its grid `scales`, `x` has `k`
    /// values and `y` `n`. Each output has the bits `gemv_reference` gives on the dequantized
    /// matrix. Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), nothing launched, as `fp8::check_matrix` refuses the
    /// matrix and its grid (`n` or `k` zero or not a multiple of 128, a grid of another shape, a
    /// short or misaligned `w`), and when `x` does not start on a 16-byte boundary, holds fewer
    /// than `k` values, or `y` fewer than `n`.
    #[allow(clippy::too_many_arguments)]
    pub fn reference(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        w: &DeviceBuffer<u8>,
        scales: &DeviceBuffer<f32>,
        n: usize,
        k: usize,
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        const KERNEL: &str = "gemv_fp8_reference";
        let config = launch_config(KERNEL, (x, 1), w, scales, (n, k), y)?;
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: KERNEL,
            detail,
        };
        crate::pdl::launch_entry!(
            self.module,
            self.pdl,
            config,
            launch_error,
            [prepare_gemv_fp8_reference, gemv_fp8_reference],
            [prepare_gemv_fp8_reference_pdl, gemv_fp8_reference_pdl],
            stream,
            (x, w, scales, n as u64, k as u64, y,),
            prefetch(crate::prefetch::weight_map(KERNEL, w.cu_deviceptr(), n, k))
        )
    }

    /// `y = x . w^T` for `m` rows of activations, `1 <= m <=` [`MAX_ROWS`]: `w` is the `[n][k]` FP8
    /// matrix with its grid `scales`, `x` is `m x k` and `y` `m x n`, row-major. Every row's output
    /// has the bits [`reference`](Self::reference) gives that row alone. Asynchronous: ordered on
    /// `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]) as [`reference`](Self::reference) is, and when `m` is
    /// 0 or above [`MAX_ROWS`] or a buffer is shorter than it needs (`x`: `m · k`, `y`: `m · n`).
    #[allow(clippy::too_many_arguments)]
    pub fn rows(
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
        const KERNEL: &str = "gemv_fp8_rows";
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: KERNEL,
            detail,
        };
        if m == 0 || m > MAX_ROWS {
            return Err(launch_error(format!(
                "m is {m}; it must be between 1 and {MAX_ROWS}"
            )));
        }
        let config = launch_config(KERNEL, (x, m), w, scales, (n, k), y)?;
        crate::pdl::launch_entry!(
            self.module,
            self.pdl,
            config,
            launch_error,
            [prepare_gemv_fp8_rows, gemv_fp8_rows],
            [prepare_gemv_fp8_rows_pdl, gemv_fp8_rows_pdl],
            stream,
            (x, w, scales, m as u64, n as u64, k as u64, y,),
            prefetch(crate::prefetch::weight_map(KERNEL, w.cu_deviceptr(), n, k))
        )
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

/// Checks the launch for `m` rows of `x` and returns its configuration: the matrix and its grid
/// by `fp8::check_matrix`, then `x` and `y`.
fn launch_config(
    kernel: &'static str,
    (x, m): (&DeviceBuffer<Bf16>, usize),
    w: &DeviceBuffer<u8>,
    scales: &DeviceBuffer<f32>,
    (n, k): (usize, usize),
    y: &DeviceBuffer<Bf16>,
) -> Result<LaunchConfig1D, GpuError> {
    let launch_error = |detail: String| GpuError::KernelLaunch { kernel, detail };
    fp8::check_matrix(kernel, w, scales, n, k)?;
    let values = |a: usize, b: usize| {
        a.checked_mul(b)
            .ok_or_else(|| launch_error(format!("{a} x {b} values overflow")))
    };
    for (name, have, need) in [("x", x.len(), values(m, k)?), ("y", y.len(), values(m, n)?)] {
        if have < need {
            return Err(launch_error(format!(
                "{name} holds {have} values; it needs {need}"
            )));
        }
    }
    if misaligned(x.cu_deviceptr()) {
        return Err(launch_error(
            "x starts at an address that is not a multiple of 16".to_string(),
        ));
    }
    let blocks = u32::try_from(n.div_ceil(ROWS_PER_BLOCK))
        .map_err(|_| launch_error(format!("{n} rows do not fit one grid")))?;
    Ok(LaunchConfig1D::new(blocks, BLOCK_THREADS, 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_group_is_a_bf16_word_of_positions() {
        // A group of 8 FP8 values sits beside one 16-byte word of 8 BF16 values of `x`, so group
        // `c` and word `c` cover the same positions, and 16 groups make a 128-wide block.
        assert_eq!(GROUP_VALUES, 8);
        assert_eq!(GROUPS_PER_BLOCK * GROUP_VALUES, BLOCK);
        assert_eq!(STAGE_WORDS, 64);
    }
}
