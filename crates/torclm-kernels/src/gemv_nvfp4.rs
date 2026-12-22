//! The decode GEMV on NVFP4 weights (W4A16): `y = w . x` with `w` an `[n][k]` NVFP4 matrix as
//! ModelOpt stores it (`packed`: two E2M1 values a byte, the first in the low nibble, `[n][k / 2]`;
//! `scales`: one E4M3 block scale per 16 values of a row, `[n][k / 16]`; `global`: the matrix's
//! FP32 global scale), `x` and `y` BF16. Each weight is dequantized in registers by ModelOpt's
//! rule (`torclm_model::nvfp4`): `bf16(e2m1 × fp32(fp32(scale) × global))`, the block scale
//! widened to FP32 (exact), times the global scale rounded once in FP32, times the E2M1 value
//! rounded once more, then to BF16 to nearest even. Then it is multiplied and added exactly as the
//! BF16 GEMV does, **in the BF16 GEMV's order**, so these kernels give the bits the BF16 kernels
//! give on the dequantized matrix (`gemv_nvfp4_equals_bf16_on_dequantized`).
//!
//! [`gemv_nvfp4_reference`](GemvNvfp4Kernels::reference) is `gemv_reference`'s walk: one warp per
//! output row, eight rows a block; lane `l` takes the 8-value groups `l`, `l + 32`, `l + 64`, ...
//! of the row (4 bytes of NVFP4, and beside them the 16-byte word of `x` with the same 8
//! positions; group `c` takes block scale `c / 2`), dequantizes the group and adds its eight
//! products to its accumulator in value order (where `gemv_reference`'s `add_word` adds the eight
//! products of a BF16 word); then the same butterfly (`gemv::sum_over_warp`) and one rounding to
//! BF16. A 4-byte load is a quarter of the BF16 kernel's, so a lane loads [`GROUPS_AHEAD`] groups
//! (and their scales and `x` words) before it adds the first of them; it still adds them one
//! after the other, in the same order.
//!
//! [`gemv_nvfp4_rows`](GemvNvfp4Kernels::rows) is `gemv_rows`' structure for 1 to 16 rows of `x`,
//! as `gemv_fp8_rows` is: each group loaded and dequantized once, applied to every row of `x` in
//! that row's own accumulator, `x` staged through shared memory 64 words of each row at a time.
//! Per row the order is the reference's, so every row has the bits `gemv_nvfp4_reference` gives
//! it alone.
//!
//! **Decoding E2M1** ([`DecodeRoute`]): both routes build the two values of a byte as an FP16 pair
//! (every E2M1 value is an FP16 value), widen it to FP32 and multiply by the block's scale:
//! - [`DecodeRoute::Lookup`]: `prmt` picks each value's FP16 high byte from an 8-byte table
//!   indexed by the code's three magnitude bits (the low byte of every E2M1 value in FP16 is 0),
//!   the sign bit is moved in beside it (the `__byte_perm` lookup other engines use, see
//!   `CREDITS.md`);
//! - [`DecodeRoute::Integer`]: the code's exponent and mantissa bits are moved into FP16 bits
//!   11-9, which is the E2M1 value times `2^-14` (FP16 bias 15 against E2M1's 1; code 1, the
//!   subnormal 0.5, lands on an FP16 subnormal with the same scaling); the block's scale is
//!   multiplied by `2^14` once (exact) so the product is the same real number, rounded once.
//!
//! The route is [`KERNEL_ROUTE`], picked by the micro-bench (`gemv_nvfp4_bench`, `docs/kernels.md`).
//!
//! **The sign of zero.** E2M1 code 8 is `-0`; ModelOpt's table maps it to `+0`, so the dequantized
//! copy holds `+0` where the kernels' product is `-0 · scale = -0`. It cannot change an output:
//! an accumulator starts at `+0` and never becomes `-0` (in round-to-nearest a sum is `-0` only
//! when both terms are `-0`; an exact cancellation gives `+0`), and adding a product of either
//! sign of zero to a partial sum that is not `-0` leaves it unchanged; the butterfly then adds
//! lanes that are none of them `-0`. So no partial sum and no output differs (the checks plant
//! code 8 in every shape they compare bit for bit, and a row of nothing but code 8).
//!
//! The bound of an output is the BF16 GEMV's, on the dequantized weights:
//! `bounds::dot_output(want, gemv::accumulation_depth(k), sum_abs)`.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer};
use cuda_device::vector::U32x4;
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_contract,
    programmatic_dependent_launch, thread, warp,
};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::Bf16;
use crate::gemv::{BLOCK_THREADS, MAX_ROWS, ROWS_PER_BLOCK, STAGE_U32, STAGE_WORDS};
use crate::registry::ModuleInfo;

/// Values that share one block scale (ModelOpt's `group_size`).
pub const BLOCK_VALUES: usize = 16;

/// NVFP4 values in a group: the 4 bytes a lane reads at once, beside one 16-byte word of BF16
/// activations (the BF16 GEMV's word).
pub const GROUP_VALUES: usize = 8;

/// Bytes the packed weight must be aligned to: the kernels read it in 4-byte groups.
pub const WEIGHT_ALIGNMENT: u64 = 4;

/// Groups `gemv_nvfp4_reference`'s lanes load before adding the first of them (the micro-bench
/// picked it, `docs/kernels.md`).
pub const GROUPS_AHEAD: usize = 2;

/// The largest global scale the launchers take: far above any checkpoint's (a global scale is a
/// matrix's largest magnitude over `6 · 448`), and low enough that the integer route's
/// `scale · global · 2^14` stays an FP32 value (`448 · 2^100 · 2^14 < 2^128`).
pub const MAX_GLOBAL: f32 = f32::from_bits((127 + 100) << 23);

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "gemv_nvfp4",
    kernels: &[
        "gemv_nvfp4_reference",
        "gemv_nvfp4_rows",
        "gemv_nvfp4_reference_pdl",
        "gemv_nvfp4_rows_pdl",
    ],
};

mod decode;

use decode::dequant_group;
pub use decode::{
    DecodeRoute, F16_HIGH_HIGH, F16_HIGH_LOW, KERNEL_ROUTE, e2m1_value, integer_pair,
    lookup_selector, nonzero_sign_bits, sign_bits,
};
pub(crate) use decode::{block_scale, dequant_byte_bf16x2};
mod launch;

pub use launch::check_matrix;
use launch::launch_config;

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

    /// `y[row]` for the row of the calling warp.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            x.len() >= k,
            packed.len() * 2 >= n * k,
            scales.len() * 16 >= n * k,
            y.len() >= n
        )
    )]
    pub fn gemv_nvfp4_reference(
        x: &[Bf16],
        packed: &[u8],
        scales: &[u8],
        global: f32,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        reference_body(x, packed, scales, global, n, k, &mut y);
    }

    /// `gemv_nvfp4_reference` launched with programmatic dependent launch: the same body.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            x.len() >= k,
            packed.len() * 2 >= n * k,
            scales.len() * 16 >= n * k,
            y.len() >= n
        )
    )]
    #[programmatic_dependent_launch]
    pub fn gemv_nvfp4_reference_pdl(
        x: &[Bf16],
        packed: &[u8],
        scales: &[u8],
        global: f32,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        reference_body(x, packed, scales, global, n, k, &mut y);
    }

    /// The body of `gemv_nvfp4_reference` and its twin: waits first ([PDL contract](crate::pdl)),
    /// lets the kernel after it start once its row's products are added. A lane loads
    /// [`GROUPS_AHEAD`] groups (`c`, `c + 32`, ...), their scales and `x` words, then adds them in
    /// that order; the groups left over (fewer than `GROUPS_AHEAD` a lane) one at a time.
    #[inline(always)]
    fn reference_body(
        x: &[Bf16],
        packed: &[u8],
        scales: &[u8],
        global: f32,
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
        // SAFETY: the host launcher refuses an `x` off a 16-byte boundary, a `packed` off a
        // 4-byte boundary and a `k` that is not a multiple of 16, so the row starts at byte
        // row k / 2, a multiple of 8, and every 16-byte word of `x` and 4-byte group read below
        // is aligned. Group `c < groups` of the row ends at byte row k / 2 + 4 (c + 1) <= n k / 2
        // <= packed.len(), its scale is byte row k / 16 + c / 2 < n k / 16 <= scales.len(), and
        // word `c` of `x` ends at 8 (c + 1) <= k <= x.len() (launch contract).
        let (x_words, row_groups, row_scales) = unsafe {
            (
                x.as_ptr().cast::<U32x4>(),
                packed.as_ptr().add(row * (k / 2)).cast::<u32>(),
                scales.as_ptr().add(row * (k / BLOCK_VALUES)),
            )
        };
        let mut acc = 0.0f32;
        let mut c = lane;
        while c + 32 * (GROUPS_AHEAD - 1) < groups {
            let mut w = [0u32; GROUPS_AHEAD];
            let mut s = [0u8; GROUPS_AHEAD];
            let mut xv = [U32x4::splat(0); GROUPS_AHEAD];
            let mut i = 0usize;
            while i < GROUPS_AHEAD {
                crate::pdl::unroll!();
                let g = c + 32 * i;
                // SAFETY: g <= c + 32 (GROUPS_AHEAD - 1) < groups, see above.
                unsafe {
                    w[i] = *row_groups.add(g);
                    s[i] = *row_scales.add(g / 2);
                    xv[i] = *x_words.add(g);
                }
                i += 1;
            }
            let mut i = 0usize;
            while i < GROUPS_AHEAD {
                crate::pdl::unroll!();
                acc = add_group(acc, &dequant_group(w[i], block_scale(s[i], global)), xv[i]);
                i += 1;
            }
            c += 32 * GROUPS_AHEAD;
        }
        while c < groups {
            // SAFETY: c < groups, see above.
            let (wv, sv, xv) =
                unsafe { (*row_groups.add(c), *row_scales.add(c / 2), *x_words.add(c)) };
            acc = add_group(acc, &dequant_group(wv, block_scale(sv, global)), xv);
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
    /// row's `x` word, in `gemv_nvfp4_reference`'s order for every row. `x` comes through shared
    /// memory as in `gemv_rows` (a stage of [`STAGE_WORDS`] words of each row; a lane adds its
    /// groups `base + lane`, then `base + lane + 32`); a warp's two groups and their scales are
    /// loaded before the stage is copied, so their latency overlaps it. The loops over rows run
    /// to [`MAX_ROWS`] and skip the rows past `m`; a warp whose row is past `n` still copies and
    /// meets every barrier.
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
    pub fn gemv_nvfp4_rows(
        x: &[Bf16],
        packed: &[u8],
        scales: &[u8],
        global: f32,
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        rows_body(x, packed, scales, global, m, n, k, &mut y);
    }

    /// `gemv_nvfp4_rows` launched with programmatic dependent launch: the same body.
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
    pub fn gemv_nvfp4_rows_pdl(
        x: &[Bf16],
        packed: &[u8],
        scales: &[u8],
        global: f32,
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        rows_body(x, packed, scales, global, m, n, k, &mut y);
    }

    /// The body of `gemv_nvfp4_rows` and its twin: waits first ([PDL contract](crate::pdl)), lets
    /// the kernel after it start once every stage is added.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn rows_body(
        x: &[Bf16],
        packed: &[u8],
        scales: &[u8],
        global: f32,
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
        // SAFETY: the host launcher refuses an `x` off a 16-byte boundary, a `packed` off a
        // 4-byte boundary and a `k` that is not a multiple of 16, so every word and group read
        // below is aligned. Word `c < groups` of row `r < m` of `x` ends at r k + 8 (c + 1) <=
        // m k <= x.len(); for an active row, its groups end at row k / 2 + k / 2 <= n k / 2 <=
        // packed.len() and its scales at row k / 16 + k / 16 <= n k / 16 <= scales.len()
        // (launch contract). A warp past `n` points at row 0, inside both too (the host refuses
        // `n` 0), and never adds what it reads there.
        let (x_words, row_groups, row_scales) = unsafe {
            let first = if active { row } else { 0 };
            (
                x.as_ptr().cast::<U32x4>(),
                packed.as_ptr().add(first * (k / 2)).cast::<u32>(),
                scales.as_ptr().add(first * (k / BLOCK_VALUES)),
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
            // SAFETY: i0, i1 < groups, so the reads are inside `packed` and `scales`, see above.
            let (w0, w1, s0, s1) = unsafe {
                (
                    *row_groups.add(i0),
                    *row_groups.add(i1),
                    *row_scales.add(i0 / 2),
                    *row_scales.add(i1 / 2),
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
            let (d0, d1) = (
                dequant_group(w0, block_scale(s0, global)),
                dequant_group(w1, block_scale(s1, global)),
            );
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

/// An NVFP4 matrix on the device, as the kernels take it: the packed values, the block scales and
/// the global scale.
#[derive(Clone, Copy)]
pub struct Nvfp4Weight<'a> {
    /// `[n][k / 2]` bytes, two E2M1 values a byte, the first in the low nibble.
    pub packed: &'a DeviceBuffer<u8>,
    /// `[n][k / 16]` E4M3 block scales.
    pub scales: &'a DeviceBuffer<u8>,
    /// The FP32 global scale.
    pub global: f32,
}

/// The NVFP4 GEMV kernels, loaded on a device.
pub struct GemvNvfp4Kernels {
    module: kernels::LoadedModule,
    pdl: bool,
}

impl GemvNvfp4Kernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module, pdl: false })
    }

    /// Launches the PDL entries (`gemv_nvfp4_reference_pdl`, `gemv_nvfp4_rows_pdl`) from now on
    /// when `on`, the plain ones when off (the default).
    pub fn set_pdl(&mut self, on: bool) {
        self.pdl = on;
    }

    /// `y = w . x` for one row: `w` is the `[n][k]` NVFP4 matrix, `x` has `k` values and `y` `n`.
    /// Each output has the bits `gemv_reference` gives on the dequantized matrix. Asynchronous:
    /// ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), nothing launched, as [`check_matrix`] refuses the
    /// matrix, and when `x` does not start on a 16-byte boundary, holds fewer than `k` values,
    /// or `y` fewer than `n`.
    pub fn reference(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        w: Nvfp4Weight<'_>,
        n: usize,
        k: usize,
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        const KERNEL: &str = "gemv_nvfp4_reference";
        let config = launch_config(KERNEL, (x, 1), w, (n, k), y)?;
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: KERNEL,
            detail,
        };
        crate::pdl::launch_entry!(
            self.module,
            self.pdl,
            config,
            launch_error,
            [prepare_gemv_nvfp4_reference, gemv_nvfp4_reference],
            [prepare_gemv_nvfp4_reference_pdl, gemv_nvfp4_reference_pdl],
            stream,
            (x, w.packed, w.scales, w.global, n as u64, k as u64, y,)
        )
    }

    /// `y = x . w^T` for `m` rows of activations, `1 <= m <=` [`MAX_ROWS`]: `w` is the `[n][k]`
    /// NVFP4 matrix, `x` is `m x k` and `y` `m x n`, row-major. Every row's output has the bits
    /// [`reference`](Self::reference) gives that row alone. Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]) as [`reference`](Self::reference) is, and when `m` is
    /// 0 or above [`MAX_ROWS`] or a buffer is shorter than it needs (`x`: `m · k`, `y`: `m · n`).
    #[allow(clippy::too_many_arguments)]
    pub fn rows(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        w: Nvfp4Weight<'_>,
        m: usize,
        n: usize,
        k: usize,
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        const KERNEL: &str = "gemv_nvfp4_rows";
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: KERNEL,
            detail,
        };
        if m == 0 || m > MAX_ROWS {
            return Err(launch_error(format!(
                "m is {m}; it must be between 1 and {MAX_ROWS}"
            )));
        }
        let config = launch_config(KERNEL, (x, m), w, (n, k), y)?;
        crate::pdl::launch_entry!(
            self.module,
            self.pdl,
            config,
            launch_error,
            [prepare_gemv_nvfp4_rows, gemv_nvfp4_rows],
            [prepare_gemv_nvfp4_rows_pdl, gemv_nvfp4_rows_pdl],
            stream,
            (
                x, w.packed, w.scales, w.global, m as u64, n as u64, k as u64, y,
            )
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
