//! The decode GEMV: `y = w . x` for one row of activations, with `w` of `n x k` (a weight stored
//! `[out, in]`, row-major, as the checkpoint holds it), `x` of `k` values and `y` of `n`. BF16 in,
//! FP32 accumulation, BF16 out, one rounding per output. Decode reads every weight once per
//! token and does almost no arithmetic on it, so this is the kernel that sets decode speed: it
//! is held against the memory's streaming ceiling, not against a FLOP rate.
//!
//! Two kernels, with the same arithmetic:
//!
//! - [`gemv_reference`](GemvKernels::reference), written to be read: one warp per output row.
//!   Lane `l` of the warp walks the row in 16-byte words (eight BF16 values) `l`, `l + 32`,
//!   `l + 64`, ..., takes one word at a time and adds its eight products to its accumulator
//!   one after the other; the 32 accumulators are then added by a butterfly (xor 16, 8, 4, 2, 1)
//!   and lane 0 rounds the sum to BF16 and writes it.
//! - [`gemv_fast`](GemvKernels::fast): **the same additions in the same order and the same
//!   butterfly**, so its output is bit for bit the reference's. It only changes when memory is
//!   asked for: each lane issues four independent 16-byte loads of the weight (and of `x`)
//!   before it uses any, so a warp has 2 KiB of weight requests in flight by construction
//!   instead of leaving the overlap to the compiler. Neither the order nor the rounding of a
//!   sum depends on when a value arrived. On the day it was measured this bought nothing
//!   (`docs/kernels.md`: both kernels stream at about 96% of the day's ceiling), the reference
//!   already having enough warps in flight to hide the latency.
//!
//! Eight rows per 256-thread block in both: block `b` computes rows `8 b ..`, warp `w` of the
//! block the row `8 b + w`. A row past `n` is not computed (its whole warp stops, which cannot
//! split a warp).
//!
//! Accumulation depth, for the error bound of an output (`bounds::dot_output`): see
//! [`accumulation_depth`].

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::vector::U32x4;
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract, thread, warp};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::Bf16;
use crate::registry::ModuleInfo;

/// Threads in a block: the kernels' `block = (256, 1, 1)`, kept equal by hand (the attribute
/// takes literals).
pub const BLOCK_THREADS: u32 = 256;

/// Output rows one block computes: one per warp.
pub const ROWS_PER_BLOCK: usize = BLOCK_THREADS as usize / 32;

/// BF16 values in a 16-byte word.
const WORD_VALUES: usize = 8;

/// Bytes the weight and `x` must be aligned to: the kernels read them as 16-byte words.
pub const ALIGNMENT: u64 = 16;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "gemv",
    kernels: &["gemv_reference", "gemv_fast"],
};

/// The longest chain of rounded FP32 operations from a product to an output, for the bound
/// `bounds::dot_output`. A lane adds the products of its words one after the other: at most
/// `ceil(k / 8 / 32)` words of 8 products; then the butterfly adds five more times. A product
/// of two BF16 values is exact in FP32 (barring underflow), so only the additions round. The
/// same for both kernels, since they add in the same order.
pub fn accumulation_depth(k: usize) -> usize {
    (k / WORD_VALUES).div_ceil(32) * WORD_VALUES + 5
}

#[cuda_module]
mod kernels {
    use super::*;

    /// Adds the eight products of a weight word and the `x` word beside it to `acc`, in value
    /// order. The low half of a 32-bit lane is the earlier BF16 value (little endian), and a
    /// BF16 widens to FP32 by moving its bits to the top half. Both kernels add through this
    /// one function, which is what makes their order of additions the same.
    #[inline(always)]
    fn add_word(mut acc: f32, w: U32x4, x: U32x4) -> f32 {
        let (w, x) = (w.to_array(), x.to_array());
        let mut j = 0usize;
        while j < 4 {
            acc += f32::from_bits(w[j] << 16) * f32::from_bits(x[j] << 16);
            acc += f32::from_bits(w[j] & 0xffff_0000) * f32::from_bits(x[j] & 0xffff_0000);
            j += 1;
        }
        acc
    }

    /// The sum of the 32 lanes' values by a butterfly: every lane ends with the same sum.
    #[inline(always)]
    fn sum_over_warp(mut v: f32) -> f32 {
        v += warp::shuffle_xor_f32(v, 16);
        v += warp::shuffle_xor_f32(v, 8);
        v += warp::shuffle_xor_f32(v, 4);
        v += warp::shuffle_xor_f32(v, 2);
        v += warp::shuffle_xor_f32(v, 1);
        v
    }

    /// `y[row]` for the row of the calling warp: one 16-byte load at a time per lane.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (x.len() >= k, w.len() >= n * k, y.len() >= n)
    )]
    pub fn gemv_reference(x: &[Bf16], w: &[Bf16], n: u64, k: u64, mut y: DisjointSlice<Bf16>) {
        let row =
            thread::blockIdx_x() as usize * ROWS_PER_BLOCK + thread::threadIdx_x() as usize / 32;
        let lane = warp::lane_id() as usize;
        let (n, k) = (n as usize, k as usize);
        if row >= n {
            return;
        }
        let words = k / WORD_VALUES;
        // SAFETY: for both pointers, the host launcher refuses a buffer that is not 16-byte aligned
        // and a `k` that is not a multiple of 8, so every word read below starts on a 16-byte
        // boundary; row * k + k <= n * k <= w.len() and k <= x.len() (launch contract) keep
        // every word inside its buffer: word `c < words` of the row ends at row * k + 8 (c + 1)
        // <= row * k + k.
        let (x_words, w_words) = unsafe {
            (
                x.as_ptr().cast::<U32x4>(),
                w.as_ptr().add(row * k).cast::<U32x4>(),
            )
        };
        let mut acc = 0.0f32;
        let mut c = lane;
        while c < words {
            // SAFETY: c < words, see above.
            let (wv, xv) = unsafe { (*w_words.add(c), *x_words.add(c)) };
            acc = add_word(acc, wv, xv);
            c += 32;
        }
        let sum = sum_over_warp(acc);
        if lane == 0 {
            // SAFETY: row < n <= y.len() (launch contract); lane 0 of this row's warp is the
            // only thread that writes this row.
            unsafe { *y.get_unchecked_mut(row) = Bf16::from_f32(sum) };
        }
    }

    /// The same sums as [`gemv_reference`], with four 16-byte loads of the weight (and of `x`)
    /// in flight per lane: the lane's words `c`, `c + 32`, `c + 64`, `c + 96` are all loaded
    /// before the first is added, then added in that order, so the order of the additions is
    /// the reference's. The words left over (fewer than four) are taken one at a time.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (x.len() >= k, w.len() >= n * k, y.len() >= n)
    )]
    pub fn gemv_fast(x: &[Bf16], w: &[Bf16], n: u64, k: u64, mut y: DisjointSlice<Bf16>) {
        let row =
            thread::blockIdx_x() as usize * ROWS_PER_BLOCK + thread::threadIdx_x() as usize / 32;
        let lane = warp::lane_id() as usize;
        let (n, k) = (n as usize, k as usize);
        if row >= n {
            return;
        }
        let words = k / WORD_VALUES;
        // SAFETY: for both pointers, as in `gemv_reference`.
        let (x_words, w_words) = unsafe {
            (
                x.as_ptr().cast::<U32x4>(),
                w.as_ptr().add(row * k).cast::<U32x4>(),
            )
        };
        let mut acc = 0.0f32;
        let mut c = lane;
        // Four words a round: none of the eight loads depends on another.
        while c + 96 < words {
            // SAFETY: c + 96 < words, so the four words c, c + 32, c + 64, c + 96 are inside the
            // row (see `gemv_reference`).
            let (w0, w1, w2, w3, x0, x1, x2, x3) = unsafe {
                (
                    *w_words.add(c),
                    *w_words.add(c + 32),
                    *w_words.add(c + 64),
                    *w_words.add(c + 96),
                    *x_words.add(c),
                    *x_words.add(c + 32),
                    *x_words.add(c + 64),
                    *x_words.add(c + 96),
                )
            };
            acc = add_word(acc, w0, x0);
            acc = add_word(acc, w1, x1);
            acc = add_word(acc, w2, x2);
            acc = add_word(acc, w3, x3);
            c += 128;
        }
        // At most three words are left.
        while c < words {
            // SAFETY: c < words.
            let (wv, xv) = unsafe { (*w_words.add(c), *x_words.add(c)) };
            acc = add_word(acc, wv, xv);
            c += 32;
        }
        let sum = sum_over_warp(acc);
        if lane == 0 {
            // SAFETY: row < n <= y.len() (launch contract); lane 0 of this row's warp is the
            // only thread that writes this row.
            unsafe { *y.get_unchecked_mut(row) = Bf16::from_f32(sum) };
        }
    }
}

/// The GEMV kernels, loaded on a device.
pub struct GemvKernels {
    module: kernels::LoadedModule,
}

impl GemvKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// `y = w . x` with the readable kernel, one load at a time per lane: `w` is `n x k`
    /// (one row per output), `x` has `k` values and `y` `n`. Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]) when `k` is zero or not a multiple of 8, `x` or `w`
    /// does not start on a 16-byte boundary (the kernels read 16-byte words; the arena's
    /// regions are 256-byte aligned), `n` is too big for one grid, or a buffer is shorter than
    /// it needs (`x`: `k`, `w`: `n * k`, `y`: `n`). With `n` zero nothing is launched.
    pub fn reference(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        w: &DeviceBuffer<Bf16>,
        n: usize,
        k: usize,
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        let Some(config) = launch_config("gemv_reference", x, w, n, k, y)? else {
            return Ok(());
        };
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "gemv_reference",
            detail,
        };
        let prepared = self
            .module
            .prepare_gemv_reference(config)
            .map_err(|e| launch_error(e.to_string()))?;
        self.module
            .gemv_reference(stream, &prepared, x, w, n as u64, k as u64, y)
            .map_err(|e| launch_error(e.to_string()))
    }

    /// The same product and the same bits as [`reference`](Self::reference), with four loads in
    /// flight per lane, under the same contract.
    pub fn fast(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        w: &DeviceBuffer<Bf16>,
        n: usize,
        k: usize,
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        let Some(config) = launch_config("gemv_fast", x, w, n, k, y)? else {
            return Ok(());
        };
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "gemv_fast",
            detail,
        };
        let prepared = self
            .module
            .prepare_gemv_fast(config)
            .map_err(|e| launch_error(e.to_string()))?;
        self.module
            .gemv_fast(stream, &prepared, x, w, n as u64, k as u64, y)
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

/// Checks the contract shared by both kernels and returns the launch configuration, `None`
/// when `n` is zero (nothing to compute).
fn launch_config(
    kernel: &'static str,
    x: &DeviceBuffer<Bf16>,
    w: &DeviceBuffer<Bf16>,
    n: usize,
    k: usize,
    y: &DeviceBuffer<Bf16>,
) -> Result<Option<LaunchConfig1D>, GpuError> {
    let launch_error = |detail: String| GpuError::KernelLaunch { kernel, detail };
    if k == 0 || !k.is_multiple_of(WORD_VALUES) {
        return Err(launch_error(format!(
            "k is {k}; it must be a non-zero multiple of 8"
        )));
    }
    let weight_values = n
        .checked_mul(k)
        .ok_or_else(|| launch_error(format!("{n} x {k} values overflow")))?;
    for (name, have, need) in [
        ("x", x.len(), k),
        ("w", w.len(), weight_values),
        ("y", y.len(), n),
    ] {
        if have < need {
            return Err(launch_error(format!(
                "{name} holds {have} values; it needs {need}"
            )));
        }
    }
    for (name, address) in [("x", x.cu_deviceptr()), ("w", w.cu_deviceptr())] {
        if misaligned(address) {
            return Err(launch_error(format!(
                "{name} starts at an address that is not a multiple of {ALIGNMENT}"
            )));
        }
    }
    if n == 0 {
        return Ok(None);
    }
    let blocks = u32::try_from(n.div_ceil(ROWS_PER_BLOCK))
        .map_err(|_| launch_error(format!("{n} rows do not fit one grid")))?;
    Ok(Some(LaunchConfig1D::new(blocks, BLOCK_THREADS, 0)))
}

/// True when a device address is not on a 16-byte boundary.
fn misaligned(address: u64) -> bool {
    !address.is_multiple_of(ALIGNMENT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_depth_counts_a_lanes_additions_and_the_butterfly() {
        // k 4096: 512 words, 16 a lane, 8 products each, plus 5 levels.
        assert_eq!(accumulation_depth(4096), 16 * 8 + 5);
        assert_eq!(accumulation_depth(12_288), 48 * 8 + 5);
        // k 4104: 513 words, so lane 0 takes a 17th.
        assert_eq!(accumulation_depth(4104), 17 * 8 + 5);
        // One word: lane 0 adds 8 products, the butterfly 5 more.
        assert_eq!(accumulation_depth(8), 8 + 5);
    }

    #[test]
    fn addresses_off_a_16_byte_boundary_are_misaligned() {
        assert!(!misaligned(0x7000_0000_0100));
        assert!(misaligned(0x7000_0000_0102));
        assert!(misaligned(0x7000_0000_0108));
    }
}
