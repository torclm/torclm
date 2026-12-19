//! The decode GEMV: `y = w . x` for one row of activations, with `w` of `n x k` (a weight stored
//! `[out, in]`, row-major, as the checkpoint holds it), `x` of `k` values and `y` of `n`. BF16 in,
//! FP32 accumulation, BF16 out, one rounding per output. Decode reads every weight once per
//! token and does almost no arithmetic on it, so this is the kernel that sets decode speed: it
//! is held against the memory's streaming ceiling, not against a FLOP rate.
//!
//! One kernel, [`gemv_reference`](GemvKernels::reference), written to be read: one warp per
//! output row, eight rows per 256-thread block (block `b` computes rows `8 b ..`, warp `w` of
//! the block the row `8 b + w`; a row past `n` stops its whole warp, which cannot split a warp).
//! Lane `l` of the warp walks the row in 16-byte words (eight BF16 values) `l`, `l + 32`,
//! `l + 64`, ..., takes one word at a time and adds its eight products to its accumulator one
//! after the other; the 32 accumulators are then added by a butterfly (xor 16, 8, 4, 2, 1) and
//! lane 0 rounds the sum to BF16 and writes it.
//!
//! M2 has no faster GEMV: this one already streams at about 95% of the day's ceiling, and a
//! variant with four loads in flight per lane measured the same (`docs/kernels.md`).
//!
//! A second kernel, [`gemv_rows`](GemvKernels::rows), serves small decode batches (`m` from 1 to
//! [`MAX_ROWS`] rows of activations, `y` of `m x n`): the same warp per weight row and the same
//! walk, but each weight word, read once, is applied to the `m` rows of `x`, each row in its own
//! accumulator. **Per row, the order of additions is the reference's, operation for operation**:
//! lane `l` adds the eight products of words `l`, `l + 32`, ... in value order into row `r`'s
//! accumulator (the same `add_word`), then the same butterfly (the same `sum_over_warp`) adds the
//! 32 lanes, and the sum is rounded to BF16 once. So every row's output has the bits
//! `gemv_reference` gives that row alone: a decode row's result does not depend on how many rows
//! share its step (`gemv_rows_equals_gemv`). The weight is the cost and is read once for all the
//! rows, which is what the tensor-core GEMM's small configuration paid for in streaming speed.
//! `x` reaches the warps through shared memory, 64 words of each row at a time, so the eight
//! warps of a block read each `x` word from memory once between them.
//!
//! Accumulation depth, for the error bound of an output (`bounds::dot_output`), the same for both
//! kernels: see [`accumulation_depth`].
//!
//! The PDL twins (`gemv_reference_pdl`, `gemv_rows_pdl`) ask the L2 for the start of the block's
//! weight rows before their wait ([`prefetch`](crate::prefetch)); the computation is the same.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::tma::TmaDescriptor;
use cuda_device::vector::U32x4;
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_contract,
    programmatic_dependent_launch, thread, warp,
};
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
    kernels: &[
        "gemv_reference",
        "gemv_rows",
        "gemv_reference_pdl",
        "gemv_rows_pdl",
    ],
};

/// The most rows of activations `gemv_rows` takes: a decode batch the tensor-core GEMM's small
/// configuration took before it (`gemm_mma::SMALL_MAX_ROWS`). The kernel keeps one accumulator a
/// row in registers, so this is a constant of the kernel (its loops over rows run to it).
pub const MAX_ROWS: usize = 16;

/// 16-byte words of each row of `x` a stage of `gemv_rows` holds: two a lane.
pub const STAGE_WORDS: usize = 64;

/// The stage in 32-bit words: [`MAX_ROWS`] rows of [`STAGE_WORDS`] 16-byte words (16 KiB).
pub(crate) const STAGE_U32: usize = MAX_ROWS * STAGE_WORDS * 4;

/// The longest chain of rounded FP32 operations from a product to an output, for the bound
/// `bounds::dot_output`. A lane adds the products of its words one after the other: at most
/// `ceil(k / 8 / 32)` words of 8 products; then the butterfly adds five more times. A product
/// of two BF16 values is exact in FP32 (barring underflow), so only the additions round.
pub fn accumulation_depth(k: usize) -> usize {
    (k / WORD_VALUES).div_ceil(32) * WORD_VALUES + 5
}

/// The sum of the 32 lanes' values by a butterfly (xor 16, 8, 4, 2, 1): every lane ends with the
/// same sum. Shared with the FP8 GEMV (`gemv_fp8`), whose bits depend on this order too.
#[inline(always)]
pub(crate) fn sum_over_warp(mut v: f32) -> f32 {
    v += warp::shuffle_xor_f32(v, 16);
    v += warp::shuffle_xor_f32(v, 8);
    v += warp::shuffle_xor_f32(v, 4);
    v += warp::shuffle_xor_f32(v, 2);
    v += warp::shuffle_xor_f32(v, 1);
    v
}

#[cuda_module]
mod kernels {
    use super::*;

    /// Adds the eight products of a weight word and the `x` word beside it to `acc`, in value
    /// order. The low half of a 32-bit lane is the earlier BF16 value (little endian), and a
    /// BF16 widens to FP32 by moving its bits to the top half. The order of additions is
    /// the one this function and the loop in the kernel give, and `lane_order_sum` in the checks
    /// models it on the CPU.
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

    /// `y[row]` for the row of the calling warp: one 16-byte load at a time per lane.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (x.len() >= k, w.len() >= n * k, y.len() >= n)
    )]
    pub fn gemv_reference(x: &[Bf16], w: &[Bf16], n: u64, k: u64, mut y: DisjointSlice<Bf16>) {
        reference_body(x, w, n, k, &mut y);
    }

    /// `gemv_reference` launched with programmatic dependent launch: the same body, after the
    /// L2 prefetch of the block's weight rows through `w_map`, the map of `w`
    /// ([`prefetch`](crate::prefetch)).
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (x.len() >= k, w.len() >= n * k, y.len() >= n)
    )]
    #[programmatic_dependent_launch]
    pub fn gemv_reference_pdl(
        #[grid_constant] w_map: &TmaDescriptor,
        x: &[Bf16],
        w: &[Bf16],
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        crate::prefetch::weight_rows(w_map);
        reference_body(x, w, n, k, &mut y);
    }

    /// The body of `gemv_reference` and its twin: waits first ([PDL contract](crate::pdl)), lets the kernel after it start once its row's products are added.
    #[inline(always)]
    fn reference_body(x: &[Bf16], w: &[Bf16], n: u64, k: u64, y: &mut DisjointSlice<Bf16>) {
        crate::pdl::wait();
        let row =
            thread::blockIdx_x() as usize * ROWS_PER_BLOCK + thread::threadIdx_x() as usize / 32;
        let lane = warp::lane_id() as usize;
        let (n, k) = (n as usize, k as usize);
        if row >= n {
            return;
        }
        let words = k / WORD_VALUES;
        // SAFETY: for both pointers, the host launcher refuses a buffer that is not 16-byte
        // aligned and a `k` that is not a multiple of 8, so every word read below starts on a
        // 16-byte boundary. row * k + k <= n * k <= w.len() and k <= x.len() (launch contract)
        // keep every word inside its buffer: word `c < words` of the row ends at
        // row * k + 8 (c + 1) <= row * k + k. (A typed `U32x4` view of the buffer was the
        // alternative: it needs `AnyBitPattern` on a foreign type and every caller re-typing its
        // buffers; this cast, the host check and this line are the M2 choice.)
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
        crate::pdl::trigger(crate::pdl::TRIGGER_GEMV);
        let sum = sum_over_warp(acc);
        if lane == 0 {
            // SAFETY: row < n <= y.len() (launch contract); lane 0 of this row's warp is the
            // only thread that writes this row.
            unsafe { *y.get_unchecked_mut(row) = Bf16::from_f32(sum) };
        }
    }

    /// `y[r][row]` for every row `r < m` of `x` and the weight row of the calling warp: each
    /// weight word is loaded once and added into the `m` accumulators, each with its row's `x`
    /// word, in `gemv_reference`'s order for every row.
    ///
    /// `x` comes through shared memory, a stage of [`STAGE_WORDS`] words of each row at a time
    /// (words `base .. base + 64`, `base` a multiple of 64): the block copies the stage in, a
    /// barrier, each lane adds its two words of it (`base + lane`, then `base + lane + 32`, so its
    /// words still come in the order `lane`, `lane + 32`, ...), a barrier before the next stage
    /// overwrites it. The eight warps of a block share each `x` word, read once from memory for
    /// them all: read by every warp from the cache instead, the rows of a long `k` (the down
    /// projection's 12,288) no longer fit beside each other and the kernel fell to a third of the
    /// ceiling at 16 rows (`docs/kernels.md`). A warp's two weight words are loaded before the
    /// stage is copied, so their latency overlaps it.
    ///
    /// The loops over rows run to the constant [`MAX_ROWS`] (so the accumulators stay in
    /// registers) and skip the rows past `m`; `m` is one value for the whole grid, so no warp
    /// diverges on it. A warp whose row is past `n` still copies and meets every barrier.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (m <= 16, x.len() >= m * k, w.len() >= n * k, y.len() >= m * n)
    )]
    pub fn gemv_rows(x: &[Bf16], w: &[Bf16], m: u64, n: u64, k: u64, mut y: DisjointSlice<Bf16>) {
        rows_body(x, w, m, n, k, &mut y);
    }

    /// `gemv_rows` launched with programmatic dependent launch: the same body, after the L2
    /// prefetch of the block's weight rows, as `gemv_reference_pdl`.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (m <= 16, x.len() >= m * k, w.len() >= n * k, y.len() >= m * n)
    )]
    #[programmatic_dependent_launch]
    pub fn gemv_rows_pdl(
        #[grid_constant] w_map: &TmaDescriptor,
        x: &[Bf16],
        w: &[Bf16],
        m: u64,
        n: u64,
        k: u64,
        mut y: DisjointSlice<Bf16>,
    ) {
        crate::prefetch::weight_rows(w_map);
        rows_body(x, w, m, n, k, &mut y);
    }

    /// The body of `gemv_rows` and its twin: waits first ([PDL contract](crate::pdl)), lets the kernel after it start once every stage is added.
    #[inline(always)]
    fn rows_body(x: &[Bf16], w: &[Bf16], m: u64, n: u64, k: u64, y: &mut DisjointSlice<Bf16>) {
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
        let words = k / WORD_VALUES;
        let stage = core::ptr::addr_of_mut!(X_STAGE) as *mut U32x4;
        // SAFETY: the host launcher refuses a buffer off a 16-byte boundary and a `k` that is not
        // a multiple of 8, so every word read below is aligned. Word `c < words` of row `r < m`
        // of `x` ends at r * k + 8 (c + 1) <= m * k <= x.len(); for an active row, row * k + k
        // <= n * k <= w.len() keeps its weight words inside `w` (launch contract); a warp past
        // `n` points at row 0, inside `w` too (the host launches nothing when `n` is 0), and
        // never adds what it reads there.
        let (x_words, w_words) = unsafe {
            (
                x.as_ptr().cast::<U32x4>(),
                w.as_ptr()
                    .add(if active { row * k } else { 0 })
                    .cast::<U32x4>(),
            )
        };
        let mut acc = [0.0f32; MAX_ROWS];
        let mut base = 0usize;
        while base < words {
            let (c0, c1) = (base + lane, base + lane + 32);
            // A lane past the row's end (or a warp past `n`) loads word 0 of its row instead and
            // never adds it: a load on every path keeps the words in registers (a word chosen
            // between a load and a constant went through the stack, 16 bytes of local memory).
            // SAFETY: the index is below `words`, so the read is inside `w`, see above.
            let w0 = unsafe { *w_words.add(if c0 < words { c0 } else { 0 }) };
            // SAFETY: as for w0.
            let w1 = unsafe { *w_words.add(if c1 < words { c1 } else { 0 }) };
            // Entry r * 64 + j of the stage is word base + j of row r.
            let mut i = tid;
            while i < m * STAGE_WORDS {
                let (r, j) = (i / STAGE_WORDS, i % STAGE_WORDS);
                if base + j < words {
                    // SAFETY: i < m * 64 <= 16 * 64 entries of 16 bytes, the stage's size
                    // (STAGE_U32 words of 4 bytes, 16-byte aligned); r < m and base + j < words
                    // keep the read inside `x`, see above. Each entry is written by one thread,
                    // and the barrier at the end of the previous stage ended every read of it.
                    unsafe { *stage.add(i) = *x_words.add(r * words + base + j) };
                }
                i += BLOCK_THREADS as usize;
            }
            thread::sync_threads();
            if active {
                let mut r = 0usize;
                while r < MAX_ROWS {
                    if r < m {
                        if c0 < words {
                            // SAFETY: r < m <= 16 and lane < 32, an entry of the stage, written
                            // (c0 < words) before the barrier above.
                            let xv = unsafe { *stage.add(r * STAGE_WORDS + lane) };
                            acc[r] = add_word(acc[r], w0, xv);
                        }
                        if c1 < words {
                            // SAFETY: as above, with lane + 32 < 64.
                            let xv = unsafe { *stage.add(r * STAGE_WORDS + lane + 32) };
                            acc[r] = add_word(acc[r], w1, xv);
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
                let sum = sum_over_warp(acc[r]);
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

/// The GEMV kernels, loaded on a device.
pub struct GemvKernels {
    module: kernels::LoadedModule,
    pdl: bool,
}

impl GemvKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module, pdl: false })
    }

    /// Launches the PDL entries (`gemv_reference_pdl`, `gemv_rows_pdl`) from now on when `on`, the plain ones when off (the
    /// default).
    pub fn set_pdl(&mut self, on: bool) {
        self.pdl = on;
    }

    /// `y = w . x`, one load at a time per lane: `w` is `n x k`
    /// (one row per output), `x` has `k` values and `y` `n`. Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]) when `k` is zero or not a multiple of 8, `x` or `w`
    /// does not start on a 16-byte boundary (the kernel reads 16-byte words; the arena's
    /// regions are 256-byte aligned, but a hand-built `Region` viewed as BF16 can start on any
    /// 2-byte boundary, so this refusal is reachable), `n` is too big for one grid, or a buffer
    /// is shorter than it needs (`x`: `k`, `w`: `n * k`, `y`: `n`). With `n` zero nothing is
    /// launched.
    pub fn reference(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        w: &DeviceBuffer<Bf16>,
        n: usize,
        k: usize,
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        let Some(config) = launch_config("gemv_reference", (x, 1), w, n, k, y)? else {
            return Ok(());
        };
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "gemv_reference",
            detail,
        };
        crate::pdl::launch_entry!(
            self.module,
            self.pdl,
            config,
            launch_error,
            [prepare_gemv_reference, gemv_reference],
            [prepare_gemv_reference_pdl, gemv_reference_pdl],
            stream,
            (x, w, n as u64, k as u64, y,),
            prefetch(weight_map("gemv_reference", w, n, k))
        )
    }

    /// `y = x . w^T` for `m` rows of activations, `1 <= m <=` [`MAX_ROWS`]: `w` is `n x k`, `x`
    /// is `m x k` and `y` `m x n`, row-major. Every row's output has the bits
    /// [`reference`](Self::reference) gives that row alone. Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]) as [`reference`](Self::reference) is, and when `m` is
    /// 0 or above [`MAX_ROWS`] or a buffer is shorter than it needs (`x`: `m * k`, `w`: `n * k`,
    /// `y`: `m * n`). With `n` zero nothing is launched.
    #[allow(clippy::too_many_arguments)]
    pub fn rows(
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
            kernel: "gemv_rows",
            detail,
        };
        if m == 0 || m > MAX_ROWS {
            return Err(launch_error(format!(
                "m is {m}; it must be between 1 and {MAX_ROWS}"
            )));
        }
        let Some(config) = launch_config("gemv_rows", (x, m), w, n, k, y)? else {
            return Ok(());
        };
        crate::pdl::launch_entry!(
            self.module,
            self.pdl,
            config,
            launch_error,
            [prepare_gemv_rows, gemv_rows],
            [prepare_gemv_rows_pdl, gemv_rows_pdl],
            stream,
            (x, w, m as u64, n as u64, k as u64, y,),
            prefetch(weight_map("gemv_rows", w, n, k))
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

/// Checks the launch contract for `m` rows of `x` and returns the launch configuration, `None`
/// when `n` is zero (nothing to compute).
fn launch_config(
    kernel: &'static str,
    (x, m): (&DeviceBuffer<Bf16>, usize),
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
    let values = |a: usize, b: usize| {
        a.checked_mul(b)
            .ok_or_else(|| launch_error(format!("{a} x {b} values overflow")))
    };
    for (name, have, need) in [
        ("x", x.len(), values(m, k)?),
        ("w", w.len(), values(n, k)?),
        ("y", y.len(), values(m, n)?),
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

/// The tensor map of the PDL entries' prefetch: `w` as `n` rows of `k` BF16 values.
fn weight_map(
    kernel: &'static str,
    w: &DeviceBuffer<Bf16>,
    n: usize,
    k: usize,
) -> Result<TmaDescriptor, GpuError> {
    crate::prefetch::weight_map(kernel, w.cu_deviceptr(), n, k * size_of::<Bf16>())
}

/// True when a device address is not on a 16-byte boundary: the GEMV's refusal, and the
/// tensor-core GEMM's (`gemm_mma`), which copies 16-byte chunks.
pub(crate) fn misaligned(address: u64) -> bool {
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
    fn gemv_rows_takes_the_decode_batches_the_small_gemm_took() {
        // The route sends 2 to MAX_ROWS rows to `gemv_rows`, what went to `gemm_mma_small`.
        assert_eq!(MAX_ROWS, crate::gemm_mma::SMALL_MAX_ROWS);
    }

    #[test]
    fn addresses_off_a_16_byte_boundary_are_misaligned() {
        assert!(!misaligned(0x7000_0000_0100));
        assert!(misaligned(0x7000_0000_0102));
        assert!(misaligned(0x7000_0000_0108));
    }
}
