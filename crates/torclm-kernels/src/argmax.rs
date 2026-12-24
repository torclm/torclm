//! The greedy choice on the device (0.7.0): for each row of logits, the index of its largest
//! value, ties to the lowest index, as the host's `greedy::argmax_lowest_id` and `torch.argmax`
//! resolve them. A verify step (speculative decoding) and a plain greedy step read back one
//! `u32` a row instead of a row of 151,936 logits.
//!
//! One block of 1,024 threads per row. Thread `t` walks values `t`, `t + 1024`, ... of its row in
//! order and keeps the first largest it meets (strictly greater displaces); the 32 lanes of a warp
//! are combined by a butterfly, then the 32 warps in order, each combination keeping the larger
//! value and, on a tie, the lower index. Selection is exact (no arithmetic on the values), so the
//! result is the CPU's whatever the order of the combinations.
//!
//! **A row that is not finite is flagged, never chosen from.** The host refuses a row holding a
//! NaN or an infinity, naming the first such index; the kernel writes [`NOT_FINITE`] `|` the
//! lowest such index instead of a choice, and [`decode`] turns it back into that refusal. A value
//! `x` is finite when `x - x == 0` (a NaN or an infinity gives NaN), with no bit test.
//!
//! Two input types, one kernel each, sharing the reduction: BF16 rows (`lm_head`'s logits, the
//! engine's) and FP32 rows (a drafter's or a check's). Each has its `_pdl` twin (it runs on the
//! decode path, inside the decode graphs).

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_contract,
    programmatic_dependent_launch, thread, warp,
};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::Bf16;
use crate::registry::ModuleInfo;

/// Threads in a block: the kernels' `block = (1024, 1, 1)`, kept equal by hand. 32 warps.
pub const BLOCK_THREADS: u32 = 1024;

/// Warps in a block: one partial choice each in shared memory.
const WARPS: usize = BLOCK_THREADS as usize / 32;

/// The flag bit of an output word: the row held a NaN or an infinity, and the low 31 bits are
/// the lowest index of one. A row is at most `2^31 - 1` values wide (refused otherwise), so a
/// choice never has this bit.
pub const NOT_FINITE: u32 = 1 << 31;

/// No index: the start of the search for a non-finite value (none found).
const NONE: u32 = u32::MAX;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "argmax",
    kernels: &[
        "argmax_rows",
        "argmax_rows_pdl",
        "argmax_rows_f32",
        "argmax_rows_f32_pdl",
    ],
};

/// What an output word says: the chosen index, or `Err(index)` of the row's first non-finite
/// value.
pub fn decode(word: u32) -> Result<u32, u32> {
    if word & NOT_FINITE == 0 {
        Ok(word)
    } else {
        Err(word & !NOT_FINITE)
    }
}

/// The kernels' rule on the CPU, the readable reference: the word for one row (non-empty, below
/// `2^31` values).
pub fn reference(row: &[f32]) -> u32 {
    if let Some(bad) = row.iter().position(|x| !x.is_finite()) {
        return NOT_FINITE | bad as u32;
    }
    let mut best = 0;
    for (i, &x) in row.iter().enumerate().skip(1) {
        if x > row[best] {
            best = i;
        }
    }
    best as u32
}

#[cuda_module]
mod kernels {
    use super::*;

    /// One block per row of `vocab` BF16 values of `x`: writes the row's word to `out[row]`.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (1024, 1, 1),
        requires = (x.len() >= rows * vocab, out.len() >= rows)
    )]
    pub fn argmax_rows(x: &[Bf16], vocab: u64, rows: u64, mut out: DisjointSlice<u32>) {
        crate::pdl::wait();
        let (best, at, bad) = scan_bf16(x, vocab, rows);
        finish(best, at, bad, rows, &mut out);
    }

    /// `argmax_rows` launched with programmatic dependent launch: the same body.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (1024, 1, 1),
        requires = (x.len() >= rows * vocab, out.len() >= rows)
    )]
    #[programmatic_dependent_launch]
    pub fn argmax_rows_pdl(x: &[Bf16], vocab: u64, rows: u64, mut out: DisjointSlice<u32>) {
        crate::pdl::wait();
        let (best, at, bad) = scan_bf16(x, vocab, rows);
        finish(best, at, bad, rows, &mut out);
    }

    /// One block per row of `vocab` FP32 values of `x`: writes the row's word to `out[row]`.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (1024, 1, 1),
        requires = (x.len() >= rows * vocab, out.len() >= rows)
    )]
    pub fn argmax_rows_f32(x: &[f32], vocab: u64, rows: u64, mut out: DisjointSlice<u32>) {
        crate::pdl::wait();
        let (best, at, bad) = scan_f32(x, vocab, rows);
        finish(best, at, bad, rows, &mut out);
    }

    /// `argmax_rows_f32` launched with programmatic dependent launch: the same body.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (1024, 1, 1),
        requires = (x.len() >= rows * vocab, out.len() >= rows)
    )]
    #[programmatic_dependent_launch]
    pub fn argmax_rows_f32_pdl(x: &[f32], vocab: u64, rows: u64, mut out: DisjointSlice<u32>) {
        crate::pdl::wait();
        let (best, at, bad) = scan_f32(x, vocab, rows);
        finish(best, at, bad, rows, &mut out);
    }

    /// The thread's part of its block's row of BF16 values: the first largest value it meets and
    /// its index, and the lowest index of a non-finite value (`NONE` if none). A block past the
    /// rows scans nothing.
    #[inline(always)]
    fn scan_bf16(x: &[Bf16], vocab: u64, rows: u64) -> (f32, u32, u32) {
        let row = thread::blockIdx_x() as u64;
        let (mut best, mut at, mut bad) = (f32::NEG_INFINITY, NONE, NONE);
        if row >= rows {
            return (best, at, bad);
        }
        let base = (row * vocab) as usize;
        let mut j = thread::threadIdx_x() as usize;
        while j < vocab as usize {
            // SAFETY: row < rows and j < vocab, so base + j < rows * vocab <= x.len() (launch
            // contract).
            let v = unsafe { x.get_unchecked(base + j) }.to_f32();
            keep(v, j as u32, &mut best, &mut at, &mut bad);
            j += BLOCK_THREADS as usize;
        }
        (best, at, bad)
    }

    /// [`scan_bf16`] over FP32 values.
    #[inline(always)]
    fn scan_f32(x: &[f32], vocab: u64, rows: u64) -> (f32, u32, u32) {
        let row = thread::blockIdx_x() as u64;
        let (mut best, mut at, mut bad) = (f32::NEG_INFINITY, NONE, NONE);
        if row >= rows {
            return (best, at, bad);
        }
        let base = (row * vocab) as usize;
        let mut j = thread::threadIdx_x() as usize;
        while j < vocab as usize {
            // SAFETY: as in `scan_bf16`.
            let v = unsafe { *x.get_unchecked(base + j) };
            keep(v, j as u32, &mut best, &mut at, &mut bad);
            j += BLOCK_THREADS as usize;
        }
        (best, at, bad)
    }

    /// One value met at index `j` (indices met in increasing order): a non-finite value lowers
    /// `bad` once; a finite one displaces the best only when strictly greater (or when none is
    /// kept yet), so the first of equal values stays.
    #[inline(always)]
    fn keep(v: f32, j: u32, best: &mut f32, at: &mut u32, bad: &mut u32) {
        #[allow(clippy::eq_op)]
        let finite = v - v == 0.0;
        if !finite {
            if j < *bad {
                *bad = j;
            }
        } else if *at == NONE || v > *best {
            *best = v;
            *at = j;
        }
    }

    /// Whether `(v, i)` beats `(w, j)`: a kept value beats none, a larger value beats a smaller
    /// one, and of equal values the lower index wins.
    #[inline(always)]
    fn beats(v: f32, i: u32, w: f32, j: u32) -> bool {
        if i == NONE {
            return false;
        }
        j == NONE || v > w || (v == w && i < j)
    }

    /// Combines the block's threads (a butterfly in each warp, then the warps in order) and
    /// thread 0 writes the row's word. Every thread of the block reaches the barrier (a block
    /// past the rows brings empty parts and writes nothing).
    #[inline(always)]
    fn finish(mut best: f32, mut at: u32, mut bad: u32, rows: u64, out: &mut DisjointSlice<u32>) {
        /// One partial choice per warp: its value, its index, its lowest non-finite index.
        static mut WARP_BEST: SharedArray<f32, WARPS> = SharedArray::UNINIT;
        static mut WARP_AT: SharedArray<u32, WARPS> = SharedArray::UNINIT;
        static mut WARP_BAD: SharedArray<u32, WARPS> = SharedArray::UNINIT;

        let mut lanes = 16u32;
        while lanes > 0 {
            let other_best = warp::shuffle_xor_f32(best, lanes);
            let other_at = warp::shuffle_xor(at, lanes);
            let other_bad = warp::shuffle_xor(bad, lanes);
            if beats(other_best, other_at, best, at) {
                best = other_best;
                at = other_at;
            }
            if other_bad < bad {
                bad = other_bad;
            }
            lanes /= 2;
        }
        let tid = thread::threadIdx_x() as usize;
        if warp::lane_id() == 0 {
            // SAFETY: tid < 1024 (the exact block of the launch contract), so tid / 32 < WARPS;
            // one lane per warp writes its own slots, and the barrier below orders them before
            // any read.
            unsafe {
                WARP_BEST[tid / 32] = best;
                WARP_AT[tid / 32] = at;
                WARP_BAD[tid / 32] = bad;
            }
        }
        thread::sync_threads();
        crate::pdl::trigger(crate::pdl::TRIGGER_ROWS);
        let row = thread::blockIdx_x() as u64;
        if tid != 0 || row >= rows {
            return;
        }
        let (mut best, mut at, mut bad) = (f32::NEG_INFINITY, NONE, NONE);
        let mut w = 0usize;
        while w < WARPS {
            // SAFETY: w < WARPS; every slot was written before the barrier, none after.
            let (v, i, b) = unsafe { (WARP_BEST[w], WARP_AT[w], WARP_BAD[w]) };
            if beats(v, i, best, at) {
                best = v;
                at = i;
            }
            if b < bad {
                bad = b;
            }
            w += 1;
        }
        let word = if bad != NONE { NOT_FINITE | bad } else { at };
        // SAFETY: row < rows <= out.len() (launch contract); one thread of one block writes it.
        unsafe { *out.get_unchecked_mut(row as usize) = word };
    }
}

/// The argmax kernels, loaded on a device.
pub struct ArgmaxKernels {
    module: kernels::LoadedModule,
    pdl: bool,
}

impl ArgmaxKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module, pdl: false })
    }

    /// Launches the PDL entries from now on when `on`, the plain ones when off (the default).
    pub fn set_pdl(&mut self, on: bool) {
        self.pdl = on;
    }

    /// Writes to `out[r]` the word of row `r` of `x` (`rows` rows of `vocab` BF16 values): its
    /// largest value's index, ties to the lowest, or [`NOT_FINITE`] `|` its first non-finite
    /// value's index ([`decode`]). Asynchronous: ordered on `stream`. Refused
    /// ([`GpuError::KernelLaunch`]) when `vocab` is 0 or not below `2^31`, `x` holds fewer than
    /// `rows · vocab` values or `out` fewer than `rows`. No rows launches nothing.
    pub fn argmax_rows(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        rows: usize,
        vocab: usize,
        out: &mut DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "argmax_rows",
            detail,
        };
        let Some(blocks) = check(rows, vocab, x.len(), out.len()).map_err(launch_error)? else {
            return Ok(());
        };
        let config = LaunchConfig1D::new(blocks, BLOCK_THREADS, 0);
        crate::pdl::launch_entry!(
            self.module,
            self.pdl,
            config,
            launch_error,
            [prepare_argmax_rows, argmax_rows],
            [prepare_argmax_rows_pdl, argmax_rows_pdl],
            stream,
            (x, vocab as u64, rows as u64, out)
        )
    }

    /// [`argmax_rows`](Self::argmax_rows) over FP32 rows. Refused as it.
    pub fn argmax_rows_f32(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        rows: usize,
        vocab: usize,
        out: &mut DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "argmax_rows_f32",
            detail,
        };
        let Some(blocks) = check(rows, vocab, x.len(), out.len()).map_err(launch_error)? else {
            return Ok(());
        };
        let config = LaunchConfig1D::new(blocks, BLOCK_THREADS, 0);
        crate::pdl::launch_entry!(
            self.module,
            self.pdl,
            config,
            launch_error,
            [prepare_argmax_rows_f32, argmax_rows_f32],
            [prepare_argmax_rows_f32_pdl, argmax_rows_f32_pdl],
            stream,
            (x, vocab as u64, rows as u64, out)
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

/// The launch checks, pure: the grid's blocks (`None` for no rows), or why the launch is
/// refused (a zero or too wide row, a short input or output, too many rows for one grid).
pub fn check(
    rows: usize,
    vocab: usize,
    x_len: usize,
    out_len: usize,
) -> Result<Option<u32>, String> {
    if vocab == 0 || vocab >= NOT_FINITE as usize {
        return Err(format!(
            "rows of {vocab} values; a row holds 1 to {} values",
            NOT_FINITE - 1
        ));
    }
    let needed = rows
        .checked_mul(vocab)
        .ok_or_else(|| format!("{rows} rows of {vocab} values overflow"))?;
    if x_len < needed {
        return Err(format!(
            "x holds {x_len} values; {rows} rows of {vocab} need {needed}"
        ));
    }
    if out_len < rows {
        return Err(format!(
            "out holds {out_len} words; {rows} rows need {rows}"
        ));
    }
    if rows == 0 {
        return Ok(None);
    }
    u32::try_from(rows)
        .map(Some)
        .map_err(|_| format!("{rows} rows do not fit one grid"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_takes_the_lowest_of_equal_values() {
        assert_eq!(reference(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(reference(&[-1.0, -1.0]), 0);
        assert_eq!(reference(&[0.0, -0.0]), 0);
        assert_eq!(reference(&[-0.0, 0.0]), 0);
        assert_eq!(reference(&[f32::MIN, f32::MAX]), 1);
    }

    #[test]
    fn reference_flags_the_first_non_finite_value() {
        assert_eq!(reference(&[1.0, f32::NAN, f32::INFINITY]), NOT_FINITE | 1);
        assert_eq!(reference(&[f32::NEG_INFINITY, 2.0]), NOT_FINITE);
        assert_eq!(decode(reference(&[1.0, f32::NAN])), Err(1));
        assert_eq!(decode(reference(&[1.0, 2.0])), Ok(1));
    }

    #[test]
    fn launch_checks_refuse_bad_sizes() {
        assert_eq!(check(0, 10, 0, 0), Ok(None));
        assert_eq!(check(2, 10, 20, 2), Ok(Some(2)));
        assert!(check(1, 0, 10, 1).is_err());
        assert!(check(1, NOT_FINITE as usize, usize::MAX, 1).is_err());
        assert!(check(2, 10, 19, 2).is_err());
        assert!(check(2, 10, 20, 1).is_err());
        assert!(check(usize::MAX, 2, usize::MAX, usize::MAX).is_err());
    }
}
