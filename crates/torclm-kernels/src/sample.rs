//! The sampler on the device (0.9.0 W7): for each row of BF16 logits, the id the host sampler
//! (`torclm_engine::sample`) draws for the same settings, seed and position, or a word saying
//! the host must decide the row. Only one `u32` a row crosses to the host.
//!
//! **The promise: 0.8.0's ids, bound zero.** The host draws by an exponential race keyed by
//! Philox (seed, position, id) over the candidates of top-k, the temperature softmax in `f64`
//! and top-p. The kernel finds the same candidates exactly (a selection: no arithmetic decides
//! membership but the bins, whose only role is to bound a superset), then computes the softmax,
//! the nucleus cut and the race in `f64` with the same formulas. Its `exp` and `ln` (libdevice)
//! may differ from the host's by an ulp or two, and it adds in a tree where the host adds in
//! sequence; so every decision those differences could flip (the cut's sum near `top_p`, two
//! race times within [`select::RACE_MARGIN`]) is left to the host: the kernel writes
//! [`FALLBACK`] `|` the reason, and the engine copies that row's logits and runs the host
//! sampler. A fallback costs time, never an id. The margins are in `docs/kernels.md`, "The
//! sampler".
//!
//! **One block of 1,024 threads a row**, in passes over the row (thread `t` reads values `t`,
//! `t + 1024`, ...):
//!
//! 1. the largest value (ties to the lowest id) and the first non-finite one: a non-finite row
//!    falls back (the host names the index), temperature 0 is that argmax;
//! 2. a histogram of [`select::BINS`] bins of the values' distance to the largest, 1/32 of a
//!    logit wide; the smallest prefix of bins that surely holds the top `k` (by counts) or the
//!    nucleus (by the bins' mass bounds, [`select::mass_bounds`]) is the gathered set: a prefix
//!    of the greedy order ([`select`]), at most `limit` ids or the row falls back;
//! 3. the set's keys gathered into shared memory and sorted (bitonic), highest first; top-k keeps
//!    the first `k`. Outside the set, the nucleus's remaining mass is added in FP32 terms with a
//!    bound on their error ([`select::rest_error`]), which widens the cut's margin;
//! 4. the `f64` phase, two candidates a thread: `e_i = exp((v_i - max) / t)`, the total (over the
//!    top-k, or the whole row for the nucleus), the cut at the first prefix sum reaching
//!    `top_p · total`, and the race `-ln(u_i) / (e_i / total)` over the kept ids.
//!
//! Rows the host must sample anyway (penalties, log-probabilities, forced ids, captured logits,
//! and rows with neither top-k nor top-p, whose race runs over the whole vocabulary) carry
//! [`select::FLAG_HOST`] and cost one word.

mod block;
pub mod draw;
mod model;
mod row;
pub mod select;

pub use model::{Fault, Plan, model, model_with, plan, race, uniform_with};

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract, thread};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::Bf16;
use crate::registry::ModuleInfo;
use select::{CAPACITY, PARAM_WORDS};

/// Threads in a block: the kernel's `block = (1024, 1, 1)`, kept equal by hand. Two bins and two
/// candidates a thread.
pub const BLOCK_THREADS: u32 = 1024;

/// Warps in a block.
const WARPS: usize = BLOCK_THREADS as usize / 32;

/// The flag bit of an output word: the host decides this row, and the low bits say why
/// ([`Fallback`]). An id never has it (a row is below `2^31` values).
pub const FALLBACK: u32 = 1 << 31;

/// Why the host decides a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Fallback {
    /// The row asked for it ([`select::FLAG_HOST`]).
    Host = 1,
    /// A value is not finite (the host names the first).
    NotFinite = 2,
    /// Neither top-k nor top-p: the race runs over the whole row.
    Full = 3,
    /// More candidates than the limit.
    Limit = 4,
    /// The bins could not bound the nucleus inside the gathered set.
    Exhausted = 5,
    /// The nucleus's cut is within its margin.
    Cut = 6,
    /// The race's two earliest times are within its margin.
    Tie = 7,
}

impl Fallback {
    /// The reason of a fallback word's low bits.
    pub fn of(word: u32) -> Option<Fallback> {
        if word & FALLBACK == 0 {
            return None;
        }
        Some(match word & !FALLBACK {
            1 => Fallback::Host,
            2 => Fallback::NotFinite,
            3 => Fallback::Full,
            4 => Fallback::Limit,
            5 => Fallback::Exhausted,
            6 => Fallback::Cut,
            _ => Fallback::Tie,
        })
    }

    /// The word.
    pub fn word(self) -> u32 {
        FALLBACK | self as u32
    }
}

/// What an output word says: the id drawn, or why the host decides the row.
pub fn decode(word: u32) -> Result<u32, Fallback> {
    match Fallback::of(word) {
        None => Ok(word),
        Some(why) => Err(why),
    }
}

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "sample",
    kernels: &["sample_rows"],
};

#[cuda_module]
mod kernels {
    use super::*;

    /// One block per row of `vocab` BF16 values of `x`, its parameters at `params[row * 8..]`:
    /// writes the row's word to `out[row]` (the module's documentation).
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (1024, 1, 1),
        requires = (
            x.len() >= rows * vocab,
            params.len() >= rows * 8,
            out.len() >= rows,
            limit <= 2048
        )
    )]
    pub fn sample_rows(
        x: &[Bf16],
        vocab: u64,
        rows: u64,
        params: &[u32],
        limit: u64,
        mut out: DisjointSlice<u32>,
    ) {
        let row = thread::blockIdx_x() as u64;
        if row >= rows {
            return;
        }
        let word = row::sample_row(x, vocab as usize, row as usize, params, limit as usize);
        if thread::threadIdx_x() == 0 {
            // SAFETY: row < rows <= out.len() (launch contract); one thread of one block writes.
            unsafe { *out.get_unchecked_mut(row as usize) = word };
        }
    }
}

/// The sampler kernel, loaded on a device.
pub struct SampleKernels {
    module: kernels::LoadedModule,
}

impl SampleKernels {
    /// Loads the kernel compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// Writes to `out[r]` the word of row `r` of `x` (`rows` rows of `vocab` BF16 values) under
    /// the parameters `params[r * 8..]` ([`Params::words`]), with at most `limit` candidates:
    /// the id drawn, or [`FALLBACK`] `|` why ([`decode`]). Asynchronous: ordered on `stream`.
    /// Refused ([`GpuError::KernelLaunch`]) when `vocab` is 0 or not below `2^31`, `x`, `params`
    /// or `out` is short, or `limit` is above [`CAPACITY`]. No rows launches nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_rows(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        rows: usize,
        vocab: usize,
        params: &DeviceBuffer<u32>,
        limit: usize,
        out: &mut DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "sample_rows",
            detail,
        };
        let Some(blocks) =
            check(rows, vocab, x.len(), params.len(), limit, out.len()).map_err(launch_error)?
        else {
            return Ok(());
        };
        let config = LaunchConfig1D::new(blocks, BLOCK_THREADS, 0);
        let prepared = self
            .module
            .prepare_sample_rows(config)
            .map_err(|e| launch_error(e.to_string()))?;
        crate::launches::record();
        self.module
            .sample_rows(
                stream,
                &prepared,
                x,
                vocab as u64,
                rows as u64,
                params,
                limit as u64,
                out,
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

/// The launch checks, pure: the grid's blocks (`None` for no rows), or why the launch is
/// refused.
pub fn check(
    rows: usize,
    vocab: usize,
    x_len: usize,
    params_len: usize,
    limit: usize,
    out_len: usize,
) -> Result<Option<u32>, String> {
    if vocab == 0 || vocab >= FALLBACK as usize {
        return Err(format!(
            "rows of {vocab} values; a row holds 1 to {} values",
            FALLBACK - 1
        ));
    }
    if limit > CAPACITY {
        return Err(format!("a limit of {limit} candidates; at most {CAPACITY}"));
    }
    let needed = rows
        .checked_mul(vocab)
        .ok_or_else(|| format!("{rows} rows of {vocab} values overflow"))?;
    if x_len < needed {
        return Err(format!(
            "x holds {x_len} values; {rows} rows of {vocab} need {needed}"
        ));
    }
    if params_len < rows.saturating_mul(PARAM_WORDS) {
        return Err(format!(
            "params hold {params_len} words; {rows} rows need {}",
            rows.saturating_mul(PARAM_WORDS)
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
    fn launch_checks_refuse_bad_shapes() {
        assert_eq!(check(0, 10, 0, 0, 64, 0), Ok(None));
        assert_eq!(check(2, 10, 20, 16, 2048, 2), Ok(Some(2)));
        assert!(check(2, 0, 20, 16, 64, 2).is_err());
        assert!(check(2, 10, 19, 16, 64, 2).is_err());
        assert!(check(2, 10, 20, 15, 64, 2).is_err());
        assert!(check(2, 10, 20, 16, 64, 1).is_err());
        assert!(check(2, 10, 20, 16, 2049, 2).is_err());
    }

    #[test]
    fn words_decode() {
        assert_eq!(decode(17), Ok(17));
        for why in [
            Fallback::Host,
            Fallback::NotFinite,
            Fallback::Full,
            Fallback::Limit,
            Fallback::Exhausted,
            Fallback::Cut,
            Fallback::Tie,
        ] {
            assert_eq!(decode(why.word()), Err(why));
        }
    }
}
