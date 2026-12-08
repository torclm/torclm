//! The reference attention kernel: causal grouped-query attention with a two-pass softmax.
//!
//! For each token (a row) and each query head, the kernel reads the query vector and every key
//! and value the token may see: positions `0` to the token's own position, in the KV cache of
//! the head's key/value group (`heads / kv_heads` query heads share one). The cache is the paged
//! pool: position `p` of the row's request is in slot `tables[seq][p / 16] * 16 + p % 16`
//! ([`crate::paged`]), so the keys are found through the request's block table; the arithmetic
//! does not depend on where they are. It computes
//!
//! ```text
//! score[p] = (q . k[p]) * scale        for p = 0..=position
//! out      = sum_p exp(score[p] - max) * v[p]  /  sum_p exp(score[p] - max)
//! ```
//!
//! This is the plain softmax, written in two passes so that nothing grows with the context:
//! pass 1 finds the largest score, pass 2 adds up `exp(score - max)` (the weights) and the
//! weighted values. Subtracting the maximum keeps `exp` from overflowing, however large a score
//! is. The scores are not stored: pass 2 computes each one again, which costs a second dot
//! product per key and needs only a few bytes of shared memory for any context length.
//!
//! Scores, weights and sums stay in FP32 (design note, section 3). The model's eager attention
//! rounds the scores to BF16 first; TorcLM does not copy that rounding, so the two differ by
//! the BF16 steps of the scores, and the tolerance of the oracle comparison accounts for it.
//!
//! One block per (row, query head) with 128 threads: thread `d` owns dimension `d` of the
//! head, so a dot product is one product per thread and a block reduction. The same kernel
//! serves prefill (many rows, positions `first..first + n`) and decode (one row).
//!
//! Accumulation depth, for the score error bound (`bounds::attention`): [`SCORE_DEPTH`].

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, launch_contract, thread, warp};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use crate::Bf16;
use crate::paged::{BLOCK_SIZE, PagedRows};
use crate::registry::ModuleInfo;

/// Threads in a block, and the head size the kernel supports: one thread per dimension. The
/// kernel's `block = (128, 1, 1)`, kept equal by hand.
pub const HEAD_DIM: usize = 128;

/// The longest chain of rounded FP32 operations in one score: the product, the 5 levels of the
/// butterfly over a warp's 32 lanes, the 3 additions of the 4 warp sums in order, and the
/// multiplication by `scale`. The scale is an `f32` the caller also gives the float64
/// reference (as `f64::from`), so there is no further rounding of the scale itself.
pub const SCORE_DEPTH: usize = 1 + 5 + 3 + 1;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "attention",
    kernels: &["attention_reference"],
};

#[cuda_module]
mod kernels {
    use super::*;

    /// Block `b` is query head `b % heads` of row `b / heads`. Row `r` is at position
    /// `positions[r]` of sequence `seq[r]` and attends to its keys `0..=positions[r]` of
    /// key/value head `head / (heads / kv_heads)`, position `p` in slot `tables[seq[r] *
    /// table_width + p / 16] * 16 + p % 16` of the pool; the caches are `[slot][kv_head][128]`
    /// for `pool_blocks * 16` slots. Writes row `r`, head `h` of `out` (`[row][head][128]`),
    /// thread `d` writing value `d`, rounded to BF16 once.
    ///
    /// A row whose sequence has no table, whose position is past its table's width, or whose
    /// table holds an entry it reads that is not a block of the pool writes nothing (the CPU
    /// refuses them first, and a launch contract cannot see device memory); all of it is checked
    /// before the two passes. So does anything the kernel cannot
    /// serve: a head size other than 128, or `heads` not a multiple of `kv_heads`. Every thread
    /// of a block reads the same indices and takes the same early exit, so the barriers below are
    /// reached by all of them or by none.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            q.len() >= rows * heads * head_dim,
            k_cache.len() >= pool_blocks * 16 * kv_heads * head_dim,
            v_cache.len() >= pool_blocks * 16 * kv_heads * head_dim,
            out.len() >= rows * heads * head_dim
        )
    )]
    pub fn attention_reference(
        q: &[Bf16],
        k_cache: &[Bf16],
        v_cache: &[Bf16],
        positions: &[u32],
        seq: &[u32],
        tables: &[u32],
        rows: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        table_width: u64,
        pool_blocks: u64,
        scale: f32,
        mut out: DisjointSlice<Bf16>,
    ) {
        /// The four warp sums of a score, twice: iteration `n` of the loops below uses half
        /// `n % 2`, so one barrier per score is enough (a thread that has passed the barrier of
        /// score `n + 1` cannot still be reading half `n % 2` of score `n`).
        static mut WARP_SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;

        let (rows, heads, kv_heads) = (rows as usize, heads as usize, kv_heads as usize);
        if head_dim != 128 || heads == 0 || kv_heads == 0 || heads % kv_heads != 0 {
            return;
        }
        let block = thread::blockIdx_x() as usize;
        let (row, head) = (block / heads, block % heads);
        if row >= rows || row >= positions.len() || row >= seq.len() {
            return;
        }
        // SAFETY: row < positions.len() and row < seq.len(), checked just above.
        let (position, sequence) = unsafe {
            (
                *positions.get_unchecked(row) as usize,
                *seq.get_unchecked(row) as usize,
            )
        };
        // The row's table is entries `first..first + width` of the matrix; it reads entries
        // `first..=first + position / 16`. Checked in this order, nothing can overflow:
        // sequence < tables.len() / width, so first + width <= tables.len().
        let width = table_width as usize;
        if width == 0 || sequence >= tables.len() / width || position / BLOCK_SIZE >= width {
            return;
        }
        let first = sequence * width;
        // Every entry the row reads is a block of the pool, checked before the loops so their
        // bodies stay M2's: the same arithmetic in the same order, only the address differs.
        let mut b = 0usize;
        while b <= position / BLOCK_SIZE {
            // SAFETY: b <= position / 16 < width, so first + b < first + width <= tables.len()
            // (checked above).
            if u64::from(unsafe { *tables.get_unchecked(first + b) }) >= pool_blocks {
                return;
            }
            b += 1;
        }
        let context = position + 1;
        let d = thread::threadIdx_x() as usize;
        let kv = head / (heads / kv_heads);
        // SAFETY: row < rows, head < heads and d < 128, so the index is below rows * heads * 128
        // = rows * heads * head_dim <= q.len() (launch contract).
        let query = unsafe { q.get_unchecked((row * heads + head) * 128 + d) }.to_f32();

        let mut max = f32::NEG_INFINITY;
        let mut total = 0.0f32;
        let mut acc = 0.0f32;
        let mut n = 0usize; // scores computed so far, over both passes
        let mut pass = 0;
        while pass < 2 {
            let mut p = 0usize;
            while p < context {
                // SAFETY: p <= position, so p / 16 < width and first + p / 16 < first + width <=
                // tables.len() (checked above).
                let entry = unsafe { *tables.get_unchecked(first + p / BLOCK_SIZE) } as usize;
                let slot = entry * BLOCK_SIZE + p % BLOCK_SIZE;
                // SAFETY: the entry is below pool_blocks (checked before the passes; no one writes
                // the tables during a launch), so slot < pool_blocks * 16, and kv < kv_heads: the
                // index is below pool_blocks * 16 * kv_heads * 128 <= k_cache.len() (launch
                // contract).
                let key =
                    unsafe { k_cache.get_unchecked((slot * kv_heads + kv) * 128 + d) }.to_f32();
                // The score: one product per thread, a butterfly over the lanes of each warp,
                // the four warp sums added in order (every thread gets the same value).
                let warp_sum = warp::reduce_sum_f32(query * key);
                if warp::lane_id() == 0 {
                    // SAFETY: d < 128, so d / 32 < 4 and (n % 2) * 4 + d / 32 < 8; one lane per
                    // warp writes its own slot, and the barrier below orders it before any read.
                    unsafe { WARP_SUMS[(n % 2) * 4 + d / 32] = warp_sum };
                }
                thread::sync_threads();
                // SAFETY: indices below 8; the four slots of this half were written before the
                // barrier, and the next write to this half is after the barrier of score n + 1.
                let dot = unsafe {
                    WARP_SUMS[(n % 2) * 4]
                        + WARP_SUMS[(n % 2) * 4 + 1]
                        + WARP_SUMS[(n % 2) * 4 + 2]
                        + WARP_SUMS[(n % 2) * 4 + 3]
                };
                let score = dot * scale;
                n += 1;
                if pass == 0 {
                    if score > max {
                        max = score;
                    }
                } else {
                    let weight = (score - max).exp();
                    // SAFETY: as for the key above, in `v_cache`.
                    let value =
                        unsafe { v_cache.get_unchecked((slot * kv_heads + kv) * 128 + d) }.to_f32();
                    total += weight;
                    acc += weight * value;
                }
                p += 1;
            }
            pass += 1;
        }
        // SAFETY: the index is below rows * heads * 128 <= out.len() (launch contract); only
        // this thread writes value `d` of row `row`, head `head`.
        unsafe {
            *out.get_unchecked_mut((row * heads + head) * 128 + d) = Bf16::from_f32(acc / total);
        }
    }
}

/// The attention kernel, loaded on a device.
pub struct AttentionKernels {
    module: kernels::LoadedModule,
}

impl AttentionKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// Attention for `rows` tokens. `q` and `out` are `[row][heads][128]`; the caches are the
    /// pool, `[slot][kv_heads][128]` for `paged.pool_blocks() * 16` slots; row `r` is at
    /// `paged`'s position `r` of its sequence and sees that sequence's positions `0..=p`, found
    /// through its block table, which must all be written already. `scale` multiplies each
    /// score (`1 / sqrt(128)` for the served model). Asynchronous: ordered on `stream`.
    ///
    /// The rows were checked when built ([`PagedRows`]); a row with a table entry outside the
    /// pool (possible only through the constructor that exists to test this) leaves its row of
    /// `out` unwritten.
    ///
    /// Refused ([`GpuError::KernelLaunch`]) when `head_dim` is not 128, `heads` is not a
    /// positive multiple of `kv_heads`, `scale` is not finite, `paged` does not hold `rows`
    /// rows, or a buffer is shorter than the sizes above need.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        stream: &CudaStream,
        q: &DeviceBuffer<Bf16>,
        k_cache: &DeviceBuffer<Bf16>,
        v_cache: &DeviceBuffer<Bf16>,
        paged: &PagedRows,
        rows: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        scale: f32,
        out: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        let launch_error = |detail: String| GpuError::KernelLaunch {
            kernel: "attention_reference",
            detail,
        };
        if head_dim != HEAD_DIM {
            return Err(launch_error(format!(
                "head_dim {head_dim}: only {HEAD_DIM} is supported"
            )));
        }
        if kv_heads == 0 || heads == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(launch_error(format!(
                "{heads} heads are not a positive multiple of {kv_heads} key/value heads"
            )));
        }
        if !scale.is_finite() {
            return Err(launch_error(format!("scale {scale} is not finite")));
        }
        if paged.len() != rows {
            return Err(launch_error(format!(
                "{} paged rows for {rows} rows",
                paged.len()
            )));
        }
        let size = |a: usize, b: usize| {
            a.checked_mul(b)
                .and_then(|x| x.checked_mul(head_dim))
                .ok_or_else(|| launch_error(format!("{a} x {b} x {head_dim} overflows")))
        };
        let slots = paged
            .pool_blocks()
            .checked_mul(BLOCK_SIZE)
            .ok_or_else(|| launch_error(format!("{} blocks overflow", paged.pool_blocks())))?;
        let need_q = size(rows, heads)?;
        let need_cache = size(slots, kv_heads)?;
        for (what, have, need) in [
            ("q", q.len(), need_q),
            ("out", out.len(), need_q),
            ("k_cache", k_cache.len(), need_cache),
            ("v_cache", v_cache.len(), need_cache),
        ] {
            if have < need {
                return Err(launch_error(format!(
                    "{what} holds {have} values, {need} are needed"
                )));
            }
        }
        let blocks = rows
            .checked_mul(heads)
            .and_then(|b| u32::try_from(b).ok())
            .ok_or_else(|| {
                launch_error(format!("{rows} rows of {heads} heads do not fit one grid"))
            })?;
        if blocks == 0 {
            return Ok(());
        }
        let config = LaunchConfig1D::new(blocks, HEAD_DIM as u32, 0);
        let prepared = self
            .module
            .prepare_attention_reference(config)
            .map_err(|e| launch_error(e.to_string()))?;
        crate::launches::record();
        self.module
            .attention_reference(
                stream,
                &prepared,
                q,
                k_cache,
                v_cache,
                paged.positions(),
                paged.seq(),
                paged.tables(),
                rows as u64,
                heads as u64,
                kv_heads as u64,
                head_dim as u64,
                paged.table_width() as u64,
                paged.pool_blocks() as u64,
                scale,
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
