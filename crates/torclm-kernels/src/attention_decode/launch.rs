//! The host side of the decode kernels: loading them, and checking and launching a call.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use super::{
    DECODE_GROUP, HEADS_PER_BLOCK, INFO, MERGE_THREADS, PARTIAL, SPLIT, SPLIT_THREADS, kernels,
};
use crate::Bf16;
use crate::attention_prefill::check_launch;
use crate::paged::{PagedRows, RowSet};

/// Launches of at most this many (row, split) pairs give each query head a split block of its
/// own (one head a block); larger ones give a block 4 heads, which read each key and value once
/// for the 4. Only the work's spread changes: each head's arithmetic is the same either way, so
/// its bits are.
pub const ONE_HEAD_WORK: usize = 4;

/// Query heads a split block computes for a group of `group_rows` rows cut into `splits` splits:
/// 1 when `group_rows x splits` is at most [`ONE_HEAD_WORK`], else [`HEADS_PER_BLOCK`]. With
/// little work the 4-head blocks leave most of the GPU idle (8 blocks for one row at a short
/// context); with more, one-head blocks read each key and value 4 times and run slower (M4a S3
/// measured both: one row at 4,096 positions, 8 splits, is slower on one-head blocks).
pub fn heads_per_block(group_rows: usize, splits: usize) -> usize {
    if group_rows.saturating_mul(splits) <= ONE_HEAD_WORK {
        1
    } else {
        HEADS_PER_BLOCK
    }
}

/// The split-K decode attention kernels, loaded on a device.
pub struct AttentionDecodeKernels {
    module: kernels::LoadedModule,
}

impl AttentionDecodeKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// Attention for the decode rows of `rows`, written to their rows of `out` (the other rows
    /// are left as they are), as [`AttentionPrefillKernels::attention`](
    /// crate::attention_prefill::AttentionPrefillKernels::attention) describes the buffers. The
    /// rows go in groups of [`DECODE_GROUP`], each a split launch then a merge launch through
    /// `scratch`, which must hold [`scratch_len`]`(heads, head_dim, n)` values for `n` at least
    /// `paged.positions_end()`. Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, as the prefill launcher
    /// refuses, and when the scratch is too short for the longest context of `paged`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        stream: &CudaStream,
        q: &DeviceBuffer<Bf16>,
        k_cache: &DeviceBuffer<Bf16>,
        v_cache: &DeviceBuffer<Bf16>,
        paged: &PagedRows,
        rows: &RowSet,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        scale: f32,
        scratch: &mut DeviceBuffer<f32>,
        out: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        let fail = |detail: String| GpuError::KernelLaunch {
            kernel: "attention_decode_split",
            detail,
        };
        check_launch(
            (q, k_cache, v_cache, &*out),
            paged,
            rows,
            (heads, kv_heads, head_dim, scale),
        )
        .map_err(fail)?;
        if rows.is_empty() {
            return Ok(());
        }
        let splits = paged.positions_end().div_ceil(SPLIT);
        let per_split = DECODE_GROUP * heads * PARTIAL;
        let max_splits = scratch.len() / per_split;
        if splits > max_splits {
            return Err(fail(format!(
                "the scratch holds {} values, {} are needed for a context of {}",
                scratch.len(),
                splits * per_split,
                paged.positions_end()
            )));
        }
        let grid = |a: usize, b: usize| {
            a.checked_mul(b)
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| fail(format!("a grid of {a} x {b} blocks")))
        };
        // The largest split grid, a group of DECODE_GROUP rows at 4 heads a block or at one.
        grid(DECODE_GROUP * heads, splits)?;
        grid(DECODE_GROUP, heads)?;
        let mut first = 0usize;
        while first < rows.len() {
            let group_rows = (rows.len() - first).min(DECODE_GROUP);
            let hpb = heads_per_block(group_rows, splits);
            let blocks = grid(
                group_rows * kv_heads * (heads / kv_heads).div_ceil(hpb),
                splits,
            )?;
            let config = LaunchConfig1D::new(blocks, SPLIT_THREADS, 0);
            let prepared = self
                .module
                .prepare_attention_decode_split(config)
                .map_err(|e| fail(e.to_string()))?;
            crate::launches::record();
            self.module
                .attention_decode_split(
                    stream,
                    &prepared,
                    q,
                    k_cache,
                    v_cache,
                    paged.positions(),
                    paged.seq(),
                    paged.tables(),
                    rows.rows(),
                    first as u64,
                    group_rows as u64,
                    paged.len() as u64,
                    heads as u64,
                    kv_heads as u64,
                    head_dim as u64,
                    paged.table_width() as u64,
                    paged.pool_blocks() as u64,
                    splits as u64,
                    max_splits as u64,
                    hpb as u64,
                    scale,
                    &mut *scratch,
                )
                .map_err(|e| fail(e.to_string()))?;
            let config = LaunchConfig1D::new((group_rows * heads) as u32, MERGE_THREADS, 0);
            let merge_fail = |detail: String| GpuError::KernelLaunch {
                kernel: "attention_decode_merge",
                detail,
            };
            let prepared = self
                .module
                .prepare_attention_decode_merge(config)
                .map_err(|e| merge_fail(e.to_string()))?;
            crate::launches::record();
            self.module
                .attention_decode_merge(
                    stream,
                    &prepared,
                    paged.positions(),
                    rows.rows(),
                    first as u64,
                    group_rows as u64,
                    paged.len() as u64,
                    heads as u64,
                    head_dim as u64,
                    max_splits as u64,
                    &*scratch,
                    &mut *out,
                )
                .map_err(|e| merge_fail(e.to_string()))?;
            first += group_rows;
        }
        Ok(())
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
