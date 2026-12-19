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

/// The split grid a decode launch runs for `needed` splits (`ceil(positions_end / 512)`, at
/// least 1): `needed` rounded up to a power of two, capped at `max_splits`, the splits the
/// scratch holds a row (80 at 40,960 positions, 256 at 131,072). A step's grid then takes one of
/// a few values (1, 2, 4, ..., `max_splits`), so a captured graph serves every context of its
/// bucket. Bit-neutral: a split past a row's position writes nothing, the merge reads only the
/// row's own `position / 512 + 1` splits, and [`heads_per_block`] changes how heads share a
/// block, not a head's arithmetic. A `needed` above `max_splits` gives `max_splits`, which
/// [`check_decode_grid`] then refuses.
pub fn split_bucket(needed: usize, max_splits: usize) -> usize {
    needed.max(1).next_power_of_two().min(max_splits)
}

/// The splits a scratch of `scratch_len` FP32 values holds a row, for `heads` query heads of
/// [`PARTIAL`]` - 2` values: `scratch_len / (DECODE_GROUP · heads · PARTIAL)` (0 for no heads).
pub fn max_splits(heads: usize, scratch_len: usize) -> usize {
    scratch_len
        .checked_div(DECODE_GROUP.saturating_mul(heads).saturating_mul(PARTIAL))
        .unwrap_or(0)
}

/// The first problem with a decode grid of `splits` splits for rows reaching `positions_end`
/// positions and a scratch of `max_splits` splits a row, if any: a grid that does not cover the
/// longest context (fewer than `ceil(positions_end / 512)` splits), or wider than the scratch.
/// Pure: the launchers run it before anything is launched, and a graph replay can run it on the
/// staged batch.
pub fn check_decode_grid(
    positions_end: usize,
    splits: usize,
    max_splits: usize,
) -> Result<(), String> {
    let needed = positions_end.div_ceil(SPLIT);
    if needed > max_splits {
        return Err(format!(
            "the scratch holds {max_splits} splits a row; a context of {positions_end} needs \
             {needed}"
        ));
    }
    if splits < needed.max(1) || splits > max_splits {
        return Err(format!(
            "a grid of {splits} splits for a context of {positions_end}: it must be {} to \
             {max_splits}",
            needed.max(1)
        ));
    }
    Ok(())
}

/// The split-K decode attention kernels, loaded on a device: over a BF16 pool, and over an FP8
/// one ([`AttentionDecodeKernels::attention_fp8`]).
pub struct AttentionDecodeKernels {
    module: kernels::LoadedModule,
    pub(super) fp8: super::fp8::Fp8Module,
    /// Whether the PDL entries are launched ([`set_pdl`](Self::set_pdl)).
    pub(super) pdl: bool,
}

/// The launch of one group's split kernel, BF16 or FP8: it writes the group's partial results
/// to the scratch it is given.
pub(super) type SplitLaunch<'a> =
    dyn FnMut(&SplitGroup, &mut DeviceBuffer<f32>) -> Result<(), GpuError> + 'a;

/// One group's split launch, as [`AttentionDecodeKernels::groups`] hands it to the split kernel's
/// launcher.
pub(super) struct SplitGroup {
    /// The launch's blocks: `group_rows · kv_heads · ceil(group / hpb) · splits`.
    pub(super) blocks: u32,
    /// The group's first entry of the row set.
    pub(super) first: usize,
    /// The group's rows, at most [`DECODE_GROUP`].
    pub(super) group_rows: usize,
    /// Splits of the longest context of the launch.
    pub(super) splits: usize,
    /// Splits the scratch holds a row.
    pub(super) max_splits: usize,
    /// Query heads a split block takes ([`heads_per_block`]).
    pub(super) hpb: usize,
}

impl AttentionDecodeKernels {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self {
            module,
            fp8: super::fp8::Fp8Module::load(ctx)?,
            pdl: false,
        })
    }

    /// Launches the PDL entries (`attention_decode_split_pdl`, `attention_decode_split_fp8_pdl`, `attention_decode_merge_pdl`) from now on when `on`, the plain ones when off (the
    /// default).
    pub fn set_pdl(&mut self, on: bool) {
        self.pdl = on;
    }

    /// Attention for the decode rows of `rows`, written to their rows of `out` (the other rows
    /// are left as they are), as [`AttentionPrefillKernels::attention`](
    /// crate::attention_prefill::AttentionPrefillKernels::attention) describes the buffers. The
    /// rows go in groups of [`DECODE_GROUP`], each a split launch then a merge launch through
    /// `scratch`, which must hold [`scratch_len`]`(heads, head_dim, n)` values for `n` at least
    /// `paged.positions_end()`. The split grid is `splits` wide: the engine passes
    /// [`split_bucket`] of the needed splits, so an eager step and a graph replay launch the same
    /// arguments; any grid from the needed splits up to the scratch's gives the same bits.
    /// Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, as the prefill launcher
    /// refuses, and when the scratch is too short for the longest context of `paged` or `splits`
    /// is outside it ([`check_decode_grid`]).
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
        splits: usize,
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
        self.groups(
            "attention_decode_split",
            stream,
            paged,
            rows,
            (heads, kv_heads, head_dim),
            (scratch, splits),
            out,
            &mut |group, scratch| {
                let config = LaunchConfig1D::new(group.blocks, SPLIT_THREADS, 0);
                crate::pdl::launch_entry!(
                    self.module,
                    self.pdl,
                    config,
                    fail,
                    [prepare_attention_decode_split, attention_decode_split],
                    [
                        prepare_attention_decode_split_pdl,
                        attention_decode_split_pdl
                    ],
                    stream,
                    (
                        q,
                        k_cache,
                        v_cache,
                        paged.positions(),
                        paged.seq(),
                        paged.tables(),
                        rows.rows(),
                        group.first as u64,
                        group.group_rows as u64,
                        paged.len() as u64,
                        heads as u64,
                        kv_heads as u64,
                        head_dim as u64,
                        paged.table_width() as u64,
                        paged.pool_blocks() as u64,
                        group.splits as u64,
                        group.max_splits as u64,
                        group.hpb as u64,
                        scale,
                        scratch,
                    )
                )
            },
        )
    }

    /// The groups of a launch whose sizes are checked, `kernel` its split kernel: refuses a scratch
    /// too short for the longest context of `paged`, a split grid of `splits` outside it
    /// ([`check_decode_grid`]) or a grid that does not fit, then for each group of up to
    /// [`DECODE_GROUP`] rows calls `split` (the split launch, BF16 or FP8, which writes the
    /// group's partial results to the scratch) and launches `attention_decode_merge` over them.
    /// Nothing is launched when a refusal comes first.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn groups(
        &self,
        kernel: &'static str,
        stream: &CudaStream,
        paged: &PagedRows,
        rows: &RowSet,
        (heads, kv_heads, head_dim): (usize, usize, usize),
        (scratch, splits): (&mut DeviceBuffer<f32>, usize),
        out: &mut DeviceBuffer<Bf16>,
        split: &mut SplitLaunch<'_>,
    ) -> Result<(), GpuError> {
        let fail = |detail: String| GpuError::KernelLaunch { kernel, detail };
        if rows.is_empty() {
            return Ok(());
        }
        let max_splits = max_splits(heads, scratch.len());
        check_decode_grid(paged.positions_end(), splits, max_splits).map_err(fail)?;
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
            let group = SplitGroup {
                blocks,
                first,
                group_rows,
                splits,
                max_splits,
                hpb,
            };
            split(&group, &mut *scratch)?;
            let config = LaunchConfig1D::new((group_rows * heads) as u32, MERGE_THREADS, 0);
            let merge_fail = |detail: String| GpuError::KernelLaunch {
                kernel: "attention_decode_merge",
                detail,
            };
            crate::pdl::launch_entry!(
                self.module,
                self.pdl,
                config,
                merge_fail,
                [prepare_attention_decode_merge, attention_decode_merge],
                [
                    prepare_attention_decode_merge_pdl,
                    attention_decode_merge_pdl
                ],
                stream,
                (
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
            )?;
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
