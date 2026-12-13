//! The host side of the prefill kernel: loading it, and checking and launching a call.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use super::{INFO, PrefillRows, THREADS, kernels};
use crate::Bf16;
use crate::attention::HEAD_DIM;
use crate::gemv::{ALIGNMENT, misaligned};
use crate::paged::{BLOCK_SIZE, PagedRows, RowSet};

/// The tiled prefill attention kernel, loaded on a device.
pub struct AttentionPrefillKernels {
    module: kernels::LoadedModule,
}

impl AttentionPrefillKernels {
    /// Loads the kernel compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// Attention for the prompt rows of `rows`, written to their rows of `out` (the other rows
    /// are left as they are). `q` and `out` are `[row][heads][128]` over all of `paged`'s rows,
    /// the caches are the pool, `[slot][kv_heads][128]` for `paged.pool_blocks() * 16` slots; a
    /// row at position `p` sees its request's positions `0..=p`, which must all be written already.
    /// `scale` multiplies each score. Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, when `head_dim` is not 128,
    /// `heads` is not a positive multiple of `kv_heads`, `scale` is not finite, `rows` was not
    /// checked against `paged`'s rows, a buffer is shorter than the sizes above need, `q` or a
    /// cache does not start on a 16-byte boundary, or the grid does not fit 32 bits.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        stream: &CudaStream,
        q: &DeviceBuffer<Bf16>,
        k_cache: &DeviceBuffer<Bf16>,
        v_cache: &DeviceBuffer<Bf16>,
        paged: &PagedRows,
        rows: &PrefillRows,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        scale: f32,
        out: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        let fail = |detail: String| GpuError::KernelLaunch {
            kernel: "attention_prefill_tiled",
            detail,
        };
        check_launch(
            (q, k_cache, v_cache, &*out),
            paged,
            rows.set(),
            (heads, kv_heads, head_dim, scale),
        )
        .map_err(fail)?;
        let blocks = rows
            .tile_count()
            .checked_mul(heads)
            .and_then(|b| u32::try_from(b).ok())
            .ok_or_else(|| fail(format!("{} tiles of {heads} heads", rows.tile_count())))?;
        if blocks == 0 {
            return Ok(());
        }
        let config = LaunchConfig1D::new(blocks, THREADS, 0);
        let prepared = self
            .module
            .prepare_attention_prefill_tiled(config)
            .map_err(|e| fail(e.to_string()))?;
        crate::launches::record();
        self.module
            .attention_prefill_tiled(
                stream,
                &prepared,
                q,
                k_cache,
                v_cache,
                paged.positions(),
                paged.seq(),
                paged.tables(),
                rows.set().rows(),
                rows.tiles(),
                paged.len() as u64,
                heads as u64,
                kv_heads as u64,
                head_dim as u64,
                paged.table_width() as u64,
                paged.pool_blocks() as u64,
                scale,
                out,
            )
            .map_err(|e| fail(e.to_string()))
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

/// What both fast attention launchers check before anything runs: the shapes the kernels serve,
/// a finite scale, a row set of `paged`'s rows, buffers long enough, and `q` and the caches on a
/// 16-byte boundary (the kernels read them 8 and 16 bytes at a time).
pub(crate) fn check_launch(
    (q, k_cache, v_cache, out): (
        &DeviceBuffer<Bf16>,
        &DeviceBuffer<Bf16>,
        &DeviceBuffer<Bf16>,
        &DeviceBuffer<Bf16>,
    ),
    paged: &PagedRows,
    rows: &RowSet,
    (heads, kv_heads, head_dim, scale): (usize, usize, usize, f32),
) -> Result<(), String> {
    let slots = check_rows((q, out), paged, rows, (heads, kv_heads, head_dim, scale))?;
    let need_cache = slots
        .checked_mul(kv_heads)
        .and_then(|x| x.checked_mul(head_dim))
        .ok_or_else(|| format!("{slots} x {kv_heads} x {head_dim} overflows"))?;
    for (what, buffer) in [("k_cache", k_cache), ("v_cache", v_cache)] {
        if buffer.len() < need_cache {
            return Err(format!(
                "{what} holds {} values, {need_cache} are needed",
                buffer.len()
            ));
        }
        if misaligned(buffer.cu_deviceptr()) {
            return Err(format!(
                "{what} starts at an address that is not a multiple of {ALIGNMENT}"
            ));
        }
    }
    Ok(())
}

/// [`check_launch`] without the caches, for a launcher whose pool is of another type (the FP8
/// pool, `kv_fp8`): the shapes the kernels serve, a finite scale, a row set of `paged`'s rows,
/// `q` and `out` long enough and `q` on a 16-byte boundary. Returns the slots of the pool `paged`
/// addresses (`pool_blocks · 16`).
pub(crate) fn check_rows(
    (q, out): (&DeviceBuffer<Bf16>, &DeviceBuffer<Bf16>),
    paged: &PagedRows,
    rows: &RowSet,
    (heads, kv_heads, head_dim, scale): (usize, usize, usize, f32),
) -> Result<usize, String> {
    if head_dim != HEAD_DIM {
        return Err(format!("head_dim {head_dim}: only {HEAD_DIM} is supported"));
    }
    if kv_heads == 0 || heads == 0 || !heads.is_multiple_of(kv_heads) {
        return Err(format!(
            "{heads} heads are not a positive multiple of {kv_heads} key/value heads"
        ));
    }
    if !scale.is_finite() {
        return Err(format!("scale {scale} is not finite"));
    }
    if rows.batch_rows() != paged.len() {
        return Err(format!(
            "a row set of a launch of {} rows, for {} paged rows",
            rows.batch_rows(),
            paged.len()
        ));
    }
    let slots = paged
        .pool_blocks()
        .checked_mul(BLOCK_SIZE)
        .ok_or_else(|| format!("{} blocks overflow", paged.pool_blocks()))?;
    let need_q = paged
        .len()
        .checked_mul(heads)
        .and_then(|x| x.checked_mul(head_dim))
        .ok_or_else(|| format!("{} x {heads} x {head_dim} overflows", paged.len()))?;
    for (what, buffer) in [("q", q), ("out", out)] {
        if buffer.len() < need_q {
            return Err(format!(
                "{what} holds {} values, {need_q} are needed",
                buffer.len()
            ));
        }
    }
    if misaligned(q.cu_deviceptr()) {
        return Err(format!(
            "q starts at an address that is not a multiple of {ALIGNMENT}"
        ));
    }
    Ok(slots)
}
