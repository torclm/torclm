//! The host side of the tensor-core prefill kernel: loading it, and checking and launching a
//! call. The interface is `attention_prefill_tiled`'s, so `blocks::attention` picks either by the
//! precision configuration alone.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use torclm_gpu::{GpuError, KernelResources, kernel_resources};

use super::{INFO, SHARED_BYTES, THREADS, grid, kernels};
use crate::Bf16;
use crate::attention_prefill::{PrefillRows, check_launch};
use crate::paged::PagedRows;

/// The tensor-core prefill attention kernels, loaded on a device: over a BF16 pool, and over an
/// FP8 one ([`AttentionPrefillMmaKernels::attention_fp8`]).
pub struct AttentionPrefillMmaKernels {
    module: kernels::LoadedModule,
    pub(super) fp8: super::fp8::Fp8Module,
}

impl AttentionPrefillMmaKernels {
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
        })
    }

    /// Attention for the prompt rows of `rows`, written to their rows of `out` (the other rows
    /// are left as they are), with the weights rounded to BF16 (`bounds::attention_mma`). The
    /// arguments and what is refused are those of
    /// [`AttentionPrefillKernels::attention`](crate::attention_prefill::AttentionPrefillKernels::attention):
    /// refused ([`GpuError::KernelLaunch`]), with nothing launched, when `head_dim` is not 128,
    /// `heads` is not a positive multiple of `kv_heads`, `scale` is not finite, `rows` was not
    /// checked against `paged`'s rows, a buffer is too short, `q` or a cache does not start on a
    /// 16-byte boundary, or the grid does not fit 32 bits. The launch opts in to
    /// [`SHARED_BYTES`] of shared memory a block when it is prepared. Asynchronous: ordered on
    /// `stream`.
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
            kernel: "attention_prefill_mma_flash",
            detail,
        };
        check_launch(
            (q, k_cache, v_cache, &*out),
            paged,
            rows.set(),
            (heads, kv_heads, head_dim, scale),
        )
        .map_err(fail)?;
        let blocks = grid(rows.tile_count(), heads, kv_heads).ok_or_else(|| {
            fail(format!(
                "{} tiles of {heads} heads over {kv_heads} key/value heads",
                rows.tile_count()
            ))
        })?;
        if blocks == 0 {
            return Ok(());
        }
        let config = LaunchConfig1D::new(blocks, THREADS, SHARED_BYTES as u32);
        let prepared = self
            .module
            .prepare_attention_prefill_mma_flash(config)
            .map_err(|e| fail(e.to_string()))?;
        crate::launches::record();
        self.module
            .attention_prefill_mma_flash(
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
