//! Every kernel module in one place: the names the gate checks, and the loaded kernels.
//!
//! To add a module: write `src/<module>.rs` with `pub const INFO: ModuleInfo`, add `<module>::INFO`
//! to [`MODULES`], add a field to [`Kernels`] and extend `load` and `resources`, and pin each
//! kernel in `resources.toml`. The gate (`cargo xtask gpu-checks`, and the unit tests of
//! `torclm-gpu-checks`) fails if any of these is missing.

use std::sync::Arc;

use cuda_core::CudaContext;
use torclm_gpu::{GpuError, KernelResources};

use crate::add::{self, AddKernels};
use crate::add_rmsnorm::{self, AddRmsnormKernels};
use crate::attention::{self, AttentionKernels};
use crate::attention_decode::{self, AttentionDecodeKernels};
use crate::attention_prefill::{self, AttentionPrefillKernels};
use crate::attention_prefill_mma::{self, AttentionPrefillMmaKernels};
use crate::embed::{self, EmbedKernels};
use crate::fp8::{self, Fp8Kernels};
use crate::gemm::{self, GemmKernels};
use crate::gemm_mma::{self, GemmMmaKernels};
use crate::gemm_mma_fp8::{self, GemmMmaFp8Kernels};
use crate::gemv::{self, GemvKernels};
use crate::gemv_fp8::{self, GemvFp8Kernels};
use crate::mma_probe::{self, MmaProbeKernels};
use crate::probe::{self, ProbeKernels};
use crate::qk_norm_rope::{self, QkNormRopeKernels};
use crate::rmsnorm::{self, RmsnormKernels};
use crate::rope::{self, RopeKernels};
use crate::swiglu::{self, SwigluKernels};
use crate::view::{self, ViewKernels};

/// What a kernel module declares about itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModuleInfo {
    /// The module's name: its file stem, and the prefix of its kernels' names.
    pub name: &'static str,
    /// The names of its `#[kernel]` functions.
    pub kernels: &'static [&'static str],
}

/// Every kernel module.
pub const MODULES: &[ModuleInfo] = &[
    probe::INFO,
    view::INFO,
    embed::INFO,
    add::INFO,
    swiglu::INFO,
    rmsnorm::INFO,
    rope::INFO,
    add_rmsnorm::INFO,
    qk_norm_rope::INFO,
    attention::INFO,
    attention_prefill::INFO,
    attention_prefill_mma::INFO,
    attention_decode::INFO,
    gemm::INFO,
    gemv::INFO,
    mma_probe::INFO,
    gemm_mma::INFO,
    fp8::INFO,
    gemv_fp8::INFO,
    gemm_mma_fp8::INFO,
];

/// Every module's kernels, loaded on one device.
pub struct Kernels {
    /// The probe kernels.
    pub probe: ProbeKernels,
    /// The word-copy kernel that exercises arena views.
    pub view: ViewKernels,
    /// The embedding gather.
    pub embed: EmbedKernels,
    /// The residual add.
    pub add: AddKernels,
    /// SwiGLU.
    pub swiglu: SwigluKernels,
    /// RMSNorm.
    pub rmsnorm: RmsnormKernels,
    /// RoPE with the KV-cache write.
    pub rope: RopeKernels,
    /// The residual add and RMSNorm, fused (`add` then `rmsnorm`, the same bits).
    pub add_rmsnorm: AddRmsnormKernels,
    /// The per-head norms of the queries and keys, RoPE and the KV-cache write, fused (two
    /// `rmsnorm` and `rope`, the same bits).
    pub qk_norm_rope: QkNormRopeKernels,
    /// The reference attention (readable, checked; not on the serving path).
    pub attention: AttentionKernels,
    /// The tiled prefill attention, FP32 weights: every prompt row under [`AttentionP::F32`]
    /// (`--exact`).
    pub attention_prefill: AttentionPrefillKernels,
    /// The tensor-core prefill attention, BF16 weights: every prompt row under
    /// [`AttentionP::Bf16`] (the default).
    pub attention_prefill_mma: AttentionPrefillMmaKernels,
    /// The split-K decode attention: every decode row.
    pub attention_decode: AttentionDecodeKernels,
    /// The reference GEMM, BF16 and FP8 weights (readable, checked; not on the serving path).
    pub gemm: GemmKernels,
    /// The decode GEMV: one row, and decode batches of up to 16 rows.
    pub gemv: GemvKernels,
    /// The tensor-core probe.
    pub mma_probe: MmaProbeKernels,
    /// The tensor-core GEMM: every projection of more than 16 rows (every one, reproducible).
    pub gemm_mma: GemmMmaKernels,
    /// FP8 weights dequantized to BF16 (the checks' reference for the FP8 kernels).
    pub fp8: Fp8Kernels,
    /// The decode GEMV on FP8 weights: one row, and decode batches of up to 16 rows.
    pub gemv_fp8: GemvFp8Kernels,
    /// The tensor-core GEMM on FP8 weights: `gemm_mma`'s configurations, the same bits as
    /// `gemm_mma` on the dequantized weights.
    pub gemm_mma_fp8: GemmMmaFp8Kernels,
    /// Which kernel a projection of up to 16 rows runs on (`blocks::linear`).
    pub linear_route: LinearRoute,
    /// The precision of prompt attention's weights, which picks its kernel
    /// (`blocks::attention`).
    pub attention_p: AttentionP,
}

/// How `blocks::linear` chooses a projection's kernel.
///
/// By default ([`LinearRoute::GemvForSmallBatches`]) a step of up to [`gemv::MAX_ROWS`] rows
/// (decode batches) runs on the GEMV kernels, which stream the weight at nearly the memory's
/// ceiling: one row on `gemv_reference`, 2 to 16 on `gemv_rows`, which gives each row the bits
/// `gemv_reference` gives it alone. More rows (prompts) go to the tensor-core GEMM (`gemm_mma`).
/// The GEMV adds in another order than the GEMM, so a row's result then depends on whether its
/// step had more than 16 rows. [`LinearRoute::MmaAlways`] sends every row to the GEMM, whose bits
/// for a row do not depend on the rows beside it: the reproducible mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LinearRoute {
    /// Up to 16 rows on the GEMV kernels, more on the tensor-core GEMM (the default).
    #[default]
    GemvForSmallBatches,
    /// Every row on the tensor-core GEMM, so a row's result never depends on the batch.
    MmaAlways,
}

/// The precision of the attention weights `p` of prompt rows, which picks the prompt attention
/// kernel (`blocks::attention`). Decode rows always run the FP32 split-K decode kernel.
///
/// A field of the model's precision configuration (`torclm_model::PrecisionConfig`): lossy by
/// default, exact under `--exact`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AttentionP {
    /// `p` rounded to BF16 before `p . v`, both products on the tensor cores
    /// (`attention_prefill_mma`, FlashAttention-2): the default.
    #[default]
    Bf16,
    /// `p` kept in FP32, both products on CUDA cores (`attention_prefill_tiled`): exact.
    F32,
}

impl AttentionP {
    /// How the start-up line and the receipts spell it: `bf16` or `f32`.
    pub fn as_str(self) -> &'static str {
        match self {
            AttentionP::Bf16 => "bf16",
            AttentionP::F32 => "f32",
        }
    }
}

impl Kernels {
    /// Loads every module from the artifact compiled into this program, with
    /// [`LinearRoute::GemvForSmallBatches`] and [`AttentionP::Bf16`].
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        Ok(Self {
            probe: ProbeKernels::load(ctx)?,
            view: ViewKernels::load(ctx)?,
            embed: EmbedKernels::load(ctx)?,
            add: AddKernels::load(ctx)?,
            swiglu: SwigluKernels::load(ctx)?,
            rmsnorm: RmsnormKernels::load(ctx)?,
            rope: RopeKernels::load(ctx)?,
            add_rmsnorm: AddRmsnormKernels::load(ctx)?,
            qk_norm_rope: QkNormRopeKernels::load(ctx)?,
            attention: AttentionKernels::load(ctx)?,
            attention_prefill: AttentionPrefillKernels::load(ctx)?,
            attention_prefill_mma: AttentionPrefillMmaKernels::load(ctx)?,
            attention_decode: AttentionDecodeKernels::load(ctx)?,
            gemm: GemmKernels::load(ctx)?,
            gemv: GemvKernels::load(ctx)?,
            mma_probe: MmaProbeKernels::load(ctx)?,
            gemm_mma: GemmMmaKernels::load(ctx)?,
            fp8: Fp8Kernels::load(ctx)?,
            gemv_fp8: GemvFp8Kernels::load(ctx)?,
            gemm_mma_fp8: GemmMmaFp8Kernels::load(ctx)?,
            linear_route: LinearRoute::GemvForSmallBatches,
            attention_p: AttentionP::Bf16,
        })
    }

    /// The registers, local and shared memory of every kernel of every module.
    pub fn resources(&self) -> Result<Vec<(&'static str, KernelResources)>, GpuError> {
        let mut all = self.probe.resources()?;
        all.extend(self.view.resources()?);
        all.extend(self.embed.resources()?);
        all.extend(self.add.resources()?);
        all.extend(self.swiglu.resources()?);
        all.extend(self.rmsnorm.resources()?);
        all.extend(self.rope.resources()?);
        all.extend(self.add_rmsnorm.resources()?);
        all.extend(self.qk_norm_rope.resources()?);
        all.extend(self.attention.resources()?);
        all.extend(self.attention_prefill.resources()?);
        all.extend(self.attention_prefill_mma.resources()?);
        all.extend(self.attention_decode.resources()?);
        all.extend(self.gemm.resources()?);
        all.extend(self.gemv.resources()?);
        all.extend(self.mma_probe.resources()?);
        all.extend(self.gemm_mma.resources()?);
        all.extend(self.fp8.resources()?);
        all.extend(self.gemv_fp8.resources()?);
        all.extend(self.gemm_mma_fp8.resources()?);
        // Later modules: `all.extend(self.<module>.resources()?);`
        Ok(all)
    }
}
