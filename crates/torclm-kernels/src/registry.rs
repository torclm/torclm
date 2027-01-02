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
use crate::argmax::{self, ArgmaxKernels};
use crate::attention::{self, AttentionKernels};
use crate::attention_decode::{self, AttentionDecodeKernels};
use crate::attention_prefill::{self, AttentionPrefillKernels};
use crate::attention_prefill_mma::{self, AttentionPrefillMmaKernels};
use crate::embed::{self, EmbedKernels};
use crate::fp4mma_probe::{self, Fp4mmaProbeKernels};
use crate::fp8::{self, Fp8Kernels};
use crate::gemm::{self, GemmKernels};
use crate::gemm_mma::{self, GemmMmaKernels};
use crate::gemm_mma_fp8::{self, GemmMmaFp8Kernels};
use crate::gemm_mma_nvfp4::{self, GemmMmaNvfp4Kernels};
use crate::gemm_w4a4::{self, GemmW4a4Kernels};
use crate::gemm_w8a8::{self, GemmW8a8Kernels};
use crate::gemv::{self, GemvKernels};
use crate::gemv_fp8::{self, GemvFp8Kernels};
use crate::gemv_nvfp4::{self, GemvNvfp4Kernels};
use crate::gemv_tc::{self, GemvTc};
use crate::kv_fp8::{self, KvFp8Kernels};
use crate::mma_probe::{self, MmaProbeKernels};
use crate::pdl_probe::{self, PdlProbeKernels};
use crate::probe::{self, ProbeKernels};
use crate::qk_norm_rope::{self, QkNormRopeKernels};
use crate::rmsnorm::{self, RmsnormKernels};
use crate::rope::{self, RopeKernels};
use crate::sample::{self, SampleKernels};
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
    gemv_nvfp4::INFO,
    gemv_tc::INFO,
    gemm_mma_fp8::INFO,
    gemm_mma_nvfp4::INFO,
    gemm_w8a8::INFO,
    gemm_w4a4::INFO,
    kv_fp8::INFO,
    pdl_probe::INFO,
    fp4mma_probe::INFO,
    argmax::INFO,
    sample::INFO,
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
    /// SwiGLU, and SwiGLU quantized for a W8A8 `down` projection.
    pub swiglu: SwigluKernels,
    /// RMSNorm.
    pub rmsnorm: RmsnormKernels,
    /// RoPE with the KV-cache write.
    pub rope: RopeKernels,
    /// The residual add and RMSNorm, fused (`add` then `rmsnorm`, the same bits), and the same
    /// with its output quantized for a W8A8 projection.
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
    /// The reference GEMM, BF16, FP8 and NVFP4 weights (readable, checked; not on the serving path).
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
    /// The decode GEMV on NVFP4 weights: one row, and decode batches of up to 16 rows.
    pub gemv_nvfp4: GemvNvfp4Kernels,
    /// The tensor-core decode kernel (0.7.0): 1 to 16 rows on the MMA, every row with the bits
    /// it gets alone (NVFP4 weights first).
    pub gemv_tc: GemvTc,
    /// The tensor-core GEMM on FP8 weights: `gemm_mma`'s configurations, the same bits as
    /// `gemm_mma` on the dequantized weights.
    pub gemm_mma_fp8: GemmMmaFp8Kernels,
    /// The tensor-core GEMM on NVFP4 weights (W4A16): `gemm_mma`'s configurations, the same bits
    /// as `gemm_mma` on the dequantized weights.
    pub gemm_mma_nvfp4: GemmMmaNvfp4Kernels,
    /// The W8A8 GEMM: FP8 activations (quantized per row and 128 values) times FP8 weights on
    /// the FP8 tensor cores, the checkpoint's scales as shipped (0.4.0): the GEMM route of FP8
    /// weights under [`GemmInput::Fp8`].
    pub gemm_w8a8: GemmW8a8Kernels,
    /// The W4A4 GEMM (0.6.0): FP4 activations, quantized per row and 16 values with the
    /// projection's static `input_scale`, times NVFP4 weights on the FP4 tensor cores: the GEMM
    /// route of NVFP4 weights under [`GemmInput::Fp4`].
    pub gemm_w4a4: GemmW4a4Kernels,
    /// FP8 KV rows quantized and read back (the checks' way to build and read an FP8 pool).
    pub kv_fp8: KvFp8Kernels,
    /// The programmatic-dependent-launch probe: a slow writer, the contract-form reader and
    /// planted breaches (the first proofs of 0.5.0 and the order checks; never on a serving path).
    pub pdl_probe: PdlProbeKernels,
    /// The NVFP4 tensor-core probe (`fp4mma`'s instructions alone; never on a serving path).
    pub fp4mma_probe: Fp4mmaProbeKernels,
    /// The greedy choice on the device: each logit row's argmax, ties to the lowest id (0.7.0).
    pub argmax: ArgmaxKernels,
    /// The sampler on the device: each logit row's sampled id, the host sampler's (0.9.0 W7).
    pub sample: SampleKernels,
    /// Which kernel a projection of up to 16 rows runs on (`blocks::linear`).
    pub linear_route: LinearRoute,
    /// The precision of prompt attention's weights, which picks its kernel
    /// (`blocks::attention`).
    pub attention_p: AttentionP,
    /// The type of the GEMM route's activations on FP8 and NVFP4 weights: [`GemmInput::Bf16`]
    /// (W8A16, W4A16), [`GemmInput::Fp8`] (W8A8, `gemm_w8a8`) for the projections it names, or
    /// [`GemmInput::Fp4`] (W4A4, `gemm_w4a4`)
    /// (`blocks::linear`).
    pub gemm_a: GemmInput,
    /// Whether the kernels of [`PDL_KERNELS`](crate::pdl::PDL_KERNELS) launch with programmatic
    /// dependent launch ([`set_pdl`](Self::set_pdl)).
    pdl: bool,
}

/// How `blocks::linear` chooses a projection's kernel.
///
/// By default ([`LinearRoute::TcForDecodeRows`], 0.7.0) a call of up to [`gemv::MAX_ROWS`] rows
/// (decode batches, and prompts of 16 tokens or fewer) runs on the tensor-core decode kernel
/// (`gemv_tc_<format>`) when the weight's format is one of the route's [`TcFormats`] and the
/// kernel takes the shape (`gemv_tc::accepts`), else on 0.6.0's GEMV kernels. Either way each row
/// gets the bits it gets alone. More rows (prompts) go to the tensor-core GEMM (`gemm_mma`).
///
/// [`LinearRoute::GemvForSmallBatches`] (`--exact`) keeps 0.6.0's GEMV kernels for every format:
/// one row on `gemv_reference`, 2 to 16 on `gemv_rows`, which gives each row the bits
/// `gemv_reference` gives it alone. The GEMV and the tc kernel add in another order than the
/// GEMM, so on both routes a row's result depends on whether its step had more than 16 rows.
/// [`LinearRoute::MmaAlways`] sends every row to the GEMM, whose bits for a row do not depend on
/// the rows beside it: the reproducible mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LinearRoute {
    /// Up to 16 rows on the tensor-core decode kernel for the formats named, on the GEMV
    /// kernels for the others, more on the tensor-core GEMM (the default).
    TcForDecodeRows {
        /// The weight formats whose calls of up to 16 rows take the tc kernel.
        formats: TcFormats,
    },
    /// Up to 16 rows on the GEMV kernels, more on the tensor-core GEMM (`--exact`: 0.6.0's
    /// route).
    GemvForSmallBatches,
    /// Every row on the tensor-core GEMM, so a row's result never depends on the batch.
    MmaAlways,
}

impl Default for LinearRoute {
    /// [`LinearRoute::TcForDecodeRows`] over every format that has a tc kernel
    /// ([`TcFormats::ALL`]).
    fn default() -> Self {
        LinearRoute::TcForDecodeRows {
            formats: TcFormats::ALL,
        }
    }
}

impl LinearRoute {
    /// The route's name, as the start-up line and the prefix cache's root spell it:
    /// `tc (nvfp4, fp8)`, `gemv`, `gemm`.
    pub fn as_str(self) -> String {
        match self {
            LinearRoute::TcForDecodeRows { formats } => format!("tc ({formats})"),
            LinearRoute::GemvForSmallBatches => "gemv".to_string(),
            LinearRoute::MmaAlways => "gemm".to_string(),
        }
    }
}

/// A set of weight formats with a tensor-core decode kernel (`gemv_tc`): which formats
/// [`LinearRoute::TcForDecodeRows`] sends to it. NVFP4 from 0.7.0 V4, FP8 from V9; BF16 joins
/// with its kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TcFormats(u8);

impl TcFormats {
    /// No format.
    pub const NONE: TcFormats = TcFormats(0);
    /// NVFP4 weights (`gemv_tc_nvfp4`).
    pub const NVFP4: TcFormats = TcFormats(1);
    /// FP8 weights (`gemv_tc_fp8`).
    pub const FP8: TcFormats = TcFormats(2);
    /// NVFP4 weights with FP4 activations (W4A4, `--gemm-a fp4`): their decode rows on
    /// `gemv_tc_nvfp4` too, with BF16 activations as the GEMV's (0.8.0 W3). Meaningful beside
    /// [`TcFormats::NVFP4`] only.
    pub const W4A4: TcFormats = TcFormats(4);
    /// Every weight format with a tc kernel today (the default configurations' set; W4A4 is
    /// opt-in and not in it).
    pub const ALL: TcFormats = TcFormats(TcFormats::NVFP4.0 | TcFormats::FP8.0);

    /// True when every format of `other` is in `self`.
    pub const fn contains(self, other: TcFormats) -> bool {
        self.0 & other.0 == other.0
    }

    /// The formats in both sets.
    pub const fn intersection(self, other: TcFormats) -> TcFormats {
        TcFormats(self.0 & other.0)
    }

    /// The formats in either set.
    pub const fn union(self, other: TcFormats) -> TcFormats {
        TcFormats(self.0 | other.0)
    }

    /// True when the set holds no format.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// The formats' names, comma separated (`nvfp4, fp8`, `nvfp4, w4a4`), `none` for the empty set.
impl std::fmt::Display for TcFormats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_empty() {
            return f.write_str("none");
        }
        let names: Vec<&str> = [
            (TcFormats::NVFP4, "nvfp4"),
            (TcFormats::W4A4, "w4a4"),
            (TcFormats::FP8, "fp8"),
        ]
        .into_iter()
        .filter(|(bit, _)| self.contains(*bit))
        .map(|(_, name)| name)
        .collect();
        f.write_str(&names.join(", "))
    }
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

/// A projection of a decoder layer, as the GEMM route groups them: the fused Q/K/V, the output,
/// the fused gate/up, and down.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Projection {
    /// The fused query, key and value projection.
    Qkv,
    /// The attention output projection.
    O,
    /// The fused gate and up projection.
    GateUp,
    /// The down projection.
    Down,
}

impl Projection {
    /// How the receipts spell it: `qkv`, `o`, `gate_up`, `down`.
    pub fn as_str(self) -> &'static str {
        match self {
            Projection::Qkv => "qkv",
            Projection::O => "o",
            Projection::GateUp => "gate_up",
            Projection::Down => "down",
        }
    }
}

/// The type of the activations the GEMM route multiplies quantized weights with: BF16, FP8 e4m3
/// with an FP32 scale per row and 128 values, computed from each step's BF16 input (0.4.0's
/// W8A8, FP8 weights), or NVFP4 with an E4M3 scale per row and 16 values and the projection's
/// static `input_scale` (0.6.0's W4A4, NVFP4 weights).
/// FP8 may keep one named projection BF16 (the owner's decision of 12 December 2026, should
/// all-FP8 fail its references). The `gemm_a` field of the model's precision configuration
/// (`torclm_model::PrecisionConfig`, the GEMM's A operand); `--exact` keeps BF16. Its name avoids
/// spelling a model family's (the repository's rules, case-insensitive).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GemmInput {
    /// BF16 activations: 0.3.0's GEMM, bit for bit.
    #[default]
    Bf16,
    /// FP8 activations on every projection of the GEMM route, except `keep_bf16` if named.
    Fp8 {
        /// The one projection kept on BF16 activations, if any.
        keep_bf16: Option<Projection>,
    },
    /// FP4 activations (W4A4) on every projection of the GEMM route of NVFP4 weights.
    Fp4,
}

impl GemmInput {
    /// How the start-up line and the receipts spell it: `bf16`, `fp8`, or
    /// `fp8-except-<projection>` (`fp8-except-down`).
    pub fn as_str(self) -> &'static str {
        match self {
            GemmInput::Bf16 => "bf16",
            GemmInput::Fp8 { keep_bf16: None } => "fp8",
            GemmInput::Fp4 => "fp4",
            GemmInput::Fp8 { keep_bf16: Some(p) } => match p {
                Projection::Qkv => "fp8-except-qkv",
                Projection::O => "fp8-except-o",
                Projection::GateUp => "fp8-except-gate_up",
                Projection::Down => "fp8-except-down",
            },
        }
    }

    /// True when projection `p` takes quantized activations on the GEMM route: FP8 (W8A8) on FP8
    /// weights, FP4 (W4A4) on NVFP4 weights; the weight's format picks which
    /// (`blocks::linear_launch`).
    pub fn applies_to(self, p: Projection) -> bool {
        match self {
            GemmInput::Bf16 => false,
            GemmInput::Fp8 { keep_bf16 } => keep_bf16 != Some(p),
            GemmInput::Fp4 => true,
        }
    }
}

impl Kernels {
    /// Loads every module from the artifact compiled into this program, with
    /// the default [`LinearRoute`], [`AttentionP::Bf16`], [`GemmInput::Bf16`] and plain
    /// launches (no PDL, [`set_pdl`](Self::set_pdl)).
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
            gemv_nvfp4: GemvNvfp4Kernels::load(ctx)?,
            gemv_tc: GemvTc::load(ctx)?,
            gemm_mma_fp8: GemmMmaFp8Kernels::load(ctx)?,
            gemm_mma_nvfp4: GemmMmaNvfp4Kernels::load(ctx)?,
            gemm_w8a8: GemmW8a8Kernels::load(ctx)?,
            gemm_w4a4: GemmW4a4Kernels::load(ctx)?,
            kv_fp8: KvFp8Kernels::load(ctx)?,
            pdl_probe: PdlProbeKernels::load(ctx)?,
            fp4mma_probe: Fp4mmaProbeKernels::load(ctx)?,
            argmax: ArgmaxKernels::load(ctx)?,
            sample: SampleKernels::load(ctx)?,
            linear_route: LinearRoute::default(),
            attention_p: AttentionP::Bf16,
            gemm_a: GemmInput::Bf16,
            pdl: false,
        })
    }

    /// Launches every kernel of [`PDL_KERNELS`](crate::pdl::PDL_KERNELS) with programmatic
    /// dependent launch (its `_pdl` entry) from now on when `on`, plainly when off; the other
    /// kernels always launch plainly. The bits are the same either way: only when a kernel may
    /// start changes (`pdl_order_*`, `pdl_tokens_on_and_off`).
    pub fn set_pdl(&mut self, on: bool) {
        self.pdl = on;
        self.embed.set_pdl(on);
        self.rmsnorm.set_pdl(on);
        self.add_rmsnorm.set_pdl(on);
        self.gemv.set_pdl(on);
        self.gemv_fp8.set_pdl(on);
        self.gemv_nvfp4.set_pdl(on);
        self.gemv_tc.set_pdl(on);
        self.qk_norm_rope.set_pdl(on);
        self.attention_decode.set_pdl(on);
        self.swiglu.set_pdl(on);
        self.add.set_pdl(on);
        self.argmax.set_pdl(on);
    }

    /// Whether the kernels of [`PDL_KERNELS`](crate::pdl::PDL_KERNELS) launch with PDL.
    pub fn pdl(&self) -> bool {
        self.pdl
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
        all.extend(self.gemv_nvfp4.resources()?);
        all.extend(self.gemv_tc.resources()?);
        all.extend(self.gemm_mma_fp8.resources()?);
        all.extend(self.gemm_mma_nvfp4.resources()?);
        all.extend(self.gemm_w8a8.resources()?);
        all.extend(self.gemm_w4a4.resources()?);
        all.extend(self.kv_fp8.resources()?);
        all.extend(self.pdl_probe.resources()?);
        all.extend(self.fp4mma_probe.resources()?);
        all.extend(self.argmax.resources()?);
        all.extend(self.sample.resources()?);
        // Later modules: `all.extend(self.<module>.resources()?);`
        Ok(all)
    }
}
