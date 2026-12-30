//! The precision configuration (design §5.8): one typed record of the lossy choices a model is
//! served with, each field with a recorded default. The active set is printed at start-up
//! (`precision attention_p=bf16 kv=bf16 gemm_a=bf16`), marked on every bench line, and named in
//! the prefix cache's root, so blocks computed under one configuration are never served under
//! another. `--exact` ([`PrecisionConfig::EXACT`]) sets every field to its exact value.
//!
//! The command line asks ([`PrecisionRequest`]: `--exact`, `--kv-cache-dtype`, `--gemm-a`) and
//! [`PrecisionConfig::resolve`] answers once the checkpoint's weight format is known: `auto`
//! follows the weights (the owner's decision of 12 December 2026).
//!
//! It is orthogonal to the reproducible mode, which chooses how projections are routed (bits
//! independent of the batch), not how precisely anything is computed.

use std::fmt;
use std::str::FromStr;

use torclm_kernels::registry::{Kernels, LinearRoute, TcFormats};

pub use torclm_kernels::registry::{AttentionP, GemmInput, Projection};

use crate::{KvDtype, ModelError, WeightFormat};

/// The lossy choices of a served model, one field each. The default is the configuration a
/// family is served with unless the operator asks otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PrecisionConfig {
    /// The precision of prompt attention's weights `p`. Default [`AttentionP::Bf16`]: the
    /// tensor-core FlashAttention-2 kernel, the owner's call of 7 December 2026 (M4 design §9,
    /// question 1). A mode that loses some precision: by the owner's decision of 7 December it is
    /// held to its own references (made by `transformers` with the kernel's rounding,
    /// `oracle/bf16p_attention.py`) and tolerances derived from them by the usual method, where
    /// `--exact` keeps the references it always had; its gain and quality change are recorded in
    /// `docs/kernels.md` ("Tensor-core prompt attention"). Exact: [`AttentionP::F32`].
    pub attention_p: AttentionP,
    /// The KV cache's element type. Default and exact [`KvDtype::Bf16`]; [`KvDtype::Fp8E4m3`]
    /// with `--kv-cache-dtype fp8`, and by `auto` for FP8 weights ([`PrecisionConfig::auto_for`]).
    pub kv: KvDtype,
    /// The GEMM route's activations for FP8 and NVFP4 weights. Exact [`GemmInput::Bf16`];
    /// [`GemmInput::Fp8`] with `--gemm-a fp8` or `fp8:keep=<p>` (FP8 weights only),
    /// [`GemmInput::Fp4`] with `--gemm-a fp4` (NVFP4 weights only), and by `auto` per weight
    /// format ([`PrecisionConfig::auto_for`]).
    pub gemm_a: GemmInput,
}

/// What `auto` gives an NVFP4 checkpoint's GEMM route: W4A16 ([`GemmInput::Bf16`]) or W4A4
/// ([`GemmInput::Fp4`]). The one line the controller's ruling on the W4A4 default sets (0.6.0
/// N6); `--gemm-a bf16` and `--gemm-a fp4` choose either way, and `--exact` keeps W4A16.
pub const NVFP4_AUTO_GEMM_A: GemmInput = GemmInput::Bf16;

/// What `auto` chooses for a weight format ([`PrecisionConfig::auto_for`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AutoDefaults {
    /// The KV cache's type.
    pub kv: KvDtype,
    /// The GEMM route's activations.
    pub gemm_a: GemmInput,
}

/// `--kv-cache-dtype`: `auto` (the default, follows the weights), `bf16` or `fp8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvCacheChoice {
    /// FP8 for FP8 checkpoints once its references pass, BF16 for BF16 checkpoints.
    #[default]
    Auto,
    /// BF16, whatever the weights.
    Bf16,
    /// FP8 e4m3, whatever the weights (an opt-in for BF16 checkpoints).
    Fp8,
}

/// `--gemm-a`: `auto` (the default, follows the weights), `bf16`, `fp8`,
/// `fp8:keep=<projection>` (`qkv`, `o`, `gate_up`, `down`) or `fp4`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GemmInputChoice {
    /// FP8 for FP8 checkpoints once its references and speed bar pass, BF16 otherwise.
    #[default]
    Auto,
    /// BF16 activations.
    Bf16,
    /// FP8 activations (FP8 weights only), every projection of the GEMM route except
    /// `keep_bf16` if named (`fp8:keep=<projection>`, the engine's `fp8-except-<projection>`).
    Fp8 {
        /// The one projection kept on BF16 activations, if any.
        keep_bf16: Option<Projection>,
    },
    /// FP4 activations on the GEMM route (W4A4, NVFP4 weights only): steps of more than 16 rows,
    /// the prompts; decode steps of up to 16 rows stay on the W4A16 GEMV.
    Fp4,
}

impl GemmInputChoice {
    /// True for `fp8` and `fp8:keep=<projection>`.
    pub fn is_fp8(self) -> bool {
        matches!(self, GemmInputChoice::Fp8 { .. })
    }

    /// True for a lossy choice `--exact` refuses: `fp8`, `fp8:keep=<projection>`, `fp4`.
    pub fn is_lossy(self) -> bool {
        self.is_fp8() || self == GemmInputChoice::Fp4
    }
}

/// The projections `fp8:keep=<projection>` may name, in the receipts' spelling.
const KEEP_PROJECTIONS: [Projection; 4] = [
    Projection::Qkv,
    Projection::O,
    Projection::GateUp,
    Projection::Down,
];

/// The values the two options accept, and the refusal of any other.
fn choice<T>(option: &str, text: &str, auto: T, bf16: T, fp8: T) -> Result<T, String> {
    match text {
        "auto" => Ok(auto),
        "bf16" => Ok(bf16),
        "fp8" => Ok(fp8),
        other => Err(format!(
            "{option} `{other}` is not supported; give `auto`, `bf16` or `fp8`"
        )),
    }
}

impl FromStr for KvCacheChoice {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        use KvCacheChoice::{Auto, Bf16, Fp8};
        choice("--kv-cache-dtype", text, Auto, Bf16, Fp8)
    }
}

impl FromStr for GemmInputChoice {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        use GemmInputChoice::{Auto, Bf16, Fp8};
        if text == "fp4" {
            return Ok(GemmInputChoice::Fp4);
        }
        if let Some(name) = text.strip_prefix("fp8:keep=") {
            return KEEP_PROJECTIONS
                .into_iter()
                .find(|p| p.as_str() == name)
                .map(|p| Fp8 { keep_bf16: Some(p) })
                .ok_or_else(|| {
                    format!(
                        "--gemm-a `{text}`: `fp8:keep=` names one projection: `qkv`, `o`, \
                         `gate_up` or `down`"
                    )
                });
        }
        choice("--gemm-a", text, Auto, Bf16, Fp8 { keep_bf16: None }).map_err(|_| {
            format!(
                "--gemm-a `{text}` is not supported; give `auto`, `bf16`, `fp8`, \
                 `fp8:keep=<qkv|o|gate_up|down>` or `fp4`"
            )
        })
    }
}

/// What the command line asks for: `--exact`, `--kv-cache-dtype`, `--gemm-a`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PrecisionRequest {
    /// `--exact`: every field at its exact value.
    pub exact: bool,
    /// `--kv-cache-dtype`.
    pub kv: KvCacheChoice,
    /// `--gemm-a`.
    pub gemm_a: GemmInputChoice,
}

impl PrecisionRequest {
    /// Refuses what no weight format can serve: `--exact` with an FP8 or FP4 choice.
    pub fn check(&self) -> Result<(), ModelError> {
        let refused = |flag: &str, value: &str| {
            Err(ModelError::Precision(format!(
                "`--exact` keeps the KV cache and the activations BF16; drop `{flag} {value}` or \
                 `--exact`"
            )))
        };
        if self.exact && self.kv == KvCacheChoice::Fp8 {
            return refused("--kv-cache-dtype", "fp8");
        }
        if self.exact && self.gemm_a.is_lossy() {
            let value = if self.gemm_a.is_fp8() { "fp8" } else { "fp4" };
            return refused("--gemm-a", value);
        }
        Ok(())
    }
}

impl PrecisionConfig {
    /// Every field at its exact value (`--exact`).
    pub const EXACT: PrecisionConfig = PrecisionConfig {
        attention_p: AttentionP::F32,
        kv: KvDtype::Bf16,
        gemm_a: GemmInput::Bf16,
    };

    /// The configuration `req` asks for, for a checkpoint whose weights are `weights`: `--exact`
    /// gives [`PrecisionConfig::EXACT`]; `auto` gives [`PrecisionConfig::auto_for`] the weight
    /// format; `bf16` and `fp8` force either way. Refused: `--exact` with an FP8 or FP4 choice,
    /// FP8 activations on weights that are not FP8 (W8A8 needs FP8 weights), and FP4 activations
    /// (W4A4) on weights that are not NVFP4. (An NVFP4 checkpoint without its `input_scale`
    /// tensors, which W4A4 multiplies by, is refused at load whatever the mode.)
    pub fn resolve(
        req: PrecisionRequest,
        weights: WeightFormat,
    ) -> Result<PrecisionConfig, ModelError> {
        req.check()?;
        let theirs = || match weights {
            WeightFormat::Bf16 => "BF16",
            WeightFormat::Fp8Block128 | WeightFormat::Fp8PerTensor => "FP8",
            WeightFormat::Nvfp4 => "NVFP4",
        };
        if req.gemm_a.is_fp8() && !weights.is_fp8() {
            return Err(ModelError::Precision(format!(
                "`--gemm-a fp8`: FP8 activations need FP8 weights (W8A8); this checkpoint's are {}",
                theirs()
            )));
        }
        if req.gemm_a == GemmInputChoice::Fp4 && !weights.is_nvfp4() {
            return Err(ModelError::Precision(format!(
                "`--gemm-a fp4`: FP4 activations (W4A4) need NVFP4 weights; this checkpoint's \
                 are {}",
                theirs()
            )));
        }
        if req.exact {
            return Ok(PrecisionConfig::EXACT);
        }
        let auto = PrecisionConfig::auto_for(weights);
        Ok(PrecisionConfig {
            attention_p: AttentionP::Bf16,
            kv: match req.kv {
                KvCacheChoice::Auto => auto.kv,
                KvCacheChoice::Bf16 => KvDtype::Bf16,
                KvCacheChoice::Fp8 => KvDtype::Fp8E4m3,
            },
            gemm_a: match req.gemm_a {
                GemmInputChoice::Auto => auto.gemm_a,
                GemmInputChoice::Bf16 => GemmInput::Bf16,
                GemmInputChoice::Fp8 { keep_bf16 } => GemmInput::Fp8 { keep_bf16 },
                GemmInputChoice::Fp4 => GemmInput::Fp4,
            },
        })
    }

    /// [`PrecisionConfig::resolve`] for a checkpoint that may not serve FP4 activations:
    /// `fp4_refusal` is why (`Family::fp4_refusal`: a weight-only NVFP4 file has no input scales;
    /// W4A4 on compressed-tensors files is not checked yet), or `None`. Then `--gemm-a fp4` is
    /// refused with that reason, and `auto` never chooses FP4 activations (it falls back to
    /// W4A16).
    pub fn resolve_for(
        req: PrecisionRequest,
        weights: WeightFormat,
        fp4_refusal: Option<&str>,
    ) -> Result<PrecisionConfig, ModelError> {
        let mut config = PrecisionConfig::resolve(req, weights)?;
        if config.gemm_a == GemmInput::Fp4
            && let Some(why) = fp4_refusal
        {
            if req.gemm_a == GemmInputChoice::Fp4 {
                return Err(ModelError::Precision(format!("`--gemm-a fp4`: {why}")));
            }
            config.gemm_a = GemmInput::Bf16;
        }
        Ok(config)
    }

    /// What `auto` chooses for `weights`: by the weight format, never by a checkpoint's name
    /// (0.4.0 K6b, K7).
    /// - BF16 weights: a BF16 KV cache (FP8 is an opt-in there) and BF16 activations (FP8
    ///   activations need FP8 weights).
    /// - FP8 weights, either format: an FP8 KV cache, which passed its references alone (`kv8`)
    ///   and with that format's FP8 activations below (K7's receipts): per-tensor FP8 cleanly,
    ///   block-scaled FP8 with one diagnosed exception, a prompt of its combined references
    ///   (`docs/checks.md`).
    /// - FP8 with 128 x 128 block scales: FP8 activations on every
    ///   projection, which passed their references and the speed bar (K6's receipts).
    /// - FP8 with per-tensor scales (ModelOpt's): FP8 activations except
    ///   `qkv`, the projection the W8A8 ablation named, which passed its own references when
    ///   all-FP8 did not (K6b's receipts).
    /// - NVFP4 weights: an FP8 KV cache, as for FP8 weights (0.6.0 design, answer 4), and the
    ///   GEMM route's activations of [`NVFP4_AUTO_GEMM_A`] (the controller's ruling on W4A4).
    pub const fn auto_for(weights: WeightFormat) -> AutoDefaults {
        let gemm_a = match weights {
            WeightFormat::Bf16 => GemmInput::Bf16,
            WeightFormat::Nvfp4 => NVFP4_AUTO_GEMM_A,
            WeightFormat::Fp8Block128 => GemmInput::Fp8 { keep_bf16: None },
            WeightFormat::Fp8PerTensor => GemmInput::Fp8 {
                keep_bf16: Some(Projection::Qkv),
            },
        };
        let kv = match weights {
            WeightFormat::Bf16 => KvDtype::Bf16,
            WeightFormat::Fp8Block128 | WeightFormat::Fp8PerTensor | WeightFormat::Nvfp4 => {
                KvDtype::Fp8E4m3
            }
        };
        AutoDefaults { kv, gemm_a }
    }

    /// The start-up line saying what `auto` chose and why, when it chose anything (`None` under
    /// `--exact` or when both options were forced).
    pub fn auto_line(req: PrecisionRequest, weights: WeightFormat) -> Option<String> {
        if req.exact {
            return None;
        }
        let auto = PrecisionConfig::auto_for(weights);
        let mut chose = Vec::new();
        if req.kv == KvCacheChoice::Auto {
            chose.push(format!("kv={}", auto.kv.as_str()));
        }
        if req.gemm_a == GemmInputChoice::Auto {
            chose.push(format!("gemm_a={}", auto.gemm_a.as_str()));
        }
        if chose.is_empty() {
            return None;
        }
        let why = if weights.is_nvfp4() {
            format!(
                "NVFP4 weights: an FP8 KV cache as for FP8 weights, {}",
                if NVFP4_AUTO_GEMM_A == GemmInput::Fp4 {
                    "FP4 activations on the prompts (W4A4; --gemm-a bf16 for W4A16)"
                } else {
                    "BF16 activations (W4A16; --gemm-a fp4 for W4A4)"
                }
            )
        } else if !weights.is_fp8() {
            "BF16 weights: an FP8 KV cache is an opt-in, --kv-cache-dtype fp8".to_string()
        } else {
            // What `auto` chose is credited, never what was forced; the one diagnosed exception
            // (block-scaled FP8 weights with an FP8 KV cache and FP8 activations on every
            // projection) is named whenever the run is that configuration.
            let what = match (
                req.kv == KvCacheChoice::Auto,
                req.gemm_a == GemmInputChoice::Auto,
            ) {
                (true, true) => "the FP8 KV cache and FP8 activations",
                (true, false) => "the FP8 KV cache",
                _ => "FP8 activations",
            };
            let exception = weights == WeightFormat::Fp8Block128
                && PrecisionConfig::resolve(req, weights).is_ok_and(|c| {
                    c.kv == KvDtype::Fp8E4m3 && c.gemm_a == GemmInput::Fp8 { keep_bf16: None }
                });
            format!(
                "FP8 weights: {what} passed their references for this weight format{}",
                if exception {
                    ", with one diagnosed exception (03-three-turns, docs/checks.md)"
                } else {
                    ""
                }
            )
        };
        Some(format!("auto chose {} ({why})", chose.join(" ")))
    }

    /// True when every field is at its exact value.
    pub fn is_exact(&self) -> bool {
        *self == PrecisionConfig::EXACT
    }

    /// Makes `kernels` run this configuration's kernel choices (`attention_p`, `gemm_a`); the KV
    /// cache's type is the pool's ([`StateSpec::with_kv`](crate::StateSpec::with_kv)).
    pub fn apply(&self, kernels: &mut Kernels) {
        kernels.attention_p = self.attention_p;
        kernels.gemm_a = self.gemm_a;
    }

    /// The linear route this configuration serves a checkpoint of `weights` with (0.7.0): the
    /// reproducible mode (`reproducible`) sends every projection to the GEMM
    /// ([`LinearRoute::MmaAlways`]); `--exact` ([`is_exact`](Self::is_exact)) keeps 0.6.0's GEMV
    /// kernels for decode rows ([`LinearRoute::GemvForSmallBatches`], the owner's decision of 24
    /// December 2026). W4A4 (`gemm_a=fp4`, opt-in) sends its decode rows to the tensor-core
    /// kernel ([`TcFormats::NVFP4`] and [`TcFormats::W4A4`]), on references made for that order
    /// (0.8.0 W2, W3; 0.7.0 kept them on the GEMV). Otherwise decode rows go to the tensor-core
    /// decode kernel ([`LinearRoute::TcForDecodeRows`]):
    /// - in the checkpoint's default configuration ([`is_default_for`](Self::is_default_for):
    ///   what `auto` chooses for its weights, BF16 attention weights), for every format with a
    ///   tc kernel ([`TcFormats::ALL`]: NVFP4, and FP8 whose default references were made on
    ///   that route in 0.7.0 V9);
    /// - in every other configuration, for NVFP4 weights only ([`TcFormats::NVFP4`], as since
    ///   0.7.0 V4): FP8 decode rows keep 0.6.0's GEMV, the order their references were made on
    ///   (FP8's `kv8`, `a8`, nothing on, and the other FP8 format's default: per-tensor FP8 with
    ///   FP8 activations on every projection, block-scaled FP8 with `qkv` kept; 0.7.0 V12).
    ///
    /// BF16 projections and `lm_head` take the GEMV in every configuration (the owner's decision
    /// of 28 December 2026: no BF16 tc kernel in 0.7.0).
    pub fn route(&self, reproducible: bool, weights: WeightFormat) -> LinearRoute {
        if reproducible {
            LinearRoute::MmaAlways
        } else if self.is_exact() {
            LinearRoute::GemvForSmallBatches
        } else if self.gemm_a == GemmInput::Fp4 {
            LinearRoute::TcForDecodeRows {
                formats: TcFormats::NVFP4.union(TcFormats::W4A4),
            }
        } else if self.is_default_for(weights) {
            LinearRoute::default()
        } else {
            LinearRoute::TcForDecodeRows {
                formats: TcFormats::NVFP4,
            }
        }
    }

    /// True for the default configuration of a checkpoint whose weights are `weights`: the KV
    /// cache and activations `auto` chooses for them ([`PrecisionConfig::auto_for`]), BF16
    /// attention weights.
    pub fn is_default_for(&self, weights: WeightFormat) -> bool {
        let auto = PrecisionConfig::auto_for(weights);
        self.attention_p == AttentionP::Bf16 && self.kv == auto.kv && self.gemm_a == auto.gemm_a
    }

    /// The configuration `kernels` runs over a KV pool of type `kv`.
    pub fn of(kernels: &Kernels, kv: KvDtype) -> PrecisionConfig {
        PrecisionConfig {
            attention_p: kernels.attention_p,
            kv,
            gemm_a: kernels.gemm_a,
        }
    }

    /// The start-up line: `precision attention_p=bf16 kv=bf16 gemm_a=bf16`.
    pub fn line(&self) -> String {
        format!("precision {self}")
    }
}

/// Every field as `name=value`, space separated, in declaration order
/// (`attention_p=bf16 kv=bf16 gemm_a=bf16`): the spelling of the start-up line, the bench
/// receipts and the prefix cache's root.
impl fmt::Display for PrecisionConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "attention_p={} kv={} gemm_a={}",
            self.attention_p.as_str(),
            self.kv.as_str(),
            self.gemm_a.as_str()
        )
    }
}
