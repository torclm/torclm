//! The Qwen3 model family (dense decoder: grouped-query attention with a per-head RMSNorm of the
//! queries and keys before RoPE, SwiGLU feed-forward).
//!
//! - [`config`]: `config.json`, with every option this engine does not implement refused.
//! - [`weights`]: the tensors the configuration expects, checked against a checkpoint's
//!   headers before anything is allocated.
//! - [`forward`]: the forward pass on the GPU, a page of calls into the shared blocks.
//! - [`reference`]: the same layer in float64 on the CPU, which the GPU is checked against.
//! - [`fp8`]: FP8 checkpoints' scale grids, built and uploaded at bind.
//! - [`checks`]: the family's GPU self-checks (a tiny random model, and one layer of the real
//!   weights), run by `torclm-gpu-checks`; [`checks_fp8`]: the tiny model with FP8 weights;
//!   [`checks_bands`]: the scale bands of a per-tensor FP8 checkpoint's fused weights;
//!   [`checks_a8`]: the tiny FP8 model with FP8 activations (W8A8); [`checks_kv8`]: the tiny
//!   model on an FP8 KV cache.
//! - [`yarn_check`]: the YaRN RoPE table against the reference implementation's dump.
//!
//! The per-head `q_norm` and `k_norm` are what set Qwen3 apart from a Llama-style layer, and why
//! the family writes its own forward pass.

mod check_compare;
pub mod checks;
pub mod checks_a8;
pub mod checks_bands;
pub mod checks_fp8;
pub mod checks_kv8;
mod checks_layers;
pub mod config;
pub mod forward;
pub mod fp8;
pub mod logits_bound;
pub mod reference;
pub mod weights;
pub mod yarn_check;

use std::path::Path;

use torclm_gpu::Gpu;
use torclm_model::eagle3::PinnedDrafter;
use torclm_model::{
    Checkpoint, Family, FamilyEntry, Forward, FusedWeight, HfOverrides, KvDtype, LayerState,
    ModelError, ModelShape, StateSpec, WeightFormat, WeightMap, Yarn, read_config,
};

pub use config::Qwen3Config;
pub use forward::Qwen3Forward;
pub use weights::{
    EMBED, FINAL_NORM, LM_HEAD, LayerTensors, check_nvfp4_scalars, check_weights, expected_tensors,
    fused_names, fused_weights,
};

/// How the registry finds this family: by the `architectures` of `config.json`.
pub const FAMILY: FamilyEntry = FamilyEntry {
    name: "qwen3",
    architectures: &["Qwen3ForCausalLM"],
    open,
};

/// Reads `config.json` in `dir` (refusing what is not implemented), with `--hf-overrides`
/// applied, into the family.
fn open(dir: &Path, overrides: &HfOverrides) -> Result<Box<dyn Family>, ModelError> {
    let config = Qwen3Config::parse_with(&read_config(dir)?, overrides)?;
    Ok(Box::new(Qwen3::new(config)))
}

/// A Qwen3 model, as its configuration describes it.
#[derive(Debug, Clone)]
pub struct Qwen3 {
    config: Qwen3Config,
    shape: ModelShape,
}

impl Qwen3 {
    /// The family for a parsed configuration.
    pub fn new(config: Qwen3Config) -> Self {
        let shape = config.shape();
        Qwen3 { config, shape }
    }

    /// The configuration.
    pub fn config(&self) -> &Qwen3Config {
        &self.config
    }
}

/// The EAGLE-3 drafter of Qwen3-8B (0.7.0): RedHat's speculators head trained for `Qwen/Qwen3-8B`
/// (Apache-2.0), at the revision 0.7.0 is built and checked with.
pub const QWEN3_8B_EAGLE3: PinnedDrafter = PinnedDrafter {
    id: "RedHatAI/Qwen3-8B-speculator.eagle3",
    revision: "1bd6def50bb39f63760358017b4ce070929a5fb7",
    sha256: "ca1fa9bba3eaa6a42848d6f7aede55ec0cc3a72e23381ee58afb8d594917a69a",
};

impl Family for Qwen3 {
    fn shape(&self) -> &ModelShape {
        &self.shape
    }

    /// Every layer keeps full-attention keys and values: `kv_heads x head_dim`, declared BF16 (the
    /// precision configuration chooses the pool's type, `StateSpec::with_kv`).
    fn state_spec(&self) -> StateSpec {
        let layer = LayerState::FullAttentionKv {
            kv_heads: self.shape.kv_heads,
            head_dim: self.shape.head_dim,
            dtype: KvDtype::Bf16,
        };
        StateSpec {
            layers: vec![layer; self.shape.layers],
        }
    }

    fn check_weights(&self, ckpt: &Checkpoint) -> Result<(), ModelError> {
        check_weights(&self.config, ckpt)
    }

    fn position_note(&self) -> Option<String> {
        self.config.positions_note()
    }

    fn yarn(&self) -> Option<Yarn> {
        self.config.yarn()
    }

    fn context_hint(&self, context: usize) -> Option<String> {
        self.config.context_hint(context)
    }

    fn rope_theta(&self) -> Option<f64> {
        Some(self.config.rope_theta)
    }

    /// Qwen3-8B's ([`QWEN3_8B_EAGLE3`]); no other size pins one.
    fn eagle3_drafter(&self) -> Option<PinnedDrafter> {
        let s = &self.shape;
        (s.hidden == 4096 && s.layers == 36 && s.vocab == 151_936).then_some(QWEN3_8B_EAGLE3)
    }

    fn embedding_tensor(&self) -> Option<&'static str> {
        Some(weights::EMBED)
    }

    fn with_rope_pos_freqs(&self, pos_freqs: &[f32]) -> Result<Box<dyn Family>, ModelError> {
        Ok(Box::new(Qwen3::new(
            self.config.with_rope_pos_freqs(pos_freqs)?,
        )))
    }

    /// The configuration without its `quantization_config`: the projections read as BF16 (a
    /// check's dequantized copy, FP8 or NVFP4). Refused for a BF16 checkpoint.
    fn dequantized(&self) -> Result<Box<dyn Family>, ModelError> {
        if self.config.weight_format == WeightFormat::Bf16 {
            return Err(ModelError::Config {
                field: "quantization_config".to_string(),
                detail: "the checkpoint is BF16 already".to_string(),
            });
        }
        let mut config = self.config.clone();
        config.weight_format = WeightFormat::Bf16;
        config.kv_cache_scales = false;
        config.input_scales = false;
        config.compressed_tensors = false;
        Ok(Box::new(Qwen3::new(config)))
    }

    fn tied_embeddings(&self) -> bool {
        self.config.tie_word_embeddings
    }

    fn skipped_tensors(&self) -> Vec<String> {
        if self.config.tie_word_embeddings {
            vec![LM_HEAD.to_string()]
        } else {
            Vec::new()
        }
    }

    /// q, k and v as one matrix, gate and up as one, per layer ([`fused_weights`]).
    fn fused_weights(&self) -> Vec<FusedWeight> {
        fused_weights(&self.config)
    }

    fn weight_format(&self) -> WeightFormat {
        self.config.weight_format
    }

    /// NVFP4 with input scales: ModelOpt's files and Red Hat's W4A4 ones, not `-NVFP4A16`.
    fn fp4_input_scales(&self) -> bool {
        self.config.weight_format.is_nvfp4() && self.config.input_scales
    }

    /// Compressed-tensors files serve W4A16 only in 0.6.0; otherwise the default (input scales).
    fn fp4_refusal(&self) -> Option<String> {
        if self.config.compressed_tensors {
            return Some(
                "W4A4 on compressed-tensors checkpoints is not checked yet; use --gemm-a bf16"
                    .to_string(),
            );
        }
        (!self.fp4_input_scales()).then(|| {
            "FP4 activations (W4A4) need the checkpoint's input scales; this NVFP4 checkpoint is \
             weight-only (no input_scale): serve it with BF16 activations (W4A16, the default)"
                .to_string()
        })
    }

    fn weight_notes(&self, ckpt: &Checkpoint) -> Vec<String> {
        weights::weight_notes(ckpt)
    }

    /// Every scale tensor of an FP8 checkpoint ([`weights::host_tensors`]).
    fn host_tensors(&self) -> Vec<String> {
        weights::host_tensors(&self.config)
    }

    /// The FP8 scale grids ([`weights::scale_grid_bytes`]).
    fn bound_bytes(&self) -> u64 {
        weights::scale_grid_bytes(&self.config)
    }

    /// For NVFP4: the fused partners' shared scalars ([`check_nvfp4_scalars`]) and every block
    /// scale scanned for NaN or negative bytes ([`weights::check_nvfp4_block_scales`]), read from
    /// their files before anything is allocated.
    fn check_values(&self, ckpt: &Checkpoint) -> Result<(), ModelError> {
        check_nvfp4_scalars(&self.config, |name| {
            let bytes = ckpt.read_tensor_bytes(name)?;
            torclm_model::nvfp4::f32_scalar(name, &bytes)
        })?;
        weights::check_nvfp4_block_scales(&self.config, |name| Ok(ckpt.read_tensor_bytes(name)?))
    }

    /// The forward pass, in the checkpoint's format (BF16, FP8 or NVFP4).
    fn bind(&self, gpu: &Gpu, weights: &WeightMap) -> Result<Box<dyn Forward>, ModelError> {
        Ok(Box::new(Qwen3Forward::bind(&self.config, gpu, weights)?))
    }
}
