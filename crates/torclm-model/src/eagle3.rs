//! The EAGLE-3 draft head (0.7.0): its file, its layout and its weights on the device.
//!
//! An EAGLE-3 drafter (Li et al., arXiv 2503.01840) is one decoder layer that reads three of the
//! target's hidden rows (the residual stream entering layers `2`, `L/2` and `L-3`, vLLM's
//! default), folds them to one row (`fc`, `3·hidden → hidden`), concatenates it with the
//! normalized embedding of the last token (`q`, `k` and `v` read `2·hidden` values), and ends on
//! a head over a smaller draft vocabulary whose ids map to the target's through `d2t`
//! (`target = draft + d2t[draft]`). The layout below is the one of RedHat's speculators
//! checkpoints (their `eagle3.py`, read for the names and shapes, not run).
//!
//! [`Eagle3Checkpoint::open`] refuses, before any allocation and with the reason: a folder with a
//! pickle file instead of safetensors, a sharded drafter, the pinned drafter with another SHA-256,
//! a `config.json` this engine does not run, a drafter built for another hidden size or
//! vocabulary, a missing, extra or misshapen tensor (`d2t` included), and a `d2t` mapping a draft
//! id outside the target's vocabulary. The file's embedding table is the target's times a
//! constant (about 0.877 for the pinned drafter against its target's checkpoints, measured row
//! by row in 0.7.0 V10; not the same bits), and the drafter reads it only through its input
//! RMSNorm, where a constant scale cancels: so the target's table is used instead when it is
//! BF16 of the same shape, and the drafter's is neither loaded nor counted. The normalized
//! inputs then differ by BF16 rounding only (the reply cannot change, only the acceptance).
//! [`Eagle3Weights::load`] then copies the rest into an arena of its own. Which drafter a target
//! pins (hub id, revision, SHA-256) and what its embedding table is called are the family's to
//! say (`Family::eagle3_drafter`, `Family::embedding_tensor`). The draft KV cache is one more layer set in the target's
//! pool ([`StateSpec::with_draft_layer`]), counted by the start-up memory plan
//! ([`crate::plan::count_drafter`]).

pub mod quant;
mod weights;

pub use weights::{DraftWeights, Eagle3Weights, Fp8Projection, PROJECTIONS};

use std::collections::BTreeSet;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::checkpoint::open_regular;
use crate::{
    Checkpoint, Dtype, KvDtype, LayerState, LoadError, ModelError, ModelShape, StateSpec,
    TensorInfo, read_config,
};

/// A drafter a family pins: fetched from the hub only at this revision, its weights held to this
/// SHA-256.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedDrafter {
    /// The hub id.
    pub id: &'static str,
    /// The commit.
    pub revision: &'static str,
    /// The SHA-256 of its `model.safetensors` at `revision` (the hub's LFS object id).
    pub sha256: &'static str,
}

/// The drafter's weights: one safetensors file.
pub const WEIGHTS_FILE: &str = "model.safetensors";

/// The drafter's copy of the target's embedding table.
const EMBEDDING: &str = "embed_tokens.weight";
/// The target-to-draft mask: redundant with `d2t`, never loaded.
const T2D: &str = "t2d";

/// Files that hold pickled Python objects: loading one would run code, so they are never read.
const PICKLE_SUFFIXES: [&str; 4] = [".bin", ".pt", ".pth", ".pkl"];

/// The target layers whose input rows the drafter reads: `(2, L/2, L-3)`, vLLM's default for
/// EAGLE-3 (2, 18 and 33 for a target of 36 layers).
pub fn aux_layers(layers: usize) -> [usize; 3] {
    [2, layers / 2, layers.saturating_sub(3)]
}

/// The shapes of the drafter's tensors, from its `config.json` and the target, checked against
/// the file's headers. Shapes are `[rows, columns]` (outermost first), vectors their length.
#[derive(Debug, Clone, PartialEq)]
pub struct Eagle3Layout {
    /// `fc.weight`: `[hidden, 3·hidden]`, the three target rows folded to one.
    pub fc: [u64; 2],
    /// `layers.0.hidden_norm.weight`: the RMSNorm of the folded row.
    pub hidden_norm: u64,
    /// `layers.0.input_layernorm.weight`: the RMSNorm of the token's embedding.
    pub input_layernorm: u64,
    /// `layers.0.post_attention_layernorm.weight`.
    pub post_attention_layernorm: u64,
    /// `q_proj`, `k_proj`, `v_proj`: `[heads·head_dim | kv_heads·head_dim, 2·hidden]` (8,192
    /// columns for a hidden size of 4,096).
    pub qkv: [[u64; 2]; 3],
    /// `o_proj`: `[hidden, heads·head_dim]`.
    pub o: [u64; 2],
    /// `gate_proj`, `up_proj` (`[intermediate, hidden]`) and `down_proj` (`[hidden,
    /// intermediate]`).
    pub mlp: [[u64; 2]; 3],
    /// `norm.weight`: the final RMSNorm.
    pub norm: u64,
    /// `lm_head.weight`: `[draft vocabulary, hidden]` (32,000 rows).
    pub head: [u64; 2],
    /// `d2t`: the draft vocabulary's offsets to target ids, I64.
    pub d2t: u64,
    /// `embed_tokens.weight`: `[target vocabulary, hidden]`.
    pub embed: [u64; 2],
    /// The target layers whose input rows are read ([`aux_layers`]).
    pub aux_layers: [usize; 3],
    /// Query heads of the draft layer.
    pub heads: usize,
    /// Key/value heads of the draft layer.
    pub kv_heads: usize,
    /// Values per head.
    pub head_dim: usize,
    /// The RMSNorm epsilon.
    pub rms_norm_eps: f64,
    /// RoPE's base.
    pub rope_theta: f64,
}

/// The part of the drafter's `config.json` that is read.
#[derive(Debug, Deserialize)]
struct DrafterConfig {
    speculators_model_type: Option<String>,
    draft_vocab_size: u64,
    norm_before_residual: Option<bool>,
    target_hidden_size: Option<u64>,
    /// vLLM's name for the target layers an EAGLE-3 head reads, when the file says (vLLM reads
    /// it in `eagle_config`; the top level and the layer's config are accepted too).
    eagle_aux_hidden_state_layer_ids: Option<Vec<u64>>,
    eagle_config: Option<EagleConfig>,
    transformer_layer_config: LayerConfig,
}

#[derive(Debug, Deserialize)]
struct EagleConfig {
    eagle_aux_hidden_state_layer_ids: Option<Vec<u64>>,
}

#[derive(Debug, Deserialize)]
struct LayerConfig {
    hidden_size: u64,
    intermediate_size: u64,
    num_attention_heads: u64,
    num_key_value_heads: u64,
    head_dim: u64,
    num_hidden_layers: u64,
    vocab_size: u64,
    rms_norm_eps: f64,
    rope_theta: f64,
    rope_scaling: Option<serde_json::Value>,
    attention_bias: Option<bool>,
    mlp_bias: Option<bool>,
    hidden_act: Option<String>,
    eagle_aux_hidden_state_layer_ids: Option<Vec<u64>>,
}

fn refused(detail: impl Into<String>) -> ModelError {
    ModelError::Drafter(detail.into())
}

impl Eagle3Layout {
    /// The layout the drafter's `config_json` describes, refused unless it is one this engine
    /// runs beside `target`: an `eagle3` speculator of one layer, the target's hidden size and
    /// vocabulary, SiLU, no biases, no RoPE scaling, the norm before the residual.
    pub fn from_config(config_json: &str, target: &ModelShape) -> Result<Eagle3Layout, ModelError> {
        let config: DrafterConfig = serde_json::from_str(config_json).map_err(|e| {
            refused(format!(
                "config.json cannot be read as an EAGLE-3 drafter's: {e}"
            ))
        })?;
        let layer = &config.transformer_layer_config;
        if config.speculators_model_type.as_deref() != Some("eagle3") {
            return Err(refused(format!(
                "config.json: `speculators_model_type` is {:?}, not \"eagle3\"",
                config.speculators_model_type
            )));
        }
        let hidden = target.hidden as u64;
        if layer.hidden_size != hidden {
            return Err(refused(format!(
                "the drafter is built for a hidden size of {}; the target's is {hidden}",
                layer.hidden_size
            )));
        }
        if let Some(t) = config.target_hidden_size
            && t != hidden
        {
            return Err(refused(format!(
                "the drafter reads target rows of {t} values; the target's are {hidden}"
            )));
        }
        if layer.vocab_size != target.vocab as u64 {
            return Err(refused(format!(
                "the drafter is built for a vocabulary of {} tokens; the target's has {}",
                layer.vocab_size, target.vocab
            )));
        }
        let checks: [(bool, &str); 6] = [
            (layer.num_hidden_layers == 1, "`num_hidden_layers` is not 1"),
            (layer.rope_scaling.is_none(), "`rope_scaling` is set"),
            (
                layer.attention_bias != Some(true),
                "`attention_bias` is true",
            ),
            (layer.mlp_bias != Some(true), "`mlp_bias` is true"),
            (
                layer.hidden_act.as_deref().is_none_or(|a| a == "silu"),
                "`hidden_act` is not silu",
            ),
            (
                config.norm_before_residual == Some(true),
                "`norm_before_residual` is not true",
            ),
        ];
        if let Some((_, what)) = checks.iter().find(|(ok, _)| !ok) {
            return Err(refused(format!(
                "config.json: {what}; this engine runs the speculators layout only"
            )));
        }
        let heads = layer.num_attention_heads;
        let kv_heads = layer.num_key_value_heads;
        let head_dim = layer.head_dim;
        let draft_vocab = config.draft_vocab_size;
        if heads == 0 || kv_heads == 0 || head_dim == 0 || draft_vocab == 0 {
            return Err(refused(
                "config.json: heads, head size and draft vocabulary must be positive",
            ));
        }
        if draft_vocab > target.vocab as u64 {
            return Err(refused(format!(
                "the draft vocabulary of {draft_vocab} is larger than the target's {}",
                target.vocab
            )));
        }
        let size = |n: u64| usize::try_from(n).map_err(|_| refused("a size out of range"));
        let product = |a: u64, key: &str| {
            a.checked_mul(head_dim).ok_or_else(|| {
                refused(format!(
                    "config.json: `{key}` × `head_dim` ({a} × {head_dim}) overflows"
                ))
            })
        };
        let (q, kv) = (
            product(heads, "num_attention_heads")?,
            product(kv_heads, "num_key_value_heads")?,
        );
        let aux = aux_layers(target.layers);
        // A head trained on other layers would load and draft badly: the file's own list, when
        // it has one (top level or in the layer's config, vLLM's key), must be the target's.
        let in_eagle = config
            .eagle_config
            .as_ref()
            .and_then(|e| e.eagle_aux_hidden_state_layer_ids.as_ref());
        for given in [
            config.eagle_aux_hidden_state_layer_ids.as_ref(),
            layer.eagle_aux_hidden_state_layer_ids.as_ref(),
            in_eagle,
        ]
        .into_iter()
        .flatten()
        {
            if given.iter().map(|&l| l as usize).ne(aux) {
                return Err(refused(format!(
                    "config.json: `eagle_aux_hidden_state_layer_ids` is {given:?}; TorcLM reads \
                     the target's layers {aux:?} (2, L/2, L-3)"
                )));
            }
        }
        let inter = layer.intermediate_size;
        Ok(Eagle3Layout {
            fc: [hidden, 3 * hidden],
            hidden_norm: hidden,
            input_layernorm: hidden,
            post_attention_layernorm: hidden,
            qkv: [[q, 2 * hidden], [kv, 2 * hidden], [kv, 2 * hidden]],
            o: [hidden, q],
            mlp: [[inter, hidden], [inter, hidden], [hidden, inter]],
            norm: hidden,
            head: [draft_vocab, hidden],
            d2t: draft_vocab,
            embed: [target.vocab as u64, hidden],
            aux_layers: aux,
            heads: size(heads)?,
            kv_heads: size(kv_heads)?,
            head_dim: size(head_dim)?,
            rms_norm_eps: layer.rms_norm_eps,
            rope_theta: layer.rope_theta,
        })
    }

    /// Every tensor the file must hold: name, element type and shape (`t2d` aside, which may be
    /// there and is never loaded).
    pub fn tensors(&self) -> Vec<(&'static str, Dtype, Vec<u64>)> {
        let bf16 = |name, shape: &[u64]| (name, Dtype::BF16, shape.to_vec());
        vec![
            ("d2t", Dtype::I64, vec![self.d2t]),
            bf16(EMBEDDING, &self.embed),
            bf16("fc.weight", &self.fc),
            bf16("layers.0.hidden_norm.weight", &[self.hidden_norm]),
            bf16("layers.0.input_layernorm.weight", &[self.input_layernorm]),
            bf16(
                "layers.0.post_attention_layernorm.weight",
                &[self.post_attention_layernorm],
            ),
            bf16("layers.0.self_attn.q_proj.weight", &self.qkv[0]),
            bf16("layers.0.self_attn.k_proj.weight", &self.qkv[1]),
            bf16("layers.0.self_attn.v_proj.weight", &self.qkv[2]),
            bf16("layers.0.self_attn.o_proj.weight", &self.o),
            bf16("layers.0.mlp.gate_proj.weight", &self.mlp[0]),
            bf16("layers.0.mlp.up_proj.weight", &self.mlp[1]),
            bf16("layers.0.mlp.down_proj.weight", &self.mlp[2]),
            bf16("norm.weight", &[self.norm]),
            bf16("lm_head.weight", &self.head),
        ]
    }

    /// Checks the checkpoint's tensors against the layout: every one present with its type and
    /// shape, nothing else but `t2d` (BOOL, one entry a target id).
    pub fn check(&self, ckpt: &Checkpoint) -> Result<(), ModelError> {
        let expected = self.tensors();
        for (name, dtype, shape) in &expected {
            let Some(found) = ckpt.tensors.get(*name) else {
                return Err(refused(format!(
                    "tensor `{name}` is missing; an EAGLE-3 drafter needs it"
                )));
            };
            if found.dtype != *dtype || found.shape != *shape {
                return Err(refused(format!(
                    "tensor `{name}` is {:?} {:?}; this target needs {dtype:?} {shape:?}",
                    found.dtype, found.shape
                )));
            }
        }
        let names: BTreeSet<&str> = expected.iter().map(|(n, _, _)| *n).collect();
        for (name, info) in &ckpt.tensors {
            if name == T2D {
                if info.dtype != Dtype::Bool || info.shape != [self.embed[0]] {
                    return Err(refused(format!(
                        "tensor `t2d` is {:?} {:?}; expected Bool [{}]",
                        info.dtype, info.shape, self.embed[0]
                    )));
                }
            } else if !names.contains(name.as_str()) {
                return Err(refused(format!(
                    "tensor `{name}` is not part of an EAGLE-3 drafter"
                )));
            }
        }
        Ok(())
    }

    /// Whether the drafter can use the target's embedding table instead of its own copy: the
    /// target's is BF16 and of the drafter's shape.
    pub fn shares_embedding(&self, target_embed: Option<&TensorInfo>) -> bool {
        target_embed.is_some_and(|t| t.dtype == Dtype::BF16 && t.shape == self.embed)
    }

    /// The draft layer's KV state: BF16 whatever the target's pool (0.7.0 V11). The drafter's
    /// keys are not normalized per head, so the FP8 store of the fused norm-RoPE kernel does not
    /// apply; BF16 keeps the drafter's attention as trained (acceptance checked on FP8 pools).
    pub fn draft_layer(&self) -> LayerState {
        LayerState::FullAttentionKv {
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            dtype: KvDtype::Bf16,
        }
    }
}

/// How the drafter's file is trusted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pin {
    /// A pinned drafter from the hub: its SHA-256 must be the pinned one.
    Pinned(PinnedDrafter),
    /// A folder the user gave: any SHA-256, logged.
    Logged,
}

/// Where the drafter's embedding table comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Embedding {
    /// The target's (BF16, same shape): the drafter's copy is neither loaded nor counted.
    Shared,
    /// The drafter's own copy, loaded with its weights.
    Own,
}

/// A drafter checked against its target, ready to load.
#[derive(Debug, Clone)]
pub struct Eagle3Checkpoint {
    /// The drafter's folder.
    pub dir: PathBuf,
    /// Its layout.
    pub layout: Eagle3Layout,
    /// The tensors to load (without `t2d`, and without the embedding when it is shared).
    pub ckpt: Checkpoint,
    /// The SHA-256 of `model.safetensors`, lowercase hexadecimal.
    pub sha256: String,
    /// Where its embedding table comes from.
    pub embedding: Embedding,
    /// How its projections are held on the device ([`Eagle3Checkpoint::with_weights`]; BF16
    /// from [`Eagle3Checkpoint::open`]).
    pub weights: DraftWeights,
}

impl Eagle3Checkpoint {
    /// The same drafter, its projections held as `weights` once loaded.
    pub fn with_weights(mut self, weights: DraftWeights) -> Eagle3Checkpoint {
        self.weights = weights;
        self
    }

    /// Opens the drafter in `dir` for `target`, whose embedding table is `target_embed` (`None`
    /// when the target has none of that name), trusting the file as `pin` says. Reads the file
    /// once for its SHA-256, then `config.json`, the header and `d2t` (256 KB); allocates
    /// nothing. Every refusal is a [`ModelError::Drafter`] naming the reason (or the
    /// [`LoadError`] of a file that cannot be read).
    pub fn open(
        dir: &Path,
        target: &ModelShape,
        target_embed: Option<&TensorInfo>,
        pin: Pin,
    ) -> Result<Eagle3Checkpoint, ModelError> {
        let weights = dir.join(WEIGHTS_FILE);
        // An index would let a checkpoint open other files than the one hashed: refused first.
        if dir.join("model.safetensors.index.json").exists() {
            return Err(refused(
                "a sharded drafter (`model.safetensors.index.json`); TorcLM reads one \
                 `model.safetensors`, the file it hashes",
            ));
        }
        if !weights.is_file() {
            if let Some(pickle) = pickle_file(dir)? {
                return Err(refused(format!(
                    "{} is a pickle file, which only Python can load by running code from it; \
                     TorcLM reads `model.safetensors` only",
                    pickle.display()
                )));
            }
            return Err(LoadError::MissingFile { path: weights }.into());
        }
        let sha256 = sha256_file(&weights)?;
        if let Pin::Pinned(p) = pin
            && sha256 != p.sha256
        {
            return Err(refused(format!(
                "{} has SHA-256 {sha256}; {} at {} has {}",
                weights.display(),
                p.id,
                p.revision,
                p.sha256
            )));
        }
        let layout = Eagle3Layout::from_config(&read_config(dir)?, target)?;
        // The hashed file and nothing else: no index is followed, and every tensor is in it.
        let ckpt = Checkpoint::open_single(&weights)?;
        if let Some(t) = ckpt.tensors.values().find(|t| t.file != weights) {
            return Err(refused(format!(
                "tensor `{}` is in {}, not in the hashed file",
                t.name,
                t.file.display()
            )));
        }
        layout.check(&ckpt)?;
        check_d2t(&ckpt, target.vocab as u64)?;
        let embedding = if layout.shares_embedding(target_embed) {
            Embedding::Shared
        } else {
            Embedding::Own
        };
        let mut skip = vec![T2D.to_string()];
        if embedding == Embedding::Shared {
            skip.push(EMBEDDING.to_string());
        }
        Ok(Eagle3Checkpoint {
            dir: dir.to_path_buf(),
            layout,
            ckpt: ckpt.without(&skip),
            sha256,
            embedding,
            weights: DraftWeights::Bf16,
        })
    }

    /// Device bytes the drafter's weights take once loaded (the embedding only when it is its
    /// own): the arena, and under [`DraftWeights::Fp8`] the projections' codes (one byte a
    /// weight) and scale grids (4 bytes a 128 × 128 block) in buffers of their own, in place of
    /// their BF16 values (quantized on the host: no BF16 copy of them reaches the device).
    pub fn device_bytes(&self) -> u64 {
        match self.weights {
            DraftWeights::Bf16 => self.ckpt.device_bytes(),
            DraftWeights::Fp8 => {
                let fp8: u64 = self.fp8_shapes().iter().fold(0u64, |sum, &(_, n, k)| {
                    let cells = (n / quant::BLOCK) as u64 * (k / quant::BLOCK) as u64;
                    sum.saturating_add((n as u64).saturating_mul(k as u64))
                        .saturating_add(cells.saturating_mul(4))
                });
                self.arena_checkpoint().device_bytes().saturating_add(fp8)
            }
        }
    }

    /// The tensors the arena loads: all under [`DraftWeights::Bf16`], all but the projections
    /// under [`DraftWeights::Fp8`].
    pub fn arena_checkpoint(&self) -> Checkpoint {
        match self.weights {
            DraftWeights::Bf16 => self.ckpt.clone(),
            DraftWeights::Fp8 => self.ckpt.without(&PROJECTIONS.map(String::from)),
        }
    }

    /// The projections' names and `[n][k]` shapes, as [`PROJECTIONS`] orders them.
    pub fn fp8_shapes(&self) -> Vec<(&'static str, usize, usize)> {
        PROJECTIONS
            .iter()
            .filter_map(|&name| {
                let t = self.ckpt.tensors.get(name)?;
                Some((name, t.shape[0] as usize, t.shape[1] as usize))
            })
            .collect()
    }
}

/// Refuses a `d2t` that maps a draft id outside the target's vocabulary.
fn check_d2t(ckpt: &Checkpoint, target_vocab: u64) -> Result<(), ModelError> {
    let bytes = ckpt.read_tensor_bytes("d2t")?;
    for (draft, word) in bytes.as_chunks::<8>().0.iter().enumerate() {
        let offset = i64::from_le_bytes(*word);
        let target = (draft as i64).checked_add(offset);
        if !target.is_some_and(|t| t >= 0 && (t as u64) < target_vocab) {
            return Err(refused(format!(
                "`d2t` maps draft id {draft} to {target:?}, outside the target's vocabulary of \
                 {target_vocab}"
            )));
        }
    }
    Ok(())
}

/// The first pickle file at the top of `dir`, if any.
fn pickle_file(dir: &Path) -> Result<Option<PathBuf>, ModelError> {
    let entries = std::fs::read_dir(dir).map_err(|source| LoadError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    let mut found: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| PICKLE_SUFFIXES.iter().any(|s| n.ends_with(s)))
        })
        .collect();
    found.sort();
    Ok(found.into_iter().next())
}

/// The SHA-256 of the file at `path`, lowercase hexadecimal, read in 8 MiB chunks.
pub fn sha256_file(path: &Path) -> Result<String, ModelError> {
    let mut file = open_regular(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let n = file.read(&mut buf).map_err(|source| LoadError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

impl StateSpec {
    /// The same state with the drafter's layer set appended (BF16, [`Eagle3Layout::draft_layer`]):
    /// what the memory plan counts. The draft KV cache is a pool of its own with the target
    /// pool's slots, so it shares the target's block tables.
    pub fn with_draft_layer(mut self, layout: &Eagle3Layout) -> StateSpec {
        self.layers.push(layout.draft_layer());
        self
    }
}
