//! The weight map: the 11 tensors of each layer, the 3 around them, their names and shapes, and
//! the check of a checkpoint against the configuration.
//!
//! [`check_weights`] reads headers only, so a checkpoint that disagrees with its `config.json`
//! (a missing, extra or misshaped tensor, a vocabulary that does not match the embedding, a
//! dtype other than BF16) is refused before any GPU allocation, naming the tensor.

use std::collections::BTreeSet;

use torclm_model::{Checkpoint, Dtype, FusedWeight, ModelError};

use crate::Qwen3Config;

/// The token embedding, `[vocab][hidden]`.
pub const EMBED: &str = "model.embed_tokens.weight";
/// The final norm, `[hidden]`.
pub const FINAL_NORM: &str = "model.norm.weight";
/// The output projection, `[vocab][hidden]`. Its own tensor, unless the configuration ties the
/// embeddings (`tie_word_embeddings`): then the head reads [`EMBED`] and a checkpoint that ships
/// this tensor anyway has it ignored, as `transformers` does.
pub const LM_HEAD: &str = "lm_head.weight";

/// Something for each of the 11 tensors of one decoder layer: their names, shapes, device
/// regions or float64 values. Matrices are `[out][in]`, row-major, as stored.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerTensors<T> {
    /// RMSNorm before attention, `[hidden]`.
    pub input_norm: T,
    /// Query projection, `[heads * head_dim][hidden]`.
    pub q_proj: T,
    /// Key projection, `[kv_heads * head_dim][hidden]`.
    pub k_proj: T,
    /// Value projection, `[kv_heads * head_dim][hidden]`.
    pub v_proj: T,
    /// Output projection, `[hidden][heads * head_dim]`.
    pub o_proj: T,
    /// Per-head RMSNorm of the queries, `[head_dim]`.
    pub q_norm: T,
    /// Per-head RMSNorm of the keys, `[head_dim]`.
    pub k_norm: T,
    /// RMSNorm before the feed-forward layer, `[hidden]`.
    pub post_norm: T,
    /// SwiGLU gate, `[intermediate][hidden]`.
    pub gate_proj: T,
    /// SwiGLU up projection, `[intermediate][hidden]`.
    pub up_proj: T,
    /// Down projection, `[hidden][intermediate]`.
    pub down_proj: T,
}

impl LayerTensors<String> {
    /// The checkpoint's tensor names for layer `layer`.
    pub fn names(layer: usize) -> Self {
        let name = |part: &str| format!("model.layers.{layer}.{part}.weight");
        LayerTensors {
            input_norm: name("input_layernorm"),
            q_proj: name("self_attn.q_proj"),
            k_proj: name("self_attn.k_proj"),
            v_proj: name("self_attn.v_proj"),
            o_proj: name("self_attn.o_proj"),
            q_norm: name("self_attn.q_norm"),
            k_norm: name("self_attn.k_norm"),
            post_norm: name("post_attention_layernorm"),
            gate_proj: name("mlp.gate_proj"),
            up_proj: name("mlp.up_proj"),
            down_proj: name("mlp.down_proj"),
        }
    }
}

impl LayerTensors<Vec<u64>> {
    /// The shapes the configuration gives every layer.
    pub fn shapes(c: &Qwen3Config) -> Self {
        let (hidden, inter) = (c.hidden_size as u64, c.intermediate_size as u64);
        let q = (c.num_attention_heads * c.head_dim) as u64;
        let kv = (c.num_key_value_heads * c.head_dim) as u64;
        let head = c.head_dim as u64;
        LayerTensors {
            input_norm: vec![hidden],
            q_proj: vec![q, hidden],
            k_proj: vec![kv, hidden],
            v_proj: vec![kv, hidden],
            o_proj: vec![hidden, q],
            q_norm: vec![head],
            k_norm: vec![head],
            post_norm: vec![hidden],
            gate_proj: vec![inter, hidden],
            up_proj: vec![inter, hidden],
            down_proj: vec![hidden, inter],
        }
    }
}

impl<T> LayerTensors<T> {
    /// The 11 entries, in the order the layer uses them.
    pub fn into_array(self) -> [T; 11] {
        [
            self.input_norm,
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.o_proj,
            self.q_norm,
            self.k_norm,
            self.post_norm,
            self.gate_proj,
            self.up_proj,
            self.down_proj,
        ]
    }

    /// `f` applied to every entry.
    pub fn map<U>(&self, mut f: impl FnMut(&T) -> U) -> LayerTensors<U> {
        LayerTensors {
            input_norm: f(&self.input_norm),
            q_proj: f(&self.q_proj),
            k_proj: f(&self.k_proj),
            v_proj: f(&self.v_proj),
            o_proj: f(&self.o_proj),
            q_norm: f(&self.q_norm),
            k_norm: f(&self.k_norm),
            post_norm: f(&self.post_norm),
            gate_proj: f(&self.gate_proj),
            up_proj: f(&self.up_proj),
            down_proj: f(&self.down_proj),
        }
    }

    /// `f` applied to every entry, stopping at the first error.
    pub fn try_map<U, E>(
        &self,
        mut f: impl FnMut(&T) -> Result<U, E>,
    ) -> Result<LayerTensors<U>, E> {
        Ok(LayerTensors {
            input_norm: f(&self.input_norm)?,
            q_proj: f(&self.q_proj)?,
            k_proj: f(&self.k_proj)?,
            v_proj: f(&self.v_proj)?,
            o_proj: f(&self.o_proj)?,
            q_norm: f(&self.q_norm)?,
            k_norm: f(&self.k_norm)?,
            post_norm: f(&self.post_norm)?,
            gate_proj: f(&self.gate_proj)?,
            up_proj: f(&self.up_proj)?,
            down_proj: f(&self.down_proj)?,
        })
    }
}

/// The names of layer `layer`'s two fused weights (not tensor names: regions of the arena).
pub fn fused_names(layer: usize) -> (String, String) {
    (
        format!("model.layers.{layer}.self_attn.qkv_proj"),
        format!("model.layers.{layer}.mlp.gate_up_proj"),
    )
}

/// Each layer's fused weights: `q_proj`, `k_proj` and `v_proj` loaded as one
/// `[(heads + 2 kv_heads) head_dim][hidden]` matrix, and `gate_proj` and `up_proj` as one
/// `[2 intermediate][hidden]` matrix, rows in that order. The forward pass runs one matrix
/// product for each, whose output row holds the queries, keys and values (the gate, then the up
/// projection) side by side.
pub fn fused_weights(c: &Qwen3Config) -> Vec<FusedWeight> {
    (0..c.num_hidden_layers)
        .flat_map(|layer| {
            let names = LayerTensors::names(layer);
            let (qkv, gate_up) = fused_names(layer);
            [
                FusedWeight {
                    name: qkv,
                    members: vec![names.q_proj, names.k_proj, names.v_proj],
                },
                FusedWeight {
                    name: gate_up,
                    members: vec![names.gate_proj, names.up_proj],
                },
            ]
        })
        .collect()
}

/// Every tensor the configuration expects, with its shape: the embedding, 11 per layer, the
/// final norm and `lm_head` (399 for Qwen3-8B; without `lm_head` when the embeddings are tied).
pub fn expected_tensors(c: &Qwen3Config) -> Vec<(String, Vec<u64>)> {
    let (hidden, vocab) = (c.hidden_size as u64, c.vocab_size as u64);
    let shapes = LayerTensors::shapes(c).into_array();
    let mut all = vec![(EMBED.to_string(), vec![vocab, hidden])];
    for layer in 0..c.num_hidden_layers {
        let names = LayerTensors::names(layer).into_array();
        all.extend(names.into_iter().zip(shapes.iter().cloned()));
    }
    all.push((FINAL_NORM.to_string(), vec![hidden]));
    if !c.tie_word_embeddings {
        all.push((LM_HEAD.to_string(), vec![vocab, hidden]));
    }
    all
}

/// Refuses a checkpoint that is not exactly the expected tensors: the first missing one (in
/// model order), then one of the wrong shape or dtype, then the first extra one (in name order).
/// An untied checkpoint without `lm_head.weight` is refused as missing it. With tied embeddings
/// a stray `lm_head.weight` is accepted if it is `[vocab, hidden]` BF16 (refused naming it
/// otherwise): it is not loaded.
/// Headers only: nothing is read from the weights and nothing is allocated.
pub fn check_weights(c: &Qwen3Config, ckpt: &Checkpoint) -> Result<(), ModelError> {
    let expected = expected_tensors(c);
    // A stray head of a tied checkpoint is not loaded, but it must be what it says it is.
    let stray = (c.tie_word_embeddings && ckpt.tensors.contains_key(LM_HEAD)).then(|| {
        (
            LM_HEAD.to_string(),
            vec![c.vocab_size as u64, c.hidden_size as u64],
        )
    });
    for (name, shape) in expected.iter().chain(&stray) {
        let Some(found) = ckpt.tensors.get(name) else {
            return Err(ModelError::MissingTensor { name: name.clone() });
        };
        if &found.shape != shape {
            return Err(ModelError::TensorShape {
                name: name.clone(),
                expected: shape.clone(),
                found: found.shape.clone(),
            });
        }
        if found.dtype != Dtype::BF16 {
            return Err(ModelError::TensorDtype {
                name: name.clone(),
                expected: Dtype::BF16,
                found: found.dtype,
            });
        }
    }
    let mut known: BTreeSet<&str> = expected.iter().map(|(n, _)| n.as_str()).collect();
    if c.tie_word_embeddings {
        known.insert(LM_HEAD);
    }
    match ckpt.tensors.keys().find(|n| !known.contains(n.as_str())) {
        Some(name) => Err(ModelError::UnexpectedTensor { name: name.clone() }),
        None => Ok(()),
    }
}

/// Tensor `name` read from its file and widened to float64 (exact: every BF16 value is a
/// float64 value). For references and checks; refused unless the tensor is BF16.
pub fn read_f64(ckpt: &Checkpoint, name: &str) -> Result<Vec<f64>, ModelError> {
    if let Some(info) = ckpt.tensors.get(name)
        && info.dtype != Dtype::BF16
    {
        return Err(ModelError::TensorDtype {
            name: name.to_string(),
            expected: Dtype::BF16,
            found: info.dtype,
        });
    }
    let bytes = ckpt.read_tensor_bytes(name)?;
    // A BF16 value is the upper half of an `f32`; safetensors stores it little-endian.
    let (pairs, _) = bytes.as_chunks::<2>();
    Ok(pairs
        .iter()
        .map(|&pair| f64::from(f32::from_bits(u32::from(u16::from_le_bytes(pair)) << 16)))
        .collect())
}
