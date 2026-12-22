//! The weight map: the 11 tensors of each layer, the 3 around them, their names and shapes, and
//! the check of a checkpoint against the configuration.
//!
//! [`check_weights`] reads headers only, so a checkpoint that disagrees with its `config.json`
//! (a missing, extra or misshaped tensor, a vocabulary that does not match the embedding, a
//! dtype other than the format's) is refused before any GPU allocation, naming the tensor.
//!
//! With FP8 weights (`quantization_config`), the seven projections of each layer are e4m3, each
//! with its scale tensor ([`scale_name`]): a BF16 `weight_scale_inv` of `[n / 128, k / 128]`
//! (Qwen's), or an FP32 scalar `weight_scale` (NVIDIA's), which also ships an FP32 scalar
//! `input_scale` per projection and, with a `kv_cache_scheme`, a `k_scale` and a `v_scale` per
//! layer. The embedding, the norms and `lm_head` stay BF16. Every scale is a host tensor
//! ([`host_tensors`]): read at bind time (the weight scales) or never (the others: an FP8 KV
//! cache and FP8 activations compute their own scales), and never placed in the arena.
//!
//! With NVFP4 weights (ModelOpt), each projection `[n][k]` is a U8 `weight` `[n, k / 2]` and an
//! F8_E4M3 `weight_scale` `[n, k / 16]`, both loaded into the arena (fused partners stacked
//! row-wise, [`fused_weights`]), with two FP32 scalars, `weight_scale_2` (the global scale) and
//! `input_scale` (for FP4 activations), and the KV cache scales as for NVIDIA's FP8 file: host
//! tensors, read before the load to check that fused partners share them
//! ([`check_nvfp4_scalars`]).

use std::collections::BTreeSet;

use torclm_model::fp8::projection_grid_cells;
use torclm_model::{Checkpoint, Dtype, FusedWeight, ModelError, WeightFormat};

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

/// The names of layer `layer`'s two fused NVFP4 block-scale regions (the `weight_scale` of q, k
/// and v; of gate and up), beside [`fused_names`]' packed values.
pub fn fused_scale_names(layer: usize) -> (String, String) {
    let (qkv, gate_up) = fused_names(layer);
    (
        format!("{qkv}.weight_scale"),
        format!("{gate_up}.weight_scale"),
    )
}

/// The tensor `scalar` (`weight_scale_2`, `input_scale`, `weight_scale`) of the projection
/// `weight` (`….weight`).
pub(crate) fn beside(weight: &str, scalar: &str) -> String {
    format!("{}{scalar}", weight.trim_end_matches("weight"))
}

/// Each layer's fused weights: `q_proj`, `k_proj` and `v_proj` loaded as one
/// `[(heads + 2 kv_heads) head_dim][hidden]` matrix, and `gate_proj` and `up_proj` as one
/// `[2 intermediate][hidden]` matrix, rows in that order. The forward pass runs one matrix
/// product for each, whose output row holds the queries, keys and values (the gate, then the up
/// projection) side by side. With NVFP4 weights the members are the packed values, and their
/// block scales are fused the same way ([`fused_scale_names`]): one row of scales per row of
/// values, so the stacked scales follow the stacked rows.
pub fn fused_weights(c: &Qwen3Config) -> Vec<FusedWeight> {
    let nvfp4 = c.weight_format.is_nvfp4();
    (0..c.num_hidden_layers)
        .flat_map(|layer| {
            let names = LayerTensors::names(layer);
            let (qkv, gate_up) = fused_names(layer);
            let qkv_members = vec![names.q_proj, names.k_proj, names.v_proj];
            let gate_up_members = vec![names.gate_proj, names.up_proj];
            let mut fused = Vec::new();
            if nvfp4 {
                let (qkv_scales, gate_up_scales) = fused_scale_names(layer);
                let scales = |members: &[String]| {
                    members.iter().map(|m| beside(m, "weight_scale")).collect()
                };
                fused.push(FusedWeight {
                    name: qkv_scales,
                    members: scales(&qkv_members),
                });
                fused.push(FusedWeight {
                    name: gate_up_scales,
                    members: scales(&gate_up_members),
                });
            }
            fused.push(FusedWeight {
                name: qkv,
                members: qkv_members,
            });
            fused.push(FusedWeight {
                name: gate_up,
                members: gate_up_members,
            });
            fused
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

/// The seven projections of layer `layer`, in the order q, k, v, o, gate, up, down: the matrices
/// an FP8 checkpoint stores in e4m3.
pub fn projection_names(layer: usize) -> [String; 7] {
    let n = LayerTensors::names(layer);
    [
        n.q_proj,
        n.k_proj,
        n.v_proj,
        n.o_proj,
        n.gate_proj,
        n.up_proj,
        n.down_proj,
    ]
}

/// The name of the scale tensor of the projection `weight` (`….weight`) in a checkpoint of
/// `format`: `….weight_scale_inv` or `….weight_scale`; `None` for BF16 (or a name that does not
/// end in `weight`).
pub fn scale_name(weight: &str, format: WeightFormat) -> Option<String> {
    let suffix = format.scale_suffix()?;
    let base = weight.strip_suffix("weight")?;
    Some(format!("{base}{suffix}"))
}

/// One tensor the configuration expects: its name, shape and dtype, and whether it is a host
/// tensor (a scale).
struct Expected {
    name: String,
    shape: Vec<u64>,
    dtype: Dtype,
    host: bool,
}

/// Every tensor the configuration expects with its dtype, in model order: [`expected_tensors`]
/// in BF16, or with FP8 weights each projection in e4m3 followed by its scale tensors.
fn layout(c: &Qwen3Config) -> Vec<Expected> {
    let format = c.weight_format;
    let tensor = |name: String, shape: Vec<u64>, dtype: Dtype, host: bool| Expected {
        name,
        shape,
        dtype,
        host,
    };
    let scalar = |name: String| tensor(name, Vec::new(), Dtype::F32, true);
    // A ModelOpt `kv_cache_scheme`'s `k_scale` and `v_scale`, after the key and value projections.
    let kv_scales = |all: &mut Vec<Expected>, base: &str| {
        if c.kv_cache_scales {
            if base.ends_with("self_attn.k_proj.") {
                all.push(scalar(format!("{base}k_scale")));
            } else if base.ends_with("self_attn.v_proj.") {
                all.push(scalar(format!("{base}v_scale")));
            }
        }
    };
    let projections: BTreeSet<String> = (0..c.num_hidden_layers)
        .flat_map(projection_names)
        .collect();
    let mut all = Vec::new();
    for (name, shape) in expected_tensors(c) {
        let Some(scale) = scale_name(&name, format).filter(|_| projections.contains(&name)) else {
            all.push(tensor(name, shape, Dtype::BF16, false));
            continue;
        };
        let base = name.trim_end_matches("weight").to_string();
        if format.is_nvfp4() {
            let (n, k) = (shape[0], shape[1]);
            let group = torclm_model::nvfp4::GROUP as u64;
            all.push(tensor(name.clone(), vec![n, k / 2], Dtype::U8, false));
            all.push(tensor(scale, vec![n, k / group], Dtype::F8E4M3, false));
            all.push(scalar(format!("{base}weight_scale_2")));
            if c.input_scales {
                all.push(scalar(format!("{base}input_scale")));
            }
            kv_scales(&mut all, &base);
            continue;
        }
        let scale_shape = match format {
            WeightFormat::Fp8Block128 => vec![shape[0] / 128, shape[1] / 128],
            _ => Vec::new(),
        };
        let scale_dtype = match format {
            WeightFormat::Fp8Block128 => Dtype::BF16,
            _ => Dtype::F32,
        };
        all.push(tensor(name.clone(), shape, Dtype::F8E4M3, false));
        all.push(tensor(scale, scale_shape, scale_dtype, true));
        if format == WeightFormat::Fp8PerTensor {
            all.push(scalar(format!("{base}input_scale")));
        }
        kv_scales(&mut all, &base);
    }
    all
}

/// The scale tensors of an FP8 checkpoint (every weight scale; NVIDIA's input and KV cache
/// scales too), or the FP32 scalars of an NVFP4 one (global, input and KV cache scales; its
/// block scales are loaded), in model order: read on the host or not at all, never loaded.
/// Empty for BF16.
pub fn host_tensors(c: &Qwen3Config) -> Vec<String> {
    layout(c)
        .into_iter()
        .filter(|t| t.host)
        .map(|t| t.name)
        .collect()
}

/// Device bytes of the FP8 scale grids the forward pass uploads at bind: one FP32 per 128 x 128
/// block of every projection (1,695,744 for Qwen3-8B), 0 for BF16.
pub fn scale_grid_bytes(c: &Qwen3Config) -> u64 {
    if !c.weight_format.is_fp8() {
        return 0;
    }
    4u64.saturating_mul(projection_grid_cells(&c.shape()))
}

/// The note `serve`, `chat` and `inspect` print when the checkpoint ships KV cache scales
/// (`k_scale`, `v_scale`, NVIDIA's) and `input_scale`, which this engine recognises and does not
/// use (their values are never read): an FP8 KV cache and FP8 activations compute their own scales from each row (the
/// owner's decision of 12 December 2026); none otherwise.
pub fn weight_notes(ckpt: &Checkpoint) -> Vec<String> {
    let ships = ckpt
        .tensors
        .keys()
        .any(|n| n.ends_with(".k_scale") || n.ends_with(".v_scale"));
    let nvfp4 = ckpt.tensors.keys().any(|n| n.ends_with(".weight_scale_2"));
    if ships && nvfp4 {
        vec![
            "KV cache scales (k_scale, v_scale per layer) recognised, not used: FP8 KV computes \
             its own scales; input_scale is for FP4 activations (--gemm-a fp4)"
                .to_string(),
        ]
    } else if ships {
        vec![
            "KV cache scales (k_scale, v_scale per layer) and input_scale recognised, not used: \
             FP8 KV and FP8 activations compute their own scales"
                .to_string(),
        ]
    } else {
        Vec::new()
    }
}

/// Refuses an NVFP4 checkpoint whose fused partners (q, k and v; gate and up) do not share one
/// `weight_scale_2` and one `input_scale` (when it ships input scales), or whose scalar is not a positive finite number
/// (`o_proj` and `down_proj` included), naming the fused region: the engine keeps one global
/// scale per fused region, so a file where they differ cannot be served right. `read(name)`
/// gives an FP32 scalar tensor's value. Nothing to check (`Ok`) for another format. Run before
/// the load, so a refusal comes before any allocation.
pub fn check_nvfp4_scalars(
    c: &Qwen3Config,
    mut read: impl FnMut(&str) -> Result<f32, ModelError>,
) -> Result<(), ModelError> {
    if !c.weight_format.is_nvfp4() {
        return Ok(());
    }
    for layer in 0..c.num_hidden_layers {
        let n = LayerTensors::names(layer);
        let (qkv, gate_up) = fused_names(layer);
        let regions = [
            (qkv, vec![n.q_proj, n.k_proj, n.v_proj]),
            (n.o_proj.clone(), vec![n.o_proj]),
            (gate_up, vec![n.gate_proj, n.up_proj]),
            (n.down_proj.clone(), vec![n.down_proj]),
        ];
        let scalars: &[&str] = if c.input_scales {
            &["weight_scale_2", "input_scale"]
        } else {
            &["weight_scale_2"]
        };
        for (region, members) in regions {
            for &what in scalars {
                let values = members
                    .iter()
                    .map(|m| {
                        let name = beside(m, what);
                        read(&name).map(|v| (name, v))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                torclm_model::nvfp4::one_scale(&region, what, &values)?;
            }
        }
    }
    Ok(())
}

/// Refuses an NVFP4 checkpoint with a NaN or negative E4M3 block scale in any projection's
/// `weight_scale` (`torclm_model::nvfp4::check_block_scales`), naming the tensor; `read(name)`
/// gives a tensor's bytes. Nothing to check for another format. 434 MB on the 8B checkpoint, read
/// once before the load.
pub fn check_nvfp4_block_scales(
    c: &Qwen3Config,
    mut read: impl FnMut(&str) -> Result<Vec<u8>, ModelError>,
) -> Result<(), ModelError> {
    if !c.weight_format.is_nvfp4() {
        return Ok(());
    }
    for layer in 0..c.num_hidden_layers {
        for weight in projection_names(layer) {
            let name = beside(&weight, "weight_scale");
            torclm_model::nvfp4::check_block_scales(&name, &read(&name)?)?;
        }
    }
    Ok(())
}

/// Refuses a checkpoint that is not exactly the expected tensors: the first missing one (in
/// model order), then one of the wrong shape or dtype, then the first extra one (in name order).
/// The dtypes are the format's: all BF16, or the projections e4m3 with their scales (module
/// documentation). An untied checkpoint without `lm_head.weight` is refused as missing it.
/// With tied embeddings a stray `lm_head.weight` is accepted if it is `[vocab, hidden]` BF16
/// (refused naming it otherwise): it is not loaded.
/// Headers only: nothing is read from the weights and nothing is allocated.
pub fn check_weights(c: &Qwen3Config, ckpt: &Checkpoint) -> Result<(), ModelError> {
    let expected = layout(c);
    // A stray head of a tied checkpoint is not loaded, but it must be what it says it is.
    let stray = (c.tie_word_embeddings && ckpt.tensors.contains_key(LM_HEAD)).then(|| Expected {
        name: LM_HEAD.to_string(),
        shape: vec![c.vocab_size as u64, c.hidden_size as u64],
        dtype: Dtype::BF16,
        host: false,
    });
    for want in expected.iter().chain(&stray) {
        let name = &want.name;
        let Some(found) = ckpt.tensors.get(name) else {
            return Err(ModelError::MissingTensor { name: name.clone() });
        };
        if found.shape != want.shape {
            return Err(ModelError::TensorShape {
                name: name.clone(),
                expected: want.shape.clone(),
                found: found.shape.clone(),
            });
        }
        if found.dtype != want.dtype {
            return Err(ModelError::TensorDtype {
                name: name.clone(),
                expected: want.dtype,
                found: found.dtype,
            });
        }
    }
    let mut known: BTreeSet<&str> = expected.iter().map(|t| t.name.as_str()).collect();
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
