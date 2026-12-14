//! The same model on the CPU in float64, built from `torclm_reference::ops`: what the GPU
//! forward pass is checked against.
//!
//! Every operation is computed in float64 and rounded to BF16 at the points the kernels round
//! (the norm output before the weight multiply, each projection output, the RoPE products and
//! sum, SiLU and its product, every residual add, the logits). Attention keeps its scores and
//! probabilities unrounded, as the kernel keeps them in FP32. It is slow on purpose: written to
//! be read beside `forward.rs`, line for line.

use torclm_reference::ops;

use crate::{LayerTensors, Qwen3Config};

/// One layer's weights, as float64 (BF16 values widened, so exact).
pub type LayerWeightsF64 = LayerTensors<Vec<f64>>;

/// The whole model's weights, as float64.
#[derive(Debug, Clone)]
pub struct ModelWeightsF64 {
    /// `[vocab][hidden]`.
    pub embed: Vec<f64>,
    /// One entry per layer.
    pub layers: Vec<LayerWeightsF64>,
    /// `[hidden]`.
    pub final_norm: Vec<f64>,
    /// `[vocab][hidden]`.
    pub lm_head: Vec<f64>,
}

/// The epsilon as the kernels use it: the configuration's value as an `f32`, widened back, so
/// both sides use one number.
fn eps(c: &Qwen3Config) -> f64 {
    f64::from(c.rms_norm_eps as f32)
}

/// One decoder layer over the rows `x` (`rows x hidden`, BF16 values) of tokens at `positions`
/// (consecutive), with the RoPE `table` of [`ops::rope_table`] for positions `0..` (row `p` at
/// `p * head_dim`, covering every position used).
///
/// The attention sees a cache indexed by position, as the engine's does: the rows' own keys and
/// values at their positions, and zeros (the engine's freshly zeroed cache) at any earlier
/// position. From position 0, that is a prefill of the whole sequence.
///
/// # Panics
/// If the sizes do not match the configuration, the positions are not consecutive, or the table
/// is too short.
pub fn layer_f64(
    c: &Qwen3Config,
    w: &LayerWeightsF64,
    x: &[f64],
    positions: &[u32],
    table: &[f64],
) -> Vec<f64> {
    layer_f64_parts(c, w, x, positions, table).out
}

/// The computed addends of a layer's two residual adds, `o` and `a`, the stream `h` between them,
/// and the layer's output (all BF16 values).
#[derive(Debug, Clone, PartialEq)]
pub struct LayerParts {
    /// The attention output, `o` (the `o_proj` output): `h = round(x + o)`.
    pub attn: Vec<f64>,
    /// The residual stream after attention, `h`.
    pub residual: Vec<f64>,
    /// The feed-forward output, `a` (the down projection).
    pub mlp: Vec<f64>,
    /// The layer's output, `round(h + a)`.
    pub out: Vec<f64>,
}

/// [`layer_f64`], keeping the addends of the residual adds: the layer check derives its bound
/// from them.
pub fn layer_f64_parts(
    c: &Qwen3Config,
    w: &LayerWeightsF64,
    x: &[f64],
    positions: &[u32],
    table: &[f64],
) -> LayerParts {
    layer_f64_parts_reading(c, w, x, positions, table, &mut |k, v, first| {
        let kv_width = c.num_key_value_heads * c.head_dim;
        let mut k_cache = vec![0.0; first * kv_width];
        let mut v_cache = k_cache.clone();
        k_cache.extend_from_slice(k);
        v_cache.extend_from_slice(v);
        (k_cache, v_cache)
    })
}

/// What a layer's attention reads: given the rows' own keys (after RoPE) and values, and the
/// first row's position, the keys and values of positions `0..first + rows` (rows of
/// `kv_heads * head_dim`).
pub type KvRead<'a> = dyn FnMut(&[f64], &[f64], usize) -> (Vec<f64>, Vec<f64>) + 'a;

/// [`layer_f64_parts`] with the cache attention reads given by `read`: an FP8 pool's rows as
/// the GPU stored and reads them back (`checks_kv8`), instead of the reference's own rows behind
/// zeros.
pub fn layer_f64_parts_reading(
    c: &Qwen3Config,
    w: &LayerWeightsF64,
    x: &[f64],
    positions: &[u32],
    table: &[f64],
    read: &mut KvRead<'_>,
) -> LayerParts {
    let (hidden, head_dim, inter) = (c.hidden_size, c.head_dim, c.intermediate_size);
    let (heads, kv_heads) = (c.num_attention_heads, c.num_key_value_heads);
    let (q_width, kv_width) = (heads * head_dim, kv_heads * head_dim);
    let rows = positions.len();
    assert_eq!(x.len(), rows * hidden, "x holds {rows} rows");
    assert!(
        positions.windows(2).all(|p| p[1] == p[0] + 1),
        "positions must be consecutive"
    );
    let eps = eps(c);

    // Attention: x + o_proj(attention(rope(q_norm(q)), rope(k_norm(k)), v)).
    let normed = ops::rms_norm(x, hidden, &w.input_norm, eps);
    let q = ops::matmul_t(&normed, &w.q_proj, rows, hidden, q_width).0;
    let k = ops::matmul_t(&normed, &w.k_proj, rows, hidden, kv_width).0;
    let v = ops::matmul_t(&normed, &w.v_proj, rows, hidden, kv_width).0;
    let q = ops::rms_norm(&q, head_dim, &w.q_norm, eps); // per head: rows of head_dim
    let k = ops::rms_norm(&k, head_dim, &w.k_norm, eps);
    let rows_table: Vec<f64> = positions
        .iter()
        .flat_map(|&p| table[p as usize * head_dim..][..head_dim].iter().copied())
        .collect();
    let q = ops::rope(&q, heads, head_dim, &rows_table);
    let k = ops::rope(&k, kv_heads, head_dim, &rows_table);

    let first = positions.first().map_or(0, |&p| p as usize);
    let (k_cache, v_cache) = read(&k, &v, first);
    assert_eq!(k_cache.len(), (first + rows) * kv_width, "the keys read");
    assert_eq!(v_cache.len(), (first + rows) * kv_width, "the values read");
    let scale = f64::from((1.0 / (head_dim as f64).sqrt()) as f32);
    let attn = ops::attention(
        &q, &k_cache, &v_cache, heads, kv_heads, head_dim, first, scale,
    )
    .out;
    let o = ops::matmul_t(&attn, &w.o_proj, rows, q_width, hidden).0;
    let x = ops::add(x, &o);

    // Feed-forward: x + down_proj(silu(gate_proj(n)) * up_proj(n)), n = post_norm(x).
    let normed = ops::rms_norm(&x, hidden, &w.post_norm, eps);
    let gate = ops::matmul_t(&normed, &w.gate_proj, rows, hidden, inter).0;
    let up = ops::matmul_t(&normed, &w.up_proj, rows, hidden, inter).0;
    let act = ops::swiglu(&gate, &up);
    let down = ops::matmul_t(&act, &w.down_proj, rows, inter, hidden).0;
    LayerParts {
        out: ops::add(&x, &down),
        attn: o,
        residual: x,
        mlp: down,
    }
}

/// The logits of the rows `logit_rows` of the sequence `tokens` at `positions`: embedding, every
/// layer ([`layer_f64`]), the final norm on those rows, `lm_head`, rounded to BF16 as the engine
/// returns them.
pub fn logits_f64(
    c: &Qwen3Config,
    w: &ModelWeightsF64,
    tokens: &[u32],
    positions: &[u32],
    table: &[f64],
    logit_rows: &[usize],
) -> Vec<Vec<f64>> {
    let hidden = c.hidden_size;
    let mut x = ops::embed(&w.embed, hidden, tokens);
    for layer in &w.layers {
        x = layer_f64(c, layer, &x, positions, table);
    }
    let picked: Vec<f64> = logit_rows
        .iter()
        .flat_map(|&r| x[r * hidden..][..hidden].iter().copied())
        .collect();
    let normed = ops::rms_norm(&picked, hidden, &w.final_norm, eps(c));
    let logits = ops::matmul_t(&normed, &w.lm_head, logit_rows.len(), hidden, c.vocab_size).0;
    logits.chunks(c.vocab_size).map(<[f64]>::to_vec).collect()
}
