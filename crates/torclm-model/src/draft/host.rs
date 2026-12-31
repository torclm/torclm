//! The draft head's buffers and weights on the host, for the checks.

use torclm_gpu::Gpu;
use torclm_kernels::Bf16;

use super::{DraftHead, Proj};

/// An FP8 projection on the host: its e4m3 codes and its FP32 grid.
pub type Fp8Host = (Vec<u8>, Vec<f32>);
use crate::ModelError;

/// A buffer of the last pass, for the checks' stage-by-stage reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// `fc`'s output (or the slot's row), `[rows][hidden]`.
    H,
    /// `[en | hn]` interleaved, `[rows][2 hidden]`.
    Cat,
    /// The queries before RoPE.
    Q,
    /// The keys before RoPE.
    K,
    /// The values.
    V,
    /// The queries after RoPE.
    QRot,
    /// The attention output, `[rows][heads · head_dim]`.
    Att,
    /// `o_proj`'s output.
    O,
    /// `hn + o`.
    X,
    /// `post_attention_layernorm(x)`.
    N,
    /// `[gate | up]` interleaved, `[rows][2 inter]`.
    GateUp,
    /// SwiGLU's output.
    Act,
    /// `down_proj`'s output.
    Down,
    /// `x + down`: the pre-norm output.
    Out,
}

impl DraftHead {
    /// The first `rows` rows of the last pass's buffer `stage`, as `f64`, for the checks.
    pub fn stage_to_host(
        &self,
        gpu: &Gpu,
        stage: Stage,
        rows: usize,
    ) -> Result<Vec<f64>, ModelError> {
        let (b, d) = (&self.buffers, &self.dims);
        let (buf, width) = match stage {
            Stage::H => (&b.h, d.hidden),
            Stage::Cat => (&b.cat, 2 * d.hidden),
            Stage::Q => (&b.q, d.q),
            Stage::K => (&b.k, d.kv),
            Stage::V => (&b.v, d.kv),
            Stage::QRot => (&b.q_rot, d.q),
            Stage::Att => (&b.att, d.q),
            Stage::O => (&b.o, d.hidden),
            Stage::X => (&b.x, d.hidden),
            Stage::N => (&b.n, d.hidden),
            Stage::GateUp => (&b.gate_up, 2 * d.inter),
            Stage::Act => (&b.act, d.inter),
            Stage::Down => (&b.down, d.hidden),
            Stage::Out => (&b.out, d.hidden),
        };
        let host = torclm_gpu::copy::buffer_prefix_to_host(gpu, buf, rows * width)?;
        Ok(host.iter().map(|v| f64::from(v.to_f32())).collect())
    }

    /// The first `rows` rows of the last pass's pre-norm output, as `f64`, for the checks.
    pub fn out_to_host(&self, gpu: &Gpu, rows: usize) -> Result<Vec<f64>, ModelError> {
        let h = self.dims.hidden;
        let host = torclm_gpu::copy::buffer_prefix_to_host(gpu, &self.buffers.out, rows * h)?;
        Ok(host.iter().map(|v| f64::from(v.to_f32())).collect())
    }

    /// The draft logits of the last pass's asked rows, as `f64` (`[row][draft vocab]`), for
    /// the checks.
    pub fn logits_to_host(&self, gpu: &Gpu, rows: usize) -> Result<Vec<f64>, ModelError> {
        let v = self.dims.vocab;
        let host = torclm_gpu::copy::buffer_prefix_to_host(gpu, &self.buffers.logits, rows * v)?;
        Ok(host.iter().map(|x| f64::from(x.to_f32())).collect())
    }

    /// The drafter's weight `name` on the host as `f64` (`d2t` aside), for the checks' CPU
    /// reference; `None` for a tensor it does not hold (a shared embedding table). An FP8
    /// projection (0.8.0 W6) is read back as its codes and grid and dequantized on the host
    /// (`torclm_reference::fp8::dequantize`, the 128 × 128 block rule the kernels apply): the
    /// weights the head runs, not the file's.
    pub fn weight_to_host(&self, gpu: &Gpu, name: &str) -> Result<Option<Vec<f64>>, ModelError> {
        let r = &self.regions;
        let proj = match name {
            "fc.weight" => Some(&r.fc),
            "layers.0.self_attn.q_proj.weight" => Some(&r.qkv[0]),
            "layers.0.self_attn.k_proj.weight" => Some(&r.qkv[1]),
            "layers.0.self_attn.v_proj.weight" => Some(&r.qkv[2]),
            "layers.0.self_attn.o_proj.weight" => Some(&r.o),
            "layers.0.mlp.gate_proj.weight" => Some(&r.mlp[0]),
            "layers.0.mlp.up_proj.weight" => Some(&r.mlp[1]),
            "layers.0.mlp.down_proj.weight" => Some(&r.mlp[2]),
            "lm_head.weight" => Some(&r.head),
            _ => None,
        };
        let region = match (name, proj) {
            (_, Some(Proj::Bf16(region))) => region,
            (_, Some(Proj::Fp8(p))) => {
                let (n, k) = self.projection_shape(name);
                let codes = torclm_gpu::copy::buffer_prefix_to_host(gpu, &p.w, n * k)?;
                let grid = torclm_gpu::copy::buffer_prefix_to_host(gpu, &p.scales, p.scales.len())?;
                let bits = torclm_reference::fp8::dequantize(&codes, &grid, n, k)
                    .map_err(ModelError::Drafter)?;
                return Ok(Some(
                    bits.iter()
                        .map(|&b| f64::from(Bf16::from_bits(b).to_f32()))
                        .collect(),
                ));
            }
            ("layers.0.hidden_norm.weight", None) => &r.hidden_norm,
            ("layers.0.input_layernorm.weight", None) => &r.input_norm,
            ("layers.0.post_attention_layernorm.weight", None) => &r.post_norm,
            ("norm.weight", None) => &r.norm,
            ("embed_tokens.weight", None) => match &r.embed {
                Some(region) => region,
                None => return Ok(None),
            },
            _ => return Ok(None),
        };
        let bytes = torclm_gpu::copy_to_host(gpu, &self.arena, region)?;
        Ok(Some(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f64::from(Bf16::from_bits(u16::from_le_bytes(*b)).to_f32()))
                .collect(),
        ))
    }

    /// Projection `name`'s FP8 codes and grid as the device holds them (0.8.0 W6), for the
    /// checks; `None` when it is not an FP8 projection.
    pub fn fp8_to_host(
        &self,
        gpu: &Gpu,
        name: &str,
    ) -> Result<Option<Fp8Host>, ModelError> {
        let r = &self.regions;
        let proj = match name {
            "fc.weight" => &r.fc,
            "layers.0.self_attn.q_proj.weight" => &r.qkv[0],
            "layers.0.self_attn.k_proj.weight" => &r.qkv[1],
            "layers.0.self_attn.v_proj.weight" => &r.qkv[2],
            "layers.0.self_attn.o_proj.weight" => &r.o,
            "layers.0.mlp.gate_proj.weight" => &r.mlp[0],
            "layers.0.mlp.up_proj.weight" => &r.mlp[1],
            "layers.0.mlp.down_proj.weight" => &r.mlp[2],
            "lm_head.weight" => &r.head,
            _ => return Ok(None),
        };
        let Proj::Fp8(p) = proj else {
            return Ok(None);
        };
        let codes = torclm_gpu::copy::buffer_prefix_to_host(gpu, &p.w, p.w.len())?;
        let grid = torclm_gpu::copy::buffer_prefix_to_host(gpu, &p.scales, p.scales.len())?;
        Ok(Some((codes, grid)))
    }

    /// The `[n][k]` shape of projection `name` (from the layout).
    fn projection_shape(&self, name: &str) -> (usize, usize) {
        let l = &self.layout;
        let s = match name {
            "fc.weight" => l.fc,
            "layers.0.self_attn.q_proj.weight" => l.qkv[0],
            "layers.0.self_attn.k_proj.weight" => l.qkv[1],
            "layers.0.self_attn.v_proj.weight" => l.qkv[2],
            "layers.0.self_attn.o_proj.weight" => l.o,
            "layers.0.mlp.gate_proj.weight" => l.mlp[0],
            "layers.0.mlp.up_proj.weight" => l.mlp[1],
            "layers.0.mlp.down_proj.weight" => l.mlp[2],
            _ => l.head,
        };
        (s[0] as usize, s[1] as usize)
    }

    /// The keys (after RoPE) and values of the draft cache's first `slots` slots, as `f64`
    /// (`[slot][kv heads · head_dim]` each), for the checks.
    pub fn kv_prefix_to_host(
        &self,
        gpu: &Gpu,
        slots: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), ModelError> {
        let width = self.dims.kv;
        let crate::LayerKv { view, .. } = self.kv.layer(0);
        let crate::state::KvView::Bf16 { k, v } = view else {
            return Err(ModelError::Shape {
                block: "draft",
                detail: "the draft cache is not BF16".to_string(),
            });
        };
        let read = |b: &cuda_core::DeviceBuffer<Bf16>| -> Result<Vec<f64>, ModelError> {
            let host = torclm_gpu::copy::buffer_prefix_to_host(gpu, b, slots * width)?;
            Ok(host.iter().map(|x| f64::from(x.to_f32())).collect())
        };
        Ok((read(k)?, read(v)?))
    }

    /// `d2t`: the target id of draft id `i` is `i + d2t[i]`.
    pub fn d2t(&self) -> &[i64] {
        &self.d2t
    }
}
