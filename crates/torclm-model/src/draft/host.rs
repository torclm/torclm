//! The draft head's buffers and weights on the host, for the checks.

use torclm_gpu::Gpu;
use torclm_kernels::Bf16;

use super::DraftHead;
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
    /// reference; `None` for a tensor it does not hold (a shared embedding table).
    pub fn weight_to_host(&self, gpu: &Gpu, name: &str) -> Result<Option<Vec<f64>>, ModelError> {
        let region = match name {
            "fc.weight" => &self.regions.fc,
            "layers.0.hidden_norm.weight" => &self.regions.hidden_norm,
            "layers.0.input_layernorm.weight" => &self.regions.input_norm,
            "layers.0.post_attention_layernorm.weight" => &self.regions.post_norm,
            "layers.0.self_attn.q_proj.weight" => &self.regions.qkv[0],
            "layers.0.self_attn.k_proj.weight" => &self.regions.qkv[1],
            "layers.0.self_attn.v_proj.weight" => &self.regions.qkv[2],
            "layers.0.self_attn.o_proj.weight" => &self.regions.o,
            "layers.0.mlp.gate_proj.weight" => &self.regions.mlp[0],
            "layers.0.mlp.up_proj.weight" => &self.regions.mlp[1],
            "layers.0.mlp.down_proj.weight" => &self.regions.mlp[2],
            "norm.weight" => &self.regions.norm,
            "lm_head.weight" => &self.regions.head,
            "embed_tokens.weight" => match &self.regions.embed {
                Some(r) => r,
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
