//! FP8 weights at bind time: each layer's four scale grids, built on the host from the
//! checkpoint's scale tensors and uploaded once.
//!
//! The forward pass runs four products a layer: the fused q/k/v weight, `o_proj`, the fused
//! gate/up weight and `down_proj`. Each FP8 product reads its weight's grid, one FP32 scale per
//! 128 × 128 block (`torclm_model::fp8`): `o_proj` and `down_proj` their own, the fused weights
//! their members' grids stacked in the order their rows are (q, k, v; gate, up). A per-tensor
//! checkpoint's FP32 scalar fills its matrix's grid, so a fused grid is made of bands, one per
//! member (three different scalars for q, k and v in NVIDIA's checkpoint). Every scale tensor is
//! a host tensor (`WeightMap::host`), read here and never placed in the arena.
//!
//! A grid that does not have exactly one cell per block of its matrix is refused before
//! anything is uploaded: the kernels would refuse it at launch, but a forward pass is never
//! bound half-checked.

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError};
use torclm_model::fp8::{FP8_BLOCK, grid_cells, scale_grid, stack_grids};
use torclm_model::{ModelError, TensorInfo, WeightMap};

use crate::weights::scale_name;
use crate::{LayerTensors, Qwen3Config};

/// One layer's grids on the device, one per product of the forward pass.
pub struct LayerGrids {
    /// The fused q/k/v weight's: q's, k's and v's grids stacked.
    pub qkv: DeviceBuffer<f32>,
    /// `o_proj`'s.
    pub o: DeviceBuffer<f32>,
    /// The fused gate/up weight's: gate's and up's grids stacked.
    pub gate_up: DeviceBuffer<f32>,
    /// `down_proj`'s.
    pub down: DeviceBuffer<f32>,
}

/// One layer's grids on the host, in [`LayerGrids`]' order.
#[derive(Debug, Clone, PartialEq)]
pub struct HostGrids {
    /// The fused q/k/v weight's.
    pub qkv: Vec<f32>,
    /// `o_proj`'s.
    pub o: Vec<f32>,
    /// The fused gate/up weight's.
    pub gate_up: Vec<f32>,
    /// `down_proj`'s.
    pub down: Vec<f32>,
}

/// The `[n][k]` matrix each grid of a layer scales, in [`HostGrids`]' order.
pub fn grid_shapes(c: &Qwen3Config) -> [(usize, usize); 4] {
    let (hidden, inter) = (c.hidden_size, c.intermediate_size);
    let (q, kv) = (
        c.num_attention_heads * c.head_dim,
        c.num_key_value_heads * c.head_dim,
    );
    [
        (q + 2 * kv, hidden),
        (hidden, q),
        (2 * inter, hidden),
        (hidden, inter),
    ]
}

/// Refuses `grid` (named `what`) unless it holds exactly one cell per 128 × 128 block of an
/// `[n][k]` matrix.
pub fn check_grid(what: &str, grid: &[f32], n: usize, k: usize) -> Result<(), ModelError> {
    let cells = grid_cells(n, k);
    if grid.len() != cells {
        return Err(ModelError::Scale {
            name: what.to_string(),
            detail: format!(
                "a grid of {} cells for a [{n}][{k}] matrix, which has {cells} blocks",
                grid.len()
            ),
        });
    }
    Ok(())
}

/// Layer `layer`'s grids, built from its scale tensors: `scale(weight)` gives the scale tensor of
/// the projection `weight` with its bytes. Each grid is checked against its matrix
/// ([`check_grid`]) before it is returned.
pub fn host_grids(
    c: &Qwen3Config,
    layer: usize,
    mut scale: impl FnMut(&str) -> Result<(TensorInfo, Vec<u8>), ModelError>,
) -> Result<HostGrids, ModelError> {
    let format = c.weight_format;
    let names = LayerTensors::names(layer);
    let shapes = LayerTensors::shapes(c);
    let mut grid = |weight: &String, shape: &[u64]| -> Result<Vec<f32>, ModelError> {
        let (n, k) = (shape[0] as usize, shape[1] as usize);
        let name = scale_name(weight, format).ok_or_else(|| ModelError::Scale {
            name: weight.clone(),
            detail: "a BF16 checkpoint has no scales".to_string(),
        })?;
        let (info, bytes) = scale(&name)?;
        scale_grid(&info, &bytes, format, n, k)
    };
    let (q, k, v) = (
        grid(&names.q_proj, &shapes.q_proj)?,
        grid(&names.k_proj, &shapes.k_proj)?,
        grid(&names.v_proj, &shapes.v_proj)?,
    );
    let (gate, up) = (
        grid(&names.gate_proj, &shapes.gate_proj)?,
        grid(&names.up_proj, &shapes.up_proj)?,
    );
    let width = c.hidden_size / FP8_BLOCK;
    let grids = HostGrids {
        qkv: stack_grids(&[&q, &k, &v], width)?,
        o: grid(&names.o_proj, &shapes.o_proj)?,
        gate_up: stack_grids(&[&gate, &up], width)?,
        down: grid(&names.down_proj, &shapes.down_proj)?,
    };
    let [qkv, o, gate_up, down] = grid_shapes(c);
    let (qkv_name, gate_up_name) = crate::fused_names(layer);
    check_grid(&qkv_name, &grids.qkv, qkv.0, qkv.1)?;
    check_grid(&names.o_proj, &grids.o, o.0, o.1)?;
    check_grid(&gate_up_name, &grids.gate_up, gate_up.0, gate_up.1)?;
    check_grid(&names.down_proj, &grids.down, down.0, down.1)?;
    Ok(grids)
}

/// Every layer's grids, read from the host tensors of `weights` (`WeightMap::host`), checked,
/// then uploaded. A missing scale tensor is refused naming it.
pub fn upload_grids(
    c: &Qwen3Config,
    gpu: &Gpu,
    weights: &WeightMap,
) -> Result<Vec<LayerGrids>, ModelError> {
    let read = |name: &str| -> Result<(TensorInfo, Vec<u8>), ModelError> {
        let info = weights
            .host
            .get(name)
            .ok_or_else(|| ModelError::MissingTensor {
                name: name.to_string(),
            })?;
        Ok((info.clone(), info.read_bytes()?))
    };
    // Every layer is built and checked before the first upload.
    let host: Vec<HostGrids> = (0..c.num_hidden_layers)
        .map(|layer| host_grids(c, layer, read))
        .collect::<Result<_, _>>()?;
    let upload = |values: &[f32]| {
        DeviceBuffer::from_host(gpu.stream(), values)
            .map_err(GpuError::driver("uploading an FP8 scale grid"))
    };
    host.iter()
        .map(|g| {
            Ok(LayerGrids {
                qkv: upload(&g.qkv)?,
                o: upload(&g.o)?,
                gate_up: upload(&g.gate_up)?,
                down: upload(&g.down)?,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use torclm_model::{Dtype, WeightFormat};

    use super::*;

    /// A tiny block-scaled configuration: hidden 256, 2 query heads and 1 key/value head of 128,
    /// intermediate 384.
    fn config() -> Qwen3Config {
        let c = Qwen3Config::parse(&config_json().to_string()).unwrap();
        assert_eq!(c.weight_format, WeightFormat::Fp8Block128);
        c
    }

    /// [`config`] with ModelOpt's per-tensor scales.
    fn per_tensor_config() -> Qwen3Config {
        let mut json = config_json();
        let fp8 = serde_json::json!({ "dynamic": false, "num_bits": 8, "type": "float" });
        json["quantization_config"] = serde_json::json!({
            "quant_method": "modelopt",
            "quant_algo": "FP8",
            "config_groups": { "group_0": {
                "input_activations": fp8, "weights": fp8, "targets": ["Linear"]
            }},
            "ignore": ["lm_head"]
        });
        let c = Qwen3Config::parse(&json.to_string()).unwrap();
        assert_eq!(c.weight_format, WeightFormat::Fp8PerTensor);
        c
    }

    fn config_json() -> serde_json::Value {
        serde_json::json!({
            "architectures": ["Qwen3ForCausalLM"],
            "attention_bias": false,
            "head_dim": 128,
            "hidden_act": "silu",
            "hidden_size": 256,
            "intermediate_size": 384,
            "max_position_embeddings": 64,
            "num_attention_heads": 2,
            "num_hidden_layers": 1,
            "num_key_value_heads": 1,
            "rms_norm_eps": 1e-6,
            "rope_scaling": null,
            "rope_theta": 1_000_000,
            "tie_word_embeddings": false,
            "torch_dtype": "bfloat16",
            "use_sliding_window": false,
            "vocab_size": 256,
            "quantization_config": {
                "quant_method": "fp8",
                "fmt": "e4m3",
                "weight_block_size": [128, 128],
                "activation_scheme": "dynamic"
            }
        })
    }

    #[test]
    fn per_tensor_scalars_make_one_band_per_member() {
        let c = per_tensor_config();
        // Each projection's scalar is distinct: q 1, k 2, v 3, o 4, gate 5, up 6, down 7.
        let names = LayerTensors::names(0);
        let order = [
            &names.q_proj,
            &names.k_proj,
            &names.v_proj,
            &names.o_proj,
            &names.gate_proj,
            &names.up_proj,
            &names.down_proj,
        ];
        let g = host_grids(&c, 0, |name: &str| {
            let i = order
                .iter()
                .position(|w| scale_name(w, WeightFormat::Fp8PerTensor).as_deref() == Some(name))
                .ok_or_else(|| ModelError::MissingTensor {
                    name: name.to_string(),
                })?;
            let value = (i + 1) as f32;
            let info = TensorInfo {
                name: name.to_string(),
                dtype: Dtype::F32,
                shape: Vec::new(),
                file: PathBuf::from("model.safetensors"),
                offset: 0,
                bytes: 4,
            };
            Ok((info, value.to_le_bytes().to_vec()))
        })
        .unwrap();
        // q [256][256]: 4 cells; k, v [128][256]: 2 each.
        assert_eq!(g.qkv, [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);
        assert_eq!(g.o, [4.0; 4]);
        // gate, up [384][256]: 6 cells each; down [256][384]: 6 cells.
        assert_eq!(g.gate_up, [[5.0; 6], [6.0; 6]].concat());
        assert_eq!(g.down, [7.0; 6]);
    }

    /// The scale tensor `name` of an `[n][k]` projection: a BF16 grid whose cell `i` is `i + 1`
    /// (exact in BF16 for the few cells used here), or `short` cells fewer in its bytes.
    fn scale(name: &str, n: u64, k: u64, short: usize) -> (TensorInfo, Vec<u8>) {
        let shape = vec![n / 128, k / 128];
        let cells = (shape[0] * shape[1]) as usize;
        let bytes: Vec<u8> = (0..cells - short)
            .flat_map(|i| (((i as f32 + 1.0).to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let info = TensorInfo {
            name: name.to_string(),
            dtype: Dtype::BF16,
            shape,
            file: PathBuf::from("model.safetensors"),
            offset: 0,
            bytes: bytes.len() as u64,
        };
        (info, bytes)
    }

    /// The scales of layer 0 of [`config`], each from its projection's shape; `short_in` names
    /// the scale whose bytes miss one cell.
    fn reader(
        short_in: Option<&str>,
    ) -> impl FnMut(&str) -> Result<(TensorInfo, Vec<u8>), ModelError> {
        let c = config();
        let names = LayerTensors::names(0).into_array();
        let shapes = LayerTensors::shapes(&c).into_array();
        let short_in = short_in.map(str::to_string);
        move |name: &str| {
            let (weight, shape) = names
                .iter()
                .zip(&shapes)
                .find(|(w, _)| scale_name(w, WeightFormat::Fp8Block128).as_deref() == Some(name))
                .ok_or_else(|| ModelError::MissingTensor {
                    name: name.to_string(),
                })?;
            let short = usize::from(short_in.as_deref().is_some_and(|s| weight.contains(s)));
            Ok(scale(name, shape[0], shape[1], short))
        }
    }

    #[test]
    fn grids_stack_the_fused_members_in_row_order() {
        let c = config();
        let g = host_grids(&c, 0, reader(None)).unwrap();
        // q [256][256]: 4 cells; k, v [128][256]: 2 each; each grid counts 1, 2, ... from its
        // own first cell.
        assert_eq!(g.qkv, [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 1.0, 2.0]);
        assert_eq!(g.o, [1.0, 2.0, 3.0, 4.0]);
        // gate, up [384][256]: 6 cells each; down [256][384]: 6 cells.
        assert_eq!(g.gate_up.len(), 12);
        assert_eq!(&g.gate_up[6..], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(g.down.len(), grid_cells(256, 384));
    }

    #[test]
    fn a_grid_of_the_wrong_length_is_refused() {
        let c = config();
        // A scale tensor whose bytes miss a cell: refused by the builder, naming it.
        let refused = host_grids(&c, 0, reader(Some("k_proj"))).unwrap_err();
        let text = refused.to_string();
        assert!(text.contains("k_proj.weight_scale_inv"), "{text}");
        // A grid that reaches the check one cell short, or one long: refused, named.
        let [qkv, ..] = grid_shapes(&c);
        let cells = grid_cells(qkv.0, qkv.1);
        assert!(check_grid("qkv", &vec![1.0; cells], qkv.0, qkv.1).is_ok());
        for wrong in [cells - 1, cells + 1, 0] {
            let text = check_grid("qkv", &vec![1.0; wrong], qkv.0, qkv.1)
                .unwrap_err()
                .to_string();
            assert!(text.contains("qkv"), "{text}");
            assert!(text.contains(&format!("{wrong} cells")), "{text}");
        }
        // A missing scale tensor is refused naming it.
        let missing = host_grids(&c, 0, |name: &str| {
            Err(ModelError::MissingTensor {
                name: name.to_string(),
            })
        })
        .unwrap_err();
        assert!(
            missing.to_string().contains("weight_scale_inv"),
            "{missing}"
        );
    }
}
