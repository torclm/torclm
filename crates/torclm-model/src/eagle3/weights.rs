//! The drafter's weights on the device: its arena, and under [`DraftWeights::Fp8`] the
//! projections quantized at load ([`quant`]).

use cuda_core::DeviceBuffer;
use torclm_gpu::{Arena, Gpu};
use torclm_kernels::Bf16;

use super::{Eagle3Checkpoint, Embedding, quant, refused};
use crate::{LoadStats, ModelError, WeightMap, load};

/// The drafter's projections, the weights `"draft_weights": "fp8"` quantizes at load (norms,
/// `d2t` and an own embedding table stay as the file has them).
pub const PROJECTIONS: [&str; 9] = [
    "fc.weight",
    "layers.0.self_attn.q_proj.weight",
    "layers.0.self_attn.k_proj.weight",
    "layers.0.self_attn.v_proj.weight",
    "layers.0.self_attn.o_proj.weight",
    "layers.0.mlp.gate_proj.weight",
    "layers.0.mlp.up_proj.weight",
    "layers.0.mlp.down_proj.weight",
    "lm_head.weight",
];

/// How the drafter's projections are held on the device (`--speculative-config`'s
/// `"draft_weights"`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DraftWeights {
    /// As the checkpoint gives them, BF16 (0.7.0's behaviour, the default).
    #[default]
    Bf16,
    /// Quantized to FP8 E4M3 at load, one scale per 128 × 128 block ([`quant`]), run on the FP8
    /// kernels (0.8.0 W6, opt-in).
    Fp8,
}

impl DraftWeights {
    /// The value `"draft_weights"` takes.
    pub fn name(self) -> &'static str {
        match self {
            DraftWeights::Bf16 => "bf16",
            DraftWeights::Fp8 => "fp8",
        }
    }
}

/// One projection quantized at load: its e4m3 codes and its FP32 grid on the device.
pub struct Fp8Projection {
    /// The codes, `[n][k]` row-major.
    pub w: DeviceBuffer<u8>,
    /// The grid, `[n / 128][k / 128]` row-major.
    pub scales: DeviceBuffer<f32>,
}

/// The drafter's weights: an arena of their own, and under [`DraftWeights::Fp8`] the
/// projections' codes and grids beside it.
pub struct Eagle3Weights {
    /// The arena.
    pub arena: Arena,
    /// Where each tensor of the arena is.
    pub weights: WeightMap,
    /// The quantized projections by name (empty under [`DraftWeights::Bf16`]).
    pub fp8: Vec<(&'static str, Fp8Projection)>,
    /// Where the embedding table comes from (with [`Embedding::Shared`], the target's arena).
    pub embedding: Embedding,
    /// What the load moved.
    pub stats: LoadStats,
    /// Under [`DraftWeights::Fp8`], seconds spent reading and quantizing the projections on
    /// the host and uploading them (0 otherwise).
    pub quantize_seconds: f64,
}

impl Eagle3Weights {
    /// Allocates the arena and loads the drafter's weights; under [`DraftWeights::Fp8`], reads
    /// each projection, quantizes it on the host ([`quant::quantize_fp8_block128`]; a
    /// non-finite weight refused naming the tensor) and uploads its codes and grid.
    pub fn load(gpu: &Gpu, drafter: &Eagle3Checkpoint) -> Result<Eagle3Weights, ModelError> {
        let ckpt = drafter.arena_checkpoint();
        let mut arena = Arena::new(gpu, ckpt.device_bytes())?;
        let (weights, stats) = load(&ckpt, gpu, &mut arena)?;
        let start = std::time::Instant::now();
        let mut fp8 = Vec::new();
        if drafter.weights == DraftWeights::Fp8 {
            for (name, n, k) in drafter.fp8_shapes() {
                let bytes = drafter.ckpt.read_tensor_bytes(name)?;
                let values: Vec<Bf16> = bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| Bf16::from_bits(u16::from_le_bytes(*b)))
                    .collect();
                drop(bytes);
                let (codes, grid) = quant::quantize_fp8_block128(&values, n, k)
                    .map_err(|e| refused(e.in_tensor(name).to_string()))?;
                drop(values);
                let s = gpu.stream();
                let w = torclm_gpu::alloc::from_host(s, &codes)?;
                let scales = torclm_gpu::alloc::from_host(s, &grid)?;
                fp8.push((name, Fp8Projection { w, scales }));
            }
        }
        Ok(Eagle3Weights {
            arena,
            weights,
            fp8,
            embedding: drafter.embedding,
            stats,
            quantize_seconds: if drafter.weights == DraftWeights::Fp8 {
                start.elapsed().as_secs_f64()
            } else {
                0.0
            },
        })
    }
}
