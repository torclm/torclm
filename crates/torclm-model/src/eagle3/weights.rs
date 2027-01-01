//! The drafter's weights on the device: its arena, and under [`DraftWeights::Fp8`] the
//! projections quantized at load ([`quant`]).

use cuda_core::DeviceBuffer;
use torclm_gpu::{Arena, Gpu, PinnedBuffer};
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
    /// As the checkpoint gives them, BF16 (0.7.0's behaviour; `"draft_weights": "bf16"`).
    Bf16,
    /// Quantized to FP8 E4M3 at load, one scale per 128 × 128 block ([`quant`]), run on the FP8
    /// kernels (0.8.0 W6; the default since the 0.8.0 measurement).
    #[default]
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
            // The GB10 copy rule (`docs/gpu-runtime.md`): the codes reach the device from
            // page-locked memory, a staging buffer of the projection's codes, freed once its
            // copy is waited for.
            let s = gpu.stream();
            for (name, n, k) in drafter.fp8_shapes() {
                let (codes, grid) = drafter.quantize_projection(name, n, k)?;
                let mut w = torclm_gpu::alloc::zeroed::<u8>(s, codes.len())?;
                let mut staging = PinnedBuffer::<u8>::new(gpu.context(), codes.len())?;
                staging.as_mut_slice()?.copy_from_slice(&codes);
                drop(codes);
                staging.copy_to_device(s, &mut w)?;
                let mut scales = torclm_gpu::alloc::zeroed::<f32>(s, grid.len())?;
                let mut grid_staging = PinnedBuffer::<f32>::new(gpu.context(), grid.len())?;
                grid_staging.as_mut_slice()?.copy_from_slice(&grid);
                grid_staging.copy_to_device(s, &mut scales)?;
                s.synchronize().map_err(torclm_gpu::GpuError::driver(
                    "waiting for the drafter's codes",
                ))?;
                drop((staging, grid_staging));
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

impl Eagle3Checkpoint {
    /// Projection `name` (`[n][k]`) read from the file and quantized on the host
    /// ([`quant::quantize_fp8_block128`]; a non-finite weight refused naming the tensor): its
    /// codes and grid. The file's bytes and their BF16 copy are dropped before it returns.
    pub fn quantize_projection(
        &self,
        name: &str,
        n: usize,
        k: usize,
    ) -> Result<(Vec<u8>, Vec<f32>), ModelError> {
        let info = self
            .ckpt
            .tensors
            .get(name)
            .ok_or_else(|| refused(format!("tensor `{name}` is missing")))?;
        // `open` checked the layout; checked again here, before any byte is read, so the
        // quantizer is never handed another type or shape.
        if info.dtype != crate::Dtype::BF16 || info.shape != [n as u64, k as u64] {
            return Err(refused(format!(
                "tensor `{name}` is {:?} {:?}; quantizing needs BF16 [{n}, {k}]",
                info.dtype, info.shape
            )));
        }
        let bytes = info.read_bytes()?;
        // As the weight loader does: the file's pages are not kept in the page cache beside the
        // codes (a hint; ignored where the file system does not take it).
        if let Ok(file) = std::fs::File::open(&info.file) {
            let _ = rustix::fs::fadvise(
                &file,
                info.offset,
                std::num::NonZeroU64::new(info.bytes),
                rustix::fs::Advice::DontNeed,
            );
        }
        let values: Vec<Bf16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| Bf16::from_bits(u16::from_le_bytes(*b)))
            .collect();
        drop(bytes);
        quant::quantize_fp8_block128(&values, n, k)
            .map_err(|e| refused(e.in_tensor(name).to_string()))
    }
}
