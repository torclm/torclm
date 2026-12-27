//! The two yardsticks every speed figure is printed against (design §2), and the work a step
//! does that they divide.
//!
//! - **Decode: the share of the memory ceiling.** A decode step must read every weight of the
//!   projections and of the head once, and the keys and values of every position each row
//!   attends to. `bytes read = weight bytes + KV bytes`. The weights are counted as stored:
//!   `weight bytes = b · layer projection parameters + 4 · scale cells + 2 · head parameters`,
//!   with `b` 2 for BF16 projections, 1 for FP8 ones, whose FP32 scale grids (one cell per
//!   128 × 128 block, none for BF16) are read alongside them, and 0.5625 for NVFP4 ones (half a
//!   byte a value and one E4M3 block scale per 16 values; its FP32 global scales, a few hundred
//!   bytes, left out); the head stays BF16; the norms'
//!   few thousand values and the `batch` embedding rows are left out, under 0.01 %. `KV bytes =
//!   batch · KV bytes per token · mean positions attended` over the window, from the tokens each
//!   request held when the window started; a token's bytes are the pool's type's (147,456 for
//!   an 8B model in BF16, 76,032 in FP8 with its scales). The share is `bytes read / step time` against the
//!   day's ceiling (`bandwidth::ceiling` by `CEILING_METHOD`, 256 MiB a run).
//! - **Prompt processing: the share of the tensor cores' peak.** `FLOP = 2 · layer projection
//!   parameters · rows computed + 2 · head parameters` (one logit row) `+ causal attention FLOP`,
//!   with `causal attention FLOP = layers · heads · 4 · head_dim · Σ positions seen`: each query
//!   row at position `p` (counting from 1) multiplies against `p` keys (`q·k`) and `p` values
//!   (`p·v`), 2 FLOP a multiply-add each. Rows already in the prefix cache are not computed and
//!   not counted. The share is `FLOP / time to first token` against `mma_probe_peak`, the BF16
//!   peak, whatever the precision configuration (FP8 activations are held to the same yardstick).

use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::bandwidth::{CEILING_METHOD, LARGE_BUFFER_METHOD, ceiling, measure_streaming};
use torclm_kernels::mma_probe::measure_peak;
use torclm_model::fp8::projection_grid_cells;
use torclm_model::{ModelShape, WeightFormat};

/// Bytes of one value of the head (BF16, whatever the projections' format) and of a scale.
const HEAD_BYTES: u64 = 2;
const SCALE_BYTES: u64 = 4;

/// What a model's steps cost, from its shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Costs {
    /// Parameters of every decoder layer's projections together (Q, K, V, O, gate, up, down).
    pub layer_projection_params: u64,
    /// Parameters of the head (`vocab · hidden`; with tied embeddings, the embedding table it
    /// reads).
    pub head_params: u64,
    /// Bytes of keys and values one token holds in the pool, every layer together.
    pub kv_bytes_per_token: u64,
    /// Decoder layers.
    pub layers: u64,
    /// Query heads.
    pub heads: u64,
    /// Values per head.
    pub head_dim: u64,
    /// How the projections are stored.
    pub format: WeightFormat,
    /// Cells of the FP32 scale grids of every projection (one per 128 × 128 block); counted
    /// only for FP8 weights (NVFP4's block scales are in [`WeightFormat::stored_bytes`]).
    pub scale_cells: u64,
}

impl Costs {
    /// The costs of a model of `shape` whose KV pool holds `kv_bytes_per_token` bytes a token
    /// (the family's state spec in the pool's type, `StateSpec::with_kv`), with its projections
    /// stored in `format`.
    pub fn of(shape: &ModelShape, kv_bytes_per_token: u64, format: WeightFormat) -> Costs {
        let [hidden, heads, kv_heads, head_dim, inter] = [
            shape.hidden,
            shape.heads,
            shape.kv_heads,
            shape.head_dim,
            shape.intermediate,
        ]
        .map(|v| v as u64);
        let attention = 2 * hidden * heads * head_dim + 2 * hidden * kv_heads * head_dim;
        let mlp = 3 * hidden * inter;
        Costs {
            layer_projection_params: shape.layers as u64 * (attention + mlp),
            head_params: shape.vocab as u64 * hidden,
            kv_bytes_per_token,
            layers: shape.layers as u64,
            heads,
            head_dim,
            format,
            scale_cells: projection_grid_cells(shape),
        }
    }

    /// Weight bytes a step reads, whatever its rows, counted as stored: every projection (and
    /// its scales, with FP8 or NVFP4 weights) and the head, once.
    pub fn weight_bytes(&self) -> f64 {
        let scales = if self.format.is_fp8() {
            SCALE_BYTES * self.scale_cells
        } else {
            0
        };
        (self.format.stored_bytes(self.layer_projection_params)
            + scales
            + HEAD_BYTES * self.head_params) as f64
    }

    /// Bytes one step of a decode window reads, on average: the weights, and the keys and
    /// values of `batch` rows that each held `held` tokens (prompt and ids, the mean over the
    /// rows) when the window started. Window step `j` (1 to `steps`) feeds the last id and
    /// attends `held - 1 + j` positions, so the mean is `held - 1 + (steps + 1) / 2`.
    pub fn decode_bytes_per_step(&self, batch: usize, held: f64, steps: usize) -> f64 {
        let mean_positions = held - 1.0 + (steps as f64 + 1.0) / 2.0;
        self.weight_bytes() + batch as f64 * self.kv_bytes_per_token as f64 * mean_positions
    }

    /// Useful FLOP of computing a prompt's rows `cached + 1` to `tokens` (the first `cached`
    /// rows came from the prefix cache) and the one logit row.
    pub fn prompt_flop(&self, cached: usize, tokens: usize) -> f64 {
        let rows = tokens.saturating_sub(cached) as f64;
        // Σ p for p in cached+1..=tokens.
        let triangle = |n: usize| n as f64 * (n as f64 + 1.0) / 2.0;
        let seen = triangle(tokens) - triangle(cached.min(tokens));
        let attention = (self.layers * self.heads * 4 * self.head_dim) as f64 * seen;
        2.0 * self.layer_projection_params as f64 * rows + 2.0 * self.head_params as f64 + attention
    }
}

/// The share (0 to 1 and more) of a ceiling of `ceiling_gb_s` GB/s that reading `bytes` in
/// `seconds` reaches.
pub fn memory_share(bytes: f64, seconds: f64, ceiling_gb_s: f64) -> f64 {
    bytes / seconds / 1e9 / ceiling_gb_s
}

/// The share of a peak of `peak_tflop_s` TFLOP/s that `flop` in `seconds` reaches.
pub fn peak_share(flop: f64, seconds: f64, peak_tflop_s: f64) -> f64 {
    flop / seconds / 1e12 / peak_tflop_s
}

/// The day's yardsticks, measured on the device before the model loads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Yardstick {
    /// The streaming ceiling in GB/s: the best run of the probes and the decode GEMV by
    /// `CEILING_METHOD` (256 MiB a run), the figure `torclm check` prints.
    pub ceiling_gb_s: f64,
    /// The kernel the ceiling came from.
    pub ceiling_kernel: &'static str,
    /// The same over 1 GiB a run (`LARGE_BUFFER_METHOD`): information, never the yardstick.
    pub large_gb_s: f64,
    /// The BF16 tensor-core peak in TFLOP/s (`mma_probe_peak`, median run).
    pub peak_tflop_s: f64,
}

impl Yardstick {
    /// Measures the three figures on `gpu` (a few seconds; needs about 1 GiB of device memory).
    pub fn measure(gpu: &Gpu) -> Result<Yardstick, GpuError> {
        let none = || GpuError::KernelLaunch {
            kernel: "probe",
            detail: "no streaming run was timed".to_string(),
        };
        let runs = measure_streaming(gpu, CEILING_METHOD)?;
        let top = ceiling(&runs).ok_or_else(none)?;
        let large = measure_streaming(gpu, LARGE_BUFFER_METHOD)?;
        let large_top = ceiling(&large).ok_or_else(none)?;
        Ok(Yardstick {
            ceiling_gb_s: top.best_gb_per_s().ok_or_else(none)?,
            ceiling_kernel: top.kernel,
            large_gb_s: large_top.best_gb_per_s().ok_or_else(none)?,
            peak_tflop_s: measure_peak(gpu)?.tflop_s,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 8B checkpoint the engine is measured on: 36 layers, 32 query and 8 key/value heads of
    /// 128, a feed-forward of 12,288, a vocabulary of 151,936.
    fn eight_b() -> Costs {
        eight_b_in(WeightFormat::Bf16)
    }

    fn eight_b_in(format: WeightFormat) -> Costs {
        let shape = ModelShape {
            hidden: 4096,
            layers: 36,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            intermediate: 12_288,
            vocab: 151_936,
            max_positions: 40_960,
        };
        Costs::of(&shape, 36 * 2 * 8 * 128 * 2, format)
    }

    #[test]
    fn weight_bytes_count_bytes_as_stored() {
        assert_eq!(
            eight_b_in(WeightFormat::Bf16).weight_bytes(),
            15_136_194_560.0
        );
        for format in [WeightFormat::Fp8Block128, WeightFormat::Fp8PerTensor] {
            let c = eight_b_in(format);
            assert_eq!(c.scale_cells, 423_936);
            // 6,945,767,424 FP8 projections + 1,695,744 bytes of grids + 1,244,659,712 head.
            assert_eq!(c.weight_bytes(), 8_192_122_880.0, "{format:?}");
            assert_eq!(
                c.weight_bytes(),
                (6_945_767_424u64 + 1_695_744 + 1_244_659_712) as f64
            );
        }
        // The CSV names the format after the GPU's state, before the speculation columns.
        assert!(super::super::report::CSV_HEADER.contains(",sm_clock_mhz,weights,spec,"));
        assert!(super::super::report::CSV_HEADER.contains(",precision,"));
    }

    #[test]
    fn bench_bytes_per_step_nvfp4() {
        // 3,472,883,712 packed bytes + 434,110,464 block scales + the BF16 head: the 5.152 GB of
        // the 0.6.0 design (which also counts the norms' 616,448 bytes) within 0.1 %.
        let nvfp4 = eight_b_in(WeightFormat::Nvfp4);
        assert_eq!(
            nvfp4.weight_bytes(),
            (3_472_883_712u64 + 434_110_464 + 1_244_659_712) as f64
        );
        assert!((nvfp4.weight_bytes() / 5.152e9 - 1.0).abs() < 1e-3);
    }

    #[test]
    fn the_weights_of_a_step_are_the_projections_and_the_head() {
        let c = eight_b();
        assert_eq!(c.layer_projection_params, 6_945_767_424);
        assert_eq!(c.head_params, 622_329_856);
        assert_eq!(c.weight_bytes(), 15_136_194_560.0);
        // 19 prompt tokens and the first id, 128 steps: a mean of 83.5 positions of 147,456
        // bytes.
        let bytes = c.decode_bytes_per_step(1, 20.0, 128);
        assert_eq!(bytes, 15_136_194_560.0 + 147_456.0 * 83.5);
        assert_eq!(
            c.decode_bytes_per_step(4, 4001.0, 128) - c.weight_bytes(),
            4.0 * 147_456.0 * 4064.5
        );
        // Rows that start the window with more ids attend more positions: a mean of 3 ids.
        assert_eq!(
            c.decode_bytes_per_step(4, 4003.0, 128) - c.weight_bytes(),
            4.0 * 147_456.0 * 4066.5
        );
    }

    #[test]
    fn kv_bytes_follow_the_pool_type() {
        use torclm_model::{KvDtype, LayerState, StateSpec};
        let spec = StateSpec {
            layers: vec![
                LayerState::FullAttentionKv {
                    kv_heads: 8,
                    head_dim: 128,
                    dtype: KvDtype::Bf16,
                };
                36
            ],
        };
        let shape = ModelShape {
            hidden: 4096,
            layers: 36,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            intermediate: 12_288,
            vocab: 151_936,
            max_positions: 40_960,
        };
        let bf16 = Costs::of(&shape, spec.bytes_per_token(), WeightFormat::Fp8Block128);
        let fp8 = Costs::of(
            &shape,
            spec.clone().with_kv(KvDtype::Fp8E4m3).bytes_per_token(),
            WeightFormat::Fp8Block128,
        );
        assert_eq!(bf16, eight_b_in(WeightFormat::Fp8Block128));
        assert_eq!(
            (bf16.kv_bytes_per_token, fp8.kv_bytes_per_token),
            (147_456, 76_032)
        );
        // The weights read the same; the keys and values read their pool's bytes.
        assert_eq!(fp8.weight_bytes(), bf16.weight_bytes());
        assert_eq!(
            fp8.decode_bytes_per_step(4, 4001.0, 128) - fp8.weight_bytes(),
            4.0 * 76_032.0 * 4064.5
        );
        // Prompt FLOP do not depend on the pool.
        assert_eq!(fp8.prompt_flop(0, 4000), bf16.prompt_flop(0, 4000));
    }

    #[test]
    fn the_memory_share_on_fixed_numbers() {
        // 15.14 GB in 70.7 ms against 251.8 GB/s: 85.0 %.
        let share = memory_share(15.14e9, 0.0707, 251.8);
        assert_eq!(format!("{:.1}", share * 100.0), "85.0");
        assert!((share - 0.850_46).abs() < 1e-5, "{share}");
    }

    #[test]
    fn prompt_flop_count_projections_and_causal_attention() {
        let c = eight_b();
        // 4,000 rows: 2 · 6.946 G · 4,000 + the head's one row + 36 · 32 · 4 · 128 · 8,002,000.
        let flop = c.prompt_flop(0, 4000);
        let want = 2.0 * 6_945_767_424.0 * 4000.0 + 2.0 * 622_329_856.0 + 589_824.0 * 8_002_000.0;
        assert_eq!(flop, want);
        assert!((flop / 1e12 - 60.29).abs() < 0.01, "{flop}");
        // Cached rows are not computed: 3,984 cached of 4,000 leaves 16 rows at positions
        // 3,985 to 4,000.
        let warm = c.prompt_flop(3984, 4000);
        let seen: f64 = (3985..=4000).map(f64::from).sum();
        assert_eq!(
            warm,
            2.0 * 6_945_767_424.0 * 16.0 + 2.0 * 622_329_856.0 + 589_824.0 * seen
        );
        // 60.29 TFLOP in 1.543 s against 116.2 TFLOP/s: 33.6 %.
        assert_eq!(
            format!("{:.1}", peak_share(flop, 1.543, 116.2) * 100.0),
            "33.6"
        );
    }
}
