//! Checks of the W8A8 GEMM (0.4.0 K5b): `gemm_w8a8_quantize`, the three configurations
//! `gemm_w8a8_small`, `_large`, `_deep` (picked by `gemm_mma::config`) and the readable
//! `gemm_w8a8_reference`.
//!
//! **The bounds** (committed before the kernels first ran, never loosened):
//!
//! - **The quantizer: zero.** Codes and scale bits equal `fp8_rows::quantize_activations` on K1's
//!   committed vectors (the edges of the rounding) laid out as `[m][k]` rows of several blocks,
//!   and on 1,048,576 random blocks; nothing past `m · k` codes and `m · k / 128` scales written.
//! - **The reference against the CPU model: zero.** `gemm_w8a8_reference` gives the bits of
//!   `torclm_reference::w8a8::output` with `Promote::PerBlock` and `truncated:26` (what K5a's
//!   probe found), the model `oracle/w8a8.py` made the W8A8 references with (the shared vectors).
//! - **Every configuration against the reference: zero.** Bit for bit, at `m` 1, 16, 17, 512,
//!   1,024, 2,048 and 4,096 on the served shapes; a row's bits do not depend on `m`, the tile, the
//!   configuration or the rows beside it.
//! - **Against float64: `bounds::dot_w8a8_output(want, k, sum_abs)`**, which is
//!   `bounds::dot_mma_output` at depth `128 + 1 + k / 128` over the products of the dequantized
//!   operands (`a · a_scale` times `w · grid`, exactly): 128 for the tensor core's four chained
//!   MMAs of a block (at least 24 bits kept at its alignment), 1 for `t = p · a_scale`, `k / 128`
//!   for the FMAs that add the blocks; derived in `torclm_reference::compare`. `want` is the
//!   exact output rounded once to BF16.
//! - **Exact inputs: zero.** Integer codes from -8 to 8 and power-of-two scales, every partial and
//!   sum an FP32 value: each output is the BF16 rounding of the exact one.
//!
//! As in the other GEMM checks, a product whose CPU references would cost too much is compared at
//! sampled outputs ([`Outputs`]), each a full dot product over `k`.
//!
//! - `gemm_w8a8_quantize_matches_cpu` (in `quantize`).
//! - `gemm_w8a8_reference_matches_cpu`, `gemm_w8a8_exact_inputs`, `gemm_w8a8_matches_cpu`,
//!   `gemm_w8a8_equals_reference` (here).
//! - `gemm_w8a8_rows_are_invariant` (in `invariant`).
//! - `gemm_w8a8_fused_bands`, `gemm_w8a8_promotion_matches_probe`, `gemm_w8a8_planted` (in
//!   `faults`); `gemm_w8a8_subnormal_products` (in `subnormal`, 0.4.0 K6).
//! - `gemm_w8a8_refuses_bad_shapes` (in `refusals`), `gemm_w8a8_small` (the sanitizer's reduced
//!   case, in `refusals`), `gemm_w8a8_bench` (in `bench`).

pub(crate) mod bench;
mod faults;
mod invariant;
mod quantize;
mod refusals;
mod subnormal;

use std::collections::BTreeSet;
use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::fp8::grid_cells;
use torclm_kernels::gemm_mma_fp8::GemmMmaFp8Kernels;
use torclm_kernels::gemm_w8a8::{GemmW8a8Kernels, config, kernel_name};
use torclm_reference::bf16;
use torclm_reference::compare::bounds;
use torclm_reference::fp8::e4m3_to_f32;
use torclm_reference::fp8_rows::quantize_activations;
use torclm_reference::mma_accumulation::Accumulation;
use torclm_reference::w8a8::{BLOCK, Promote, output};

use crate::checks::Check;
use crate::gemm_inputs::{PROJECTIONS, sample};
use crate::kernels_gemv_fp8::{Fp8Matrix, bits, integer_codes, same_bits};
use crate::kernels_rows::{text, zeroed};
use crate::kit::{expect_pass, random_bf16, splitmix};

/// What the GB10's FP8 MMA does (0.4.0 K5a).
pub(crate) const GB10: Accumulation = Accumulation::Truncated { bits: 26 };

/// Every check of the W8A8 GEMM, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        (
            "gemm_w8a8_quantize_matches_cpu",
            quantize::gemm_w8a8_quantize_matches_cpu,
        ),
        (
            "gemm_w8a8_reference_matches_cpu",
            gemm_w8a8_reference_matches_cpu,
        ),
        ("gemm_w8a8_exact_inputs", gemm_w8a8_exact_inputs),
        ("gemm_w8a8_matches_cpu", gemm_w8a8_matches_cpu),
        ("gemm_w8a8_equals_reference", gemm_w8a8_equals_reference),
        (
            "gemm_w8a8_rows_are_invariant",
            invariant::gemm_w8a8_rows_are_invariant,
        ),
        ("gemm_w8a8_fused_bands", faults::gemm_w8a8_fused_bands),
        (
            "gemm_w8a8_promotion_matches_probe",
            faults::gemm_w8a8_promotion_matches_probe,
        ),
        ("gemm_w8a8_planted", faults::gemm_w8a8_planted),
        (
            "gemm_w8a8_subnormal_products",
            subnormal::gemm_w8a8_subnormal_products,
        ),
        (
            "gemm_w8a8_refuses_bad_shapes",
            refusals::gemm_w8a8_refuses_bad_shapes,
        ),
        ("gemm_w8a8_small", refusals::gemm_w8a8_small),
        ("gemm_w8a8_bench", bench::gemm_w8a8_bench),
    ]
}

/// Row counts of the float64 check: decode batches (small), prompts (large), and 1,143 and 2,048,
/// which put `down` on `gemm_w8a8_deep`.
const MMA_ROWS: [usize; 7] = [1, 7, 16, 17, 128, 1143, 2048];
/// The reference's, against the CPU model.
const REFERENCE_ROWS: [usize; 3] = [1, 17, 1143];
/// Edges as `(m, n, k)`: one block; rows off every tile; three column tiles and a `k` of 33
/// blocks; a deep product with rows off the 128-row tile and a `k` of five blocks.
const EDGES: [(usize, usize, usize); 5] = [
    (2, 128, 128),
    (17, 256, 384),
    (300, 384, 4224),
    (16, 1152, 4224),
    (1030, 128, 640),
];
/// Row counts of the bit-identity check, as the task gives them.
pub(crate) const EQUAL_ROWS: [usize; 7] = [1, 16, 17, 512, 1024, 2048, 4096];

/// Which W8A8 product a check runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kernel {
    /// `gemm_w8a8_reference`.
    Reference,
    /// The configuration the shape picks.
    Mma,
}

impl Kernel {
    /// The kernel's name for this shape.
    pub(crate) fn name(self, m: usize, n: usize, k: usize) -> &'static str {
        match self {
            Kernel::Reference => "gemm_w8a8_reference",
            Kernel::Mma => kernel_name(m, n, k),
        }
    }
}

/// The kernels the checks run.
pub(crate) struct Loaded {
    pub(crate) w8a8: GemmW8a8Kernels,
    pub(crate) mma_fp8: GemmMmaFp8Kernels,
}

pub(crate) fn load(gpu: &Gpu) -> Result<Loaded, String> {
    let ctx = gpu.context();
    Ok(Loaded {
        w8a8: GemmW8a8Kernels::load(ctx).map_err(text)?,
        mma_fp8: GemmMmaFp8Kernels::load(ctx).map_err(text)?,
    })
}

/// FP8 activations on the host: `[rows][k]` codes and `[rows][k / 128]` scales.
pub(crate) struct Acts {
    pub(crate) k: usize,
    pub(crate) codes: Vec<u8>,
    pub(crate) scales: Vec<f32>,
}

impl Acts {
    /// `x` (`rows x k` BF16-exact values) quantized on the CPU.
    pub(crate) fn quantized(x: &[f64], rows: usize, k: usize) -> Result<Self, String> {
        let bits: Vec<u16> = x
            .iter()
            .map(|&v| ((v as f32).to_bits() >> 16) as u16)
            .collect();
        let (codes, scales) = quantize_activations(&bits, rows, k)?;
        Ok(Self { k, codes, scales })
    }

    /// Random activations: `rows x k` uniform BF16 values in `[-1, 1]`, quantized.
    pub(crate) fn random(seed: u64, rows: usize, k: usize) -> Result<Self, String> {
        Self::quantized(&random_bf16(seed, rows * k, 1.0), rows, k)
    }

    /// The first `m` rows on the device: codes and scales, each exactly `m` rows long.
    pub(crate) fn upload(
        &self,
        gpu: &Gpu,
        m: usize,
    ) -> Result<(DeviceBuffer<u8>, DeviceBuffer<f32>), String> {
        let s = gpu.stream();
        let codes = DeviceBuffer::from_host(s, &self.codes[..m * self.k]).map_err(text)?;
        let scales =
            DeviceBuffer::from_host(s, &self.scales[..m * (self.k / BLOCK)]).map_err(text)?;
        s.synchronize().map_err(text)?;
        Ok((codes, scales))
    }

    /// Row `r`: its codes and its scales.
    pub(crate) fn row(&self, r: usize) -> (&[u8], &[f32]) {
        let blocks = self.k / BLOCK;
        (
            &self.codes[r * self.k..][..self.k],
            &self.scales[r * blocks..][..blocks],
        )
    }
}

/// Weight row `c` of `w`: its codes and its block row of the grid.
pub(crate) fn weight_row(w: &Fp8Matrix, c: usize) -> (&[u8], &[f32]) {
    let blocks = w.k / BLOCK;
    (
        &w.bytes[c * w.k..][..w.k],
        &w.grid[(c / BLOCK) * blocks..][..blocks],
    )
}

impl Loaded {
    /// `kernel` on activations `(a, a_scales)` of `m` rows and the FP8 matrix `w`: the `m x n`
    /// outputs.
    pub(crate) fn run(
        &self,
        gpu: &Gpu,
        kernel: Kernel,
        a: (&DeviceBuffer<u8>, &DeviceBuffer<f32>),
        w: &Fp8Matrix,
        m: usize,
    ) -> Result<DeviceBuffer<Bf16>, String> {
        let (n, k, s) = (w.n, w.k, gpu.stream());
        let mut y = zeroed(gpu, m * n)?;
        let weight = (&w.w, &w.scales);
        match kernel {
            Kernel::Reference => self.w8a8.reference(s, a, weight, m, n, k, &mut y),
            Kernel::Mma => self.w8a8.matmul_t(s, a, weight, m, n, k, &mut y),
        }
        .map_err(text)?;
        Ok(y)
    }

    /// `kernel` on the first `m` rows of `acts`, as BF16 bits.
    pub(crate) fn run_bits(
        &self,
        gpu: &Gpu,
        kernel: Kernel,
        acts: &Acts,
        w: &Fp8Matrix,
        m: usize,
    ) -> Result<Vec<u16>, String> {
        let (a, scales) = acts.upload(gpu, m)?;
        bits(gpu, &self.run(gpu, kernel, (&a, &scales), w, m)?)
    }
}

/// Above this many multiply-adds the CPU references are taken at sampled outputs.
const FULL_LIMIT: usize = 1 << 26;

/// The outputs a comparison covers: every one, or rows 0, `m - 1` and 30 between by columns 0,
/// `n - 1` and 126 between.
pub(crate) struct Outputs {
    pub(crate) rows: Vec<usize>,
    pub(crate) columns: Vec<usize>,
}

impl Outputs {
    pub(crate) fn new(m: usize, n: usize, k: usize) -> Self {
        if m * n * k <= FULL_LIMIT {
            Self {
                rows: (0..m).collect(),
                columns: (0..n).collect(),
            }
        } else {
            Self {
                rows: sample(m, 30),
                columns: sample(n, 126),
            }
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.rows.len() * self.columns.len()
    }

    /// `all` (`m x n`, row-major) at these outputs, row by row.
    pub(crate) fn pick<T: Copy>(&self, all: &[T], n: usize) -> Vec<T> {
        self.rows
            .iter()
            .flat_map(|&r| self.columns.iter().map(move |&c| all[r * n + c]))
            .collect()
    }

    /// The CPU model's bits (`Promote::PerBlock`, `truncated:26`) at these outputs.
    pub(crate) fn model(&self, acts: &Acts, w: &Fp8Matrix) -> Vec<u16> {
        self.rows
            .iter()
            .flat_map(|&r| {
                self.columns
                    .iter()
                    .map(move |&c| output(acts.row(r), weight_row(w, c), Promote::PerBlock, GB10))
            })
            .collect()
    }

    /// The exact outputs rounded once to BF16, and each one's sum of magnitudes, at these
    /// outputs: float64 over the code values (every e4m3 value is a float64 value), the products
    /// of a block summed exactly, then scaled.
    pub(crate) fn exact(&self, acts: &Acts, w: &Fp8Matrix) -> (Vec<f64>, Vec<f64>) {
        let table: Vec<f64> = (0..=255u8)
            .map(|b| e4m3_to_f32(b).map_or(f64::NAN, f64::from))
            .collect();
        let k = w.k;
        let weights: Vec<Vec<f64>> = self
            .columns
            .iter()
            .map(|&c| {
                w.bytes[c * k..][..k]
                    .iter()
                    .map(|&b| table[b as usize])
                    .collect()
            })
            .collect();
        let (mut want, mut sum_abs) = (Vec::new(), Vec::new());
        for &r in &self.rows {
            let (codes, scales) = acts.row(r);
            let a: Vec<f64> = codes.iter().map(|&b| table[b as usize]).collect();
            for (&c, wv) in self.columns.iter().zip(&weights) {
                let cells = weight_row(w, c).1;
                let (mut sum, mut abs) = (0.0f64, 0.0f64);
                for kb in 0..k / BLOCK {
                    let (mut p, mut p_abs) = (0.0f64, 0.0f64);
                    for j in kb * BLOCK..(kb + 1) * BLOCK {
                        let product = a[j] * wv[j];
                        p += product;
                        p_abs += product.abs();
                    }
                    let scale = f64::from(scales[kb]) * f64::from(cells[kb]);
                    sum += p * scale;
                    abs += p_abs * scale.abs();
                }
                want.push(bf16::round(sum));
                sum_abs.push(abs);
            }
        }
        (want, sum_abs)
    }
}

/// The kernel's outputs at `outputs`, as float64.
fn values_at(outputs: &Outputs, y: &[u16], n: usize) -> Vec<f64> {
    outputs
        .pick(y, n)
        .iter()
        .map(|&b| f64::from(f32::from_bits(u32::from(b) << 16)))
        .collect()
}

/// One launch of `kernel` on the first `m` rows of `acts`: against float64 with the W8A8 bound,
/// and, when `model`, against the CPU model bit for bit.
fn check_shape(
    gpu: &Gpu,
    kernels: &Loaded,
    (kernel, model): (Kernel, bool),
    acts: &Acts,
    w: &Fp8Matrix,
    m: usize,
) -> Result<(), String> {
    let (n, k) = (w.n, w.k);
    let y = kernels.run_bits(gpu, kernel, acts, w, m)?;
    let outputs = Outputs::new(m, n, k);
    let name = kernel.name(m, n, k);
    if model {
        same_bits(
            &format!("{name} m {m} n {n} k {k} against the CPU model"),
            &outputs.pick(&y, n),
            &outputs.model(acts, w),
        )?;
    }
    let (want, sum_abs) = outputs.exact(acts, w);
    expect_pass(
        &format!("{name} m {m} n {n} k {k} ({} outputs)", outputs.len()),
        &values_at(&outputs, &y, n),
        &want,
        &|i| bounds::dot_w8a8_output(want[i], k, sum_abs[i]),
    )
    .map(drop)
}

/// `kernel` at `rows` on every served projection, then on the edges.
fn on_shapes(gpu: &Gpu, kernel: (Kernel, bool), rows: &[usize], seed: u64) -> Result<(), String> {
    let kernels = load(gpu)?;
    let most = rows.iter().copied().max().unwrap_or(1);
    for (case, (n, k)) in PROJECTIONS.into_iter().enumerate() {
        let seed = seed + 10 * case as u64;
        let w = Fp8Matrix::random(gpu, seed, (n, k))?;
        let acts = Acts::random(seed + 1, most, k)?;
        for &m in rows {
            check_shape(gpu, &kernels, kernel, &acts, &w, m)?;
        }
    }
    for (case, (m, n, k)) in EDGES.into_iter().enumerate() {
        let seed = seed + 100 + 10 * case as u64;
        let w = Fp8Matrix::random(gpu, seed, (n, k))?;
        let acts = Acts::random(seed + 1, m, k)?;
        check_shape(gpu, &kernels, kernel, &acts, &w, m)?;
    }
    Ok(())
}

/// `gemm_w8a8_reference` gives the CPU model's bits, and stays within the float64 bound.
fn gemm_w8a8_reference_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    on_shapes(gpu, (Kernel::Reference, true), &REFERENCE_ROWS, 5100)
}

/// The configurations against float64, at decode-batch and prompt row counts and the edges.
fn gemm_w8a8_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    for (m, n, k) in [(16, 4096, 12_288), (17, 4096, 12_288), (1143, 4096, 12_288)] {
        println!(
            "INFO gemm_w8a8 m {m} n {n} k {k} runs on {:?}",
            config(m, n, k)
        );
    }
    on_shapes(gpu, (Kernel::Mma, false), &MMA_ROWS, 5300)
}

/// Integer codes from -8 to 8 for both operands, activation scales 1, 1/2, 1/4 and cells 1/4, 1,
/// 1/2, each cycling with the index; with 96 blocks a row (a multiple of 3) both patterns depend on
/// the K block only, so this case sees a scale read from the wrong K block but not one read from
/// the wrong row or column block (`gemm_w8a8_planted` covers those): each product of a block is an
/// integer up to 64 in magnitude, a block's partial an integer below 2^13 that the tensor core
/// keeps whole (26 bits below its alignment), `t` and `t · g` multiples of 1/16, and the sum over
/// `k / 128 = 96` blocks below `96 · 2^13 · 16 < 2^24` sixteenths: every step is exact in FP32 in
/// any order, so each output must be the BF16 rounding of the exact value, bound zero. `n` 256
/// and `k` 12,288 at 7, 17 and 1,143 rows reach the three configurations; the reference runs at
/// 17.
fn gemm_w8a8_exact_inputs(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let (n, k) = (256usize, 12_288usize);
    let blocks = k / BLOCK;
    if blocks * BLOCK * 64 * 16 >= 1 << 24 {
        return Err(format!("k {k} is not exact in FP32 for these inputs"));
    }
    let kernels = load(gpu)?;
    let codes = integer_codes()?;
    let small = &codes[8..=24]; // -8 ..= 8
    let mut state = 5500u64;
    let mut pick = || small[(splitmix(&mut state) % small.len() as u64) as usize];
    let bytes = (0..n * k).map(|_| pick()).collect();
    let rows = 1143usize;
    let acts = Acts {
        k,
        codes: (0..rows * k).map(|_| pick()).collect(),
        scales: (0..rows * blocks)
            .map(|i| [1.0, 0.5, 0.25][i % 3])
            .collect(),
    };
    let grid = (0..grid_cells(n, k))
        .map(|c| [0.25, 1.0, 0.5][c % 3])
        .collect();
    let w = Fp8Matrix::new(gpu, (n, k), bytes, grid)?;
    let mut reached = BTreeSet::new();
    for (kernel, m) in [
        (Kernel::Mma, 7usize),
        (Kernel::Mma, 17),
        (Kernel::Mma, rows),
        (Kernel::Reference, 17),
    ] {
        let y = kernels.run_bits(gpu, kernel, &acts, &w, m)?;
        let outputs = Outputs::new(m, n, k);
        let (want, _) = outputs.exact(&acts, &w);
        expect_pass(
            &format!("{} exact inputs m {m} n {n} k {k}", kernel.name(m, n, k)),
            &values_at(&outputs, &y, n),
            &want,
            &|_| bounds::exact(),
        )?;
        reached.insert(kernel.name(m, n, k));
    }
    if reached.len() != 4 {
        return Err(format!("the exact case reached only {reached:?}"));
    }
    Ok(())
}

/// Every configuration gives the reference's bits, every output: at each row count of
/// [`EQUAL_ROWS`] on the served shapes, which reach all three (the check fails if one is
/// missed).
fn gemm_w8a8_equals_reference(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let most = EQUAL_ROWS.into_iter().max().unwrap_or(1);
    let mut reached = BTreeSet::new();
    for (case, (n, k)) in PROJECTIONS.into_iter().enumerate() {
        let w = Fp8Matrix::random(gpu, 5700 + case as u64, (n, k))?;
        let acts = Acts::random(5710 + case as u64, most, k)?;
        let mut names = Vec::new();
        for m in EQUAL_ROWS {
            let (a, scales) = acts.upload(gpu, m)?;
            let want = bits(
                gpu,
                &kernels.run(gpu, Kernel::Reference, (&a, &scales), &w, m)?,
            )?;
            let got = bits(gpu, &kernels.run(gpu, Kernel::Mma, (&a, &scales), &w, m)?)?;
            let name = Kernel::Mma.name(m, n, k);
            same_bits(
                &format!("{name} against gemm_w8a8_reference m {m} n {n} k {k}"),
                &got,
                &want,
            )?;
            reached.insert(config(m, n, k) as u8);
            names.push(format!("{m} ({name})"));
        }
        println!(
            "INFO gemm_w8a8 n {n} k {k}: the reference's bits at m {}",
            names.join(", ")
        );
    }
    if reached.len() != 3 {
        return Err(format!(
            "the bit-identity check reached {} of the three configurations",
            reached.len()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use torclm_kernels::gemm_w8a8::Config;

    #[test]
    fn the_rows_reach_every_configuration() {
        let (n, k) = (4096, 12_288);
        let configs: BTreeSet<u8> = MMA_ROWS.iter().map(|&m| config(m, n, k) as u8).collect();
        assert_eq!(configs.len(), 3);
        let configs: BTreeSet<u8> = PROJECTIONS
            .iter()
            .flat_map(|&(n, k)| EQUAL_ROWS.iter().map(move |&m| config(m, n, k) as u8))
            .collect();
        assert_eq!(configs.len(), 3);
        assert_eq!(config(1143, 256, 12_288), Config::Deep);
        assert_eq!(config(17, 256, 12_288), Config::Large);
        assert_eq!(config(7, 256, 12_288), Config::Small);
        let configs: BTreeSet<u8> = EDGES
            .iter()
            .map(|&(m, n, k)| config(m, n, k) as u8)
            .collect();
        assert_eq!(configs.len(), 3);
        for (m, n, k) in EDGES {
            assert!(n % 128 == 0 && k % 128 == 0, "{m} x {n} x {k}");
        }
    }

    #[test]
    fn sampled_outputs_pick_rows_and_columns() {
        let full = Outputs::new(2, 128, 128);
        assert_eq!(full.len(), 256);
        let sampled = Outputs::new(2048, 4096, 4096);
        assert_eq!(sampled.len(), 32 * 128);
        let all: Vec<u32> = (0..6).collect();
        let picked = Outputs {
            rows: vec![1],
            columns: vec![0, 2],
        }
        .pick(&all, 3);
        assert_eq!(picked, [3, 5]);
    }
}
