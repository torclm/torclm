//! Checks of the FP8 tensor-core GEMM (M4b F4): `gemm_mma_fp8` in its three configurations
//! (`small`, `large`, `deep`, picked by `gemm_mma::config` as for BF16) and its readable
//! reference `gemm_fp8_reference` (`GemmKernels::matmul_t_fp8`).
//!
//! **The bound** (derived and committed before the kernels first ran). Every FP8 weight is
//! dequantized by the rule of `torclm_reference::fp8::dequantize`: widened to FP32, multiplied by
//! its block's scale in FP32, rounded once to BF16. What the kernels do after that is the BF16
//! kernels' arithmetic on the dequantized matrix: `gemm_mma_fp8` gives the tensor cores the same
//! BF16 values in the same fragment places as `gemm_mma` (BF16 × BF16 products, FP32
//! accumulation, `k` ascending in steps of 16 in one accumulator, one rounding to BF16), and
//! `gemm_fp8_reference` adds as `gemm_reference` does (a serial FP32 chain of `k`). The float64
//! reference is `ops::matmul_t` over the matrix the CPU rule dequantizes, so an output's bound is
//! the BF16 kernel's on that matrix, `sum_abs` over the dequantized products:
//! `bounds::dot_mma_output(want, k, sum_abs)` for `gemm_mma_fp8`, and
//! `bounds::dot_output(want, gemm::accumulation_depth(k), sum_abs)` for the reference. No new
//! bound in `compare.rs`. The dequantization itself is held to bound zero, and the binding claim
//! is stronger than any bound: `gemm_mma_fp8` gives `gemm_mma`'s bits on the matrix
//! `fp8_dequantize` makes, in every configuration.
//!
//! As in `kernels_gemm_mma`, a product whose float64 reference would cost more than 2^31
//! multiply-adds is compared at sampled outputs (`gemm_inputs::Plan`), each a full dot product.
//!
//! - `gemm_fp8_reference_matches_cpu`, `gemm_mma_fp8_matches_cpu`: the served projections at
//!   decode-batch and prompt row counts (all three configurations) and edges, against float64.
//! - `gemm_mma_fp8_exact_inputs`: integer weights and activations, scales 1, 1/2, 1/4, whose
//!   every partial sum FP32 holds: bound zero, in each configuration and the reference.
//! - `gemm_mma_fp8_equals_bf16_on_dequantized`: `gemm_mma_fp8` against `gemm_mma` on the matrix
//!   `fp8_dequantize` makes (by the route the kernels do not take), bit for bit, at `m` 1, 16,
//!   17, 512, 1,024, 2,048 and 4,096 on F3's shapes, the fused q/k/v with three FP32 per-tensor
//!   scales, and two shapes that reach `deep` with the same kind of scales; `gemm_fp8_reference` against `gemm_reference` at 17 rows; the dequantized matrix
//!   against the CPU rule, bit for bit.
//! - `gemm_mma_fp8_rows_are_invariant` (in `invariant`): a row's bits do not depend on `m`, the
//!   tile or the configuration.
//! - `gemm_mma_fp8_fused_bands`, `gemm_mma_fp8_planted` (in `faults`): the fused q/k/v weight
//!   with three scale bands against the three products; a grid shifted one block in `k`, then in
//!   `n`, one cell inverted and one byte flipped, each failing at its place, in every
//!   configuration.
//! - `gemm_mma_fp8_refuses_bad_shapes` (in `refusals`), `gemm_mma_fp8_bench` (in `bench`).

pub(crate) mod bench;
mod faults;
mod invariant;
mod refusals;

use std::collections::BTreeSet;
use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::fp8::{Fp8Kernels, grid_cells};
use torclm_kernels::gemm::{GemmKernels, accumulation_depth};
use torclm_kernels::gemm_mma::GemmMmaKernels;
use torclm_kernels::gemm_mma_fp8::{Config, GemmMmaFp8Kernels, config};
use torclm_reference::compare::bounds;
use torclm_reference::fp8::dequantize;
use torclm_reference::ops::matmul_t;

use crate::checks::Check;
use crate::gemm_inputs::{PROJECTIONS, Plan};
use crate::kernels_gemv::scattered_bf16;
use crate::kernels_gemv_fp8::{
    EQUAL_SHAPES, Fp8Matrix, PER_TENSOR, bits, check_route, integer_codes, per_tensor_bands,
    random_fp8, same_bits, upload_bf16,
};
use crate::kernels_rows::{text, zeroed};
use crate::kit::{exact_in_fp32, expect_pass, random_bf16, small_integers, splitmix, upload};

/// Every check of the FP8 GEMM, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        (
            "gemm_fp8_reference_matches_cpu",
            gemm_fp8_reference_matches_cpu,
        ),
        ("gemm_mma_fp8_matches_cpu", gemm_mma_fp8_matches_cpu),
        ("gemm_mma_fp8_exact_inputs", gemm_mma_fp8_exact_inputs),
        (
            "gemm_mma_fp8_equals_bf16_on_dequantized",
            gemm_mma_fp8_equals_bf16_on_dequantized,
        ),
        (
            "gemm_mma_fp8_rows_are_invariant",
            invariant::gemm_mma_fp8_rows_are_invariant,
        ),
        ("gemm_mma_fp8_fused_bands", faults::gemm_mma_fp8_fused_bands),
        ("gemm_mma_fp8_planted", faults::gemm_mma_fp8_planted),
        (
            "gemm_mma_fp8_refuses_bad_shapes",
            refusals::gemm_mma_fp8_refuses_bad_shapes,
        ),
        ("gemm_mma_fp8_bench", bench::gemm_mma_fp8_bench),
    ]
}

/// `gemm_mma_fp8`'s row counts against float64: decode batches (small), prompts (large), and
/// 1,143 and 2,048, which put the down projection on `gemm_mma_fp8_deep`.
const MMA_ROWS: [usize; 7] = [1, 7, 16, 17, 128, 1143, 2048];
/// `gemm_fp8_reference`'s (the reference is slow, and its tiles have no configurations).
const REFERENCE_ROWS: [usize; 3] = [1, 17, 1143];
/// Edges as `(m, n, k)`: one block; rows off the 128-row tile; three column tiles and rows off
/// every tile; a `k` of 33 blocks (an odd count of 32-deep stages a block: 132); and two deep
/// products (`k` above twice `n`, 1,024 rows or more), rows off the 256-row tile and a `k` of
/// five blocks.
const EDGES: [(usize, usize, usize); 6] = [
    (2, 128, 128),
    (17, 256, 384),
    (300, 384, 4096),
    (16, 1152, 4224),
    (1030, 128, 1024),
    (1024, 256, 640),
];
/// Row counts of the bit-identity check, as the task gives them.
const EQUAL_ROWS: [usize; 7] = [1, 16, 17, 512, 1024, 2048, 4096];

/// Which of the two FP8 GEMMs a check runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kernel {
    /// `gemm_fp8_reference`.
    Reference,
    /// `gemm_mma_fp8`, in the configuration the shape picks.
    Mma,
}

impl Kernel {
    /// The kernel's name for this shape.
    pub(crate) fn name(self, m: usize, n: usize, k: usize) -> &'static str {
        match (self, config(m, n, k)) {
            (Kernel::Reference, _) => "gemm_fp8_reference",
            (Kernel::Mma, Config::Small) => "gemm_mma_fp8_small",
            (Kernel::Mma, Config::Large) => "gemm_mma_fp8_large",
            (Kernel::Mma, Config::Deep) => "gemm_mma_fp8_deep",
        }
    }

    /// The bound of an output of `k` terms against float64.
    pub(crate) fn bound(self, want: f64, k: usize, sum_abs: f64) -> f64 {
        match self {
            Kernel::Reference => bounds::dot_output(want, accumulation_depth(k), sum_abs),
            Kernel::Mma => bounds::dot_mma_output(want, k, sum_abs),
        }
    }
}

/// The kernels the checks run.
pub(crate) struct Loaded {
    pub(crate) fp8: Fp8Kernels,
    pub(crate) gemm: GemmKernels,
    pub(crate) mma: GemmMmaKernels,
    pub(crate) mma_fp8: GemmMmaFp8Kernels,
}

pub(crate) fn load(gpu: &Gpu) -> Result<Loaded, String> {
    let ctx = gpu.context();
    Ok(Loaded {
        fp8: Fp8Kernels::load(ctx).map_err(text)?,
        gemm: GemmKernels::load(ctx).map_err(text)?,
        mma: GemmMmaKernels::load(ctx).map_err(text)?,
        mma_fp8: GemmMmaFp8Kernels::load(ctx).map_err(text)?,
    })
}

impl Loaded {
    /// `kernel` on the first `m` rows of `x` and the FP8 matrix `w`: the `m x n` outputs.
    pub(crate) fn run(
        &self,
        gpu: &Gpu,
        kernel: Kernel,
        x: &DeviceBuffer<Bf16>,
        w: &Fp8Matrix,
        m: usize,
    ) -> Result<DeviceBuffer<Bf16>, String> {
        let (n, k, s) = (w.n, w.k, gpu.stream());
        let mut y = zeroed(gpu, m * n)?;
        match kernel {
            Kernel::Reference => self
                .gemm
                .matmul_t_fp8(s, x, &w.w, &w.scales, m, n, k, &mut y),
            Kernel::Mma => self
                .mma_fp8
                .matmul_t(s, x, &w.w, &w.scales, m, n, k, &mut y),
        }
        .map_err(text)?;
        Ok(y)
    }

    /// `w` dequantized on the GPU by the route the kernels do not take, held to the CPU rule bit
    /// for bit.
    pub(crate) fn dequantized(
        &self,
        gpu: &Gpu,
        w: &Fp8Matrix,
    ) -> Result<DeviceBuffer<Bf16>, String> {
        let (n, k, route) = (w.n, w.k, check_route());
        let mut out = zeroed(gpu, n * k)?;
        self.fp8
            .dequantize(gpu.stream(), &w.w, &w.scales, n, k, route, &mut out)
            .map_err(text)?;
        same_bits(
            &format!("fp8_dequantize ({}) n {n} k {k}", route.as_str()),
            &bits(gpu, &out)?,
            &dequantize(&w.bytes, &w.grid, n, k)?,
        )?;
        Ok(out)
    }
}

/// The weight rows `rows` (ascending) of `w`, dequantized by the CPU rule, in float64: each
/// 128-row block holding one of them is dequantized once.
fn dequantized_rows(w: &Fp8Matrix, rows: &[usize]) -> Result<Vec<f64>, String> {
    let (k, width) = (w.k, w.k / 128);
    let mut out = Vec::with_capacity(rows.len() * k);
    let mut block: Option<(usize, Vec<u16>)> = None;
    for &r in rows {
        let b = r / 128;
        if block.as_ref().map(|(at, _)| *at) != Some(b) {
            let bytes = &w.bytes[b * 128 * k..(b + 1) * 128 * k];
            let grid = &w.grid[b * width..(b + 1) * width];
            block = Some((b, dequantize(bytes, grid, 128, k)?));
        }
        let values = &block.as_ref().ok_or("no block dequantized")?.1;
        out.extend(
            values[(r % 128) * k..][..k]
                .iter()
                .map(|&v| f64::from(f32::from_bits(u32::from(v) << 16))),
        );
    }
    Ok(out)
}

/// The float64 reference over `plan` for `x` (`m x k`, row-major): the outputs, row by row, at
/// the plan's columns, and each one's sum of magnitudes.
pub(crate) fn reference_at(
    w: &Fp8Matrix,
    x: &[f64],
    plan: &Plan,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let k = w.k;
    let x_rows: Vec<f64> = plan
        .rows
        .iter()
        .flat_map(|&r| x[r * k..(r + 1) * k].iter().copied())
        .collect();
    if plan.columns.len() == w.n {
        return w.reference(&x_rows, plan.rows.len());
    }
    let values = dequantized_rows(w, &plan.columns)?;
    Ok(matmul_t(
        &x_rows,
        &values,
        plan.rows.len(),
        k,
        plan.columns.len(),
    ))
}

/// The kernel's outputs at the plan's places, row by row.
pub(crate) fn outputs_at(
    gpu: &Gpu,
    y: &DeviceBuffer<Bf16>,
    plan: &Plan,
    n: usize,
) -> Result<Vec<f64>, String> {
    let host = y.to_host_vec(gpu.stream()).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(plan
        .rows
        .iter()
        .flat_map(|&r| {
            let host = &host;
            plan.columns
                .iter()
                .map(move |&c| f64::from(host[r * n + c].to_f32()))
        })
        .collect())
}

/// One launch of `kernel` on the first `m` rows of `x` (host `x`, its device copy `x_device`)
/// against float64, with the kernel's bound.
fn check_shape(
    gpu: &Gpu,
    kernels: &Loaded,
    kernel: Kernel,
    w: &Fp8Matrix,
    (x, x_device): (&[f64], &DeviceBuffer<Bf16>),
    m: usize,
) -> Result<(), String> {
    let (n, k) = (w.n, w.k);
    let y = kernels.run(gpu, kernel, x_device, w, m)?;
    let plan = Plan::new(m, n, k);
    let (want, sum_abs) = reference_at(w, x, &plan)?;
    let got = outputs_at(gpu, &y, &plan, n)?;
    let how = if plan.full { "all" } else { "sampled" };
    expect_pass(
        &format!(
            "{} m {m} n {n} k {k} ({how} {} outputs)",
            kernel.name(m, n, k),
            got.len()
        ),
        &got,
        &want,
        &|i| kernel.bound(want[i], k, sum_abs[i]),
    )
    .map(drop)
}

/// `kernel` at `rows` on every served projection, then on the edges, against float64.
fn matches_cpu(gpu: &Gpu, kernel: Kernel, rows: &[usize], seed: u64) -> Result<(), String> {
    let kernels = load(gpu)?;
    let most = rows.iter().copied().max().unwrap_or(1);
    for (case, (n, k)) in PROJECTIONS.into_iter().enumerate() {
        let seed = seed + 10 * case as u64;
        let w = Fp8Matrix::random(gpu, seed, (n, k))?;
        let x = random_bf16(seed + 1, most * k, 1.0);
        let x_device = upload(gpu, &x)?;
        for &m in rows {
            check_shape(gpu, &kernels, kernel, &w, (&x, &x_device), m)?;
        }
    }
    for (case, (m, n, k)) in EDGES.into_iter().enumerate() {
        let seed = seed + 100 + 10 * case as u64;
        let w = Fp8Matrix::random(gpu, seed, (n, k))?;
        let x = random_bf16(seed + 1, m * k, 1.0);
        let x_device = upload(gpu, &x)?;
        check_shape(gpu, &kernels, kernel, &w, (&x, &x_device), m)?;
    }
    Ok(())
}

fn gemm_fp8_reference_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    matches_cpu(gpu, Kernel::Reference, &REFERENCE_ROWS, 2300)
}

fn gemm_mma_fp8_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    for (m, n, k) in [(16, 4096, 12_288), (17, 4096, 12_288), (1143, 4096, 12_288)] {
        println!(
            "INFO gemm_mma_fp8 m {m} n {n} k {k} runs on {:?}",
            config(m, n, k)
        );
    }
    matches_cpu(gpu, Kernel::Mma, &MMA_ROWS, 2500)
}

/// The exact-input case: weights are integers from -16 to 16, scales 1, 1/2 and 1/4 (by cell, so
/// a cell read from the wrong block changes the sum), `x` integers from -16 to 16. Every product
/// is a multiple of 1/4 up to 256 in magnitude, and every partial sum a multiple of 1/4 below
/// `k · 256`: counted in quarters, `k · 1024 < 2^24`, so every partial sum is an FP32 value and
/// the tensor cores' alignment (24 bits at least below the largest term, under `2^22`) keeps every
/// quarter: each output must equal the BF16 rounding of the exact sum, bound zero. `n` 256 and `k`
/// 12,288 at 7, 17 and 1,143 rows reach the small, large and deep configurations.
fn gemm_mma_fp8_exact_inputs(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    const MAX: u32 = 16;
    let (n, k) = (256usize, 12_288usize);
    if !exact_in_fp32(4 * k, MAX) {
        return Err(format!("k {k} is not exact in FP32 for these inputs"));
    }
    let kernels = load(gpu)?;
    let codes = integer_codes()?;
    let mut state = 2700u64;
    let bytes = (0..n * k)
        .map(|_| codes[(splitmix(&mut state) % codes.len() as u64) as usize])
        .collect();
    let grid = (0..grid_cells(n, k))
        .map(|c| [1.0, 0.5, 0.25][c % 3])
        .collect();
    let w = Fp8Matrix::new(gpu, (n, k), bytes, grid)?;
    let x = small_integers(2701, 1143 * k, MAX);
    let x_device = upload(gpu, &x)?;
    let mut reached = BTreeSet::new();
    for (kernel, m) in [
        (Kernel::Mma, 7usize),
        (Kernel::Mma, 17),
        (Kernel::Mma, 1143),
        (Kernel::Reference, 17),
    ] {
        let y = kernels.run(gpu, kernel, &x_device, &w, m)?;
        let plan = Plan::new(m, n, k);
        let (want, _) = reference_at(&w, &x, &plan)?;
        expect_pass(
            &format!("{} exact inputs m {m} n {n} k {k}", kernel.name(m, n, k)),
            &outputs_at(gpu, &y, &plan, n)?,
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

/// `gemm_mma_fp8` gives `gemm_mma`'s bits on the matrix `fp8_dequantize` makes (by the route the
/// kernels do not take), and that matrix is the CPU rule's, bit for bit: F3's six shapes and the
/// fused q/k/v with three ModelOpt-style FP32 scales (0.0123, 0.0071, 0.0042, not BF16 values, so
/// the FP32 product rounds before the BF16 rounding), and the same kind of scales on two shapes
/// that reach `gemm_mma_fp8_deep` ([`PER_TENSOR_DEEP`]; the check fails if none does), at every
/// row count of [`EQUAL_ROWS`], every output. `gemm_fp8_reference` against `gemm_reference` at 17 rows, too. Between them the shapes
/// and row counts reach all three configurations; the check fails if one is missed.
fn gemm_mma_fp8_equals_bf16_on_dequantized(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let mut cases = EQUAL_SHAPES
        .into_iter()
        .enumerate()
        .map(|(case, shape)| Fp8Matrix::random(gpu, 2800 + case as u64, shape))
        .collect::<Vec<_>>();
    cases.push(per_tensor_bands(gpu));
    // ModelOpt-style scales on the deep configuration too (it dequantizes by its own code path):
    // `down` with one FP32 per-tensor scale, and 384 x 4,096 with three bands of 128 rows.
    let first_deep = cases.len();
    cases.extend(PER_TENSOR_DEEP.map(|(shape, bands)| per_tensor(gpu, 2850, shape, bands)));
    let mut reached = BTreeSet::new();
    let most = EQUAL_ROWS.into_iter().max().unwrap_or(1);
    let mut deep_per_tensor = 0usize;
    for (case, w) in cases.into_iter().enumerate() {
        let w = w?;
        let (n, k, s) = (w.n, w.k, gpu.stream());
        let dequantized = kernels.dequantized(gpu, &w)?;
        let x = upload_bf16(gpu, &scattered_bf16(2900 + case as u64, most * k))?;
        let mut names = Vec::new();
        for m in EQUAL_ROWS {
            let mut want = zeroed(gpu, m * n)?;
            kernels
                .mma
                .matmul_t(s, &x, &dequantized, m, n, k, &mut want)
                .map_err(text)?;
            let name = Kernel::Mma.name(m, n, k);
            same_bits(
                &format!("{name} against gemm_mma m {m} n {n} k {k}"),
                &bits(gpu, &kernels.run(gpu, Kernel::Mma, &x, &w, m)?)?,
                &bits(gpu, &want)?,
            )?;
            reached.insert(config(m, n, k) as u8);
            if case >= first_deep && config(m, n, k) == Config::Deep {
                deep_per_tensor += 1;
            }
            names.push(format!("{m} ({name})"));
        }
        let m = 17;
        let mut want = zeroed(gpu, m * n)?;
        kernels
            .gemm
            .matmul_t(s, &x, &dequantized, m, n, k, &mut want)
            .map_err(text)?;
        same_bits(
            &format!("gemm_fp8_reference against gemm_reference m {m} n {n} k {k}"),
            &bits(gpu, &kernels.run(gpu, Kernel::Reference, &x, &w, m)?)?,
            &bits(gpu, &want)?,
        )?;
        println!(
            "INFO gemm_mma_fp8 n {n} k {k}: gemm_mma's bits on the dequantized matrix at m {}; \
             gemm_fp8_reference has gemm_reference's at 17",
            names.join(", ")
        );
    }
    if reached.len() != 3 {
        return Err(format!(
            "the bit-identity check reached {} of the three configurations",
            reached.len()
        ));
    }
    if deep_per_tensor == 0 {
        return Err("no per-tensor FP32 scale case reached gemm_mma_fp8_deep".to_string());
    }
    println!(
        "INFO gemm_mma_fp8 per-tensor FP32 scales: {deep_per_tensor} launches on gemm_mma_fp8_deep \
         with gemm_mma's bits"
    );
    Ok(())
}

/// The deep-reaching shapes with ModelOpt-style scales, `((n, k), bands)`: `k` above twice `n`,
/// so 1,024 rows and more run on `gemm_mma_fp8_deep`.
const PER_TENSOR_DEEP: [((usize, usize), usize); 2] = [((4096, 12_288), 1), ((384, 4096), 3)];

/// An `[n][k]` matrix of random codes whose grid holds ModelOpt-style FP32 per-tensor scales, not
/// BF16 values: `bands` equal bands of rows, band `b` with [`PER_TENSOR`]`[b]`.
fn per_tensor(
    gpu: &Gpu,
    seed: u64,
    (n, k): (usize, usize),
    bands: usize,
) -> Result<Fp8Matrix, String> {
    let (width, band_rows) = (k / 128, n / bands);
    let grid = (0..grid_cells(n, k))
        .map(|c| PER_TENSOR[(c / width) * 128 / band_rows])
        .collect();
    Fp8Matrix::new(gpu, (n, k), random_fp8(seed + n as u64, n * k), grid)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rows_reach_every_configuration() {
        let (n, k) = (4096, 12_288);
        let configs: BTreeSet<u8> = MMA_ROWS.iter().map(|&m| config(m, n, k) as u8).collect();
        assert_eq!(configs.len(), 3);
        let configs: BTreeSet<u8> = EQUAL_SHAPES
            .iter()
            .flat_map(|&(n, k)| EQUAL_ROWS.iter().map(move |&m| config(m, n, k) as u8))
            .collect();
        assert_eq!(configs.len(), 3);
        assert_eq!(config(1143, 256, 12_288), Config::Deep);
        assert_eq!(config(17, 256, 12_288), Config::Large);
        assert_eq!(config(7, 256, 12_288), Config::Small);
        // The per-tensor cases reach deep from 1,024 rows, and their bands are whole blocks.
        for ((n, k), bands) in PER_TENSOR_DEEP {
            assert_eq!(config(1024, n, k), Config::Deep, "{n} x {k}");
            assert!((n / bands).is_multiple_of(128) && bands <= PER_TENSOR.len());
        }
    }

    #[test]
    fn the_edges_are_whole_blocks_and_reach_every_configuration() {
        for (m, n, k) in EDGES {
            assert!(n % 128 == 0 && k % 128 == 0, "{m} x {n} x {k}");
        }
        let configs: BTreeSet<u8> = EDGES
            .iter()
            .map(|&(m, n, k)| config(m, n, k) as u8)
            .collect();
        assert_eq!(configs.len(), 3);
    }

    #[test]
    fn the_exact_case_is_exact() {
        assert!(exact_in_fp32(4 * 12_288, 16));
    }
}
