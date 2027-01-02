//! Checks of the NVFP4 tensor-core GEMM (0.6.0 N4): `gemm_mma_nvfp4` in its three configurations
//! (`small`, `large`, `deep`, picked by `gemm_mma::config` as for BF16) and its readable reference
//! `gemm_nvfp4_reference` (`GemmKernels::matmul_t_nvfp4`).
//!
//! **The bound** (written before the kernels first ran). Every weight is dequantized by
//! ModelOpt's rule (`torclm_model::nvfp4::dequantize_reference`); what the kernels do after that is
//! the BF16 kernels' arithmetic on the dequantized matrix: `gemm_mma_nvfp4` gives the tensor cores
//! the same BF16 values in the same fragment places as `gemm_mma` (BF16 × BF16 products, FP32
//! accumulation, `k` ascending in steps of 16 in one accumulator, one rounding to BF16), and
//! `gemm_nvfp4_reference` adds as `gemm_reference` does (a serial FP32 chain of `k`). So an
//! output's bound against float64 is the BF16 kernel's on the dequantized matrix,
//! `bounds::dot_mma_output(want, k, sum_abs)` for `gemm_mma_nvfp4` and
//! `bounds::dot_output(want, gemm::accumulation_depth(k), sum_abs)` for the reference; against the
//! BF16 kernels on the dequantized matrix it is zero. No new bound in `compare.rs`.
//!
//! As in `kernels_gemm_mma`, a product whose float64 reference would cost more than 2^31
//! multiply-adds is compared at sampled outputs (`gemm_inputs::Plan`), each a full dot product.
//!
//! - `gemm_nvfp4_reference_matches_cpu`, `gemm_mma_nvfp4_matches_cpu`: the served projections at
//!   decode-batch and prompt row counts (all three configurations) and edges, against float64.
//! - `gemm_mma_nvfp4_exact_inputs`: E2M1 weights, block scales 1, 2 and 4, global 1/4, integer
//!   `x`: every partial sum FP32 holds, bound zero, in each configuration and the reference.
//! - `gemm_mma_nvfp4_equals_bf16_on_dequantized`: `gemm_mma_nvfp4` against `gemm_mma` on the
//!   matrix the CPU rule dequantizes, bit for bit, at `m` 7, 17, 64, 300 and 4,096 on the served
//!   shapes and edges, and on the fixed case of the sign of zero; `gemm_nvfp4_reference` against
//!   `gemm_reference` at 17 rows.
//! - `nvfp4_pair_conversion_equals_scalar_all_codes_and_scales` (in `pairs`, 0.9.0 W5): every
//!   E2M1 pair under every E4M3 block scale, read through the GEMM, equals the CPU rule, bound
//!   zero, in each configuration; with its planted fault (the scale rounded to BF16 first).
//! - `gemm_mma_nvfp4_rows_are_invariant` (in `invariant`): a row's bits do not depend on `m`,
//!   the tile or the configuration.
//! - `gemm_mma_nvfp4_planted` (in `faults`), `gemm_mma_nvfp4_refuses_bad_shapes` (in
//!   `refusals`), `gemm_mma_nvfp4_bench` (in `bench`).

mod bench;
mod faults;
mod invariant;
mod pairs;
mod refusals;

use std::collections::BTreeSet;
use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::gemm::{GemmKernels, accumulation_depth};
use torclm_kernels::gemm_mma::GemmMmaKernels;
use torclm_kernels::gemm_mma_nvfp4::{Config, GemmMmaNvfp4Kernels, config};
use torclm_reference::compare::bounds;
use torclm_reference::ops::matmul_t;

use crate::checks::Check;
use crate::gemm_inputs::{PROJECTIONS, Plan};
use crate::kernels_gemv::scattered_bf16;
use crate::kernels_gemv_fp8::{bits, same_bits, upload_bf16};
use crate::kernels_gemv_nvfp4::{
    GLOBALS, Nvfp4Matrix, ZERO_SIGN_SHAPE, random_packed, zero_sign_case,
};
use crate::kernels_rows::{text, zeroed};
use crate::kit::{exact_in_fp32, expect_pass, random_bf16, small_integers, upload};

/// Every check of the NVFP4 GEMM, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        (
            "gemm_nvfp4_reference_matches_cpu",
            gemm_nvfp4_reference_matches_cpu,
        ),
        ("gemm_mma_nvfp4_matches_cpu", gemm_mma_nvfp4_matches_cpu),
        ("gemm_mma_nvfp4_exact_inputs", gemm_mma_nvfp4_exact_inputs),
        (
            "gemm_mma_nvfp4_equals_bf16_on_dequantized",
            gemm_mma_nvfp4_equals_bf16_on_dequantized,
        ),
        (
            "nvfp4_pair_conversion_equals_scalar_all_codes_and_scales",
            pairs::nvfp4_pair_conversion_equals_scalar_all_codes_and_scales,
        ),
        (
            "gemm_mma_nvfp4_rows_are_invariant",
            invariant::gemm_mma_nvfp4_rows_are_invariant,
        ),
        ("gemm_mma_nvfp4_planted", faults::gemm_mma_nvfp4_planted),
        (
            "gemm_mma_nvfp4_refuses_bad_shapes",
            refusals::gemm_mma_nvfp4_refuses_bad_shapes,
        ),
        ("gemm_mma_nvfp4_bench", bench::gemm_mma_nvfp4_bench),
    ]
}

/// `gemm_mma_nvfp4`'s row counts against float64: decode batches (small), prompts (large), and
/// 1,143 and 2,048, which put the down projection on `gemm_mma_nvfp4_deep`.
const MMA_ROWS: [usize; 7] = [1, 7, 16, 17, 128, 1143, 2048];
/// `gemm_nvfp4_reference`'s (the reference is slow, and its tiles have no configurations).
const REFERENCE_ROWS: [usize; 3] = [1, 17, 1143];
/// Edges as `(m, n, k)`: one output column; rows off the 128-row tile and columns off the
/// 32-column small tile and the 128-column tile at one 32-deep stage (fewer stages than the ring
/// fills ahead); three stages; a `k` of 4,224 (132 stages, an odd count of 128-value blocks); and
/// two deep products (`k` above twice `n`, 1,024 rows or more), rows off the 256-row tile, columns
/// off the 128-column tile.
const EDGES: [(usize, usize, usize); 7] = [
    (17, 1, 4096),
    (13, 13, 32),
    (300, 1027, 32),
    (17, 200, 96),
    (16, 1152, 4224),
    (1030, 136, 1024),
    (1024, 256, 640),
];
/// Row counts of the bit-identity check: the task's 17, 64, 300 and 4,096, and 7 (`small`).
const EQUAL_ROWS: [usize; 5] = [7, 17, 64, 300, 4096];
/// Shapes of the bit-identity check besides the served projections, `(n, k)`: one column; a last
/// small and large tile partly filled at one stage; three stages; `k` 4,224; and a deep product
/// with columns off the 128-column tile (from 1,024 rows).
const EQUAL_EDGES: [(usize, usize); 5] = [(1, 4096), (13, 32), (1027, 96), (24, 4224), (136, 4224)];

/// Which of the two NVFP4 GEMMs a check runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kernel {
    /// `gemm_nvfp4_reference`.
    Reference,
    /// `gemm_mma_nvfp4`, in the configuration the shape picks.
    Mma,
}

impl Kernel {
    /// The kernel's name for this shape.
    pub(crate) fn name(self, m: usize, n: usize, k: usize) -> &'static str {
        match (self, config(m, n, k)) {
            (Kernel::Reference, _) => "gemm_nvfp4_reference",
            (Kernel::Mma, Config::Small) => "gemm_mma_nvfp4_small",
            (Kernel::Mma, Config::Large) => "gemm_mma_nvfp4_large",
            (Kernel::Mma, Config::Deep) => "gemm_mma_nvfp4_deep",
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
    pub(crate) gemm: GemmKernels,
    pub(crate) mma: GemmMmaKernels,
    pub(crate) mma_nvfp4: GemmMmaNvfp4Kernels,
}

pub(crate) fn load(gpu: &Gpu) -> Result<Loaded, String> {
    let ctx = gpu.context();
    Ok(Loaded {
        gemm: GemmKernels::load(ctx).map_err(text)?,
        mma: GemmMmaKernels::load(ctx).map_err(text)?,
        mma_nvfp4: GemmMmaNvfp4Kernels::load(ctx).map_err(text)?,
    })
}

impl Loaded {
    /// `kernel` on the first `m` rows of `x` and the NVFP4 matrix `w`: the `m x n` outputs.
    pub(crate) fn run(
        &self,
        gpu: &Gpu,
        kernel: Kernel,
        x: &DeviceBuffer<Bf16>,
        w: &Nvfp4Matrix,
        m: usize,
    ) -> Result<DeviceBuffer<Bf16>, String> {
        let (n, k, s) = (w.n, w.k, gpu.stream());
        let mut y = zeroed(gpu, m * n)?;
        match kernel {
            Kernel::Reference => self.gemm.matmul_t_nvfp4(s, x, w.weight(), m, n, k, &mut y),
            Kernel::Mma => self.mma_nvfp4.matmul_t(s, x, w.weight(), m, n, k, &mut y),
        }
        .map_err(text)?;
        Ok(y)
    }
}

/// The float64 reference over `plan` for `x` (`m x k`, row-major): the outputs, row by row, at
/// the plan's columns, and each one's sum of magnitudes.
pub(crate) fn reference_at(
    w: &Nvfp4Matrix,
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
    let mut values = Vec::with_capacity(plan.columns.len() * k);
    for &c in &plan.columns {
        values.extend(
            w.dequantized_rows(c, 1)?
                .into_iter()
                .map(|b| f64::from(b.to_f32())),
        );
    }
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
    w: &Nvfp4Matrix,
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

/// `kernel` at `rows` on every served projection, then on the edges, against float64; the global
/// scales are ModelOpt-like FP32 values.
fn matches_cpu(gpu: &Gpu, kernel: Kernel, rows: &[usize], seed: u64) -> Result<(), String> {
    let kernels = load(gpu)?;
    let most = rows.iter().copied().max().unwrap_or(1);
    for (case, (n, k)) in PROJECTIONS.into_iter().enumerate() {
        let seed = seed + 10 * case as u64;
        let w = Nvfp4Matrix::random(gpu, seed, (n, k), GLOBALS[case % GLOBALS.len()])?;
        let x = random_bf16(seed + 1, most * k, 1.0);
        let x_device = upload(gpu, &x)?;
        for &m in rows {
            check_shape(gpu, &kernels, kernel, &w, (&x, &x_device), m)?;
        }
    }
    for (case, (m, n, k)) in EDGES.into_iter().enumerate() {
        let seed = seed + 100 + 10 * case as u64;
        let w = Nvfp4Matrix::random(gpu, seed, (n, k), GLOBALS[case % GLOBALS.len()])?;
        let x = random_bf16(seed + 1, m * k, 1.0);
        let x_device = upload(gpu, &x)?;
        check_shape(gpu, &kernels, kernel, &w, (&x, &x_device), m)?;
    }
    Ok(())
}

fn gemm_nvfp4_reference_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    matches_cpu(gpu, Kernel::Reference, &REFERENCE_ROWS, 5100)
}

fn gemm_mma_nvfp4_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    for (m, n, k) in [(16, 4096, 12_288), (17, 4096, 12_288), (1143, 4096, 12_288)] {
        println!(
            "INFO gemm_mma_nvfp4 m {m} n {n} k {k} runs on {:?}",
            config(m, n, k)
        );
    }
    matches_cpu(gpu, Kernel::Mma, &MMA_ROWS, 5300)
}

/// The exact-input case: every E2M1 code, block scales 1, 2 and 4 (E4M3 `0x38`, `0x40`, `0x48`,
/// by block, so a scale read from the wrong block changes the sum), global 1/4, `x` integers from
/// -16 to 16. Weights are multiples of 1/8 up to 6 and products up to 96: counted in eighths,
/// `k · 96 · 8 < 2^24` keeps every partial sum an FP32 value, and the tensor cores' alignment (24
/// bits at least below the largest term) keeps every eighth: each output must equal the BF16
/// rounding of the exact sum, bound zero. `n` 256 and `k` 12,288 at 7, 17 and 1,143 rows reach the
/// small, large and deep configurations.
fn gemm_mma_nvfp4_exact_inputs(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    const MAX: u32 = 16;
    let (n, k) = (256usize, 12_288usize);
    // k · 96 · 8 = k · 768 < 2^24, the check exact_in_fp32 makes for k · 48 · 16.
    if !exact_in_fp32(48 * k, 4) {
        return Err(format!("k {k} is not exact in FP32 for these inputs"));
    }
    let kernels = load(gpu)?;
    let packed = random_packed(5500, n * k / 2);
    let scales = (0..n * k / 16).map(|b| [0x38, 0x40, 0x48][b % 3]).collect();
    let w = Nvfp4Matrix::new(gpu, (n, k), packed, scales, 0.25)?;
    let x = small_integers(5501, 1143 * k, MAX);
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

/// `gemm_mma_nvfp4` gives `gemm_mma`'s bits on the matrix the CPU rule dequantizes: the served
/// projections and [`EQUAL_EDGES`] with ModelOpt-like global scales (FP32 values that are not
/// BF16 values, so the FP32 product rounds before the BF16 rounding), at every row count of
/// [`EQUAL_ROWS`], every output; and the fixed case of the sign of zero (a row of code 8, a row of
/// codes 8 and 9, subnormal block scales, negative and `-0` values of `x`) at 7, 17 and 300 rows.
/// `gemm_nvfp4_reference` against `gemm_reference` at 17 rows, too. The check fails if a
/// configuration is missed.
fn gemm_mma_nvfp4_equals_bf16_on_dequantized(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let mut reached = BTreeSet::new();
    let most = EQUAL_ROWS.into_iter().max().unwrap_or(1);
    for (case, (n, k)) in PROJECTIONS.into_iter().chain(EQUAL_EDGES).enumerate() {
        let w = Nvfp4Matrix::random(gpu, 5600 + case as u64, (n, k), GLOBALS[case % 3])?;
        let x = scattered_bf16(5700 + case as u64, most * k);
        equal_case(gpu, &kernels, &w, &x, &EQUAL_ROWS, &mut reached)?;
    }
    // The sign of zero: the GEMV's fixed case, its 16 rows of x repeated to 300.
    let (packed, scales, x16) = zero_sign_case();
    let (n, k) = ZERO_SIGN_SHAPE;
    let w = Nvfp4Matrix::new(gpu, (n, k), packed, scales, GLOBALS[0])?;
    let x: Vec<Bf16> = x16.iter().copied().cycle().take(300 * k).collect();
    equal_case(gpu, &kernels, &w, &x, &[7, 17, 300], &mut reached)?;
    if reached.len() != 3 {
        return Err(format!(
            "the bit-identity check reached {} of the three configurations",
            reached.len()
        ));
    }
    Ok(())
}

/// One case of `gemm_mma_nvfp4_equals_bf16_on_dequantized`: `gemm_mma_nvfp4` against `gemm_mma`
/// at each of `rows`, and the reference against `gemm_reference` at 17 rows, on the matrix the
/// CPU rule dequantizes.
fn equal_case(
    gpu: &Gpu,
    kernels: &Loaded,
    w: &Nvfp4Matrix,
    x: &[Bf16],
    rows: &[usize],
    reached: &mut BTreeSet<u8>,
) -> Result<(), String> {
    let (n, k, s) = (w.n, w.k, gpu.stream());
    let dequantized = upload_bf16(gpu, &w.dequantized()?)?;
    let x = upload_bf16(gpu, x)?;
    let mut names = Vec::new();
    for &m in rows {
        let mut want = zeroed(gpu, m * n)?;
        kernels
            .mma
            .matmul_t(s, &x, &dequantized, m, n, k, &mut want)
            .map_err(text)?;
        let name = Kernel::Mma.name(m, n, k);
        same_bits(
            &format!("{name} against gemm_mma m {m} n {n} k {k}"),
            &bits(gpu, &kernels.run(gpu, Kernel::Mma, &x, w, m)?)?,
            &bits(gpu, &want)?,
        )?;
        reached.insert(config(m, n, k) as u8);
        names.push(format!("{m} ({name})"));
    }
    let m = 17;
    let mut want = zeroed(gpu, m * n)?;
    kernels
        .gemm
        .matmul_t(s, &x, &dequantized, m, n, k, &mut want)
        .map_err(text)?;
    same_bits(
        &format!("gemm_nvfp4_reference against gemm_reference m {m} n {n} k {k}"),
        &bits(gpu, &kernels.run(gpu, Kernel::Reference, &x, w, m)?)?,
        &bits(gpu, &want)?,
    )?;
    println!(
        "INFO gemm_mma_nvfp4 n {n} k {k}: gemm_mma's bits on the dequantized matrix at m {}; \
         gemm_nvfp4_reference has gemm_reference's at 17",
        names.join(", ")
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rows_reach_every_configuration() {
        let (n, k) = (4096, 12_288);
        let configs: BTreeSet<u8> = MMA_ROWS.iter().map(|&m| config(m, n, k) as u8).collect();
        assert_eq!(configs.len(), 3);
        let configs: BTreeSet<u8> = PROJECTIONS
            .iter()
            .chain(&EQUAL_EDGES)
            .flat_map(|&(n, k)| EQUAL_ROWS.iter().map(move |&m| config(m, n, k) as u8))
            .collect();
        assert_eq!(configs.len(), 3);
        assert_eq!(config(1143, 256, 12_288), Config::Deep);
        assert_eq!(config(17, 256, 12_288), Config::Large);
        assert_eq!(config(7, 256, 12_288), Config::Small);
        assert_eq!(config(4096, 136, 4224), Config::Deep);
    }

    #[test]
    fn the_edges_are_whole_stages_and_reach_every_configuration() {
        for (m, n, k) in EDGES {
            assert!(m > 0 && n > 0 && k % 32 == 0, "{m} x {n} x {k}");
        }
        for (n, k) in EQUAL_EDGES {
            assert!(n > 0 && k % 32 == 0, "{n} x {k}");
        }
        let configs: BTreeSet<u8> = EDGES
            .iter()
            .map(|&(m, n, k)| config(m, n, k) as u8)
            .collect();
        assert_eq!(configs.len(), 3);
        assert_eq!(ZERO_SIGN_SHAPE.1 % 32, 0);
    }

    #[test]
    fn the_exact_case_is_exact() {
        assert!(exact_in_fp32(48 * 12_288, 4));
    }
}
