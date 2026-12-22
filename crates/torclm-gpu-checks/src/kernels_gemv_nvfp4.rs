//! Checks of the NVFP4 decode GEMV (0.6.0 N3): `gemv_nvfp4_reference` and `gemv_nvfp4_rows`.
//!
//! **The bound** (written before the kernels first ran). Every weight is dequantized by
//! ModelOpt's rule (`torclm_model::nvfp4::dequantize_reference`); what the kernels do after that
//! is the BF16 GEMV's arithmetic on the dequantized matrix: BF16 × BF16 products, exact in FP32,
//! the same chain of FP32 additions, one rounding to BF16. So the bound of an output against
//! float64 is the BF16 GEMV's, `bounds::dot_output(want, gemv::accumulation_depth(k), sum_abs)`,
//! and against the BF16 kernels on the dequantized matrix it is zero.
//!
//! - `gemv_nvfp4_matches_cpu`: the served projections and edges, both kernels, against float64.
//! - `gemv_nvfp4_exact_inputs`: E2M1 weights with scales 1, 2, 4 and global 1/4, integer `x`:
//!   every partial sum is exact in FP32, bound zero.
//! - `gemv_nvfp4_equals_bf16_on_dequantized`: both kernels against `gemv_reference` and
//!   `gemv_rows` (1 to 16 rows) on the CPU's dequantized matrix, bit for bit, on the served
//!   shapes and edges (one row, a last block of rows partly filled, short `k`).
//! - `gemv_nvfp4_rows_equals_gemv`: every row of `gemv_nvfp4_rows` (1 to 16 rows) against
//!   `gemv_nvfp4_reference` on that row alone, bit for bit.
//! - `gemv_nvfp4_planted` (in `faults`), `gemv_nvfp4_refuses_bad_shapes` (in `refusals`),
//!   `gemv_nvfp4_bench` (in `bench`).

mod bench;
mod faults;
mod refusals;

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::gemv::{GemvKernels, MAX_ROWS, accumulation_depth};
use torclm_kernels::gemv_nvfp4::{GemvNvfp4Kernels, Nvfp4Weight};
use torclm_model::nvfp4::dequantize_reference;
use torclm_reference::compare::bounds;
use torclm_reference::ops::matmul_t;

use crate::checks::Check;
use crate::gemm_inputs::{CHUNK_VALUES, PROJECTIONS};
use crate::kernels_gemv::scattered_bf16;
use crate::kernels_gemv_fp8::{bits, same_bits, upload_bf16};
use crate::kernels_rows::{text, zeroed};
use crate::kit::{download, exact_in_fp32, expect_pass, random_bf16, small_integers, splitmix};

/// Every check of the NVFP4 GEMV, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        ("gemv_nvfp4_matches_cpu", gemv_nvfp4_matches_cpu),
        ("gemv_nvfp4_exact_inputs", gemv_nvfp4_exact_inputs),
        (
            "gemv_nvfp4_equals_bf16_on_dequantized",
            gemv_nvfp4_equals_bf16_on_dequantized,
        ),
        ("gemv_nvfp4_rows_equals_gemv", gemv_nvfp4_rows_equals_gemv),
        ("gemv_nvfp4_planted", faults::gemv_nvfp4_planted),
        (
            "gemv_nvfp4_refuses_bad_shapes",
            refusals::gemv_nvfp4_refuses_bad_shapes,
        ),
        ("gemv_nvfp4_bench", bench::gemv_nvfp4_bench),
    ]
}

/// Edges as `(n, k)`: one output row; 13 rows (the last block of 8 rows partly filled) at
/// `k` 16 (two groups: lanes 2 to 31 add nothing, no group ahead); 1,027 rows at `k` 48 (six
/// groups) and 4,224 (528 groups: lanes 0 to 15 take 17, a leftover past the groups ahead, and
/// the last stage of `gemv_nvfp4_rows` holds 16 words).
const EDGES: [(usize, usize); 4] = [(1, 4096), (13, 16), (1027, 48), (24, 4224)];

/// Row counts of `gemv_nvfp4_rows` against float64.
const ROWS: [usize; 6] = [1, 2, 3, 4, 8, MAX_ROWS];

/// Global scales as a ModelOpt checkpoint has them: FP32 values that are not BF16 values.
pub(crate) const GLOBALS: [f32; 3] = [2.1307e-4, 3.3119e-4, 1.7e-3];

/// `len` random bytes of packed E2M1 codes (every code, `-0` included).
pub(crate) fn random_packed(seed: u64, len: usize) -> Vec<u8> {
    let mut state = seed;
    (0..len).map(|_| splitmix(&mut state) as u8).collect()
}

/// `len` random positive E4M3 block scales, `2^-6` to `2^7` with every mantissa (subnormals and
/// the NaN codes excluded), as a checkpoint's are.
pub(crate) fn random_scales(seed: u64, len: usize) -> Vec<u8> {
    let mut state = seed;
    (0..len)
        .map(|_| 0x08 + (splitmix(&mut state) % (0x78 - 0x08)) as u8)
        .collect()
}

/// An NVFP4 matrix, on the host and on the device.
pub(crate) struct Nvfp4Matrix {
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) packed: Vec<u8>,
    pub(crate) scales: Vec<u8>,
    pub(crate) global: f32,
    pub(crate) d_packed: DeviceBuffer<u8>,
    pub(crate) d_scales: DeviceBuffer<u8>,
}

impl Nvfp4Matrix {
    /// Uploads `packed` (`[n][k / 2]`) and `scales` (`[n][k / 16]`) and waits.
    pub(crate) fn new(
        gpu: &Gpu,
        (n, k): (usize, usize),
        packed: Vec<u8>,
        scales: Vec<u8>,
        global: f32,
    ) -> Result<Self, String> {
        if packed.len() != n * k / 2 || scales.len() != n * k / 16 {
            return Err(format!("a [{n}][{k}] NVFP4 matrix with the wrong sizes"));
        }
        let d_packed = DeviceBuffer::from_host(gpu.stream(), &packed).map_err(text)?;
        let d_scales = DeviceBuffer::from_host(gpu.stream(), &scales).map_err(text)?;
        gpu.stream().synchronize().map_err(text)?;
        Ok(Self {
            n,
            k,
            packed,
            scales,
            global,
            d_packed,
            d_scales,
        })
    }

    /// Random codes and scales, with `global`.
    pub(crate) fn random(
        gpu: &Gpu,
        seed: u64,
        (n, k): (usize, usize),
        global: f32,
    ) -> Result<Self, String> {
        let packed = random_packed(seed, n * k / 2);
        let scales = random_scales(seed ^ 0x5ca1e, n * k / 16);
        Self::new(gpu, (n, k), packed, scales, global)
    }

    /// What the kernels take.
    pub(crate) fn weight(&self) -> Nvfp4Weight<'_> {
        Nvfp4Weight {
            packed: &self.d_packed,
            scales: &self.d_scales,
            global: self.global,
        }
    }

    /// Replaces the device copies of the codes and scales (a planted fault, or its repair).
    pub(crate) fn set(&mut self, gpu: &Gpu, packed: &[u8], scales: &[u8]) -> Result<(), String> {
        self.d_packed = DeviceBuffer::from_host(gpu.stream(), packed).map_err(text)?;
        self.d_scales = DeviceBuffer::from_host(gpu.stream(), scales).map_err(text)?;
        gpu.stream().synchronize().map_err(text)
    }

    /// Rows `first..first + count` dequantized by the CPU rule.
    pub(crate) fn dequantized_rows(&self, first: usize, count: usize) -> Result<Vec<Bf16>, String> {
        let (k, h, b) = (self.k, self.k / 2, self.k / 16);
        dequantize_reference(
            &self.packed[first * h..(first + count) * h],
            &self.scales[first * b..(first + count) * b],
            self.global,
            count,
            k,
        )
        .map_err(text)
    }

    /// The whole matrix dequantized by the CPU rule.
    pub(crate) fn dequantized(&self) -> Result<Vec<Bf16>, String> {
        self.dequantized_rows(0, self.n)
    }

    /// The float64 reference for `rows` rows of `x`: the outputs (`rows x n`) and each one's sum
    /// of magnitudes, a chunk of rows at a time.
    pub(crate) fn reference(&self, x: &[f64], rows: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
        let (n, k) = (self.n, self.k);
        let chunk_rows = (CHUNK_VALUES / k).max(1);
        let (mut want, mut sum_abs) = (vec![0.0; rows * n], vec![0.0; rows * n]);
        for first in (0..n).step_by(chunk_rows) {
            let count = chunk_rows.min(n - first);
            let values: Vec<f64> = self
                .dequantized_rows(first, count)?
                .into_iter()
                .map(|b| f64::from(b.to_f32()))
                .collect();
            let (y, abs) = matmul_t(x, &values, rows, k, count);
            for r in 0..rows {
                want[r * n + first..][..count].copy_from_slice(&y[r * count..][..count]);
                sum_abs[r * n + first..][..count].copy_from_slice(&abs[r * count..][..count]);
            }
        }
        Ok((want, sum_abs))
    }
}

/// The kernels the checks run.
pub(crate) struct Loaded {
    pub(crate) gemv: GemvKernels,
    pub(crate) gemv_nvfp4: GemvNvfp4Kernels,
}

pub(crate) fn load(gpu: &Gpu) -> Result<Loaded, String> {
    Ok(Loaded {
        gemv: GemvKernels::load(gpu.context()).map_err(text)?,
        gemv_nvfp4: GemvNvfp4Kernels::load(gpu.context()).map_err(text)?,
    })
}

impl Loaded {
    /// `gemv_nvfp4_reference` on row 0 of `x`.
    pub(crate) fn reference(
        &self,
        gpu: &Gpu,
        x: &DeviceBuffer<Bf16>,
        w: &Nvfp4Matrix,
    ) -> Result<DeviceBuffer<Bf16>, String> {
        let mut y = zeroed(gpu, w.n)?;
        self.gemv_nvfp4
            .reference(gpu.stream(), x, w.weight(), w.n, w.k, &mut y)
            .map_err(text)?;
        Ok(y)
    }

    /// `gemv_nvfp4_rows` on the first `m` rows of `x`.
    pub(crate) fn rows(
        &self,
        gpu: &Gpu,
        x: &DeviceBuffer<Bf16>,
        w: &Nvfp4Matrix,
        m: usize,
    ) -> Result<DeviceBuffer<Bf16>, String> {
        let mut y = zeroed(gpu, m * w.n)?;
        self.gemv_nvfp4
            .rows(gpu.stream(), x, w.weight(), m, w.n, w.k, &mut y)
            .map_err(text)?;
        Ok(y)
    }
}

/// Both kernels against float64, every output, with the BF16 GEMV's bound.
fn gemv_nvfp4_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    for (case, (n, k)) in PROJECTIONS.into_iter().chain(EDGES).enumerate() {
        let seed = 3100 + 10 * case as u64;
        let w = Nvfp4Matrix::random(gpu, seed, (n, k), GLOBALS[case % GLOBALS.len()])?;
        let x = random_bf16(seed + 1, MAX_ROWS * k, 1.0);
        let (want, sum_abs) = w.reference(&x, MAX_ROWS)?;
        let bound = |i: usize| bounds::dot_output(want[i], accumulation_depth(k), sum_abs[i]);
        let x = crate::kit::upload(gpu, &x)?;
        expect_pass(
            &format!("gemv_nvfp4_reference n {n} k {k}"),
            &download(gpu, &kernels.reference(gpu, &x, &w)?)?,
            &want[..n],
            &bound,
        )?;
        for m in ROWS {
            expect_pass(
                &format!("gemv_nvfp4_rows m {m} n {n} k {k}"),
                &download(gpu, &kernels.rows(gpu, &x, &w, m)?)?,
                &want[..m * n],
                &bound,
            )?;
        }
    }
    Ok(())
}

/// The exact-input case: every E2M1 code, block scales 1, 2 and 4 (E4M3 `0x38`, `0x40`, `0x48`,
/// by block, so a scale read from the wrong block changes the sum), global 1/4, `x` integers from
/// -16 to 16. Weights are multiples of 1/8 up to 6 and products up to 96: counted in eighths,
/// `k · 96 · 8 < 2^24` keeps every partial sum an FP32 value in any order, so each output equals
/// the BF16 rounding of the exact sum, bound zero.
fn gemv_nvfp4_exact_inputs(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    const MAX: u32 = 16;
    let kernels = load(gpu)?;
    for (case, (n, k)) in [(256usize, 12_288usize), (13, 4224), (1, 16)]
        .into_iter()
        .enumerate()
    {
        // k · 96 · 8 = k · 768 < 2^24, the check exact_in_fp32 makes for k · 48 · 16.
        if !exact_in_fp32(48 * k, 4) {
            return Err(format!("k {k} is not exact in FP32 for these inputs"));
        }
        let seed = 3300 + 10 * case as u64;
        let packed = random_packed(seed, n * k / 2);
        let scales = (0..n * k / 16).map(|b| [0x38, 0x40, 0x48][b % 3]).collect();
        let w = Nvfp4Matrix::new(gpu, (n, k), packed, scales, 0.25)?;
        let x = small_integers(seed + 1, MAX_ROWS * k, MAX);
        let (want, _) = w.reference(&x, MAX_ROWS)?;
        let x = crate::kit::upload(gpu, &x)?;
        expect_pass(
            &format!("gemv_nvfp4_reference exact inputs n {n} k {k}"),
            &download(gpu, &kernels.reference(gpu, &x, &w)?)?,
            &want[..n],
            &|_| bounds::exact(),
        )?;
        for m in [2, MAX_ROWS] {
            expect_pass(
                &format!("gemv_nvfp4_rows exact inputs m {m} n {n} k {k}"),
                &download(gpu, &kernels.rows(gpu, &x, &w, m)?)?,
                &want[..m * n],
                &|_| bounds::exact(),
            )?;
        }
    }
    Ok(())
}

/// The shapes of the bit-identity check: the served projections (q/k/v fused, o, gate/up fused,
/// down) and the edges.
const EQUAL_SHAPES: [(usize, usize); 8] = [
    (6144, 4096),
    (4096, 4096),
    (24_576, 4096),
    (4096, 12_288),
    (1, 4096),
    (13, 16),
    (1027, 48),
    (1027, 4224),
];

/// The NVFP4 kernels give the BF16 kernels' bits on the matrix the CPU rule dequantizes, bit for
/// bit: `gemv_nvfp4_reference` against `gemv_reference`, `gemv_nvfp4_rows` against `gemv_rows`
/// at 1 to 16 rows.
fn gemv_nvfp4_equals_bf16_on_dequantized(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    for (case, (n, k)) in EQUAL_SHAPES.into_iter().enumerate() {
        let w = Nvfp4Matrix::random(gpu, 3500 + case as u64, (n, k), GLOBALS[case % 3])?;
        let x = scattered_bf16(3600 + case as u64, MAX_ROWS * k);
        equal_case(gpu, &kernels, &w, &x)?;
    }
    let (packed, scales, x) = zero_sign_case();
    let (n, k) = ZERO_SIGN_SHAPE;
    let w = Nvfp4Matrix::new(gpu, (n, k), packed, scales, GLOBALS[0])?;
    equal_case(gpu, &kernels, &w, &x)
}

/// The shape of [`zero_sign_case`].
pub(crate) const ZERO_SIGN_SHAPE: (usize, usize) = (16, 4096);

/// A fixed case for the sign of zero and subnormal block scales (`[16][4096]`): row 0 holds
/// nothing but code 8 (`-0`), row 1 alternates codes 8 and 9 (`-0`, `-0.5`); every other row
/// is random. Block scales are random but for the first four blocks of every row, which are
/// the E4M3 subnormals `0x01`, `0x03`, `0x05` and `0x07`. `x` is negative everywhere in its
/// first row and `-0` at every eighth value of every row.
pub(crate) fn zero_sign_case() -> (Vec<u8>, Vec<u8>, Vec<Bf16>) {
    let (n, k) = ZERO_SIGN_SHAPE;
    let mut packed = random_packed(3900, n * k / 2);
    packed[..k / 2].fill(0x88);
    packed[k / 2..k].fill(0x98);
    let mut scales = random_scales(3901, n * k / 16);
    for row in scales.chunks_mut(k / 16) {
        row[..4].copy_from_slice(&[0x01, 0x03, 0x05, 0x07]);
    }
    let mut x = scattered_bf16(3902, MAX_ROWS * k);
    for (i, v) in x.iter_mut().enumerate() {
        if i < k {
            *v = Bf16::from_bits(v.to_bits() | 0x8000);
        }
        if i % 8 == 0 {
            *v = Bf16::from_bits(0x8000);
        }
    }
    (packed, scales, x)
}

/// One case of `gemv_nvfp4_equals_bf16_on_dequantized`.
fn equal_case(gpu: &Gpu, kernels: &Loaded, w: &Nvfp4Matrix, x: &[Bf16]) -> Result<(), String> {
    let (n, k) = (w.n, w.k);
    {
        let dequantized = upload_bf16(gpu, &w.dequantized()?)?;
        let x = upload_bf16(gpu, x)?;
        let mut y = zeroed(gpu, n)?;
        kernels
            .gemv
            .reference(gpu.stream(), &x, &dequantized, n, k, &mut y)
            .map_err(text)?;
        same_bits(
            &format!("gemv_nvfp4_reference against gemv_reference n {n} k {k}"),
            &bits(gpu, &kernels.reference(gpu, &x, w)?)?,
            &bits(gpu, &y)?,
        )?;
        for m in 1..=MAX_ROWS {
            let mut y = zeroed(gpu, m * n)?;
            kernels
                .gemv
                .rows(gpu.stream(), &x, &dequantized, m, n, k, &mut y)
                .map_err(text)?;
            same_bits(
                &format!("gemv_nvfp4_rows against gemv_rows m {m} n {n} k {k}"),
                &bits(gpu, &kernels.rows(gpu, &x, w, m)?)?,
                &bits(gpu, &y)?,
            )?;
        }
        println!(
            "INFO gemv_nvfp4 n {n} k {k}: the BF16 kernels' bits on the dequantized matrix \
             (reference, and rows at 1 to 16)"
        );
    }
    Ok(())
}

/// Every row of `gemv_nvfp4_rows` at 1 to 16 rows has the bits `gemv_nvfp4_reference` gives
/// that row alone.
fn gemv_nvfp4_rows_equals_gemv(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    for (case, (n, k)) in PROJECTIONS.into_iter().chain(EDGES).enumerate() {
        let w = Nvfp4Matrix::random(gpu, 3700 + case as u64, (n, k), GLOBALS[case % 3])?;
        let x = scattered_bf16(3800 + case as u64, MAX_ROWS * k);
        let alone = (0..MAX_ROWS)
            .map(|r| {
                let row = upload_bf16(gpu, &x[r * k..(r + 1) * k])?;
                bits(gpu, &kernels.reference(gpu, &row, &w)?)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let x = upload_bf16(gpu, &x)?;
        for m in 1..=MAX_ROWS {
            let batch = bits(gpu, &kernels.rows(gpu, &x, &w, m)?)?;
            for (r, want) in alone.iter().enumerate().take(m) {
                same_bits(
                    &format!("gemv_nvfp4_rows row {r} of {m} n {n} k {k}"),
                    &batch[r * n..(r + 1) * n],
                    want,
                )?;
            }
        }
        println!(
            "INFO gemv_nvfp4_rows n {n} k {k}: every row of 1- to 16-row batches has \
             gemv_nvfp4_reference's bits"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use torclm_model::nvfp4::check_block_scales;

    #[test]
    fn random_inputs_are_valid_and_repeatable() {
        assert_eq!(random_packed(3, 1000), random_packed(3, 1000));
        let s = random_scales(4, 10_000);
        check_block_scales("s", &s).unwrap();
        assert!(s.iter().all(|&b| (0x08..0x78).contains(&b)));
        // Code 8 (-0) shows up in both nibbles.
        let p = random_packed(5, 10_000);
        assert!(p.iter().any(|&b| b & 0xf == 8) && p.iter().any(|&b| b >> 4 == 8));
    }

    #[test]
    fn the_shapes_are_whole_blocks_of_16() {
        for (n, k) in PROJECTIONS.into_iter().chain(EDGES).chain(EQUAL_SHAPES) {
            assert!(n > 0 && k % 16 == 0, "{n} x {k}");
        }
        assert!(EDGES.iter().any(|&(n, _)| n % 8 != 0 && n > 8));
        assert!(GLOBALS.iter().all(|g| g.to_bits() & 0xffff != 0));
    }

    #[test]
    fn the_zero_sign_case_holds_what_it_says() {
        let (packed, scales, x) = zero_sign_case();
        let (n, k) = ZERO_SIGN_SHAPE;
        check_block_scales("s", &scales).unwrap();
        assert!(packed[..k / 2].iter().all(|&b| b == 0x88));
        assert!(
            scales
                .chunks(k / 16)
                .all(|r| r[..4].iter().all(|&b| b < 0x08))
        );
        assert!(x[..k].iter().all(|v| v.to_bits() & 0x8000 != 0));
        assert_eq!(x[8].to_bits(), 0x8000);
        // Row 0 dequantizes to +0 everywhere (ModelOpt's table).
        let w = dequantize_reference(&packed, &scales, GLOBALS[0], n, k).unwrap();
        assert!(w[..k].iter().all(|v| v.to_bits() == 0));
    }

    #[test]
    fn the_exact_case_stays_exact() {
        assert!(exact_in_fp32(48 * 12_288, 4));
        assert!(!exact_in_fp32(48 * 30_000, 4));
    }
}
