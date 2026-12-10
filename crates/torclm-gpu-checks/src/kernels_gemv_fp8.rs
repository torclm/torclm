//! Checks of the FP8 weights' kernels (M4b): the conversion `fp8_dequantize` and the decode GEMV
//! on FP8 weights, `gemv_fp8_reference` and `gemv_fp8_rows`.
//!
//! **The bound** (derived and committed before the kernels first ran). Every FP8 weight is
//! dequantized by the rule of `torclm_reference::fp8::dequantize`: widened to FP32, multiplied by
//! its block's scale in FP32, rounded once to BF16. What the kernels do after that is the BF16
//! GEMV's arithmetic on the dequantized matrix: each product is BF16 × BF16, exact in FP32 (8 + 8
//! significant bits; barring underflow, which these inputs stay far from), then the same chain of
//! FP32 additions (a lane's products in order, then the five butterfly levels:
//! `gemv::accumulation_depth(k)`), then one rounding to BF16. The float64 reference is
//! `ops::matmul_t` over the matrix dequantized on the CPU, so the bound of an output is the BF16
//! GEMV's, `bounds::dot_output(want, gemv::accumulation_depth(k), sum_abs)` with `sum_abs` over
//! the dequantized products: no new bound in `compare.rs`. The dequantization itself is held to
//! bound zero.
//!
//! - `fp8_dequantize_all_codes` (in `codes`): the 254 finite e4m3 codes, in every position of a
//!   group, under the scales 1, 2^-9 (a BF16 scale), 0.0123 (an FP32 scale) and 1/448, through
//!   both conversion routes, against the CPU rule, bound zero; the two routes' bits are equal.
//! - `gemv_fp8_matches_cpu`: the four served projections and edges, both kernels (`gemv_fp8_rows`
//!   at 1 to 16 rows), every output against float64 with the bound above.
//! - `gemv_fp8_exact_inputs`: integer weights and activations and scales 1, 1/2, 1/4, whose every
//!   partial sum FP32 holds: bound zero.
//! - `gemv_fp8_equals_bf16_on_dequantized`: the FP8 kernels against the BF16 kernels
//!   (`gemv_reference`, `gemv_rows` at 1 to 16 rows) on the matrix `fp8_dequantize` gives, bit for
//!   bit, on the served shapes; the GPU's dequantized matrix against the CPU's, bit for bit.
//! - `gemv_fp8_rows_equals_gemv_fp8`: every row of `gemv_fp8_rows` (1 to 16 rows) against
//!   `gemv_fp8_reference` on that row alone, bit for bit.
//! - `gemv_fp8_fused_bands` and `gemv_fp8_planted` (in `faults`): the fused q/k/v weight with its
//!   three scale bands against the three products; a grid shifted one block in `k`, then in `n`,
//!   one cell inverted and one byte flipped, each failing at its place.
//! - `gemv_fp8_refuses_bad_shapes` (in `refusals`), `gemv_fp8_bench` (in `bench`).

mod bench;
mod codes;
pub(crate) mod faults;
mod refusals;

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::fp8::{ConvertRoute, Fp8Kernels, KERNEL_ROUTE, grid_cells};
use torclm_kernels::gemv::{GemvKernels, MAX_ROWS, accumulation_depth};
use torclm_kernels::gemv_fp8::GemvFp8Kernels;
use torclm_reference::compare::bounds;
use torclm_reference::fp8::{dequantize, e4m3_to_f32};
use torclm_reference::ops::matmul_t;

use crate::checks::Check;
use crate::gemm_inputs::{CHUNK_VALUES, PROJECTIONS};
use crate::kernels_gemv::scattered_bf16;
use crate::kernels_rows::{text, zeroed};
use crate::kit::{download, exact_in_fp32, expect_pass, random_bf16, small_integers, splitmix};

/// Every check of the FP8 kernels, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        ("fp8_dequantize_all_codes", codes::fp8_dequantize_all_codes),
        ("gemv_fp8_matches_cpu", gemv_fp8_matches_cpu),
        ("gemv_fp8_exact_inputs", gemv_fp8_exact_inputs),
        (
            "gemv_fp8_equals_bf16_on_dequantized",
            gemv_fp8_equals_bf16_on_dequantized,
        ),
        (
            "gemv_fp8_rows_equals_gemv_fp8",
            gemv_fp8_rows_equals_gemv_fp8,
        ),
        ("gemv_fp8_fused_bands", faults::gemv_fp8_fused_bands),
        ("gemv_fp8_planted", faults::gemv_fp8_planted),
        (
            "gemv_fp8_refuses_bad_shapes",
            refusals::gemv_fp8_refuses_bad_shapes,
        ),
        ("gemv_fp8_bench", bench::gemv_fp8_bench),
    ]
}

/// Edges as `(n, k)`: the smallest matrix (one block; 16 groups a row, so lanes 16 to 31 add
/// nothing), three blocks of `k` (48 groups: lanes 0 to 15 take two), and a `k` of 33 blocks
/// (528 groups: lanes 0 to 15 take 17, and the last stage of `gemv_fp8_rows` holds 16 words).
const EDGES: [(usize, usize); 3] = [(128, 128), (256, 384), (1152, 4224)];

/// The shapes of the bit-identity check, as the task gives them: the smallest, the key and value
/// rows beside the hidden size, and the served projections.
pub(crate) const EQUAL_SHAPES: [(usize, usize); 6] = [
    (128, 128),
    (384, 4096),
    (4096, 4096),
    (6144, 4096),
    (24_576, 4096),
    (4096, 12_288),
];

/// Row counts of `gemv_fp8_rows` against float64.
const ROWS: [usize; 6] = [1, 2, 3, 4, 8, MAX_ROWS];

/// The route `fp8_dequantize` uses where the checks compare the FP8 kernels with the BF16 kernels
/// on a dequantized matrix: the route the kernels do not take, so the two meet only through the
/// CPU rule both are held to.
pub(crate) fn check_route() -> ConvertRoute {
    match KERNEL_ROUTE {
        ConvertRoute::Cvt => ConvertRoute::Integer,
        ConvertRoute::Integer => ConvertRoute::Cvt,
    }
}

/// The 254 finite e4m3 codes, ascending (every byte but `0x7f` and `0xff`).
pub(crate) fn finite_codes() -> Vec<u8> {
    (0..=255u8).filter(|b| b & 0x7f != 0x7f).collect()
}

/// `len` random finite e4m3 bytes made from `seed`: the whole range, both signs, subnormals too.
pub(crate) fn random_fp8(seed: u64, len: usize) -> Vec<u8> {
    let codes = finite_codes();
    let mut state = seed;
    (0..len)
        .map(|_| codes[(splitmix(&mut state) % codes.len() as u64) as usize])
        .collect()
}

/// `cells` random scales made from `seed`, BF16 values as a block-scale checkpoint's are: a
/// magnitude from `2^-12` to just below `2^-4`, with every mantissa (so a weight of 448
/// dequantizes to just under 28).
pub(crate) fn random_grid(seed: u64, cells: usize) -> Vec<f32> {
    let mut state = seed;
    (0..cells)
        .map(|_| {
            let r = splitmix(&mut state);
            let (exponent, mantissa) = (127 - 12 + (r >> 8) % 8, r & 0x7f);
            f32::from_bits(((exponent << 7 | mantissa) as u32) << 16)
        })
        .collect()
}

/// An FP8 matrix with its grid, on the host and on the device.
pub(crate) struct Fp8Matrix {
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) bytes: Vec<u8>,
    pub(crate) grid: Vec<f32>,
    pub(crate) w: DeviceBuffer<u8>,
    pub(crate) scales: DeviceBuffer<f32>,
}

impl Fp8Matrix {
    /// Uploads `bytes` (`[n][k]`) and `grid` and waits.
    pub(crate) fn new(
        gpu: &Gpu,
        (n, k): (usize, usize),
        bytes: Vec<u8>,
        grid: Vec<f32>,
    ) -> Result<Self, String> {
        if bytes.len() != n * k || grid.len() != grid_cells(n, k) {
            return Err(format!("a [{n}][{k}] matrix with the wrong sizes"));
        }
        let w = DeviceBuffer::from_host(gpu.stream(), &bytes).map_err(text)?;
        let scales = DeviceBuffer::from_host(gpu.stream(), &grid).map_err(text)?;
        gpu.stream().synchronize().map_err(text)?;
        Ok(Self {
            n,
            k,
            bytes,
            grid,
            w,
            scales,
        })
    }

    /// A random matrix: random finite codes and a random grid.
    pub(crate) fn random(gpu: &Gpu, seed: u64, (n, k): (usize, usize)) -> Result<Self, String> {
        let bytes = random_fp8(seed, n * k);
        let grid = random_grid(seed ^ 0x5ca1e, grid_cells(n, k));
        Self::new(gpu, (n, k), bytes, grid)
    }

    /// Replaces the device copy of the grid (a planted fault, or its repair) and waits.
    pub(crate) fn set_grid(&mut self, gpu: &Gpu, grid: &[f32]) -> Result<(), String> {
        self.scales = DeviceBuffer::from_host(gpu.stream(), grid).map_err(text)?;
        gpu.stream().synchronize().map_err(text)
    }

    /// Replaces the device copy of the weight bytes and waits.
    pub(crate) fn set_bytes(&mut self, gpu: &Gpu, bytes: &[u8]) -> Result<(), String> {
        self.w = DeviceBuffer::from_host(gpu.stream(), bytes).map_err(text)?;
        gpu.stream().synchronize().map_err(text)
    }

    /// The float64 reference for the `rows` rows of `x` (`rows x k`): the outputs (`rows x n`)
    /// and each one's sum of magnitudes, over the matrix the CPU rule dequantizes. The matrix is
    /// dequantized a chunk of whole blocks of rows at a time, so no float64 copy of it exists.
    pub(crate) fn reference(&self, x: &[f64], rows: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
        let (n, k) = (self.n, self.k);
        let chunk_rows = ((CHUNK_VALUES / k) / 128).max(1) * 128;
        let width = k / 128;
        let (mut want, mut sum_abs) = (vec![0.0; rows * n], vec![0.0; rows * n]);
        for first in (0..n).step_by(chunk_rows) {
            let count = chunk_rows.min(n - first);
            let bytes = &self.bytes[first * k..(first + count) * k];
            let grid = &self.grid[(first / 128) * width..((first + count) / 128) * width];
            let values: Vec<f64> = dequantize(bytes, grid, count, k)?
                .into_iter()
                .map(|b| f64::from(f32::from_bits(u32::from(b) << 16)))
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

/// Uploads BF16 values and waits.
pub(crate) fn upload_bf16(gpu: &Gpu, values: &[Bf16]) -> Result<DeviceBuffer<Bf16>, String> {
    let device = DeviceBuffer::from_host(gpu.stream(), values).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(device)
}

/// The bits of a BF16 buffer, after the work queued on the stream.
pub(crate) fn bits(gpu: &Gpu, buffer: &DeviceBuffer<Bf16>) -> Result<Vec<u16>, String> {
    let host = buffer.to_host_vec(gpu.stream()).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(host.iter().map(|v| v.to_bits()).collect())
}

/// `got` and `want` hold the same bits (the first `want.len()` values of `got`); the error names
/// the first difference.
pub(crate) fn same_bits(what: &str, got: &[u16], want: &[u16]) -> Result<(), String> {
    if got.len() < want.len() {
        return Err(format!(
            "{what}: {} values against {}",
            got.len(),
            want.len()
        ));
    }
    match got.iter().zip(want).position(|(g, w)| g != w) {
        None => Ok(()),
        Some(i) => Err(format!(
            "{what}: value {i} has bits {:#06x}, the reference {:#06x}",
            got[i], want[i]
        )),
    }
}

/// The kernels the checks run.
pub(crate) struct Loaded {
    pub(crate) fp8: Fp8Kernels,
    pub(crate) gemv: GemvKernels,
    pub(crate) gemv_fp8: GemvFp8Kernels,
}

pub(crate) fn load(gpu: &Gpu) -> Result<Loaded, String> {
    Ok(Loaded {
        fp8: Fp8Kernels::load(gpu.context()).map_err(text)?,
        gemv: GemvKernels::load(gpu.context()).map_err(text)?,
        gemv_fp8: GemvFp8Kernels::load(gpu.context()).map_err(text)?,
    })
}

impl Loaded {
    /// `gemv_fp8_reference` on row 0 of `x`: the `n` outputs.
    pub(crate) fn reference(
        &self,
        gpu: &Gpu,
        x: &DeviceBuffer<Bf16>,
        w: &Fp8Matrix,
    ) -> Result<DeviceBuffer<Bf16>, String> {
        let mut y = zeroed(gpu, w.n)?;
        self.gemv_fp8
            .reference(gpu.stream(), x, &w.w, &w.scales, w.n, w.k, &mut y)
            .map_err(text)?;
        Ok(y)
    }

    /// `gemv_fp8_rows` on the first `m` rows of `x`: the `m x n` outputs.
    pub(crate) fn rows(
        &self,
        gpu: &Gpu,
        x: &DeviceBuffer<Bf16>,
        w: &Fp8Matrix,
        m: usize,
    ) -> Result<DeviceBuffer<Bf16>, String> {
        let mut y = zeroed(gpu, m * w.n)?;
        self.gemv_fp8
            .rows(gpu.stream(), x, &w.w, &w.scales, m, w.n, w.k, &mut y)
            .map_err(text)?;
        Ok(y)
    }
}

/// Both kernels against float64: `gemv_fp8_reference` on row 0 of a 16-row `x`, `gemv_fp8_rows`
/// on its first `m` rows, every output, with the bound of the module's documentation.
fn gemv_fp8_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    for (case, (n, k)) in PROJECTIONS.into_iter().chain(EDGES).enumerate() {
        let seed = 1100 + 10 * case as u64;
        let w = Fp8Matrix::random(gpu, seed, (n, k))?;
        let x = random_bf16(seed + 1, MAX_ROWS * k, 1.0);
        let (want, sum_abs) = w.reference(&x, MAX_ROWS)?;
        let bound = |i: usize| bounds::dot_output(want[i], accumulation_depth(k), sum_abs[i]);
        let x = crate::kit::upload(gpu, &x)?;
        expect_pass(
            &format!("gemv_fp8_reference n {n} k {k} (all {n} outputs)"),
            &download(gpu, &kernels.reference(gpu, &x, &w)?)?,
            &want[..n],
            &bound,
        )?;
        for m in ROWS {
            expect_pass(
                &format!("gemv_fp8_rows m {m} n {n} k {k} (all {} outputs)", m * n),
                &download(gpu, &kernels.rows(gpu, &x, &w, m)?)?,
                &want[..m * n],
                &bound,
            )?;
        }
    }
    Ok(())
}

/// The e4m3 byte of each integer from -16 to 16 (all of them are e4m3 values).
pub(crate) fn integer_codes() -> Result<Vec<u8>, String> {
    (-16..=16)
        .map(|v: i32| {
            (0..=255u8)
                .find(|&b| e4m3_to_f32(b) == Some(v as f32) && (v != 0 || b == 0))
                .ok_or_else(|| format!("{v} is not an e4m3 value"))
        })
        .collect()
}

/// The exact-input case: weights are integers from -16 to 16, scales 1, 1/2 and 1/4 (by cell, so
/// a cell read from the wrong block changes the sum), `x` integers from -16 to 16. Every product
/// is a multiple of 1/4 up to 256 in magnitude, and every partial sum a multiple of 1/4 below
/// `k · 256`: counted in quarters, `k · 1024 < 2^24` keeps them all FP32 values, so any order of
/// additions is exact and each output must equal the BF16 rounding of the exact sum, bound zero.
fn gemv_fp8_exact_inputs(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    const MAX: u32 = 16;
    let kernels = load(gpu)?;
    let codes = integer_codes()?;
    for (case, (n, k)) in [(256usize, 12_288usize), (128, 4224), (128, 128)]
        .into_iter()
        .enumerate()
    {
        if !exact_in_fp32(4 * k, MAX) {
            return Err(format!("k {k} is not exact in FP32 for these inputs"));
        }
        let seed = 1300 + 10 * case as u64;
        let mut state = seed;
        let bytes = (0..n * k)
            .map(|_| codes[(splitmix(&mut state) % codes.len() as u64) as usize])
            .collect();
        let grid = (0..grid_cells(n, k))
            .map(|c| [1.0, 0.5, 0.25][c % 3])
            .collect();
        let w = Fp8Matrix::new(gpu, (n, k), bytes, grid)?;
        let x = small_integers(seed + 1, MAX_ROWS * k, MAX);
        let (want, _) = w.reference(&x, MAX_ROWS)?;
        let x = crate::kit::upload(gpu, &x)?;
        expect_pass(
            &format!("gemv_fp8_reference exact inputs n {n} k {k}"),
            &download(gpu, &kernels.reference(gpu, &x, &w)?)?,
            &want[..n],
            &|_| bounds::exact(),
        )?;
        for m in [2, MAX_ROWS] {
            expect_pass(
                &format!("gemv_fp8_rows exact inputs m {m} n {n} k {k}"),
                &download(gpu, &kernels.rows(gpu, &x, &w, m)?)?,
                &want[..m * n],
                &|_| bounds::exact(),
            )?;
        }
    }
    Ok(())
}

/// The FP8 kernels give the BF16 kernels' bits on the matrix `fp8_dequantize` makes (by the route
/// the kernels do not take), and that matrix is the CPU rule's, bit for bit.
///
/// Besides the random BF16 grids of the six shapes, the fused q/k/v shape once more with the
/// scales of a ModelOpt checkpoint: three FP32 scalars that are not BF16 values (0.0123, 0.0071,
/// 0.0042, one per band), so the FP32 product rounds before the BF16 rounding.
fn gemv_fp8_equals_bf16_on_dequantized(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let mut cases = EQUAL_SHAPES
        .into_iter()
        .enumerate()
        .map(|(case, shape)| Fp8Matrix::random(gpu, 1500 + case as u64, shape))
        .collect::<Vec<_>>();
    cases.push(per_tensor_bands(gpu));
    for (case, w) in cases.into_iter().enumerate() {
        equal_on_dequantized(gpu, &kernels, case as u64, &w?)?;
    }
    Ok(())
}

/// The fused q/k/v weight `[6144][4096]` with random codes and the three FP32 per-tensor scales
/// [`PER_TENSOR`] as three bands of its grid.
pub(crate) fn per_tensor_bands(gpu: &Gpu) -> Result<Fp8Matrix, String> {
    let (n, k) = (6144usize, 4096usize);
    let width = k / 128;
    let grid = (0..grid_cells(n, k))
        .map(|c| match (c / width) * 128 {
            r if r < 4096 => PER_TENSOR[0],
            r if r < 5120 => PER_TENSOR[1],
            _ => PER_TENSOR[2],
        })
        .collect();
    Fp8Matrix::new(gpu, (n, k), random_fp8(1590, n * k), grid)
}

/// ModelOpt-style scales: FP32 values with low mantissa bits set, not BF16 values.
pub(crate) const PER_TENSOR: [f32; 3] = [0.0123, 0.0071, 0.0042];

/// One case of `gemv_fp8_equals_bf16_on_dequantized`.
fn equal_on_dequantized(
    gpu: &Gpu,
    kernels: &Loaded,
    case: u64,
    w: &Fp8Matrix,
) -> Result<(), String> {
    let route = check_route();
    let (n, k) = (w.n, w.k);
    {
        let mut dequantized = zeroed(gpu, n * k)?;
        kernels
            .fp8
            .dequantize(gpu.stream(), &w.w, &w.scales, n, k, route, &mut dequantized)
            .map_err(text)?;
        same_bits(
            &format!("fp8_dequantize ({}) n {n} k {k}", route.as_str()),
            &bits(gpu, &dequantized)?,
            &dequantize(&w.bytes, &w.grid, n, k)?,
        )?;
        let x = upload_bf16(gpu, &scattered_bf16(1600 + case, MAX_ROWS * k))?;
        let mut y = zeroed(gpu, n)?;
        kernels
            .gemv
            .reference(gpu.stream(), &x, &dequantized, n, k, &mut y)
            .map_err(text)?;
        same_bits(
            &format!("gemv_fp8_reference against gemv_reference n {n} k {k}"),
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
                &format!("gemv_fp8_rows against gemv_rows m {m} n {n} k {k}"),
                &bits(gpu, &kernels.rows(gpu, &x, w, m)?)?,
                &bits(gpu, &y)?,
            )?;
        }
        println!(
            "INFO gemv_fp8 n {n} k {k}: the BF16 kernels' bits on the dequantized matrix \
             (reference, and rows at 1 to 16)"
        );
    }
    Ok(())
}

/// Every row of `gemv_fp8_rows` at 1 to 16 rows has the bits `gemv_fp8_reference` gives that row
/// alone, on the served projections and the edges.
fn gemv_fp8_rows_equals_gemv_fp8(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    for (case, (n, k)) in PROJECTIONS.into_iter().chain(EDGES).enumerate() {
        let w = Fp8Matrix::random(gpu, 1700 + case as u64, (n, k))?;
        let x = scattered_bf16(1800 + case as u64, MAX_ROWS * k);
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
                    &format!("gemv_fp8_rows row {r} of {m} against gemv_fp8_reference n {n} k {k}"),
                    &batch[r * n..(r + 1) * n],
                    want,
                )?;
            }
        }
        println!(
            "INFO gemv_fp8_rows n {n} k {k}: every row of 1- to 16-row batches has \
             gemv_fp8_reference's bits"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_finite_codes_are_all_but_the_two_nans() {
        let codes = finite_codes();
        assert_eq!(codes.len(), 254);
        assert!(!codes.contains(&0x7f) && !codes.contains(&0xff));
        assert!(codes.iter().all(|&b| e4m3_to_f32(b).is_some()));
    }

    #[test]
    fn random_weights_and_grids_are_finite_and_repeatable() {
        let w = random_fp8(3, 10_000);
        assert_eq!(w, random_fp8(3, 10_000));
        assert!(w.iter().all(|&b| e4m3_to_f32(b).is_some()));
        // Both signs, subnormals and the largest magnitude all show up.
        assert!(w.iter().any(|&b| b & 0x78 == 0 && b & 7 != 0));
        assert!(w.contains(&0x7e) && w.contains(&0xfe));
        let g = random_grid(4, 5000);
        assert!(g.iter().all(|&s| s.to_bits() & 0xffff == 0));
        assert!(
            g.iter()
                .all(|&s| (2f32.powi(-12)..2f32.powi(-4)).contains(&s))
        );
    }

    #[test]
    fn the_integers_are_e4m3_codes() {
        let codes = integer_codes().unwrap();
        assert_eq!(codes.len(), 33);
        for (v, b) in (-16..=16).zip(codes) {
            assert_eq!(e4m3_to_f32(b), Some(v as f32));
        }
        // The exact case holds at the largest k it uses, and not far past it.
        assert!(exact_in_fp32(4 * 12_288, 16));
        assert!(!exact_in_fp32(4 * 20_000, 16));
    }

    #[test]
    fn the_shapes_are_whole_blocks() {
        for (n, k) in PROJECTIONS.into_iter().chain(EDGES).chain(EQUAL_SHAPES) {
            assert!(n % 128 == 0 && k % 128 == 0, "{n} x {k}");
        }
        assert_eq!(4224 / 8, 528);
    }

    /// The kernels' grid (`torclm_kernels::fp8`) and the loader's (`torclm_model::fp8`) are two
    /// copies of one definition (the kernels crate cannot depend on the model crate): they must
    /// agree, or a bound projection would be refused at its first launch.
    #[test]
    fn the_kernels_grid_is_the_loaders() {
        use torclm_kernels::fp8::BLOCK;
        use torclm_model::fp8::{FP8_BLOCK, grid_cells as loader_cells};
        assert_eq!(BLOCK, FP8_BLOCK);
        for (n, k) in PROJECTIONS
            .into_iter()
            .chain(EDGES)
            .chain(EQUAL_SHAPES)
            .chain([(136, 4096), (4096, 136), (1024, 4096), (127, 128)])
        {
            assert_eq!(grid_cells(n, k), loader_cells(n, k), "{n} x {k}");
        }
    }

    #[test]
    fn the_per_tensor_scales_are_not_bf16() {
        assert!(PER_TENSOR.iter().all(|s| s.to_bits() & 0xffff != 0));
    }

    #[test]
    fn the_check_route_is_the_other_one() {
        assert_ne!(check_route(), KERNEL_ROUTE);
    }
}
