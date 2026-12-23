//! The tensor-core kernel's order on the CPU (`gemv_tc_order_reference`), and the warp-order
//! case: inputs whose result depends on the order the eight warps' partials are added in.
//!
//! The reference takes each warp's partial in float64 (warp `w` holds super-chunks `w, w + 8,
//! ...` of 128 values), converts it to FP32, adds the eight in FP32 in the given order from
//! `+0`, and rounds the sum to BF16, as the kernel does after its MMAs. When every warp's partial
//! is exact in FP32 and in the MMAs (the warp-order case), that is the kernel's result bit for
//! bit; otherwise it is within `dot_mma_output` of float64 (the unit tests below).

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::gemv::MAX_ROWS;
use torclm_kernels::gemv_tc::{SUPER_VALUES, WARPS, splits};

use super::super::kernels_gemv_nvfp4::Nvfp4Matrix;
use crate::kit::upload;

/// The kernel's warp order.
pub(crate) const WARP_ORDER: [usize; WARPS] = [0, 1, 2, 3, 4, 5, 6, 7];

/// The order `gemv_tc_planted_warp_order_swapped` plants.
pub(crate) const WARP_ORDER_SWAPPED: [usize; WARPS] = [7, 6, 5, 4, 3, 2, 1, 0];

/// `y[r][j]` for `m` rows of `x` (`m x k`) and the `n x k` weights `w`, both float64 holding BF16
/// values, in the tensor-core kernel's order at `splits` blocks a tile (`gemv_tc::splits`):
/// super-chunk `c` goes to warp `c % 8` of block rank `c / 8 % splits`; each rank adds its warps'
/// partials in `order` from `+0` in FP32, then the ranks' sums are added in rank order from `+0`.
/// The outputs as BF16 values (in float64).
pub(crate) fn gemv_tc_order_reference(
    x: &[f64],
    w: &[f64],
    (m, n, k): (usize, usize, usize),
    order: [usize; WARPS],
    splits: usize,
) -> Vec<f64> {
    assert_eq!(x.len(), m * k);
    assert_eq!(w.len(), n * k);
    let mut y = Vec::with_capacity(m * n);
    for row in x.chunks(k) {
        for col in w.chunks(k) {
            let mut partial = vec![0.0f64; WARPS * splits];
            for (c, (xs, ws)) in row
                .chunks(SUPER_VALUES)
                .zip(col.chunks(SUPER_VALUES))
                .enumerate()
            {
                partial[c % (WARPS * splits)] += xs.iter().zip(ws).map(|(a, b)| a * b).sum::<f64>();
            }
            let mut total = 0.0f32;
            for rank in partial.chunks(WARPS) {
                let mut sum = 0.0f32;
                for w in order {
                    sum += rank[w] as f32;
                }
                total += sum;
            }
            y.push(f64::from(Bf16::from_f32(total).to_f32()));
        }
    }
    y
}

/// The warp-order case's shape: one block of 16 weight rows, `k` 1,024 (warp `w` takes values
/// `128 w .. 128 w + 128`).
pub(crate) const N: usize = 16;
pub(crate) const K: usize = 1024;

/// E2M1 codes of the case's weight rows, a row's every value the same: 1, 2, 4, -1 (codes 2, 4,
/// 6, 10), so each output is a power of two times the pattern's sum, sign included.
const ROW_CODES: [u8; 4] = [2, 4, 6, 10];

/// The case: block scales 1 (E4M3 `0x38`), global 1, weight row `i` all `ROW_CODES[i % 4]`;
/// row `r` of `x` holds `s 2^24`, `s 2^16`, `s` and `s` at the first value of super-chunks 0
/// to 3 (warps 0 to 3), zero elsewhere, `s = ±2^(r % 3)`. In warp order 0 to 7 the sum is
/// `2^24`, then `2^24 + 2^16`, then two ties that stay (round to even), and the BF16 rounding
/// of `2^24 + 2^16` is a tie that goes to `2^24`; in order 7 to 0 the small terms meet first,
/// `2^24 + 2^16 + 2` is exact in FP32 and rounds up to `2^24 + 2^17` in BF16. Every partial
/// is one product, exact everywhere.
pub(crate) struct WarpOrderCase {
    /// `MAX_ROWS` rows of `x` on the device.
    pub(crate) x: DeviceBuffer<Bf16>,
    /// The weights.
    pub(crate) w: Nvfp4Matrix,
    x_host: Vec<f64>,
    w_host: Vec<f64>,
}

/// Row `r` of the case's `x`.
pub(crate) fn case_x() -> Vec<f64> {
    let mut x = vec![0.0f64; MAX_ROWS * K];
    for r in 0..MAX_ROWS {
        let s = if r % 2 == 0 { 1.0 } else { -1.0 } * f64::from(1u32 << (r % 3));
        for (warp, v) in [(0, 16_777_216.0), (1, 65_536.0), (2, 1.0), (3, 1.0)] {
            x[r * K + warp * SUPER_VALUES] = s * v;
        }
    }
    x
}

/// The case's packed weights: row `i` every nibble `ROW_CODES[i % 4]`.
pub(crate) fn case_packed() -> Vec<u8> {
    (0..N)
        .flat_map(|i| {
            let c = ROW_CODES[i % ROW_CODES.len()];
            std::iter::repeat_n(c | (c << 4), K / 2)
        })
        .collect()
}

impl WarpOrderCase {
    pub(crate) fn new(gpu: &Gpu) -> Result<Self, String> {
        let w = Nvfp4Matrix::new(gpu, (N, K), case_packed(), vec![0x38; N * K / 16], 1.0)?;
        let w_host = w
            .dequantized()?
            .iter()
            .map(|v| f64::from(v.to_f32()))
            .collect();
        let x_host = case_x();
        Ok(Self {
            x: upload(gpu, &x_host)?,
            w,
            x_host,
            w_host,
        })
    }

    /// The outputs of all 16 rows in warp order `order`.
    pub(crate) fn want(&self, order: [usize; WARPS]) -> Vec<f64> {
        gemv_tc_order_reference(&self.x_host, &self.w_host, (MAX_ROWS, N, K), order, 1)
    }
}

/// The split order cases: `16 × 2,048` (2 blocks a tile) and `16 × 4,096` (4), weights as in
/// [`WarpOrderCase`]. Row `r` of `x` holds `s 2^24` at super-chunk 0 (rank 0, warp 0) and `s`,
/// `s`, `s 2^16` at the first three super-chunks of the last rank (`8 (S - 1)` to `8 (S - 1) +
/// 2`, its warps 0 to 2), zero elsewhere. In the kernel's order the last rank's sum is
/// `2^16 + 2`, exact, and the total `2^24 + 2^16 + 2` rounds up to `2^24 + 2^17` in BF16. A
/// mapping of super-chunks to ranks other than "warp `v = c mod 8 S` of rank `v / 8`" (for
/// example `c = S · warp + rank`) puts a `1` beside `2^24` in one rank's sum, where it is lost
/// to a tie, and the result rounds to `2^24`: only bits tell the two apart.
pub(crate) struct SplitOrderCase {
    /// `k` of the case.
    pub(crate) k: usize,
    /// `MAX_ROWS` rows of `x` on the device.
    pub(crate) x: DeviceBuffer<Bf16>,
    /// The weights.
    pub(crate) w: Nvfp4Matrix,
    x_host: Vec<f64>,
    w_host: Vec<f64>,
}

/// The `k` of the split order cases.
pub(crate) const SPLIT_CASES: [usize; 2] = [2048, 4096];

/// The case's `x` at `k` with `splits` blocks a tile.
pub(crate) fn split_case_x(k: usize, splits: usize) -> Vec<f64> {
    let last = WARPS * (splits - 1);
    let mut x = vec![0.0f64; MAX_ROWS * k];
    for r in 0..MAX_ROWS {
        let s = if r % 2 == 0 { 1.0 } else { -1.0 } * f64::from(1u32 << (r % 3));
        for (chunk, v) in [
            (0, 16_777_216.0),
            (last, 1.0),
            (last + 1, 1.0),
            (last + 2, 65_536.0),
        ] {
            x[r * k + chunk * SUPER_VALUES] = s * v;
        }
    }
    x
}

/// Packed weights of `k` columns: row `i` every nibble `ROW_CODES[i % 4]`.
fn packed_k(k: usize) -> Vec<u8> {
    (0..N)
        .flat_map(|i| {
            let c = ROW_CODES[i % ROW_CODES.len()];
            std::iter::repeat_n(c | (c << 4), k / 2)
        })
        .collect()
}

impl SplitOrderCase {
    pub(crate) fn new(gpu: &Gpu, k: usize) -> Result<Self, String> {
        let w = Nvfp4Matrix::new(gpu, (N, k), packed_k(k), vec![0x38; N * k / 16], 1.0)?;
        let w_host = w
            .dequantized()?
            .iter()
            .map(|v| f64::from(v.to_f32()))
            .collect();
        let x_host = split_case_x(k, splits(N, k));
        Ok(Self {
            k,
            x: upload(gpu, &x_host)?,
            w,
            x_host,
            w_host,
        })
    }

    /// The outputs of all 16 rows in the kernel's order at the shape's split count.
    pub(crate) fn want(&self) -> Vec<f64> {
        let k = self.k;
        gemv_tc_order_reference(
            &self.x_host,
            &self.w_host,
            (MAX_ROWS, N, k),
            WARP_ORDER,
            splits(N, k),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use torclm_kernels::gemv_tc::accumulation_depth;
    use torclm_reference::compare::bounds;
    use torclm_reference::ops::matmul_t;

    use crate::kit::random_bf16;

    /// A tensor core's MMA as Fasi et al. describe it (`bounds::dot_mma`): the exact products
    /// and the accumulator aligned to the largest exponent among them, each truncated to 24
    /// bits below it, added exactly, the sum truncated to 24 significant bits.
    fn mma_truncating(acc: f64, products: &[f64]) -> f64 {
        let terms: Vec<f64> = std::iter::once(acc)
            .chain(products.iter().copied())
            .collect();
        let largest = terms.iter().fold(0.0f64, |a, t| a.max(t.abs()));
        if largest == 0.0 {
            return 0.0;
        }
        let quantum = 2f64.powi(largest.log2().floor() as i32 - 23);
        let sum: f64 = terms.iter().map(|t| (t / quantum).trunc() * quantum).sum();
        if sum == 0.0 {
            return 0.0;
        }
        let q = 2f64.powi(sum.abs().log2().floor() as i32 - 23);
        (sum / q).trunc() * q
    }

    /// The kernel's order with truncating MMAs at `splits` blocks a tile: per warp, its
    /// super-chunks in ascending order, each as 8 MMAs of 16 products (the lanes' permutation of
    /// `k` inside a step does not matter to this model: it adds a step's 16 products at once),
    /// then the FP32 sums over each rank's warps and over the ranks.
    fn truncating_order(x: &[f64], w: &[f64], k: usize, splits: usize) -> f64 {
        let mut acc = vec![0.0f64; WARPS * splits];
        for (c, (xs, ws)) in x
            .chunks(SUPER_VALUES)
            .zip(w.chunks(SUPER_VALUES))
            .enumerate()
        {
            let v = c % (WARPS * splits);
            for (xa, wa) in xs.chunks(16).zip(ws.chunks(16)) {
                let p: Vec<f64> = xa.iter().zip(wa).map(|(a, b)| a * b).collect();
                acc[v] = mma_truncating(acc[v], &p);
            }
        }
        assert_eq!(x.len(), k);
        let mut total = 0.0f32;
        for rank in acc.chunks(WARPS) {
            let mut sum = 0.0f32;
            for a in rank {
                sum += *a as f32;
            }
            total += sum;
        }
        f64::from(total)
    }

    #[test]
    fn the_order_reference_is_within_the_bound() {
        for (seed, n, k) in [(1u64, 16usize, 1024usize), (2, 4112, 4096), (3, 32, 12_288)] {
            let m = 2;
            let x = random_bf16(seed, m * k, 1.0);
            let w = random_bf16(seed + 100, n * k, 0.05);
            let (want, sum_abs) = matmul_t(&x, &w, m, k, n);
            let got = gemv_tc_order_reference(&x, &w, (m, n, k), WARP_ORDER, splits(n, k));
            for i in 0..m * n {
                let b = bounds::dot_mma_output(want[i], accumulation_depth(k), sum_abs[i]);
                assert!((got[i] - want[i]).abs() <= b, "k {k} output {i}");
            }
        }
    }

    /// `dot_mma_output` at the kernel's depth holds for truncating MMAs in the kernel's order
    /// (before the BF16 rounding, against the exact sum: `dot_mma`), and is not so loose that
    /// one dropped super-chunk (a warp's 128 products) hides in it, as it would in a serial
    /// depth of `k` at 12,288.
    #[test]
    fn dot_mma_holds_for_the_order_and_catches_a_dropped_chunk() {
        for (seed, k) in [(11u64, 1024usize), (12, 4096), (13, 12_288)] {
            let mut caught = 0;
            let outputs = 64;
            for o in 0..outputs {
                let x = random_bf16(seed * 1000 + o, k, 1.0);
                let w = random_bf16(seed * 1000 + o + 500, k, 1.0);
                let exact: f64 = x.iter().zip(&w).map(|(a, b)| a * b).sum();
                let sum_abs: f64 = x.iter().zip(&w).map(|(a, b)| (a * b).abs()).sum();
                let got = truncating_order(&x, &w, k, splits(4096, k));
                let d = bounds::dot_mma(accumulation_depth(k), sum_abs);
                assert!((got - exact).abs() <= d, "k {k} output {o}");
                // Super-chunk 3 (warp 3's first) dropped.
                let mut dropped = x.clone();
                dropped[3 * SUPER_VALUES..4 * SUPER_VALUES].fill(0.0);
                let bad = truncating_order(&dropped, &w, k, splits(4096, k));
                let b = bounds::dot_mma_output(exact, accumulation_depth(k), sum_abs);
                if (f64::from(Bf16::from_f32(bad as f32).to_f32()) - exact).abs() > b {
                    caught += 1;
                }
            }
            assert!(
                caught * 4 >= outputs * 3,
                "k {k}: {caught} of {outputs} caught"
            );
        }
    }

    #[test]
    fn the_warp_order_case_depends_on_the_order() {
        let w: Vec<f64> = (0..N)
            .flat_map(|i| {
                let v = [1.0, 2.0, 4.0, -1.0][i % 4];
                std::iter::repeat_n(v, K)
            })
            .collect();
        let x = case_x();
        let forward = gemv_tc_order_reference(&x, &w, (MAX_ROWS, N, K), WARP_ORDER, 1);
        let reversed = gemv_tc_order_reference(&x, &w, (MAX_ROWS, N, K), WARP_ORDER_SWAPPED, 1);
        for i in 0..MAX_ROWS * N {
            assert_ne!(forward[i], reversed[i], "output {i}");
        }
        // Row 0 of x, weight row 0 (value 1).
        assert_eq!(forward[0], 16_777_216.0);
        assert_eq!(reversed[0], 16_777_216.0 + 131_072.0);
        // The exact sum lies between: both are within the bound, only bits tell them apart.
        let (want, sum_abs) = matmul_t(&x, &w, MAX_ROWS, K, N);
        for i in 0..MAX_ROWS * N {
            let b = bounds::dot_mma_output(want[i], accumulation_depth(K), sum_abs[i]);
            assert!((forward[i] - want[i]).abs() <= b && (reversed[i] - want[i]).abs() <= b);
        }
        // The packed codes are the values above.
        let p = case_packed();
        assert_eq!(p[0], 0x22);
        assert_eq!(p[3 * K / 2], 0xaa);
    }

    /// The split cases: the kernel's mapping rounds up, a transposed mapping (`c = S · warp +
    /// rank`) rounds down, on every output; and both splits are what `splits` gives.
    #[test]
    fn the_split_order_cases_see_the_mapping() {
        for (k, want_splits) in SPLIT_CASES.into_iter().zip([2, 4]) {
            let sp = splits(N, k);
            assert_eq!(sp, want_splits);
            let x = split_case_x(k, sp);
            let w: Vec<f64> = (0..N)
                .flat_map(|i| std::iter::repeat_n([1.0, 2.0, 4.0, -1.0][i % 4], k))
                .collect();
            let right = gemv_tc_order_reference(&x, &w, (MAX_ROWS, N, k), WARP_ORDER, sp);
            // The transposed mapping: super-chunk c to warp (c mod 8S) / S of rank (c mod S).
            let wrong: Vec<f64> = x
                .chunks(k)
                .flat_map(|row| {
                    w.chunks(k).map(move |col| {
                        let mut part = vec![0.0f64; WARPS * sp];
                        for (c, (xs, ws)) in row
                            .chunks(SUPER_VALUES)
                            .zip(col.chunks(SUPER_VALUES))
                            .enumerate()
                        {
                            let v = c % (WARPS * sp);
                            let (rank, warp) = (v % sp, v / sp);
                            part[rank * WARPS + warp] +=
                                xs.iter().zip(ws).map(|(a, b)| a * b).sum::<f64>();
                        }
                        let mut total = 0.0f32;
                        for r in part.chunks(WARPS) {
                            let mut sum = 0.0f32;
                            for v in r {
                                sum += *v as f32;
                            }
                            total += sum;
                        }
                        f64::from(Bf16::from_f32(total).to_f32())
                    })
                })
                .collect();
            for i in 0..MAX_ROWS * N {
                assert_ne!(right[i], wrong[i], "k {k} output {i}");
            }
            assert_eq!(right[0], 16_777_216.0 + 131_072.0);
        }
    }
}
