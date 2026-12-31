//! Checks of the FP8 tensor-core decode kernel (0.7.0 V9): `gemv_tc_fp8`, the kit of
//! `gemv_tc_nvfp4` (the module above) on FP8 weights, plus the check that the two formats share
//! one order and a rank-order case and plant at four blocks a tile.
//!
//! **The bound** (written before the kernel first ran in the kit): every weight is dequantized by
//! the FP8 rule (`fp8::dequant`, as `fp8_dequantize`), so it is a BF16 value; then the kernel is
//! `gemv_tc_nvfp4`'s arithmetic, so an output against float64 is held to
//! `bounds::dot_mma_output(want, gemv_tc::accumulation_depth(k), sum_abs)` on the dequantized
//! matrix, as there.
//!
//! - `gemv_tc_fp8_matches_cpu`: the served projections and edges, 1 to 16 rows, against float64.
//! - `gemv_tc_fp8_exact_inputs`: integer-valued weights and `x` with scales 1, 1/2 and 1/4 by
//!   cell, bound zero; then the warp-order case, the split order cases and the rank-order case
//!   against the CPU's tc order reference, bound zero.
//! - `gemv_tc_fp8_rows_invariant`: every row of 1- to 16-row launches has the bits of a one-row
//!   launch of that row.
//! - `gemv_tc_fp8_equals_nvfp4_order`: an FP8 matrix and an NVFP4 matrix that dequantize to the
//!   same BF16 values give the same bits, on the served projections at 1, 5 and 16 rows (the
//!   shared order: what keeps a quantized run equal to its dequantized BF16 copy on this route).
//! - `gemv_tc_fp8_planted_*`: warp order swapped, next super-chunk's scale cell, neighbour B
//!   fragment, and (at four blocks a tile) the ranks' sums reversed.
//! - `gemv_tc_fp8_refuses_bad_shapes`, `fp8_at_splits_refuses_bad_split` and
//!   `fp8_at_splits_refuses_splits_k_cannot_feed` (explicit split counts, as NVFP4's),
//!   `gemv_tc_fp8_bench`.

mod bench;
mod faults;
mod refusals;

use std::collections::HashMap;
use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::fp8::grid_cells;
use torclm_kernels::gemv::MAX_ROWS;
use torclm_kernels::gemv_tc::{GemvTc, Plant, SUPER_VALUES, splits};
use torclm_reference::compare::bounds;
use torclm_reference::fp8::e4m3_to_f32;

use super::order::{WARP_ORDER, case_x, gemv_tc_order_reference, split_case_x};
use super::{EDGES_FP8, ROWS, bound, load};
use crate::checks::Check;
use crate::gemm_inputs::PROJECTIONS;
use crate::kernels_gemv::scattered_bf16;
use crate::kernels_gemv_fp8::{Fp8Matrix, bits, integer_codes, same_bits, upload_bf16};
use crate::kernels_gemv_nvfp4::{Nvfp4Matrix, random_packed};
use crate::kernels_rows::{text, zeroed};
use crate::kit::{
    download, exact_in_fp32, expect_pass, random_bf16, small_integers, splitmix, upload,
};

/// Every check of the FP8 tensor-core kernel, in the order they run.
pub(super) fn all() -> Vec<Check> {
    vec![
        ("gemv_tc_fp8_matches_cpu", gemv_tc_fp8_matches_cpu),
        ("gemv_tc_fp8_exact_inputs", gemv_tc_fp8_exact_inputs),
        ("gemv_tc_fp8_rows_invariant", gemv_tc_fp8_rows_invariant),
        (
            "gemv_tc_fp8_equals_nvfp4_order",
            gemv_tc_fp8_equals_nvfp4_order,
        ),
        (
            "gemv_tc_fp8_planted_warp_order_swapped",
            faults::gemv_tc_fp8_planted_warp_order_swapped,
        ),
        (
            "gemv_tc_fp8_planted_next_scale_cell",
            faults::gemv_tc_fp8_planted_next_scale_cell,
        ),
        (
            "gemv_tc_fp8_planted_neighbour_b_fragment",
            faults::gemv_tc_fp8_planted_neighbour_b_fragment,
        ),
        (
            "gemv_tc_fp8_planted_rank_order_reversed",
            faults::gemv_tc_fp8_planted_rank_order_reversed,
        ),
        (
            "gemv_tc_fp8_refuses_bad_shapes",
            refusals::gemv_tc_fp8_refuses_bad_shapes,
        ),
        (
            "fp8_at_splits_refuses_bad_split",
            refusals::fp8_at_splits_refuses_bad_split,
        ),
        (
            "fp8_at_splits_refuses_splits_k_cannot_feed",
            refusals::fp8_at_splits_refuses_splits_k_cannot_feed,
        ),
        ("gemv_tc_fp8_bench", bench::gemv_tc_fp8_bench),
    ]
}

/// `gemv_tc_fp8` on the first `m` rows of `x`, plain or with a planted fault.
fn run(
    gpu: &Gpu,
    tc: &GemvTc,
    x: &DeviceBuffer<Bf16>,
    w: &Fp8Matrix,
    m: usize,
    plant: Plant,
) -> Result<DeviceBuffer<Bf16>, String> {
    let mut y = zeroed(gpu, m * w.n)?;
    let s = gpu.stream();
    match plant {
        Plant::None => tc.fp8(s, x, &w.w, &w.scales, m, w.n, w.k, &mut y),
        _ => tc.fp8_planted(s, x, (&w.w, &w.scales), (m, w.n, w.k), &mut y, plant),
    }
    .map_err(text)?;
    Ok(y)
}

/// Every output against float64, with `dot_mma_output`.
fn gemv_tc_fp8_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let tc = load(gpu)?;
    for (case, (n, k)) in PROJECTIONS.into_iter().chain(EDGES_FP8).enumerate() {
        let seed = 9100 + 10 * case as u64;
        let w = Fp8Matrix::random(gpu, seed, (n, k))?;
        let x = random_bf16(seed + 1, MAX_ROWS * k, 1.0);
        let (want, sum_abs) = w.reference(&x, MAX_ROWS)?;
        let bound = bound(&want, &sum_abs, k);
        let x = upload(gpu, &x)?;
        for m in ROWS {
            expect_pass(
                &format!("gemv_tc_fp8 m {m} n {n} k {k}"),
                &download(gpu, &run(gpu, &tc, &x, &w, m, Plant::None)?)?,
                &want[..m * n],
                &bound,
            )?;
        }
    }
    Ok(())
}

/// The order cases' weight rows: row `i` all `[1, 2, 4, -1][i % 4]` (e4m3 `0x38`, `0x40`,
/// `0x48`, `0xb8`), scale 1, `n` 128 (the smallest FP8 `n`: eight tiles, each the 16 rows of
/// [`order::WarpOrderCase`](super::order::WarpOrderCase)).
pub(super) const CASE_N: usize = 128;
const CASE_CODES: [u8; 4] = [0x38, 0x40, 0x48, 0xb8];
pub(super) const CASE_VALUES: [f64; 4] = [1.0, 2.0, 4.0, -1.0];

/// An order case on FP8 weights: `x` (16 rows of `k`) on the host and the device, the weights,
/// and their values on the host.
struct OrderCase {
    k: usize,
    x_host: Vec<f64>,
    x: DeviceBuffer<Bf16>,
    w: Fp8Matrix,
    w_host: Vec<f64>,
}

impl OrderCase {
    fn new(gpu: &Gpu, k: usize, x_host: Vec<f64>) -> Result<Self, String> {
        let bytes = (0..CASE_N)
            .flat_map(|i| std::iter::repeat_n(CASE_CODES[i % 4], k))
            .collect();
        let w = Fp8Matrix::new(gpu, (CASE_N, k), bytes, vec![1.0; grid_cells(CASE_N, k)])?;
        let w_host = (0..CASE_N)
            .flat_map(|i| std::iter::repeat_n(CASE_VALUES[i % 4], k))
            .collect();
        Ok(Self {
            k,
            x: upload(gpu, &x_host)?,
            x_host,
            w,
            w_host,
        })
    }

    /// The outputs of all 16 rows in warp order `order` at `sp` blocks a tile.
    fn want(&self, order: [usize; 8], sp: usize) -> Vec<f64> {
        gemv_tc_order_reference(
            &self.x_host,
            &self.w_host,
            (MAX_ROWS, CASE_N, self.k),
            order,
            sp,
        )
    }
}

/// The rank-order case's `k`: four blocks a tile at 128 rows.
pub(super) const RANK_K: usize = 4096;

/// The rank-order case's `x`: row `r` holds `s 2^24`, `s 2^16`, `s`, `s` at the first value of
/// super-chunks 0, 8, 16 and 24 (warp 0 of ranks 0 to 3), zero elsewhere, `s = ±2^(r % 3)`. In
/// rank order 0 to 3 the total is `2^24 + 2^16` (the two `1`s are FP32 ties that stay), a BF16
/// tie that rounds to `2^24`; in order 3 to 0 the small terms meet first, `2^24 + 2^16 + 2` is
/// exact in FP32 and rounds up to `2^24 + 2^17`. Every rank's sum is one exact product.
pub(super) fn rank_case_x() -> Vec<f64> {
    let k = RANK_K;
    let mut x = vec![0.0f64; MAX_ROWS * k];
    for r in 0..MAX_ROWS {
        let s = if r % 2 == 0 { 1.0 } else { -1.0 } * f64::from(1u32 << (r % 3));
        for (rank, v) in [(0, 16_777_216.0), (1, 65_536.0), (2, 1.0), (3, 1.0)] {
            x[r * k + rank * 8 * SUPER_VALUES] = s * v;
        }
    }
    x
}

/// The rank-order case's want in rank order 0 to 3 (`forward`) or 3 to 0: the ranks' sums are
/// single products, so the order reference's sum over warps is exact and only the ranks' order
/// decides.
fn rank_case_want(case: &OrderCase, forward: bool) -> Vec<f64> {
    rank_order_want(&case.x_host, &case.w_host, (CASE_N, case.k), forward)
}

/// [`rank_case_want`] for `x` (16 rows) and `w` (`n` rows) of `k` values on the host: also the
/// BF16 kernel's (`super::bf16`).
pub(super) fn rank_order_want(
    x_host: &[f64],
    w_host: &[f64],
    (n, k): (usize, usize),
    forward: bool,
) -> Vec<f64> {
    if forward {
        return gemv_tc_order_reference(x_host, w_host, (MAX_ROWS, n, k), WARP_ORDER, 4);
    }
    let mut y = Vec::with_capacity(MAX_ROWS * n);
    for row in x_host.chunks(k) {
        for col in w_host.chunks(k) {
            let mut rank = [0.0f64; 4];
            for (c, (xs, ws)) in row
                .chunks(SUPER_VALUES)
                .zip(col.chunks(SUPER_VALUES))
                .enumerate()
            {
                rank[c / 8 % 4] += xs.iter().zip(ws).map(|(a, b)| a * b).sum::<f64>();
            }
            let mut total = 0.0f32;
            for r in rank.iter().rev() {
                total += *r as f32;
            }
            y.push(f64::from(Bf16::from_f32(total).to_f32()));
        }
    }
    y
}

/// The exact-input case, bound zero: weights integers from -16 to 16 (their e4m3 codes), scales
/// 1, 1/2 and 1/4 by cell (a scale from the wrong cell changes the sum), `x` integers from -16
/// to 16. Every product is a multiple of 1/4 up to 256; counted in quarters `k · 1,024 < 2^24`
/// keeps every partial an FP32 value, the MMAs' included (their alignment drops nothing below
/// `2^22`), so each output is the BF16 rounding of the exact sum. The shapes run 4 (12,288), 4
/// (4,224: 33 super-chunks), 1 (1,024) and 2 (4,224 × 2,176: 17 super-chunks, the last iteration
/// half used) blocks a tile. Then the warp-order case, the split order cases (2 and 4 blocks a
/// tile) and the rank-order case against the tc order reference, bound zero.
fn gemv_tc_fp8_exact_inputs(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    const MAX: u32 = 16;
    let tc = load(gpu)?;
    let codes = integer_codes()?;
    for (case, (n, k)) in [
        (256usize, 12_288usize),
        (128, 4224),
        (128, 1024),
        (4224, 2176),
    ]
    .into_iter()
    .enumerate()
    {
        if !exact_in_fp32(4 * k, MAX) {
            return Err(format!("k {k} is not exact in FP32 for these inputs"));
        }
        let seed = 9300 + 10 * case as u64;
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
        let x = upload(gpu, &x)?;
        for m in [1, 5, MAX_ROWS] {
            expect_pass(
                &format!(
                    "gemv_tc_fp8 exact inputs m {m} n {n} k {k} (splits {})",
                    splits(n, k)
                ),
                &download(gpu, &run(gpu, &tc, &x, &w, m, Plant::None)?)?,
                &want[..m * n],
                &|_| bounds::exact(),
            )?;
        }
    }
    let warp = OrderCase::new(gpu, 1024, case_x())?;
    expect_pass(
        "gemv_tc_fp8 warp-order case against the tc order reference",
        &download(
            gpu,
            &run(gpu, &tc, &warp.x, &warp.w, MAX_ROWS, Plant::None)?,
        )?,
        &warp.want(WARP_ORDER, 1),
        &|_| bounds::exact(),
    )?;
    for k in super::order::SPLIT_CASES {
        let sp = splits(CASE_N, k);
        let case = OrderCase::new(gpu, k, split_case_x(k, sp))?;
        expect_pass(
            &format!(
                "gemv_tc_fp8 split order case {CASE_N} x {k} ({sp} blocks a tile) against the \
                 tc order reference"
            ),
            &download(
                gpu,
                &run(gpu, &tc, &case.x, &case.w, MAX_ROWS, Plant::None)?,
            )?,
            &case.want(WARP_ORDER, sp),
            &|_| bounds::exact(),
        )?;
    }
    let rank = OrderCase::new(gpu, RANK_K, rank_case_x())?;
    expect_pass(
        "gemv_tc_fp8 rank-order case 128 x 4096 (4 blocks a tile) against the tc order reference",
        &download(
            gpu,
            &run(gpu, &tc, &rank.x, &rank.w, MAX_ROWS, Plant::None)?,
        )?,
        &rank_case_want(&rank, true),
        &|_| bounds::exact(),
    )?;
    Ok(())
}

/// Every row of 1- to 16-row launches has the bits a one-row launch of that row gives, on the
/// served projections and the edges.
fn gemv_tc_fp8_rows_invariant(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let tc = load(gpu)?;
    for (case, (n, k)) in PROJECTIONS.into_iter().chain(EDGES_FP8).enumerate() {
        let w = Fp8Matrix::random(gpu, 9700 + case as u64, (n, k))?;
        let x = scattered_bf16(9800 + case as u64, MAX_ROWS * k);
        let alone = (0..MAX_ROWS)
            .map(|r| {
                let row = upload_bf16(gpu, &x[r * k..(r + 1) * k])?;
                bits(gpu, &run(gpu, &tc, &row, &w, 1, Plant::None)?)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let x = upload_bf16(gpu, &x)?;
        for m in 1..=MAX_ROWS {
            let batch = bits(gpu, &run(gpu, &tc, &x, &w, m, Plant::None)?)?;
            for (r, want) in alone.iter().enumerate().take(m) {
                same_bits(
                    &format!("gemv_tc_fp8 row {r} of {m} n {n} k {k}"),
                    &batch[r * n..(r + 1) * n],
                    want,
                )?;
            }
        }
        println!(
            "INFO gemv_tc_fp8 n {n} k {k}: every row of 1- to 16-row launches has its one-row bits"
        );
    }
    Ok(())
}

/// The e4m3 code of each value an NVFP4 weight of global `1/2` and block scales 1/2, 1 and 2
/// takes, divided by the FP8 scale `1/2`: `e2m1 × block scale`, every one an e4m3 value. Keyed
/// by the FP32 bits, so `-0` keeps its sign.
pub(super) fn e4m3_codes() -> HashMap<u32, u8> {
    let mut codes = HashMap::new();
    for b in 0..=255u8 {
        if let Some(v) = e4m3_to_f32(b) {
            codes.entry(v.to_bits()).or_insert(b);
        }
    }
    codes
}

/// An FP8 matrix and an NVFP4 matrix that dequantize to the same BF16 values give the same bits
/// on the tc kernels: NVFP4 random codes (every E2M1 code, `-0` included), block scales 1/2, 1
/// and 2 (E4M3 `0x30`, `0x38`, `0x40`) by block, global 1/2; FP8 the e4m3 code of each weight's
/// `e2m1 × block scale`, every cell 1/2. Both rules then give `e2m1 × block scale / 2` exactly
/// (checked on the host first), and the kernels must agree bit for bit at 1, 5 and 16 rows on
/// the served projections, whose split counts are 2, 4, 2 and 4.
fn gemv_tc_fp8_equals_nvfp4_order(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let tc = load(gpu)?;
    let codes = e4m3_codes();
    for (case, (n, k)) in PROJECTIONS.into_iter().enumerate() {
        let seed = 9900 + 10 * case as u64;
        let mut state = seed;
        let scales: Vec<u8> = (0..n * k / 16)
            .map(|_| [0x30, 0x38, 0x40][(splitmix(&mut state) % 3) as usize])
            .collect();
        let nvfp4 = Nvfp4Matrix::new(gpu, (n, k), random_packed(seed, n * k / 2), scales, 0.5)?;
        let values = nvfp4.dequantized()?;
        let bytes = values
            .iter()
            .map(|v| {
                let doubled = v.to_f32() * 2.0;
                codes
                    .get(&doubled.to_bits())
                    .copied()
                    .ok_or_else(|| format!("{doubled} is not an e4m3 value"))
            })
            .collect::<Result<Vec<u8>, String>>()?;
        let fp8 = Fp8Matrix::new(gpu, (n, k), bytes, vec![0.5; grid_cells(n, k)])?;
        // The two rules agree on the host, bit for bit.
        let fp8_values =
            torclm_reference::fp8::dequantize(&fp8.bytes, &fp8.grid, n, k).map_err(text)?;
        if let Some(i) = (0..n * k).find(|&i| fp8_values[i] != values[i].to_bits()) {
            return Err(format!(
                "n {n} k {k}: weight {i} dequantizes to {:#06x} (FP8) and {:#06x} (NVFP4)",
                fp8_values[i],
                values[i].to_bits()
            ));
        }
        let x = upload_bf16(gpu, &scattered_bf16(seed + 1, MAX_ROWS * k))?;
        for m in [1, 5, MAX_ROWS] {
            let mut y = zeroed(gpu, m * n)?;
            tc.nvfp4(gpu.stream(), &x, nvfp4.weight(), m, n, k, &mut y)
                .map_err(text)?;
            let want = bits(gpu, &y)?;
            let got = bits(gpu, &run(gpu, &tc, &x, &fp8, m, Plant::None)?)?;
            same_bits(
                &format!(
                    "gemv_tc_fp8 against gemv_tc_nvfp4 m {m} n {n} k {k} (splits {})",
                    splits(n, k)
                ),
                &got,
                &want,
            )?;
        }
        println!(
            "INFO gemv_tc_fp8 n {n} k {k}: the bits of gemv_tc_nvfp4 on the same BF16 values at \
             1, 5 and 16 rows"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use torclm_kernels::gemv_tc::accepts_fp8;

    #[test]
    fn the_cases_take_their_splits() {
        assert_eq!(splits(CASE_N, 1024), 1);
        assert_eq!(splits(CASE_N, 2048), 2);
        assert_eq!(splits(CASE_N, RANK_K), 4);
        assert_eq!(splits(4224, 2176), 2);
        for (n, k) in [(256, 12_288), (128, 4224), (128, 1024), (4224, 2176)] {
            assert!(accepts_fp8(n, k), "{n} x {k}");
        }
        assert!(exact_in_fp32(4 * 12_288, 16));
    }

    /// Forward rank order rounds to `2^24`, reversed to `2^24 + 2^17`, on every output: only bits
    /// tell them apart; both lie within the bound.
    #[test]
    fn the_rank_case_depends_on_the_rank_order() {
        let x = rank_case_x();
        let w: Vec<f64> = (0..CASE_N)
            .flat_map(|i| std::iter::repeat_n(CASE_VALUES[i % 4], RANK_K))
            .collect();
        let case_host = |forward| {
            // The OrderCase arithmetic without a device.
            let mut y = Vec::new();
            for row in x.chunks(RANK_K) {
                for col in w.chunks(RANK_K) {
                    let mut rank = [0.0f64; 4];
                    for (c, (xs, ws)) in row
                        .chunks(SUPER_VALUES)
                        .zip(col.chunks(SUPER_VALUES))
                        .enumerate()
                    {
                        rank[c / 8 % 4] += xs.iter().zip(ws).map(|(a, b)| a * b).sum::<f64>();
                    }
                    let mut total = 0.0f32;
                    let order: Vec<usize> = if forward {
                        (0..4).collect()
                    } else {
                        (0..4).rev().collect()
                    };
                    for r in order {
                        total += rank[r] as f32;
                    }
                    y.push(f64::from(Bf16::from_f32(total).to_f32()));
                }
            }
            y
        };
        let (forward, reversed) = (case_host(true), case_host(false));
        let reference = gemv_tc_order_reference(&x, &w, (MAX_ROWS, CASE_N, RANK_K), WARP_ORDER, 4);
        assert_eq!(forward, reference);
        for i in 0..forward.len() {
            assert_ne!(forward[i], reversed[i], "output {i}");
        }
        assert_eq!(forward[0], 16_777_216.0);
        assert_eq!(reversed[0], 16_777_216.0 + 131_072.0);
    }

    #[test]
    fn the_case_codes_are_their_values() {
        for (c, v) in CASE_CODES.iter().zip(CASE_VALUES) {
            assert_eq!(e4m3_to_f32(*c), Some(v as f32));
        }
    }

    #[test]
    fn nvfp4_values_halved_scales_are_e4m3_values() {
        let codes = e4m3_codes();
        for e2m1 in [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0] {
            for bs in [0.5f32, 1.0, 2.0] {
                for sign in [1.0f32, -1.0] {
                    assert!(codes.contains_key(&(sign * e2m1 * bs).to_bits()));
                }
            }
        }
    }
}
