//! The W8A8 product on the CPU (0.4.0): FP8 activations times FP8 weights on the FP8 tensor
//! cores, with the checkpoint's scales as shipped, modelled as the GPU computes it. The kernels
//! `gemm_w8a8_*` must give these bits, and so does `oracle/w8a8.py`'s `blocked` order (the
//! committed vectors, `tests/data/w8a8_vectors.json`, hold the two together).
//!
//! The inputs: `a`, the `[m][k]` e4m3 codes of the activations, with their scales `a_scales`,
//! `[m][k / 128]` (one per row and 128-wide block of `k`, by `fp8_rows::quantize_activations`);
//! `w`, the `[n][k]` e4m3 codes of the weight, with its FP32 grid `[n / 128][k / 128]`.
//!
//! **The output rule** (the plan's, fixed before any kernel ran). For each output `y[r][c]` and
//! each 128-wide block `kb` in ascending order:
//!
//! 1. `p` = the block's partial: the 128 products `a[r][j] · w[c][j]` of the block through four
//!    FP8 MMAs of 32 (`m16n8k32`), accumulated as the hardware does ([`Accumulation`]) and
//!    combined by [`Promote`];
//! 2. `t = p · a_scales[r][kb]`, in FP32;
//! 3. `acc = fma(t, grid[c / 128][kb], acc)`, one rounding (`f32::mul_add`), `acc` starting at 0;
//!
//! and `y = bf16_rne(acc)`.
//!
//! The GB10 accumulates as `truncated:26` (0.4.0 K5a), and the kernel takes [`Promote::PerBlock`]
//! (the ruling of K5b's brief): the four MMAs of a block are chained through `C` from zero, in the
//! tensor core, and the block's partial is the last one's `D`. [`Promote::PerMma`] (each MMA from
//! zero, the four results added in FP32) is the other way a kernel could promote; it is here so a
//! check can show the GPU takes the first (`gemm_w8a8_promotion_matches_probe`).
//!
//! Every product of two e4m3 values is exact in float64 (4 significant bits each), and so is the
//! sum of a block's 128 products (each a multiple of `2^-18` below `2^18`); the models of
//! [`mma_accumulation`](crate::mma_accumulation) work on those exact values.

use crate::fp8::{bf16_bits, e4m3_to_f32, find_nan};
use crate::mma_accumulation::{Accumulation, MMA_K};

/// Values of `k` that share one activation scale and one cell of the weight's grid; also the
/// side of a weight block.
pub const BLOCK: usize = 128;

/// How a kernel combines the four FP8 MMAs of a 128-wide block into the block's partial.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Promote {
    /// The four MMAs chained through `C` from zero, in the tensor core: the partial is the last
    /// MMA's `D`. The W8A8 kernel's way.
    PerBlock,
    /// Each MMA from zero; the four results added in FP32 (rounded to nearest), in order.
    PerMma,
}

impl Promote {
    /// The name `oracle/w8a8.py` gives the same promotion in its documentation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PerBlock => "PerBlock",
            Self::PerMma => "PerMma",
        }
    }
}

/// The partial of one 128-wide block: `a` and `w` hold the block's 128 codes of one row and one
/// weight row, combined by `promote` under `accumulation`.
///
/// # Panics
/// If `a` or `w` is not [`BLOCK`] codes or holds a NaN code: [`gemm`] checks both first.
pub fn block_partial(a: &[u8], w: &[u8], promote: Promote, accumulation: Accumulation) -> f32 {
    assert!(
        a.len() == BLOCK && w.len() == BLOCK,
        "a block is {BLOCK} codes"
    );
    let steps = a
        .as_chunks::<MMA_K>()
        .0
        .iter()
        .zip(w.as_chunks::<MMA_K>().0);
    match promote {
        Promote::PerBlock => steps.fold(0.0f32, |d, (a, w)| accumulation.mma(d, a, w)),
        Promote::PerMma => steps.fold(0.0f32, |p, (a, w)| p + accumulation.mma(0.0, a, w)),
    }
}

/// One output of the rule: row `a` (`k` codes) with its scales `a_scales` (`k / 128`), weight row
/// `w` (`k` codes) with its block row of the grid `grid_row` (`k / 128` cells). Returns the BF16
/// bits.
///
/// # Panics
/// As [`block_partial`], or if the lengths do not match: [`gemm`] checks them first.
pub fn output(
    (a, a_scales): (&[u8], &[f32]),
    (w, grid_row): (&[u8], &[f32]),
    promote: Promote,
    accumulation: Accumulation,
) -> u16 {
    let blocks = a_scales.len();
    assert!(
        a.len() == blocks * BLOCK && w.len() == a.len() && grid_row.len() == blocks,
        "an output of {blocks} blocks"
    );
    let acc = (0..blocks).fold(0.0f32, |acc, kb| {
        let at = kb * BLOCK..(kb + 1) * BLOCK;
        let p = block_partial(&a[at.clone()], &w[at], promote, accumulation);
        let t = p * a_scales[kb];
        t.mul_add(grid_row[kb], acc)
    });
    bf16_bits(acc)
}

/// The exact value of one output of the rule and its sum of magnitudes, in float64: for each
/// block, the exact sum of its 128 products times the two scales, summed over the blocks (the
/// float64 rounding of the scaling and of that sum is far below any bound); `sum_abs` is the same
/// over the products' magnitudes, the products of the dequantized operands `a · a_scale` and
/// `w · grid`. What the float64 checks compare the kernels with.
///
/// # Panics
/// As [`output`].
pub fn exact((a, a_scales): (&[u8], &[f32]), (w, grid_row): (&[u8], &[f32])) -> (f64, f64) {
    let blocks = a_scales.len();
    assert!(
        a.len() == blocks * BLOCK && w.len() == a.len() && grid_row.len() == blocks,
        "an output of {blocks} blocks"
    );
    let value = |code: u8| f64::from(e4m3_to_f32(code).expect("a checked code"));
    let (mut sum, mut sum_abs) = (0.0f64, 0.0f64);
    for kb in 0..blocks {
        let (mut p, mut p_abs) = (0.0f64, 0.0f64);
        for j in kb * BLOCK..(kb + 1) * BLOCK {
            let product = value(a[j]) * value(w[j]);
            p += product;
            p_abs += product.abs();
        }
        let scale = f64::from(a_scales[kb]) * f64::from(grid_row[kb]);
        sum += p * scale;
        sum_abs += p_abs * scale.abs();
    }
    (sum, sum_abs)
}

/// The checks of [`gemm`]'s inputs: `n` and `k` non-zero multiples of 128, every length exact, no
/// NaN code. Returns `k / 128`.
pub fn check(
    (a, a_scales): (&[u8], &[f32]),
    (w, grid): (&[u8], &[f32]),
    (m, n, k): (usize, usize, usize),
) -> Result<usize, String> {
    for (name, value) in [("n", n), ("k", k)] {
        if value == 0 || !value.is_multiple_of(BLOCK) {
            return Err(format!(
                "{name} is {value}; it must be a non-zero multiple of {BLOCK}"
            ));
        }
    }
    let blocks = k / BLOCK;
    let size = |x: usize, y: usize| {
        x.checked_mul(y)
            .ok_or_else(|| format!("{x} x {y} values overflow"))
    };
    for (name, have, need) in [
        ("a", a.len(), size(m, k)?),
        ("a_scales", a_scales.len(), size(m, blocks)?),
        ("w", w.len(), size(n, k)?),
        ("grid", grid.len(), size(n / BLOCK, blocks)?),
    ] {
        if have != need {
            return Err(format!(
                "{name} holds {have} values; [{m}][{n}][{k}] needs {need}"
            ));
        }
    }
    for (name, codes) in [("a", a), ("w", w)] {
        if let Some(i) = find_nan(codes) {
            return Err(format!(
                "{name} code {:#04x} at row {}, column {} is NaN",
                codes[i],
                i / k,
                i % k
            ));
        }
    }
    Ok(blocks)
}

/// `y = a · w^T` by the module's rule: the `[m][n]` BF16 bits, row-major, from the activations'
/// codes and scales and the weight's codes and grid. Refused as [`check`] refuses.
#[allow(clippy::too_many_arguments)]
pub fn gemm(
    a: &[u8],
    a_scales: &[f32],
    w: &[u8],
    grid: &[f32],
    m: usize,
    n: usize,
    k: usize,
    promote: Promote,
    accumulation: &Accumulation,
) -> Result<Vec<u16>, String> {
    let blocks = check((a, a_scales), (w, grid), (m, n, k))?;
    let mut y = Vec::with_capacity(m * n);
    for r in 0..m {
        let row = (
            &a[r * k..(r + 1) * k],
            &a_scales[r * blocks..(r + 1) * blocks],
        );
        for c in 0..n {
            let cells = &grid[(c / BLOCK) * blocks..][..blocks];
            y.push(output(
                row,
                (&w[c * k..(c + 1) * k], cells),
                promote,
                *accumulation,
            ));
        }
    }
    Ok(y)
}
