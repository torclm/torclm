//! The tensor-core decode kernel (0.7.0): `y = x . w^T` for 1 to `gemv::MAX_ROWS` (16) rows of
//! `x` on the `m16n8k16` BF16 MMA, one kernel per weight format, every row with the bits it gets
//! alone.
//!
//! **Why tensor cores for decode.** The decode GEMVs (`gemv_*_rows`) stream the weight once but
//! do every row's products on CUDA cores, so a batch of 8 rows costs two to three times one row.
//! The MMA does 16 × 8 × 16 products an instruction, so the products of up to 16 rows cost what
//! one row's do and the kernel stays bound by the weight's bytes.
//!
//! **The order** (shared by every format's kernel, NVFP4 first in 0.7.0 V2, FP8 in V9, BF16 in
//! V12, so a quantized run still equals a run of its dequantized BF16 copy on this route):
//! - "Swap-AB": a block takes 16 weight rows as the MMA's M (rows `16 b` to `16 b + 15`) and the
//!   batch rows as its N: one `m16n8k16` tile for up to 8 rows, two (sharing the A fragment) for
//!   9 to 16. A column of `x` past `m` is zero and its outputs are never stored, so a row's
//!   products and sums are the same whatever `m` is: the kernel is row-invariant by construction.
//! - `k` is cut into super-chunks of [`SUPER_VALUES`] (128) values. Lane `(g, t)` (`g = lane /
//!   4`, `t = lane % 4`) holds values `32 t .. 32 t + 32` of a super-chunk, for weight rows `g`
//!   and `g + 8` (A) and batch rows `g` and `g + 8` (B), as two halves of 16; MMA step `s` of half
//!   `h` takes values `32 t + 16 h + 4 s .. + 4` from each lane, at the A fragment's columns `2 t,
//!   2 t + 1, 2 t + 8, 2 t + 9` and the B fragment's matching rows. `k` is permuted the same way
//!   in A and B, so no shuffle is needed and the product is the dot product.
//! - Both MMA accumulators start at `+0`; a B column past `m` is fed exact zeros (it still goes
//!   through every MMA, never skipped) and its outputs are never stored.
//! - [`WARPS`] (8) warps split `k`: warp `w` takes super-chunks `w, w + 8, w + 16, ...` in
//!   ascending order, eight MMAs each (two halves of four steps), chained through one FP32
//!   accumulator per tile. A warp loads the weights of its next two super-chunks while it
//!   computes the current two (a register double buffer: 128 bytes a lane in flight).
//! - The eight warps' partial tiles go through shared memory and are added in warp order 0 to 7
//!   into a sum that starts at `+0`, then rounded once to BF16.
//! - Split-k ([`splits`], a property of the shape alone): with `S` blocks a tile (a thread-block
//!   cluster of `S`), block rank `r` holds warps `8 r .. 8 r + 8` of `8 S`, warp `v` taking
//!   super-chunks `v, v + 8 S, ...`; each rank adds its warps in order 0 to 7, then rank 0 adds
//!   the ranks' sums in rank order from `+0` (distributed shared memory) before the rounding.
//!   Too few tiles leave SMs idle: the weights of 4,096 rows or fewer take 4, larger ones 2.
//!
//! **The bound** of an output against float64 is `torclm_reference::compare::bounds::
//! dot_mma_output` at [`accumulation_depth`]`(k)`: a warp's chain of MMAs adds `k / (8 S)`
//! exact products (tensor cores align and truncate, `dot_mma`), then 8 FP32 additions over warps
//! and `S` over ranks round to nearest (the first of each, to `+0`, is exact); `gamma'` covers
//! both, and `k / 8 + 8` is at least `k / (8 S) + 8 + S` for every `S` of [`splits`] at
//! `k >= 1,024`.
//!
//! Credit: the pattern (small-M MMA GEMV, batch as N, a fixed warp order so the bits do not
//! depend on M) is SGLang's sm120 kernel, `sgl@34a2721:python/sglang/kernels/jit/csrc/gemm/
//! sm120_pdl_gemv.cuh`, read and not copied (`CREDITS.md`).

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer};
use torclm_gpu::{GpuError, KernelResources};

use crate::Bf16;
use crate::gemv_nvfp4::Nvfp4Weight;
use crate::registry::ModuleInfo;

mod bf16;
mod fp8;
mod nvfp4;

/// Weight rows a block computes: the MMA's M.
pub const TILE_ROWS: usize = 16;

/// Warps of a block, splitting `k`; their partials are added in warp order `0..WARPS`.
pub const WARPS: usize = 8;

/// Values of `k` a warp takes at a time: 4 lanes × 32 values.
pub const SUPER_VALUES: usize = 128;

/// The smallest `k` taken: one super-chunk a warp.
pub const MIN_K: usize = WARPS * SUPER_VALUES;

/// This module in the [registry](crate::registry).
pub const INFO: ModuleInfo = ModuleInfo {
    name: "gemv_tc",
    kernels: &[
        "gemv_tc_nvfp4",
        "gemv_tc_nvfp4_pdl",
        "gemv_tc_nvfp4_split2",
        "gemv_tc_nvfp4_split2_pdl",
        "gemv_tc_nvfp4_split4",
        "gemv_tc_nvfp4_split4_pdl",
        "gemv_tc_nvfp4_planted",
        "gemv_tc_fp8",
        "gemv_tc_fp8_pdl",
        "gemv_tc_fp8_split2",
        "gemv_tc_fp8_split2_pdl",
        "gemv_tc_fp8_split4",
        "gemv_tc_fp8_split4_pdl",
        "gemv_tc_fp8_planted",
        "gemv_tc_fp8_planted_split4",
        "gemv_tc_bf16",
        "gemv_tc_bf16_pdl",
        "gemv_tc_bf16_split2",
        "gemv_tc_bf16_split2_pdl",
        "gemv_tc_bf16_split4",
        "gemv_tc_bf16_split4_pdl",
        "gemv_tc_bf16_planted",
        "gemv_tc_bf16_planted_split4",
    ],
};

/// Whether the tensor-core kernels take an `[n][k]` weight: `n` a multiple of 16 (whole blocks)
/// and `k` a multiple of 128 of at least 1,024 (whole super-chunks, one a warp at least). A
/// row of such a weight starts on a 16-byte boundary in every format when the weight does. Other
/// shapes stay on the GEMV kernels.
pub fn accepts(n: usize, k: usize) -> bool {
    n > 0 && n.is_multiple_of(TILE_ROWS) && k.is_multiple_of(SUPER_VALUES) && k >= MIN_K
}

/// Whether `gemv_tc_fp8` takes an `[n][k]` FP8 weight: what [`accepts`] takes, with `n` a
/// multiple of 128 as the FP8 scale grid needs (`fp8::check_matrix`), so a block's 16 rows lie in
/// one row of the grid.
pub fn accepts_fp8(n: usize, k: usize) -> bool {
    accepts(n, k) && n.is_multiple_of(crate::fp8::BLOCK)
}

/// How many blocks share one tile's `k` (split-k over a thread-block cluster, summed through
/// distributed shared memory in rank order): 4 when the weight has at most 4,096 rows (256
/// tiles or fewer, too few to keep 48 SMs streaming) and `k` gives every warp of four blocks a
/// super-chunk, 2 for more rows when `k` gives every warp of two blocks one, else 1. A property
/// of the shape alone, never of `m`: a row's bits stay its own at every batch size. Picked by
/// the V2 micro-bench (`docs/kernels.md`).
pub fn splits(n: usize, k: usize) -> usize {
    let chunks = k / SUPER_VALUES;
    if n <= 4096 && chunks >= 4 * WARPS {
        4
    } else if chunks >= 2 * WARPS {
        2
    } else {
        1
    }
}

/// `splits` when [`fp8_at_splits`](GemvTc::fp8_at_splits) and
/// [`nvfp4_at_splits`](GemvTc::nvfp4_at_splits) take it for an `[n][k]` weight: 1, 2 or 4, with
/// every warp of the `splits` blocks given a super-chunk. Not [`splits`]'s choice: a check runs
/// a member of a fused weight (q of q/k/v) in the fused shape's order, which [`splits`] picks
/// from the fused row count (`splits(6144, 4096)` is 2, `splits(4096, 4096)` is 4).
pub fn takes_splits(k: usize, splits: usize) -> bool {
    matches!(splits, 1 | 2 | 4) && k / SUPER_VALUES >= splits * WARPS
}

/// The depth of an output for the bound (`dot_mma_output` in
/// `torclm_reference::compare::bounds`): the `k / 8` products a warp chains through its MMAs,
/// plus the 8 FP32 additions over warps (one more than happen, the first being to `+0`).
pub fn accumulation_depth(k: usize) -> usize {
    k / WARPS + WARPS
}

/// A fault planted in `gemv_tc_nvfp4_planted`, so the checks can show they catch it (never on a
/// serving path; the serving entries pass [`Plant::None`] as a constant, which the compiler
/// folds away).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Plant {
    /// No fault: the serving kernel's arithmetic.
    None,
    /// The warps' partials added in order 7 to 0.
    WarpOrderSwapped,
    /// The first block of every pair of block scales a lane reads (blocks `2 j`) takes the next
    /// block's scale (`2 j + 1`); on FP8, every even super-chunk reads the next super-chunk's
    /// cell of the scale grid. BF16 weights have no scale: refused there.
    NextBlockScale,
    /// Column `g` of the B fragment (batch row `g`) loads its neighbour's row, `g ^ 1`, when that
    /// row exists.
    NeighbourBFragment,
    /// The ranks' sums added in order `S - 1` to 0 (FP8 and BF16, on the 4-block entries
    /// `gemv_tc_fp8_planted_split4`, `gemv_tc_bf16_planted_split4`).
    RankOrderReversed,
}

/// The kernel's codes for [`Plant`] (kernel arguments are plain values).
pub(crate) const PLANT_NONE: u32 = 0;
pub(crate) const PLANT_WARP_ORDER: u32 = 1;
pub(crate) const PLANT_NEXT_SCALE: u32 = 2;
pub(crate) const PLANT_NEIGHBOUR_B: u32 = 3;
pub(crate) const PLANT_RANK_ORDER: u32 = 4;

impl Plant {
    /// The code the kernel takes.
    pub const fn code(self) -> u32 {
        match self {
            Self::None => PLANT_NONE,
            Self::WarpOrderSwapped => PLANT_WARP_ORDER,
            Self::NextBlockScale => PLANT_NEXT_SCALE,
            Self::NeighbourBFragment => PLANT_NEIGHBOUR_B,
            Self::RankOrderReversed => PLANT_RANK_ORDER,
        }
    }
}

/// The tensor-core decode kernels, loaded on a device.
pub struct GemvTc {
    nvfp4: nvfp4::Nvfp4Tc,
    fp8: fp8::Fp8Tc,
    bf16: bf16::Bf16Tc,
    pdl: bool,
}

impl GemvTc {
    /// Loads the kernels compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        Ok(Self {
            nvfp4: nvfp4::Nvfp4Tc::load(ctx)?,
            fp8: fp8::Fp8Tc::load(ctx)?,
            bf16: bf16::Bf16Tc::load(ctx)?,
            pdl: false,
        })
    }

    /// Launches the PDL entries (`gemv_tc_nvfp4_pdl`, `gemv_tc_fp8_pdl`, ...) from now on when
    /// `on`, the plain ones when off (the default).
    pub fn set_pdl(&mut self, on: bool) {
        self.pdl = on;
    }

    /// `y = x . w^T` for `m` rows of activations, `1 <= m <= 16`, on NVFP4 weights
    /// (W4A16): `w` is the `[n][k]` NVFP4 matrix, `x` is `m x k` and `y` `m x n`, row-major. Each
    /// weight is dequantized by ModelOpt's rule (`gemv_nvfp4`) into the A fragment, then the
    /// [order](self) above. Every row's output has the bits that row gets alone. Asynchronous:
    /// ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), nothing launched: `m` 0 or above 16; a
    /// shape [`accepts`] does not take; a matrix `gemv_nvfp4::check_matrix` refuses; `packed` or
    /// `x` off a 16-byte boundary, `scales` off a 2-byte one; `x` shorter than `m · k` or `y`
    /// than `m · n`.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        w: Nvfp4Weight<'_>,
        m: usize,
        n: usize,
        k: usize,
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        self.nvfp4
            .launch(stream, self.pdl, x, w, (m, n, k), y, PLANT_NONE, None)
    }

    /// [`nvfp4`](Self::nvfp4) at `splits` blocks a tile instead of [`splits`]'s count for the
    /// shape, on the plain serving entry of that count: for the checks (a fused weight's member
    /// summed in the fused weight's order), never on a serving path. The same refusals, and
    /// `splits` that [`takes_splits`] refuses.
    ///
    /// Hidden from the documentation: public only because the checks (`torclm-gpu-checks` and
    /// a model crate's band checks) live in other crates, and a cargo feature would be on
    /// in every workspace build anyway (features unify), so it would hide nothing.
    #[doc(hidden)]
    pub fn nvfp4_at_splits(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        w: Nvfp4Weight<'_>,
        (m, n, k): (usize, usize, usize),
        y: &mut DeviceBuffer<Bf16>,
        splits: usize,
    ) -> Result<(), GpuError> {
        self.nvfp4
            .launch(stream, false, x, w, (m, n, k), y, PLANT_NONE, Some(splits))
    }

    /// [`nvfp4`](Self::nvfp4) with a planted fault, on the plain entry `gemv_tc_nvfp4_planted`:
    /// for the checks, never on a serving path. The same refusals.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_planted(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        w: Nvfp4Weight<'_>,
        (m, n, k): (usize, usize, usize),
        y: &mut DeviceBuffer<Bf16>,
        plant: Plant,
    ) -> Result<(), GpuError> {
        self.nvfp4
            .launch(stream, false, x, w, (m, n, k), y, plant.code(), None)
    }

    /// `y = x . w^T` for `m` rows of activations, `1 <= m <= 16`, on FP8 weights (W8A16): `w`
    /// is the `[n][k]` e4m3 matrix and `scales` its FP32 grid (one scale per 128 × 128 block,
    /// `[n / 128][k / 128]`), `x` is `m x k` and `y` `m x n`, row-major. Each weight is
    /// dequantized as `fp8_dequantize` does (`fp8::dequant_bf16x2`) into the A fragment, then
    /// the [order](self) above, NVFP4's: an FP8 and an NVFP4 matrix that dequantize to the same
    /// BF16 values give the same bits. Every row's output has the bits that row gets alone.
    /// Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), nothing launched: `m` 0 or above 16; a shape
    /// [`accepts_fp8`] does not take; a matrix or grid `fp8::check_matrix` refuses; `w` or `x`
    /// off a 16-byte boundary; `x` shorter than `m · k` or `y` than `m · n`.
    #[allow(clippy::too_many_arguments)]
    pub fn fp8(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        w: &DeviceBuffer<u8>,
        scales: &DeviceBuffer<f32>,
        m: usize,
        n: usize,
        k: usize,
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        self.fp8.launch(
            stream,
            self.pdl,
            x,
            (w, scales),
            (m, n, k),
            y,
            PLANT_NONE,
            None,
        )
    }

    /// [`fp8`](Self::fp8) at `splits` blocks a tile instead of [`splits`]'s count for the shape,
    /// on the plain serving entry of that count: for the checks (a fused weight's member summed
    /// in the fused weight's order), never on a serving path. The same refusals, and `splits`
    /// that [`takes_splits`] refuses.
    ///
    /// Hidden from the documentation: public only because the checks (`torclm-gpu-checks` and
    /// a model crate's band checks) live in other crates, and a cargo feature would be on
    /// in every workspace build anyway (features unify), so it would hide nothing.
    #[doc(hidden)]
    pub fn fp8_at_splits(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        (w, scales): (&DeviceBuffer<u8>, &DeviceBuffer<f32>),
        (m, n, k): (usize, usize, usize),
        y: &mut DeviceBuffer<Bf16>,
        splits: usize,
    ) -> Result<(), GpuError> {
        self.fp8.launch(
            stream,
            false,
            x,
            (w, scales),
            (m, n, k),
            y,
            PLANT_NONE,
            Some(splits),
        )
    }

    /// [`fp8`](Self::fp8) with a planted fault, on the plain entry `gemv_tc_fp8_planted` (or
    /// `gemv_tc_fp8_planted_split4` for [`Plant::RankOrderReversed`], refused unless
    /// [`splits`] gives 4): for the checks, never on a serving path. The same refusals.
    pub fn fp8_planted(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        (w, scales): (&DeviceBuffer<u8>, &DeviceBuffer<f32>),
        (m, n, k): (usize, usize, usize),
        y: &mut DeviceBuffer<Bf16>,
        plant: Plant,
    ) -> Result<(), GpuError> {
        self.fp8.launch(
            stream,
            false,
            x,
            (w, scales),
            (m, n, k),
            y,
            plant.code(),
            None,
        )
    }

    /// `y = x . w^T` for `m` rows of activations, `1 <= m <= 16`, on BF16 weights: `w` is the
    /// `[n][k]` BF16 matrix (a projection of a BF16 checkpoint, or any checkpoint's `lm_head`),
    /// `x` is `m x k` and `y` `m x n`, row-major. The weights are the A fragment as stored, then
    /// the [order](self) above, NVFP4's and FP8's: a quantized matrix and its dequantized BF16
    /// copy give the same bits. Every row's output has the bits that row gets alone.
    /// Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), nothing launched: `m` 0 or above 16; a shape
    /// [`accepts`] does not take; `w` shorter than `n · k`; `w` or `x` off a 16-byte boundary;
    /// `x` shorter than `m · k` or `y` than `m · n`.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        w: &DeviceBuffer<Bf16>,
        m: usize,
        n: usize,
        k: usize,
        y: &mut DeviceBuffer<Bf16>,
    ) -> Result<(), GpuError> {
        self.bf16
            .launch(stream, self.pdl, x, w, (m, n, k), y, PLANT_NONE)
    }

    /// [`bf16`](Self::bf16) with a planted fault, on the plain entry `gemv_tc_bf16_planted` (or
    /// `gemv_tc_bf16_planted_split4` for [`Plant::RankOrderReversed`], refused unless
    /// [`splits`] gives 4; [`Plant::NextBlockScale`] is refused, a BF16 weight has no scale):
    /// for the checks, never on a serving path. The same refusals.
    pub fn bf16_planted(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<Bf16>,
        w: &DeviceBuffer<Bf16>,
        (m, n, k): (usize, usize, usize),
        y: &mut DeviceBuffer<Bf16>,
        plant: Plant,
    ) -> Result<(), GpuError> {
        self.bf16
            .launch(stream, false, x, w, (m, n, k), y, plant.code())
    }

    /// The registers, local memory and shared memory of each kernel, as [`INFO`].
    pub fn resources(&self) -> Result<Vec<(&'static str, KernelResources)>, GpuError> {
        let mut all = self.nvfp4.resources()?;
        all.extend(self.fp8.resources()?);
        all.extend(self.bf16.resources()?);
        Ok(all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_the_served_shapes_and_refuses_the_rest() {
        for (n, k) in [(6144, 4096), (4096, 4096), (24_576, 4096), (4096, 12_288)] {
            assert!(accepts(n, k), "{n} x {k}");
        }
        for (n, k) in [
            (0, 4096),
            (8, 4096),
            (4104, 4096),
            (4096, 4160),
            (4096, 896),
            (16, 0),
        ] {
            assert!(!accepts(n, k), "{n} x {k}");
        }
        assert!(accepts(16, 1024));
        for (n, k) in [
            (6144, 4096),
            (4096, 4096),
            (24_576, 4096),
            (4096, 12_288),
            (128, 1024),
        ] {
            assert!(accepts_fp8(n, k), "{n} x {k}");
        }
        for (n, k) in [(16, 1024), (1040, 1152), (4112, 2176), (128, 896)] {
            assert!(!accepts_fp8(n, k), "{n} x {k}");
        }
    }

    #[test]
    fn the_served_shapes_split_as_measured() {
        // lm_head (151,936 x 4,096; a tied head of hidden size 2,560 too).
        assert_eq!(splits(151_936, 4096), 2);
        assert!(accepts(151_936, 4096) && accepts(151_936, 2560));
        assert_eq!(splits(6144, 4096), 2);
        assert_eq!(splits(4096, 4096), 4);
        assert_eq!(splits(24_576, 4096), 2);
        assert_eq!(splits(4096, 12_288), 4);
        assert_eq!(splits(16, 1024), 1);
        assert_eq!(splits(4096, 2048), 2);
    }

    #[test]
    fn fused_qkv_splits_unlike_its_members() {
        // Why the fused-bands check runs q/k/v's members at the fused count (V14a): the fused
        // 6,144-row weight takes 2, q (4,096 rows) and k, v (1,024) take 4; gate/up agree.
        assert_eq!(splits(6144, 4096), 2);
        assert_eq!(splits(4096, 4096), 4);
        assert_eq!(splits(1024, 4096), 4);
        assert_eq!(splits(24_576, 4096), splits(12_288, 4096));
        assert!(takes_splits(4096, 2) && takes_splits(4096, 4) && takes_splits(1024, 1));
        assert!(!takes_splits(2048, 4) && !takes_splits(4096, 3) && !takes_splits(4096, 8));
        assert!(!takes_splits(4096, 0));
    }

    #[test]
    fn the_depth_is_a_warp_chain_plus_the_warps() {
        assert_eq!(accumulation_depth(4096), 520);
        assert_eq!(accumulation_depth(12_288), 1544);
        assert_eq!(MIN_K, 1024);
    }

    #[test]
    fn plant_codes_are_distinct() {
        let codes = [
            Plant::None,
            Plant::WarpOrderSwapped,
            Plant::NextBlockScale,
            Plant::NeighbourBFragment,
            Plant::RankOrderReversed,
        ]
        .map(Plant::code);
        for (i, a) in codes.iter().enumerate() {
            assert!(codes[i + 1..].iter().all(|b| b != a));
        }
        assert_eq!(Plant::None.code(), 0);
    }
}
