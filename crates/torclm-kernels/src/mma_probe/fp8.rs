//! The FP8 forms of the probe (M4b F4b): how fast the GB10's tensor cores multiply e4m3 values,
//! for a later decision on FP8 arithmetic (W8A8). No engine path uses these kernels.
//!
//! Three `m16n8k32` instructions, e4m3 times e4m3 into FP32, all reached through cuda-oxide's
//! typed intrinsics:
//!
//! - `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` ([`PeakKind::E4m3`]), the plain FP8
//!   form (`sm_89` and later);
//! - `mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e4m3.e4m3.f32` ([`PeakKind::F8f6f4`]),
//!   the form `sm_120a`/`sm_121a` adds for its 8-, 6- and 4-bit types;
//! - `mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.f32.e4m3.e4m3.f32.ue8m0`
//!   ([`PeakKind::Mxf8f6f4`]), the block-scaled form: one UE8M0 scale per row of `A` and per
//!   column of `B` over the 32 values of `k` (`scale_vec::1X`, which cuda-oxide leaves implied:
//!   it is the only vector size of this kind), every scale [`UE8M0_ONE`], exactly 1, in the peak
//!   loop. It is here because, on consumer Blackwell, it has been reported to avoid the plain
//!   form's half-rate FP32 accumulation (see `CREDITS.md`); the probe compares the forms' rates
//!   on the GB10 (it does not measure the accumulator's width).
//!
//! Fragments (PTX's layout for 8-bit types at `m16n8k32`; lane `l`, `g = l / 4`, `t = l % 4`; each
//! register holds four e4m3 bytes, the lowest `k` in the lowest byte): `a[0]` row `g`, `k` `4t` to
//! `4t+3`; `a[1]` row `g + 8`, same `k`; `a[2]` row `g`, `k` `16+4t` to `16+4t+3`; `a[3]` row
//! `g + 8`, same `k`. `b[0]` column `g`, `k` `4t` to `4t+3`; `b[1]` column `g`, `k` `16+4t` on.
//! The accumulators are laid out as for the BF16 MMA ([`mma_tile::acc_coords`]).

use cuda_device::wmma::{
    mma_m16n8k32_f32_e4m3_e4m3, mma_m16n8k32_fp8_f32_e4m3_e4m3, mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3,
};

use cuda_core::{CudaStream, DeviceBuffer, LaunchConfig1D};
use torclm_gpu::GpuError;

use super::{FLOP_PER_MMA, FRAGMENT_THREADS, MmaProbeKernels, TILE_OUTPUTS, launch_error};
use crate::mma_tile::{self, MMA_M, MMA_N};

/// `k` of one FP8 MMA.
pub const FP8_MMA_K: usize = 32;

/// Floating-point operations of one `m16n8k32` MMA: `2 · 16 · 8 · 32`.
pub const FLOP_PER_MMA_K32: u64 = 2 * (MMA_M * MMA_N * FP8_MMA_K) as u64;

/// Words (four e4m3 bytes each) in a row of an FP8 fragment tile: 32 values of `k`.
pub const FP8_ROW_WORDS: usize = FP8_MMA_K / 4;

/// Words of the `A` tile of `mma_probe_fp8_fragment`: 16 rows of 32 bytes.
pub const FP8_A_WORDS: usize = MMA_M * FP8_ROW_WORDS;

/// Words of the `B` tile of `mma_probe_fp8_fragment`: 8 rows (output columns) of 32 bytes.
pub const FP8_B_WORDS: usize = MMA_N * FP8_ROW_WORDS;

/// Four UE8M0 scales of `2^(127 - 127)` = 1: every byte `0x7f`. The block-scaled form reads one
/// byte of the register (`byte_id`), so all four are 1.
pub const UE8M0_ONE: u32 = 0x7f7f_7f7f;

/// Which tensor-core instruction a peak run measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeakKind {
    /// `mma.sync … m16n8k16 … bf16.bf16.f32`, the GEMM's instruction ([`super::measure_peak`]).
    Bf16,
    /// `mma.sync … m16n8k32 … f32.e4m3.e4m3.f32`.
    E4m3,
    /// `mma.sync … m16n8k32 … kind::f8f6f4.f32.e4m3.e4m3.f32`.
    F8f6f4,
    /// `mma.sync … m16n8k32 … kind::mxf8f6f4.block_scale.scale_vec::1X … e4m3.e4m3.f32.ue8m0`,
    /// every scale 1.
    Mxf8f6f4,
}

impl PeakKind {
    /// Every kind, in the order the check prints them.
    pub const ALL: [Self; 4] = [Self::E4m3, Self::F8f6f4, Self::Mxf8f6f4, Self::Bf16];

    /// The FP8 kinds, which `mma_probe_fp8_fragment` takes.
    pub const FP8: [Self; 3] = [Self::E4m3, Self::F8f6f4, Self::Mxf8f6f4];

    /// Floating-point operations of one MMA of this kind.
    pub const fn flop_per_mma(self) -> u64 {
        match self {
            Self::Bf16 => FLOP_PER_MMA,
            Self::E4m3 | Self::F8f6f4 | Self::Mxf8f6f4 => FLOP_PER_MMA_K32,
        }
    }

    /// A short name, as the check prints it.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::E4m3 => "e4m3 mma.sync",
            Self::F8f6f4 => "kind::f8f6f4",
            Self::Mxf8f6f4 => "kind::mxf8f6f4",
        }
    }

    /// The peak kernel of this kind.
    pub const fn kernel(self) -> &'static str {
        match self {
            Self::Bf16 => "mma_probe_peak",
            Self::E4m3 => "mma_probe_peak_e4m3",
            Self::F8f6f4 => "mma_probe_peak_f8f6f4",
            Self::Mxf8f6f4 => "mma_probe_peak_mxf8f6f4",
        }
    }

    /// The code `mma_probe_fp8_fragment` takes (cuda-oxide kernel arguments are plain values).
    pub(super) const fn code(self) -> u32 {
        match self {
            Self::Bf16 => FORM_BF16,
            Self::E4m3 => FORM_E4M3,
            Self::F8f6f4 => FORM_F8F6F4,
            Self::Mxf8f6f4 => FORM_MXF8F6F4,
        }
    }
}

pub(super) const FORM_BF16: u32 = 0;
pub(super) const FORM_E4M3: u32 = 1;
pub(super) const FORM_F8F6F4: u32 = 2;
pub(super) const FORM_MXF8F6F4: u32 = 3;

/// The scale selectors of the block-scaled form at `scale_vec::1X`: which byte of the scale
/// register (`byte-id`, 0 to 3) and which thread of each group (`thread-id`: 0 or 1 for `A`, 0 to 3
/// for `B`) supply the scales. Other values make the instruction undefined, so the launcher
/// refuses them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ScaleSelectors {
    /// `byte-id-a`.
    pub byte_a: u8,
    /// `thread-id-a`.
    pub thread_a: u8,
    /// `byte-id-b`.
    pub byte_b: u8,
    /// `thread-id-b`.
    pub thread_b: u8,
}

impl ScaleSelectors {
    /// The four selectors in one word, `byte_a` in the lowest byte, then `thread_a`, `byte_b`,
    /// `thread_b`; an error if one is out of its range.
    pub fn packed(self) -> Result<u32, String> {
        if self.byte_a > 3 || self.byte_b > 3 || self.thread_a > 1 || self.thread_b > 3 {
            return Err(format!(
                "selectors {self:?} out of range (byte 0 to 3, thread 0 to 1 for A, 0 to 3 for B)"
            ));
        }
        Ok(u32::from_le_bytes([
            self.byte_a,
            self.thread_a,
            self.byte_b,
            self.thread_b,
        ]))
    }
}

impl MmaProbeKernels {
    /// `d = a · b^T` for one `16 x 8` tile through one `m16n8k32` of the FP8 instruction `kind`:
    /// `a` is a `16 x 32` e4m3 tile and `b` an `8 x 32` one (`[n][k]`), each row-major in words
    /// of four bytes (the lowest `k` in the lowest byte); `d` receives 128 FP32 values
    /// row-major. Asynchronous: ordered on `stream`.
    ///
    /// The block-scaled form ([`PeakKind::Mxf8f6f4`]) also takes the scale registers: lane `l`
    /// holds `scales[l % 4]` for `A` and `scales[4 + l % 4]` for `B` (four UE8M0 bytes each), and
    /// `selectors` picks the byte and the thread of each, as PTX's `byte-id` and `thread-id`. The
    /// other forms ignore `scales` and `selectors`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]) for [`PeakKind::Bf16`] (it has
    /// [`MmaProbeKernels::fragment`]), for a selector out of its range, or when a buffer is
    /// shorter than it needs (`a`: 128 words, `b`: 64, `scales`: 8, `d`: 128).
    #[allow(clippy::too_many_arguments)]
    pub fn fp8_fragment(
        &self,
        stream: &CudaStream,
        kind: PeakKind,
        a: &DeviceBuffer<u32>,
        b: &DeviceBuffer<u32>,
        scales: &DeviceBuffer<u32>,
        selectors: ScaleSelectors,
        d: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let fail = |detail: String| launch_error("mma_probe_fp8_fragment", &detail);
        if kind == PeakKind::Bf16 {
            return Err(fail(
                "the BF16 instruction is probed by mma_probe_fragment".to_string(),
            ));
        }
        for (name, have, need) in [
            ("a", a.len(), FP8_A_WORDS),
            ("b", b.len(), FP8_B_WORDS),
            ("scales", scales.len(), 8),
            ("d", d.len(), TILE_OUTPUTS),
        ] {
            if have < need {
                return Err(fail(format!("{name} holds {have} values; it needs {need}")));
            }
        }
        let selectors = selectors.packed().map_err(fail)?;
        let config = LaunchConfig1D::new(1, FRAGMENT_THREADS, 0);
        let prepared = self
            .module
            .prepare_mma_probe_fp8_fragment(config)
            .map_err(|e| fail(e.to_string()))?;
        crate::launches::record();
        self.module
            .mma_probe_fp8_fragment(stream, &prepared, a, b, kind.code(), scales, selectors, d)
            .map_err(|e| fail(e.to_string()))
    }
}

/// One FP8 tensor-core instruction, e4m3 times e4m3 into FP32: the lane's four accumulators in
/// and out, fragments as the module documentation lays them out.
pub(super) trait Fp8Mma {
    /// `acc + A · B` for one `m16n8k32` tile.
    ///
    /// # Safety
    /// Called by all 32 lanes of the warp together, outside divergent code, with fragments in the
    /// layout of the instruction.
    unsafe fn mma(acc: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4];
}

/// [`PeakKind::E4m3`].
pub(super) struct E4m3;
/// [`PeakKind::F8f6f4`].
pub(super) struct F8f6f4;
/// [`PeakKind::Mxf8f6f4`].
pub(super) struct Mxf8f6f4;

impl Fp8Mma for E4m3 {
    #[inline(always)]
    unsafe fn mma(acc: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
        // SAFETY: the caller's contract: the whole warp, converged, fragments in layout.
        unsafe { mma_m16n8k32_fp8_f32_e4m3_e4m3(acc, a, b) }
    }
}

impl Fp8Mma for F8f6f4 {
    #[inline(always)]
    unsafe fn mma(acc: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
        // SAFETY: the caller's contract: the whole warp, converged, fragments in layout.
        unsafe { mma_m16n8k32_f32_e4m3_e4m3(acc, a, b) }
    }
}

impl Fp8Mma for Mxf8f6f4 {
    #[inline(always)]
    unsafe fn mma(acc: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
        // SAFETY: the caller's contract: the whole warp, converged, fragments in layout. Every
        // scale byte is 1 (UE8M0_ONE), so the selectors only need to be in range: byte 0 of
        // the register, thread 0 of each scale's group (`byte_id` in 0..=3, `thread_id_a` in
        // 0..=1, `thread_id_b` in 0..=3 for scale_vec::1X).
        unsafe { mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3(acc, a, b, UE8M0_ONE, 0, 0, UE8M0_ONE, 0, 0) }
    }
}

/// The lane's `A` fragment of a `16 x 32` e4m3 tile stored row-major, [`FP8_ROW_WORDS`] words a
/// row.
///
/// # Safety
/// `lane < 32` and `a.len() >= FP8_A_WORDS`.
#[inline(always)]
pub(super) unsafe fn a_fragment(a: &[u32], lane: usize) -> [u32; 4] {
    // SAFETY: the caller's contract, with the tile at word 0.
    unsafe { a_fragment_at(a, 0, lane) }
}

/// [`a_fragment`] of the tile that starts at word `base` of `a`.
///
/// # Safety
/// `lane < 32` and `a.len() >= base + FP8_A_WORDS`.
#[inline(always)]
pub(super) unsafe fn a_fragment_at(a: &[u32], base: usize, lane: usize) -> [u32; 4] {
    let (g, t) = (lane / 4, lane % 4);
    // SAFETY: r < 16 and half * 4 + t < 8, so the index is below base + 16 * 8 = base +
    // FP8_A_WORDS <= a.len().
    let row = |r: usize, half: usize| unsafe {
        *a.get_unchecked(base + r * FP8_ROW_WORDS + half * 4 + t)
    };
    [row(g, 0), row(g + 8, 0), row(g, 1), row(g + 8, 1)]
}

/// The lane's `B` fragment of an `8 x 32` e4m3 tile stored `[n][k]` row-major, [`FP8_ROW_WORDS`]
/// words a row.
///
/// # Safety
/// `lane < 32` and `b.len() >= FP8_B_WORDS`.
#[inline(always)]
pub(super) unsafe fn b_fragment(b: &[u32], lane: usize) -> [u32; 2] {
    // SAFETY: the caller's contract, with the tile at word 0.
    unsafe { b_fragment_at(b, 0, lane) }
}

/// [`b_fragment`] of the tile that starts at word `base` of `b`.
///
/// # Safety
/// `lane < 32` and `b.len() >= base + FP8_B_WORDS`.
#[inline(always)]
pub(super) unsafe fn b_fragment_at(b: &[u32], base: usize, lane: usize) -> [u32; 2] {
    let (g, t) = (lane / 4, lane % 4);
    // SAFETY: g < 8 and 4 + t < 8, so both indices are below base + 8 * 8 = base + FP8_B_WORDS
    // <= b.len().
    unsafe {
        [
            *b.get_unchecked(base + g * FP8_ROW_WORDS + t),
            *b.get_unchecked(base + g * FP8_ROW_WORDS + 4 + t),
        ]
    }
}

/// One `m16n8k32` of `M` from zero accumulators: the lane's four outputs.
///
/// # Safety
/// As [`Fp8Mma::mma`] (so `lane < 32`); the slices hold at least [`FP8_A_WORDS`] and
/// [`FP8_B_WORDS`] words.
#[inline(always)]
pub(super) unsafe fn fragment<M: Fp8Mma>(a: &[u32], b: &[u32], lane: usize) -> [f32; 4] {
    // SAFETY: the caller's contract.
    unsafe { M::mma([0.0; 4], a_fragment(a, lane), b_fragment(b, lane)) }
}

/// One block-scaled `m16n8k32` from zero accumulators, with lane `l`'s scale registers
/// `scales[l % 4]` (`A`) and `scales[4 + l % 4]` (`B`) and the selectors packed in `selectors`.
///
/// # Safety
/// As [`fragment`], with `scales.len() >= 8` and `selectors` from [`ScaleSelectors::packed`].
#[inline(always)]
pub(super) unsafe fn fragment_scaled(
    a: &[u32],
    b: &[u32],
    lane: usize,
    scales: &[u32],
    selectors: u32,
) -> [f32; 4] {
    let t = lane % 4;
    let sel = |i: u32| ((selectors >> (8 * i)) & 0xff) as u16;
    // SAFETY: the caller's contract: t + 4 < 8 <= scales.len(); the whole warp, converged; the
    // selectors in range (ScaleSelectors::packed).
    unsafe {
        let (scale_a, scale_b) = (*scales.get_unchecked(t), *scales.get_unchecked(4 + t));
        mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3(
            [0.0; 4],
            a_fragment(a, lane),
            b_fragment(b, lane),
            scale_a,
            sel(0),
            sel(1),
            scale_b,
            sel(2),
            sel(3),
        )
    }
}

/// The FP8 peak loop: `iterations` rounds of 8 independent MMAs of `M` from registers (as the BF16
/// loop), and the sum of the lane's 32 accumulators.
///
/// # Safety
/// Every thread of the block runs it with the same `iterations`, so each MMA is executed by the
/// whole warp, converged.
#[inline(always)]
pub(super) unsafe fn peak_loop<M: Fp8Mma>(iterations: u32, lane: u32) -> f32 {
    // Small positive e4m3 values (exponent field 4: 2^-3 times 1 to 1.875), different per lane:
    // the sums stay far from overflow and from the subnormal range, and no byte is a NaN code.
    let x = 0x20u32 + (lane & 7);
    let y = 0x20u32 + ((lane >> 3) & 3);
    let (xy, yx) = (x | (y << 8), y | (x << 8));
    let a = [
        xy | (xy << 16),
        yx | (yx << 16),
        xy | (yx << 16),
        yx | (xy << 16),
    ];
    let b = [xy | (yx << 16), yx | (xy << 16)];
    let (mut c0, mut c1, mut c2, mut c3) = ([0.0f32; 4], [1.0f32; 4], [2.0f32; 4], [3.0f32; 4]);
    let (mut c4, mut c5, mut c6, mut c7) = ([4.0f32; 4], [5.0f32; 4], [6.0f32; 4], [7.0f32; 4]);
    let mut i = 0u32;
    while i < iterations {
        // SAFETY: the caller's contract; the fragments are plain values of finite e4m3 bytes.
        unsafe {
            c0 = M::mma(c0, a, b);
            c1 = M::mma(c1, a, b);
            c2 = M::mma(c2, a, b);
            c3 = M::mma(c3, a, b);
            c4 = M::mma(c4, a, b);
            c5 = M::mma(c5, a, b);
            c6 = M::mma(c6, a, b);
            c7 = M::mma(c7, a, b);
        }
        i += 1;
    }
    let lane_sum = |c: [f32; 4]| c[0] + c[1] + c[2] + c[3];
    lane_sum(c0)
        + lane_sum(c1)
        + lane_sum(c2)
        + lane_sum(c3)
        + lane_sum(c4)
        + lane_sum(c5)
        + lane_sum(c6)
        + lane_sum(c7)
}

/// Where the lane's accumulator `j` goes in the `16 x 8` output, as for the BF16 MMA.
#[inline(always)]
pub(super) fn acc_coords(lane: usize, j: usize) -> (usize, usize) {
    mma_tile::acc_coords(lane, j)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_fp8_mma_is_8192_flop() {
        assert_eq!(FLOP_PER_MMA_K32, 8192);
        assert_eq!(PeakKind::E4m3.flop_per_mma(), 8192);
        assert_eq!(PeakKind::Mxf8f6f4.flop_per_mma(), 8192);
        assert_eq!(PeakKind::Bf16.flop_per_mma(), 4096);
        // 256 threads (8 warps), 10 rounds of 8 MMAs.
        assert_eq!(
            super::super::peak_flop_of(PeakKind::F8f6f4, 256, 10),
            8 * 10 * 8 * 8192
        );
    }

    #[test]
    fn form_codes_are_distinct() {
        assert_eq!(PeakKind::ALL.map(PeakKind::code), [1, 2, 3, 0]);
        assert_eq!(UE8M0_ONE.to_le_bytes(), [0x7f; 4]);
        let s = ScaleSelectors {
            byte_a: 1,
            thread_a: 1,
            byte_b: 2,
            thread_b: 3,
        };
        assert_eq!(s.packed(), Ok(0x0302_0101));
        for bad in [
            ScaleSelectors { byte_a: 4, ..s },
            ScaleSelectors { thread_a: 2, ..s },
            ScaleSelectors { byte_b: 4, ..s },
            ScaleSelectors { thread_b: 4, ..s },
        ] {
            assert!(bad.packed().is_err());
        }
    }

    /// The fragment helpers place every `(row, k)` of `A` and `(column, k)` of `B` exactly once,
    /// as PTX lays them out (checked on the host, the byte a lane holds against its formula).
    #[test]
    fn fragments_cover_each_value_once() {
        let a: Vec<u32> = (0..FP8_A_WORDS as u32).collect();
        let b: Vec<u32> = (0..FP8_B_WORDS as u32).collect();
        let mut seen_a = [false; FP8_A_WORDS];
        let mut seen_b = [false; FP8_B_WORDS];
        for lane in 0..32 {
            let (g, t) = (lane / 4, lane % 4);
            // SAFETY: lane < 32, and the slices have the tiles' lengths.
            for (i, word) in unsafe { a_fragment(&a, lane) }.into_iter().enumerate() {
                let row = g + 8 * (i % 2);
                let k0 = 4 * t + 16 * (i / 2);
                assert_eq!(word as usize, row * FP8_ROW_WORDS + k0 / 4);
                assert!(!std::mem::replace(&mut seen_a[word as usize], true));
            }
            // SAFETY: as above.
            for (i, word) in unsafe { b_fragment(&b, lane) }.into_iter().enumerate() {
                assert_eq!(word as usize, g * FP8_ROW_WORDS + (4 * t + 16 * i) / 4);
                assert!(!std::mem::replace(&mut seen_b[word as usize], true));
            }
        }
        assert!(seen_a.iter().all(|&s| s) && seen_b.iter().all(|&s| s));
        // A tile at an offset gives the fragments of the same tile at word 0.
        let (a2, b2) = (
            [vec![0; 3], a.clone()].concat(),
            [vec![0; 5], b.clone()].concat(),
        );
        for lane in 0..32 {
            // SAFETY: lane < 32, and each tile lies inside its slice.
            unsafe {
                assert_eq!(a_fragment_at(&a2, 3, lane), a_fragment(&a, lane));
                assert_eq!(b_fragment_at(&b2, 5, lane), b_fragment(&b, lane));
            }
        }
    }
}
