//! How the FP8 MMA accumulates (0.4.0 K5a): `mma_probe_fp8_accumulation` runs the plain e4m3
//! instruction, `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` (the one the W8A8 kernel
//! uses), on crafted tiles, one MMA or several chained through `C`, from a given `C`, and writes
//! the FP32 results untouched. The checks compare them with the models of
//! `torclm_reference::mma_accumulation`, whose answer fixes `--mma-accumulation` for the W8A8
//! references and how the W8A8 kernel promotes its partial sums. No engine path uses the kernel.
//!
//! One block of one warp per case. Case `i`'s `m`-th MMA reads the `A` tile at word
//! `(i · mmas + m) · FP8_A_WORDS` and the `B` tile at `(i · mmas + m) · FP8_B_WORDS`, each in
//! [`fp8`]'s layout (`16 x 32` and `8 x 32` e4m3 codes, row-major, four codes a word, the lowest
//! `k` in the lowest byte); `C` and `D` are `16 x 8` FP32 tiles, row-major, at `i · 128`.
//!
//! The kernel takes a planted fault ([`AccumulationPlant`]), as `mma_probe_fragment` does, so the
//! checks show their comparison catches a dropped MMA and an ignored `C`.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract, thread};
use torclm_gpu::GpuError;

use super::fp8::{self, E4m3, FP8_A_WORDS, FP8_B_WORDS, Fp8Mma};
use super::{FRAGMENT_THREADS, TILE_OUTPUTS, launch_error};
use crate::mma_tile::MMA_N;

/// The kernel's name.
pub const KERNEL: &str = "mma_probe_fp8_accumulation";

/// A fault planted in `mma_probe_fp8_accumulation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccumulationPlant {
    /// No fault.
    None,
    /// The last MMA of each chain of two or more skipped.
    SkipLastMma,
    /// `C` ignored: every chain starts from zero.
    IgnoreC,
}

const PLANT_NONE: u32 = 0;
const PLANT_SKIP_LAST_MMA: u32 = 1;
const PLANT_IGNORE_C: u32 = 2;

impl AccumulationPlant {
    /// The code the kernel takes.
    pub const fn code(self) -> u32 {
        match self {
            Self::None => PLANT_NONE,
            Self::SkipLastMma => PLANT_SKIP_LAST_MMA,
            Self::IgnoreC => PLANT_IGNORE_C,
        }
    }
}

#[cuda_module]
mod kernels {
    use super::*;

    /// Block `i < cases`, one warp: `d[i]` = `c[i]` plus `mmas` FP8 MMAs of case `i`'s tiles,
    /// chained through the accumulators, in order (the module documentation gives the layout).
    /// `plant` (an [`AccumulationPlant`] code) breaks it on purpose. The host checks `mmas` and
    /// `cases` are not zero, and launches `cases` blocks of one warp.
    #[kernel]
    #[launch_contract(
        domain = 1,
        block = (32, 1, 1),
        requires = (
            a.len() >= cases * mmas * 128,
            b.len() >= cases * mmas * 64,
            c.len() >= cases * 128,
            d.len() >= cases * 128
        )
    )]
    pub fn mma_probe_fp8_accumulation(
        a: &[u32],
        b: &[u32],
        c: &[f32],
        mmas: u64,
        cases: u64,
        plant: u32,
        mut d: DisjointSlice<f32>,
    ) {
        let lane = thread::threadIdx_x() as usize;
        let case = thread::blockIdx_x() as usize;
        // The whole block leaves together: no MMA is left without its warp.
        if case >= cases as usize {
            return;
        }
        let mmas = mmas as usize;
        let out = case * TILE_OUTPUTS;
        let mut acc = [0.0f32; 4];
        if plant != PLANT_IGNORE_C {
            let mut j = 0usize;
            while j < 4 {
                let (row, col) = fp8::acc_coords(lane, j);
                // SAFETY: case < cases, row < 16 and col < 8, so the index is below cases · 128
                // <= c.len() (launch contract).
                acc[j] = unsafe { *c.get_unchecked(out + row * MMA_N + col) };
                j += 1;
            }
        }
        let run = if plant == PLANT_SKIP_LAST_MMA && mmas > 1 {
            mmas - 1
        } else {
            mmas
        };
        let mut m = 0usize;
        while m < run {
            let tile = case * mmas + m;
            // SAFETY: the whole warp runs every MMA, converged (`run` is one value for the
            // block); tile < cases · mmas, so the A tile ends at or before cases · mmas ·
            // FP8_A_WORDS <= a.len() and the B tile before cases · mmas · FP8_B_WORDS <=
            // b.len() (launch contract: FP8_A_WORDS = 128, FP8_B_WORDS = 64); lane < 32.
            acc = unsafe {
                E4m3::mma(
                    acc,
                    fp8::a_fragment_at(a, tile * FP8_A_WORDS, lane),
                    fp8::b_fragment_at(b, tile * FP8_B_WORDS, lane),
                )
            };
            m += 1;
        }
        let mut j = 0usize;
        while j < 4 {
            let (row, col) = fp8::acc_coords(lane, j);
            // SAFETY: as for `c`, the index is below cases · 128 <= d.len(); the (lane, j) to
            // (row, col) map is a bijection and each block writes its own tile, so no two
            // writes share a slot.
            unsafe {
                *d.get_unchecked_mut(out + row * MMA_N + col) = acc[j];
            }
            j += 1;
        }
    }
}

/// `mma_probe_fp8_accumulation`, loaded on a device.
pub struct AccumulationKernels {
    module: kernels::LoadedModule,
}

impl AccumulationKernels {
    /// Loads the kernel compiled into this program (`cargo oxide build`, never JIT).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the module is this crate's own `#[cuda_module]`, and the artifact that
        // `cargo oxide build` embeds is compiled from exactly this source.
        let module = unsafe { kernels::load(ctx) }.map_err(|e| GpuError::KernelModule {
            detail: e.to_string(),
        })?;
        Ok(Self { module })
    }

    /// Runs `cases` chains of `mmas` FP8 MMAs (the module documentation gives the layout of `a`,
    /// `b`, `c` and `d`), with `plant` planted. Asynchronous: ordered on `stream`.
    ///
    /// Refused ([`GpuError::KernelLaunch`]), with nothing launched, when `mmas` or `cases` is
    /// zero, their product overflows, `cases` does not fit a grid, or a buffer is shorter than
    /// it needs (`a`: `128 · cases · mmas` words, `b`: `64 · cases · mmas`, `c` and `d`:
    /// `128 · cases` values).
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        stream: &CudaStream,
        a: &DeviceBuffer<u32>,
        b: &DeviceBuffer<u32>,
        c: &DeviceBuffer<f32>,
        mmas: usize,
        cases: usize,
        plant: AccumulationPlant,
        d: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let fail = |detail: String| launch_error(KERNEL, &detail);
        if mmas == 0 || cases == 0 {
            return Err(fail(format!(
                "mmas is {mmas} and cases {cases}; neither may be 0"
            )));
        }
        let blocks = u32::try_from(cases)
            .map_err(|_| fail(format!("cases is {cases}; a grid holds at most 2^32 - 1")))?;
        let tiles = cases
            .checked_mul(mmas)
            .ok_or_else(|| fail(format!("{cases} cases of {mmas} MMAs overflow")))?;
        let words = |per: usize| {
            tiles
                .checked_mul(per)
                .ok_or_else(|| fail(format!("{tiles} tiles of {per} words overflow")))
        };
        let outputs = cases
            .checked_mul(TILE_OUTPUTS)
            .ok_or_else(|| fail(format!("{cases} tiles of outputs overflow")))?;
        for (name, have, need) in [
            ("a", a.len(), words(FP8_A_WORDS)?),
            ("b", b.len(), words(FP8_B_WORDS)?),
            ("c", c.len(), outputs),
            ("d", d.len(), outputs),
        ] {
            if have < need {
                return Err(fail(format!("{name} holds {have} values; it needs {need}")));
            }
        }
        let config = LaunchConfig1D::new(blocks, FRAGMENT_THREADS, 0);
        let prepared = self
            .module
            .prepare_mma_probe_fp8_accumulation(config)
            .map_err(|e| fail(e.to_string()))?;
        crate::launches::record();
        self.module
            .mma_probe_fp8_accumulation(
                stream,
                &prepared,
                a,
                b,
                c,
                mmas as u64,
                cases as u64,
                plant.code(),
                d,
            )
            .map_err(|e| fail(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plant_codes_are_distinct() {
        let codes = [
            AccumulationPlant::None,
            AccumulationPlant::SkipLastMma,
            AccumulationPlant::IgnoreC,
        ]
        .map(AccumulationPlant::code);
        assert_eq!(codes, [0, 1, 2]);
        assert_eq!((FP8_A_WORDS, FP8_B_WORDS, TILE_OUTPUTS), (128, 64, 128));
    }
}
