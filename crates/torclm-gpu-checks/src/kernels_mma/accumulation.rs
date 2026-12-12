//! Checks of `mma_probe_fp8_accumulation` (0.4.0 K5a): how the plain FP8 MMA
//! (`mma.sync … m16n8k32 … f32.e4m3.e4m3.f32`) accumulates.
//!
//! - `mma_probe_fp8_accumulation_exact`: four chained MMAs of integers, held to the exact sums
//!   with a bound of zero; then the two planted faults (the last MMA skipped, `C` ignored) fail
//!   exactly where the CPU model of each fault moves an output, and nowhere else.
//! - `mma_probe_fp8_accumulation`: the crafted cases of `torclm_reference::mma_accumulation`, and
//!   the one model of the W8A8 references that explains every output, printed as
//!   `INFO mma_probe_fp8_accumulation accumulation <model>` in `oracle/generate.py`'s spelling
//!   (`truncated:26` on the GB10).
//!   The check fails when no model, or more than one, explains them all. Then the `INFO bench`
//!   line.
//! - `mma_probe_fp8_accumulation_refusals`: what the launcher refuses, with nothing launched.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::launches;
use torclm_kernels::mma_probe::TILE_OUTPUTS;
use torclm_kernels::mma_probe::accumulation::{AccumulationKernels, AccumulationPlant, KERNEL};
use torclm_kernels::mma_probe::fp8::{FP8_A_WORDS, FP8_B_WORDS, FP8_MMA_K};
use torclm_reference::mma_accumulation::{
    self as model, Accumulation, AccumulationCase, COLS, ROWS,
};

use crate::kernels_rows::text;
use crate::kit::{expect_pass, expect_planted_only, time_median};

fn load(gpu: &Gpu) -> Result<AccumulationKernels, String> {
    AccumulationKernels::load(gpu.context()).map_err(text)
}

/// The tiles of `rows x k` codes (`k = 32 mmas`), MMA by MMA: each `rows x 32` tile row-major,
/// four codes a word, the lowest `k` in the lowest byte.
fn tiles(codes: &[u8], rows: usize, mmas: usize) -> Vec<u32> {
    let k = mmas * FP8_MMA_K;
    let mut words = Vec::with_capacity(rows * k / 4);
    for m in 0..mmas {
        for r in 0..rows {
            let row = &codes[r * k + m * FP8_MMA_K..r * k + (m + 1) * FP8_MMA_K];
            words.extend(
                row.chunks(4)
                    .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])),
            );
        }
    }
    words
}

/// The device buffers of `cases` (all with the same number of MMAs), and a zeroed `d`.
struct Inputs {
    a: DeviceBuffer<u32>,
    b: DeviceBuffer<u32>,
    c: DeviceBuffer<f32>,
    d: DeviceBuffer<f32>,
    mmas: usize,
    cases: usize,
}

fn inputs(gpu: &Gpu, cases: &[&AccumulationCase]) -> Result<Inputs, String> {
    let mmas = cases[0].mmas;
    if cases.iter().any(|c| c.mmas != mmas) {
        return Err("one launch runs cases of one chain length".into());
    }
    let a: Vec<u32> = cases.iter().flat_map(|c| tiles(&c.a, ROWS, mmas)).collect();
    let b: Vec<u32> = cases.iter().flat_map(|c| tiles(&c.b, COLS, mmas)).collect();
    let c: Vec<f32> = cases.iter().flat_map(|c| c.c.iter().copied()).collect();
    let s = gpu.stream();
    let inputs = Inputs {
        a: DeviceBuffer::from_host(s, &a).map_err(text)?,
        b: DeviceBuffer::from_host(s, &b).map_err(text)?,
        c: DeviceBuffer::from_host(s, &c).map_err(text)?,
        d: DeviceBuffer::<f32>::zeroed(s, cases.len() * TILE_OUTPUTS).map_err(text)?,
        mmas,
        cases: cases.len(),
    };
    s.synchronize().map_err(text)?;
    Ok(inputs)
}

/// Runs the probe on `x` with `plant` and returns `d`.
fn run(
    gpu: &Gpu,
    kernels: &AccumulationKernels,
    x: &mut Inputs,
    plant: AccumulationPlant,
) -> Result<Vec<f32>, String> {
    let s = gpu.stream();
    kernels
        .run(s, &x.a, &x.b, &x.c, x.mmas, x.cases, plant, &mut x.d)
        .map_err(text)?;
    let d = x.d.to_host_vec(s).map_err(text)?;
    s.synchronize().map_err(text)?;
    Ok(d)
}

/// The probe's outputs: the one-MMA cases in one launch, the chained ones in another, in the
/// order of `cases`.
fn observe(
    gpu: &Gpu,
    kernels: &AccumulationKernels,
    cases: &[AccumulationCase],
) -> Result<Vec<f32>, String> {
    if cases.iter().any(|c| c.mmas != 1 && c.mmas != 4) {
        return Err("the cases chain one or four MMAs".into());
    }
    let mut observed = vec![0.0f32; cases.len() * TILE_OUTPUTS];
    for mmas in [1, 4] {
        let index: Vec<usize> = (0..cases.len())
            .filter(|&i| cases[i].mmas == mmas)
            .collect();
        let group: Vec<&AccumulationCase> = index.iter().map(|&i| &cases[i]).collect();
        let got = run(
            gpu,
            kernels,
            &mut inputs(gpu, &group)?,
            AccumulationPlant::None,
        )?;
        for (n, &i) in index.iter().enumerate() {
            observed[i * TILE_OUTPUTS..(i + 1) * TILE_OUTPUTS]
                .copy_from_slice(&got[n * TILE_OUTPUTS..(n + 1) * TILE_OUTPUTS]);
        }
    }
    Ok(observed)
}

pub(super) fn mma_probe_fp8_accumulation_exact(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let case = model::exact_case();
    let mut x = inputs(gpu, &[&case])?;
    let want = case.exact(case.mmas, true);
    let wide = |v: Vec<f32>| v.into_iter().map(f64::from).collect::<Vec<f64>>();
    let what = "mma_probe_fp8_accumulation, integers, four chained MMAs";
    let got = wide(run(gpu, &kernels, &mut x, AccumulationPlant::None)?);
    expect_pass(what, &got, &want, &|_| 0.0)?;
    for (plant, faulty) in [
        (
            AccumulationPlant::SkipLastMma,
            case.exact(case.mmas - 1, true),
        ),
        (AccumulationPlant::IgnoreC, case.exact(case.mmas, false)),
    ] {
        let got = wide(run(gpu, &kernels, &mut x, plant)?);
        // The fault's own outputs must be what the CPU model of the fault gives, and the
        // comparison with the correct sums must fail exactly where the fault moves them.
        expect_pass(
            &format!("{what}, {plant:?}, against its model"),
            &got,
            &faulty,
            &|_| 0.0,
        )?;
        expect_planted_only(&format!("{what}, {plant:?}"), &got, &want, &|_| 0.0, &|i| {
            faulty[i] != want[i]
        })?;
    }
    Ok(())
}

pub(super) fn mma_probe_fp8_accumulation(gpu: &Gpu, scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let cases = model::cases();
    let observed = observe(gpu, &kernels, &cases)?;
    // The raw outputs, for a reading the models here do not cover: one line per case, its name
    // then the 128 FP32 bit patterns, row-major.
    let raw: String = cases
        .iter()
        .zip(observed.chunks(TILE_OUTPUTS))
        .map(|(case, tile)| {
            let bits: Vec<String> = tile
                .iter()
                .map(|v| format!("{:08x}", v.to_bits()))
                .collect();
            format!("{}\t{}\n", case.name, bits.join(" "))
        })
        .collect();
    let file = scratch.join("mma_probe_fp8_accumulation.observed.txt");
    std::fs::write(&file, raw).map_err(|e| format!("{}: {e}", file.display()))?;
    if let Some(i) = observed.iter().position(|v| !v.is_finite()) {
        return Err(format!("output {i} is {}", observed[i]));
    }
    let found = model::classify(&cases, &observed);
    for candidate in [
        Accumulation::Wider,
        Accumulation::Fp32Rn,
        Accumulation::Narrower { kept_bits: 23 },
        Accumulation::Truncated { bits: 26 },
    ] {
        let fit = model::fit(&cases, &observed, candidate);
        println!(
            "INFO mma_probe_fp8_accumulation: {} misses {} of {} outputs{}",
            fit.name,
            fit.mismatches,
            observed.len(),
            fit.first
                .map_or(String::new(), |f| format!(" (first: {f})"))
        );
    }
    let found = match found {
        Ok(found) => found,
        Err(e) => {
            let others = model::diagnose(&cases, &observed);
            println!(
                "INFO mma_probe_fp8_accumulation: outside the references' models, {}",
                if others.is_empty() {
                    "none of the wider family fits either".to_string()
                } else {
                    format!("these fit: {}", others.join("; "))
                }
            );
            return Err(e);
        }
    };
    println!(
        "INFO mma_probe_fp8_accumulation: {} cases ({} outputs), one model of {} explains every \
         output bit for bit",
        cases.len(),
        observed.len(),
        Accumulation::candidates().len()
    );
    println!("INFO mma_probe_fp8_accumulation accumulation {found}");

    let mut x = inputs(
        gpu,
        &cases.iter().filter(|c| c.mmas == 4).collect::<Vec<_>>(),
    )?;
    let s = gpu.stream();
    let micros = time_median(gpu, KERNEL, &mut || {
        kernels.run(
            s,
            &x.a,
            &x.b,
            &x.c,
            x.mmas,
            x.cases,
            AccumulationPlant::None,
            &mut x.d,
        )
    })?;
    println!(
        "INFO bench {KERNEL}: {micros:.1} µs for {} chains of 4 MMAs, one warp each (a probe: \
         the launch, not the tensor cores)",
        x.cases
    );
    Ok(())
}

/// One call, a fragment of the reason it must be refused for, and its result.
type Outcome = (&'static str, &'static str, Result<(), GpuError>);

pub(super) fn mma_probe_fp8_accumulation_refusals(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    let kernels = load(gpu)?;
    let s = gpu.stream();
    let words = |n: usize| DeviceBuffer::<u32>::zeroed(s, n).map_err(text);
    let values = |n: usize| DeviceBuffer::from_host(s, &vec![7.0f32; n]).map_err(text);
    // Two cases of two MMAs.
    let (a, b, c) = (
        words(4 * FP8_A_WORDS)?,
        words(4 * FP8_B_WORDS)?,
        values(256)?,
    );
    let (short_a, short_b, short_c) = (
        words(4 * FP8_A_WORDS - 1)?,
        words(4 * FP8_B_WORDS - 1)?,
        values(255)?,
    );
    let mut d = values(256)?;
    let mut short_d = values(255)?;
    s.synchronize().map_err(text)?;
    let before = launches::count();
    let none = AccumulationPlant::None;
    let k = &kernels;
    let outcomes: Vec<Outcome> = vec![
        (
            "mmas 0",
            "neither may be 0",
            k.run(s, &a, &b, &c, 0, 2, none, &mut d),
        ),
        (
            "cases 0",
            "neither may be 0",
            k.run(s, &a, &b, &c, 2, 0, none, &mut d),
        ),
        (
            "a grid too large",
            "a grid holds",
            k.run(s, &a, &b, &c, 1, 1 << 32, none, &mut d),
        ),
        (
            "overflow",
            "overflow",
            k.run(s, &a, &b, &c, usize::MAX, 2, none, &mut d),
        ),
        (
            "short a",
            "a holds",
            k.run(s, &short_a, &b, &c, 2, 2, none, &mut d),
        ),
        (
            "short b",
            "b holds",
            k.run(s, &a, &short_b, &c, 2, 2, none, &mut d),
        ),
        (
            "short c",
            "c holds",
            k.run(s, &a, &b, &short_c, 2, 2, none, &mut d),
        ),
        (
            "short d",
            "d holds",
            k.run(s, &a, &b, &c, 2, 2, none, &mut short_d),
        ),
        (
            "three MMAs",
            "a holds",
            k.run(s, &a, &b, &c, 3, 2, none, &mut d),
        ),
    ];
    for (what, reason, result) in &outcomes {
        match result {
            Err(GpuError::KernelLaunch { detail, .. }) if detail.contains(reason) => {}
            other => {
                return Err(format!(
                    "{what} was not refused with KernelLaunch for \"{reason}\": {other:?}"
                ));
            }
        }
    }
    if launches::count() != before {
        return Err("a refused call launched".into());
    }
    let d_host = d.to_host_vec(s).map_err(text)?;
    s.synchronize().map_err(text)?;
    if d_host.iter().any(|&v| v != 7.0) {
        return Err("the output changed after the refused calls".into());
    }
    println!(
        "INFO {KERNEL} refusals: {} calls refused, none launched",
        outcomes.len()
    );
    // A valid launch still runs: zero codes give `C` back.
    k.run(s, &a, &b, &c, 2, 2, none, &mut d).map_err(text)?;
    let d_host = d.to_host_vec(s).map_err(text)?;
    s.synchronize().map_err(text)?;
    if d_host.iter().any(|&v| v != 7.0) {
        return Err("zero tiles did not give C back".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use torclm_kernels::mma_probe::fp8::FP8_ROW_WORDS;

    use super::*;

    #[test]
    fn tiles_follow_the_fragment_layout() {
        // Two MMAs of a 2-row source: code (r, j) = 64 r + j.
        let k = 2 * FP8_MMA_K;
        let codes: Vec<u8> = (0..2 * k).map(|i| (64 * (i / k) + i % k) as u8).collect();
        let words = tiles(&codes, 2, 2);
        assert_eq!(words.len(), 2 * 2 * FP8_ROW_WORDS);
        // MMA 0, row 0, k 0-3; MMA 0, row 1, k 0-3; MMA 1, row 0, k 32-35.
        assert_eq!(words[0], u32::from_le_bytes([0, 1, 2, 3]));
        assert_eq!(words[FP8_ROW_WORDS], u32::from_le_bytes([64, 65, 66, 67]));
        assert_eq!(
            words[2 * FP8_ROW_WORDS],
            u32::from_le_bytes([32, 33, 34, 35])
        );
        assert_eq!(FP8_A_WORDS, ROWS * FP8_ROW_WORDS);
        assert_eq!(FP8_B_WORDS, COLS * FP8_ROW_WORDS);
    }
}
