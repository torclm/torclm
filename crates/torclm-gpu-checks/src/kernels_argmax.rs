//! The kit of the greedy choice on the device (`torclm_kernels::argmax`, 0.7.0): every word the
//! kernels write against the readable reference (`argmax::reference`, the host's rule), bit for
//! bit (bound zero: selection does no arithmetic). Rows of the served vocabulary (151,936) and
//! the block's edges; ties planted at both ends of a row, rows of equal values, signed zeros;
//! NaN and infinities flagged at their first index as the host refuses them; the exact-input
//! case (small integers, many ties); a planted fault (rows read one row off) the same
//! comparison must catch; refusals with nothing launched; an `INFO bench` line.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::Bf16;
use torclm_kernels::argmax::{ArgmaxKernels, NOT_FINITE, reference};

use crate::checks::Check;
use crate::kernels_rows::{ceiling_gb_s, text, upload_ids};
use crate::kit::{bench, splitmix};

/// The served vocabulary.
const VOCAB: usize = 151_936;

/// Every check of the greedy choice, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        ("argmax_matches_reference", matches_reference),
        ("argmax_flags_non_finite", flags_non_finite),
        ("argmax_exact_input", exact_input),
        ("argmax_planted_row_off_by_one", planted_row_off_by_one),
        ("argmax_refusals", refusals),
        ("argmax_bench", argmax_bench),
    ]
}

/// `rows` rows of `vocab` random BF16 values in [-16, 16), from `seed`, each with ties planted:
/// the row's largest value copied to a later index, sometimes at the very end, and an equal
/// value placed before it in one row of three.
fn rows_with_ties(seed: u64, rows: usize, vocab: usize) -> Vec<f32> {
    let mut state = seed;
    let mut x: Vec<f32> = (0..rows * vocab)
        .map(|_| {
            let r = splitmix(&mut state);
            Bf16::from_f32((r % 8192) as f32 / 256.0 - 16.0).to_f32()
        })
        .collect();
    for (r, row) in x.chunks_mut(vocab).enumerate() {
        let best = reference(row) as usize;
        let later = if r % 2 == 0 {
            vocab - 1
        } else {
            best + (vocab - best) / 2
        };
        row[later] = row[best];
        if r % 3 == 0 && best > 0 {
            // The same value earlier still: the choice moves to it.
            row[best / 2] = row[best];
        }
        if r % 5 == 4 {
            row.fill(row[0]);
        }
    }
    x
}

fn bf16_rows(x: &[f32]) -> Vec<Bf16> {
    x.iter().map(|&v| Bf16::from_f32(v)).collect()
}

/// The kernels' words for `rows` rows of `x` (BF16 when `bf16`, else FP32).
fn words(
    gpu: &Gpu,
    k: &ArgmaxKernels,
    x: &[f32],
    rows: usize,
    vocab: usize,
    bf16: bool,
) -> Result<Vec<u32>, String> {
    let s = gpu.stream();
    let mut out =
        DeviceBuffer::<u32>::from_host(s, &vec![0xdead_beef; rows.max(1)]).map_err(text)?;
    if bf16 {
        let dx = DeviceBuffer::from_host(s, &bf16_rows(x)).map_err(text)?;
        k.argmax_rows(s, &dx, rows, vocab, &mut out).map_err(text)?;
    } else {
        let dx = DeviceBuffer::from_host(s, x).map_err(text)?;
        k.argmax_rows_f32(s, &dx, rows, vocab, &mut out)
            .map_err(text)?;
    }
    let host = out.to_host_vec(s).map_err(text)?;
    s.synchronize().map_err(text)?;
    Ok(host[..rows].to_vec())
}

/// Compares the words of `x` with the reference's, naming the first row that differs.
fn compare(
    gpu: &Gpu,
    k: &ArgmaxKernels,
    x: &[f32],
    (rows, vocab): (usize, usize),
    label: &str,
) -> Result<(), String> {
    for bf16 in [true, false] {
        let got = words(gpu, k, x, rows, vocab, bf16)?;
        // The reference over the values the kernel reads (BF16 rounds `f32::MAX` up to an
        // infinity, for one).
        let read: Vec<f32> = if bf16 {
            bf16_rows(x).iter().map(|v| v.to_f32()).collect()
        } else {
            x.to_vec()
        };
        let want: Vec<u32> = read.chunks(vocab).map(reference).collect();
        if let Some(r) = (0..rows).find(|&r| got[r] != want[r]) {
            return Err(format!(
                "{label} ({}): row {r} is {:#x}, the reference {:#x}",
                if bf16 { "BF16" } else { "FP32" },
                got[r],
                want[r]
            ));
        }
    }
    Ok(())
}

fn matches_reference(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = ArgmaxKernels::load(gpu.context()).map_err(text)?;
    let mut cases = 0;
    for (rows, vocab) in [
        (1, VOCAB),
        (5, VOCAB),
        (16, VOCAB),
        (64, VOCAB),
        (3, 1),
        (3, 2),
        (4, 1023),
        (4, 1024),
        (4, 1025),
        (2, 32_000),
    ] {
        let x = rows_with_ties(rows as u64 * 7 + vocab as u64, rows, vocab);
        compare(gpu, &k, &x, (rows, vocab), &format!("{rows} x {vocab}"))?;
        cases += 1;
    }
    // Signed zeros and the extremes.
    let edges = [
        0.0f32,
        -0.0,
        f32::MAX,
        f32::MAX,
        -f32::MAX,
        1.0e-38,
        -0.0,
        0.0,
    ];
    compare(gpu, &k, &edges, (2, 4), "signed zeros and extremes")?;
    println!(
        "INFO argmax_matches_reference: {} shapes, BF16 and FP32, bit for bit",
        cases + 1
    );
    Ok(())
}

fn flags_non_finite(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = ArgmaxKernels::load(gpu.context()).map_err(text)?;
    let rows = 6;
    let mut x = rows_with_ties(41, rows, VOCAB);
    // Row 0 a NaN where the best would be; row 1 an infinity late and a NaN early; row 2 a
    // negative infinity first; row 3 a NaN last; row 4 two NaNs; row 5 finite.
    let best = reference(&x[..VOCAB]) as usize;
    x[best] = f32::NAN;
    x[VOCAB + 150_000] = f32::INFINITY;
    x[VOCAB + 17] = f32::NAN;
    x[2 * VOCAB] = f32::NEG_INFINITY;
    x[4 * VOCAB - 1] = f32::NAN;
    x[4 * VOCAB + 1025] = f32::NAN;
    x[4 * VOCAB + 1024] = f32::NAN;
    compare(gpu, &k, &x, (rows, VOCAB), "non-finite rows")?;
    let got = words(gpu, &k, &x, rows, VOCAB, true)?;
    let want = [
        NOT_FINITE | best as u32,
        NOT_FINITE | 17,
        NOT_FINITE,
        NOT_FINITE | (VOCAB as u32 - 1),
        NOT_FINITE | 1024,
    ];
    if got[..5] != want || got[5] & NOT_FINITE != 0 {
        return Err(format!(
            "flags {got:x?}, expected {want:x?} and a finite row"
        ));
    }
    println!("INFO argmax_flags_non_finite: NaN and infinities flagged at their first index");
    Ok(())
}

fn exact_input(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = ArgmaxKernels::load(gpu.context()).map_err(text)?;
    let rows = 16;
    let mut state = 99u64;
    // Integers in [-8, 8]: every row full of ties.
    let x: Vec<f32> = (0..rows * VOCAB)
        .map(|_| (splitmix(&mut state) % 17) as f32 - 8.0)
        .collect();
    compare(gpu, &k, &x, (rows, VOCAB), "small integers")?;
    println!("INFO argmax_exact_input: 16 rows of small integers, ties to the lowest id");
    Ok(())
}

/// The planted fault: the kernels read each row one row off (the input passed from its second
/// row). The comparison with the reference must fail at row 0.
fn planted_row_off_by_one(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = ArgmaxKernels::load(gpu.context()).map_err(text)?;
    let rows = 4;
    let x = rows_with_ties(5, rows + 1, VOCAB);
    let shifted = &x[VOCAB..];
    let got = words(gpu, &k, shifted, rows, VOCAB, true)?;
    let want: Vec<u32> = x.chunks(VOCAB).take(rows).map(reference).collect();
    match (0..rows).find(|&r| got[r] != want[r]) {
        Some(r) => {
            println!("INFO argmax_planted_row_off_by_one: caught at row {r}");
            Ok(())
        }
        None => Err("rows read one row off gave the reference's words: no power".to_string()),
    }
}

fn refusals(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    fn refused(what: &str, result: Result<(), GpuError>) -> Result<(), String> {
        match result {
            Err(GpuError::KernelLaunch { .. }) => Ok(()),
            Err(other) => Err(format!("{what}: wrong error: {other}")),
            Ok(()) => Err(format!("{what}: was accepted")),
        }
    }
    let k = ArgmaxKernels::load(gpu.context()).map_err(text)?;
    let s = gpu.stream();
    let x = DeviceBuffer::from_host(s, &bf16_rows(&[1.0; 20])).map_err(text)?;
    let xf = DeviceBuffer::from_host(s, &[1.0f32; 20]).map_err(text)?;
    let mut out = upload_ids(gpu, &[0, 0])?;
    let mut short = upload_ids(gpu, &[0])?;
    let before = torclm_kernels::launches::count();
    refused("x too short", k.argmax_rows(s, &x, 3, 7, &mut out))?;
    refused("out too short", k.argmax_rows(s, &x, 2, 10, &mut short))?;
    refused("a row of 0 values", k.argmax_rows(s, &x, 1, 0, &mut out))?;
    refused(
        "a row of 2^31 values",
        k.argmax_rows(s, &x, 1, NOT_FINITE as usize, &mut out),
    )?;
    refused(
        "FP32, x too short",
        k.argmax_rows_f32(s, &xf, 3, 7, &mut out),
    )?;
    refused(
        "FP32, out too short",
        k.argmax_rows_f32(s, &xf, 2, 10, &mut short),
    )?;
    if torclm_kernels::launches::count() != before {
        return Err("a refused launch launched".to_string());
    }
    k.argmax_rows(s, &x, 0, 10, &mut out)
        .map_err(|e| format!("no rows was refused: {e}"))?;
    if torclm_kernels::launches::count() != before {
        return Err("no rows launched a kernel".to_string());
    }
    k.argmax_rows(s, &x, 2, 10, &mut out)
        .map_err(|e| format!("exact sizes were refused: {e}"))?;
    s.synchronize().map_err(text)?;
    Ok(())
}

/// Bytes read: the logit rows once. The decode step's 1 row, a verify step's 16 and the
/// workspace's 64.
fn argmax_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = ArgmaxKernels::load(gpu.context()).map_err(text)?;
    let ceiling = ceiling_gb_s(gpu)?;
    let x = rows_with_ties(3, 64, VOCAB);
    let dx = DeviceBuffer::from_host(gpu.stream(), &bf16_rows(&x)).map_err(text)?;
    let mut out = upload_ids(gpu, &[0; 64])?;
    for rows in [1, 8, 16, 64] {
        bench(
            gpu,
            &format!("argmax_rows {rows} x {VOCAB}"),
            (rows * VOCAB * 2) as u64,
            0,
            ceiling,
            &mut || k.argmax_rows(gpu.stream(), &dx, rows, VOCAB, &mut out),
        )?;
    }
    Ok(())
}
