//! Checks of the embedding gather and the residual add.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::Bf16;
use torclm_kernels::add::AddKernels;
use torclm_kernels::embed::EmbedKernels;
use torclm_reference::compare::bounds;
use torclm_reference::{bf16, ops};

use super::{ceiling_gb_s, text, upload_ids, zeroed};
use crate::kit::{
    bench, download, expect_pass, expect_planted, random_bf16, small_integers, splitmix, upload,
};

// ---- embed ----------------------------------------------------------------------------------

/// The vocabulary of the served model, and its hidden width.
const VOCAB: usize = 151_936;
const HIDDEN: usize = 4096;

/// Bits of the table value at (`row`, `col`): well mixed, and always a finite BF16 value (the
/// exponent's top bit is cleared), so any gather bug changes a value the comparator can see.
fn table_bits(row: usize, col: usize, width: usize) -> u16 {
    let mut state = ((row * width + col) as u64).wrapping_mul(0x2545_F491_4F6C_DD1D);
    (splitmix(&mut state) >> 48) as u16 & !0x4000
}

fn table_row(row: usize, width: usize) -> Vec<f64> {
    (0..width)
        .map(|c| f64::from(Bf16::from_bits(table_bits(row, c, width)).to_f32()))
        .collect()
}

/// A table of `rows` rows of `width` values on the device (the host copy is dropped).
fn upload_table(gpu: &Gpu, rows: usize, width: usize) -> Result<DeviceBuffer<Bf16>, String> {
    let host: Vec<Bf16> = (0..rows * width)
        .map(|i| Bf16::from_bits(table_bits(i / width, i % width, width)))
        .collect();
    let buffer = DeviceBuffer::from_host(gpu.stream(), &host).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(buffer)
}

/// `rows` ids below `vocab`: the first is the last row of the table, from two rows on the last
/// is 0 (both ends of the id range), and from four rows on rows 1 and 2 name the same id (a
/// repeat).
fn make_ids(rows: usize, vocab: usize, seed: u64) -> Vec<u32> {
    let mut state = seed;
    let mut ids: Vec<u32> = (0..rows)
        .map(|_| (splitmix(&mut state) % vocab as u64) as u32)
        .collect();
    ids[0] = (vocab - 1) as u32;
    if rows >= 4 {
        ids[2] = ids[1];
    }
    if rows >= 2 {
        ids[rows - 1] = 0;
    }
    ids
}

/// The reference gather for a table made by [`table_bits`]: `ops::embed` over the rows the ids
/// name (the table itself would be 5 GB of float64), with the ids renumbered to match.
fn reference_embed(ids: &[u32], width: usize) -> Vec<f64> {
    let mut used: Vec<u32> = ids.to_vec();
    used.sort_unstable();
    used.dedup();
    let rows: Vec<f64> = used
        .iter()
        .flat_map(|&id| table_row(id as usize, width))
        .collect();
    let renumbered: Vec<u32> = ids
        .iter()
        .map(|id| used.binary_search(id).expect("an id of the list") as u32)
        .collect();
    ops::embed(&rows, width, &renumbered)
}

pub(super) fn embed_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = EmbedKernels::load(gpu.context()).map_err(text)?;
    let stream = gpu.stream();
    let table = upload_table(gpu, VOCAB, HIDDEN)?;
    // One id at each end of the table, then 17 and 1143 rows that hold both ends and a repeat.
    let cases = [
        vec![(VOCAB - 1) as u32],
        vec![0],
        make_ids(17, VOCAB, 1),
        make_ids(1143, VOCAB, 2),
    ];
    for ids in &cases {
        let device_ids = upload_ids(gpu, ids)?;
        let mut out = zeroed(gpu, ids.len() * HIDDEN)?;
        kernels
            .gather_rows(stream, &table, HIDDEN, VOCAB, &device_ids, &mut out)
            .map_err(text)?;
        let got = download(gpu, &out)?;
        let want = reference_embed(ids, HIDDEN);
        expect_pass(&format!("embed {} rows", ids.len()), &got, &want, &|_| {
            bounds::exact()
        })?;
    }

    // The planted fault, on a small table: one value of the table is changed after the reference
    // was made. The comparator's first mismatch must be that column of the first row using that
    // id, and every row using the id must differ at that column (checked below).
    const ROWS: usize = 64;
    const FAULTY_ID: u32 = 5;
    const COLUMN: usize = 1234;
    let ids = [FAULTY_ID, 9, FAULTY_ID, 63, 0, FAULTY_ID];
    let want = reference_embed(&ids, HIDDEN);
    let mut host: Vec<Bf16> = (0..ROWS * HIDDEN)
        .map(|i| Bf16::from_bits(table_bits(i / HIDDEN, i % HIDDEN, HIDDEN)))
        .collect();
    let at = FAULTY_ID as usize * HIDDEN + COLUMN;
    host[at] = Bf16::from_bits(host[at].to_bits() ^ 0x0100);
    let faulty = DeviceBuffer::from_host(stream, &host).map_err(text)?;
    stream.synchronize().map_err(text)?;
    let mut out = zeroed(gpu, ids.len() * HIDDEN)?;
    kernels
        .gather_rows(
            stream,
            &faulty,
            HIDDEN,
            ROWS,
            &upload_ids(gpu, &ids)?,
            &mut out,
        )
        .map_err(text)?;
    let got = download(gpu, &out)?;
    expect_planted(
        "embed planted table value",
        &got,
        &want,
        &|_| bounds::exact(),
        &|i| i % HIDDEN == COLUMN && ids[i / HIDDEN] == FAULTY_ID,
    )?;
    for (r, _) in ids.iter().enumerate().filter(|&(_, &id)| id == FAULTY_ID) {
        if got[r * HIDDEN + COLUMN] == want[r * HIDDEN + COLUMN] {
            return Err(format!(
                "embed planted table value: row {r} uses the id and did not differ"
            ));
        }
    }
    Ok(())
}

pub(super) fn embed_out_of_range_id_writes_nothing(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    const WIDTH: usize = 128;
    let kernels = EmbedKernels::load(gpu.context()).map_err(text)?;
    let table = upload_table(gpu, VOCAB, WIDTH)?;
    // The id equal to the row count, one far past it, and valid ids between them.
    let ids = [5, VOCAB as u32, 7, u32::MAX, (VOCAB - 1) as u32];
    let sentinel = random_bf16(9, ids.len() * WIDTH, 100.0);
    let mut out = upload(gpu, &sentinel)?;
    kernels
        .gather_rows(
            gpu.stream(),
            &table,
            WIDTH,
            VOCAB,
            &upload_ids(gpu, &ids)?,
            &mut out,
        )
        .map_err(text)?;
    // The rows of valid ids are the gather; the others are exactly what they were.
    let mut want = sentinel;
    for (r, &id) in ids.iter().enumerate() {
        if (id as usize) < VOCAB {
            want[r * WIDTH..][..WIDTH].copy_from_slice(&table_row(id as usize, WIDTH));
        }
    }
    expect_pass(
        "embed with ids out of range",
        &download(gpu, &out)?,
        &want,
        &|_| bounds::exact(),
    )?;
    Ok(())
}

// ---- add ------------------------------------------------------------------------------------

pub(super) fn add_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = AddKernels::load(gpu.context()).map_err(text)?;
    let stream = gpu.stream();
    let run = |a: &[f64], b: &[f64]| -> Result<Vec<f64>, String> {
        let mut out = zeroed(gpu, a.len())?;
        kernels
            .add(
                stream,
                &upload(gpu, a)?,
                &upload(gpu, b)?,
                &mut out,
                a.len(),
            )
            .map_err(text)?;
        download(gpu, &out)
    };
    for rows in [1, 17, 1143] {
        let n = rows * 4096;
        let a = random_bf16(10 + rows as u64, n, 8.0);
        let mut b = random_bf16(20 + rows as u64, n, 8.0);
        // Edge pairs: exact cancellation, and an addend too small to move the sum.
        for i in 0..64 {
            b[i] = -a[i];
            b[64 + i] = bf16::round(a[64 + i] * 2f64.powi(-12));
        }
        let want = ops::add(&a, &b);
        expect_pass(&format!("add n = {n}"), &run(&a, &b)?, &want, &|i| {
            bounds::add(want[i])
        })?;
    }
    // The exact-input case: integer sums, which FP32 holds exactly; BF16 rounding is the only
    // rounding left, and it is the same in the kernel and the reference.
    let n = 4096 * 17;
    let a = small_integers(30, n, 256);
    let b = small_integers(31, n, 256);
    let want = ops::add(&a, &b);
    expect_pass("add exact inputs", &run(&a, &b)?, &want, &|_| {
        bounds::exact()
    })?;
    // The planted fault: one `a` value moved by 16.
    const PLANTED: usize = 12_345;
    let a = random_bf16(40, n, 8.0);
    let b = random_bf16(41, n, 8.0);
    let want = ops::add(&a, &b);
    let mut faulty = a.clone();
    faulty[PLANTED] = bf16::round(a[PLANTED] + 16.0);
    expect_planted(
        "add planted value",
        &run(&faulty, &b)?,
        &want,
        &|i| bounds::add(want[i]),
        &|i| i == PLANTED,
    )
}

/// Bytes moved: the gathered values read and written. A gather does no arithmetic (0 FLOP).
pub(super) fn embed_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let rows = 4096;
    let kernels = EmbedKernels::load(gpu.context()).map_err(text)?;
    let table = upload_table(gpu, VOCAB, HIDDEN)?;
    let ids = upload_ids(gpu, &make_ids(rows, VOCAB, 3))?;
    let mut out = zeroed(gpu, rows * HIDDEN)?;
    let bytes = 2 * (rows * HIDDEN * 2) as u64;
    bench(
        "embed_gather_rows 4096 x 4096",
        bytes,
        0,
        ceiling_gb_s(gpu)?,
        &mut || {
            kernels.gather_rows(gpu.stream(), &table, HIDDEN, VOCAB, &ids, &mut out)?;
            gpu.stream()
                .synchronize()
                .map_err(GpuError::driver("waiting for a benchmark run"))
        },
    )
}

/// Bytes moved: two inputs read, one output written. One FP32 addition per element.
pub(super) fn add_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let n = 4096 * 4096;
    let kernels = AddKernels::load(gpu.context()).map_err(text)?;
    let a = upload(gpu, &random_bf16(1, n, 8.0))?;
    let b = upload(gpu, &random_bf16(2, n, 8.0))?;
    let mut out = zeroed(gpu, n)?;
    bench(
        "add_apply 4096 x 4096",
        3 * 2 * n as u64,
        n as u64,
        ceiling_gb_s(gpu)?,
        &mut || {
            kernels.add(gpu.stream(), &a, &b, &mut out, n)?;
            gpu.stream()
                .synchronize()
                .map_err(GpuError::driver("waiting for a benchmark run"))
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_embedding_reference_takes_only_the_rows_it_needs() {
        let ids = [7, 3, 7, 0];
        let got = reference_embed(&ids, 4);
        let want: Vec<f64> = ids
            .iter()
            .flat_map(|&id| table_row(id as usize, 4))
            .collect();
        assert_eq!(got, want);
        assert!(got.iter().all(|v| v.is_finite() && bf16::is_exact(*v)));
    }
}
