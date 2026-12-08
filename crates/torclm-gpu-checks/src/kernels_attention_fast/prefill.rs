//! The prefill kernels against the float64 reference, and their chunk-start invariance: the
//! tiled kernel's checks, which the tensor-core kernel's (`mma.rs`) run too.

use std::path::Path;

use torclm_gpu::Gpu;

use super::{Kind, Launch, Pool, Request, first_difference, run, run_paged, want_of};
use crate::kernels_attention::{HEAD_DIM, HEADS, report_fp32_part};
use crate::kernels_rows::text;
use crate::kit::{expect_pass, expect_planted};

/// The pool of the prefill checks: 1,024 blocks (16,384 slots).
pub(super) const BLOCKS: usize = 1024;
/// The prompt the chunks are cut from.
pub(super) const PROMPT: usize = 1207;
/// Values of one row of the output.
const ROW: usize = HEADS * HEAD_DIM;

/// The rows `first..first + rows` of `prompt` as a request of their own (same table, same
/// queries): a chunk of the prompt.
pub(super) fn chunk(prompt: &Request, first: usize, rows: usize) -> Request {
    let row = prompt.heads * HEAD_DIM;
    Request {
        positions: prompt.positions[first..first + rows].to_vec(),
        table: prompt.table.clone(),
        q: prompt.q[first * row..(first + rows) * row].to_vec(),
        heads: prompt.heads,
    }
}

/// The 1,207-row prompt over `pool`, with its reference and `kind`'s bounds.
pub(super) fn prompt_and_want(pool: &Pool, kind: Kind) -> (Request, Vec<f64>, Vec<f64>) {
    let prompt = Request::new(100, 0, PROMPT, BLOCKS);
    let (want, bound) = want_of(pool, std::slice::from_ref(&prompt), kind);
    (prompt, want, bound)
}

/// Every prompt row within `bounds::attention_rescaled` (depth 129, `ceil(context / 64) - 1`
/// rescales): chunks of 512 rows starting at 0, 100 and 512, the whole 1,207-row prompt, and
/// three requests in one row set with a decode row among them that the kernel must leave alone.
/// Planted, through the same comparator: one row given its position + 1 on the device sees a key
/// of its future, and fails there.
pub(super) fn attention_prefill_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    matches_cpu(gpu, Kind::Prefill)
}

/// [`attention_prefill_matches_cpu`] for either prefill kernel.
pub(super) fn matches_cpu(gpu: &Gpu, kind: Kind) -> Result<(), String> {
    let name = kind.name();
    let pool = Pool::random(gpu, 10, BLOCKS)?;
    let (prompt, prompt_want, prompt_bound) = prompt_and_want(&pool, kind);
    let (want, bound) = (&prompt_want, &prompt_bound);
    let whole = Launch::of(std::slice::from_ref(&prompt));
    let got = run(gpu, kind, &pool, &whole, None, None)?;
    let what = format!("{name}, a prompt of 1,207 rows");
    expect_pass(&what, &got, want, &|i| bound[i])?;
    report_fp32_part(&what, &got, want, &|i| bound[i]);
    for first in [0usize, 100, 512] {
        let part = Launch::of(&[chunk(&prompt, first, 512)]);
        let got = run(gpu, kind, &pool, &part, None, None)?;
        let at = first * ROW;
        expect_pass(
            &format!("{name}, rows {first}..{} of the prompt", first + 512),
            &got,
            &want[at..][..got.len()],
            &|i| bound[at + i],
        )?;
    }

    // Three requests in one row set (70 rows from 0, 130 from 300, 40 from 1,000), and a decode
    // row of a fourth request between the second and the third, outside the row set: left as
    // the marker.
    let requests = [
        Request::new(200, 0, 70, BLOCKS),
        Request::new(210, 300, 130, BLOCKS),
        Request::new(220, 777, 1, BLOCKS),
        Request::new(230, 1000, 40, BLOCKS),
    ];
    let launch = Launch::of(&requests);
    let (mut want, mut bound) = want_of(&pool, &requests, kind);
    let decode_row = 70 + 130;
    let marker = crate::kit::random_bf16(240, launch.q.len(), 1.0);
    want[decode_row * ROW..][..ROW].copy_from_slice(&marker[decode_row * ROW..][..ROW]);
    bound[decode_row * ROW..][..ROW].fill(0.0);
    let rows: Vec<u32> = (0..launch.rows() as u32)
        .filter(|&r| r as usize != decode_row)
        .collect();
    let got = run(gpu, kind, &pool, &launch, Some(&rows), Some(&marker))?;
    let what = format!("{name}, three requests in one row set (a decode row left alone)");
    expect_pass(&what, &got, &want, &|i| bound[i])?;
    report_fp32_part(&what, &got, &want, &|i| bound[i]);

    // The planted position: a prompt row is given its position + 1 on the device. Row 700 for the
    // FP32 kernel; row 40 for the tensor-core one, whose bound (a BF16 step of the largest |v|)
    // hides one extra key among 701 (a weight near 1/700) but not among 41.
    let at = if kind == Kind::PrefillMma { 40 } else { 700 };
    let mut planted = whole;
    planted.positions[at] = at as u32 + 1;
    let (matrix, width) = crate::kernels_attention::table_matrix(&planted.tables);
    let paged = torclm_kernels::paged::PagedRows::new(
        gpu.stream(),
        &planted.positions,
        &planted.seq,
        &matrix,
        width,
        BLOCKS,
    )
    .map_err(text)?;
    let got = run_paged(gpu, kind, &pool, &planted, &paged, None, None)?;
    expect_planted(
        &format!("{name} planted key from the future (row {at})"),
        &got,
        &prompt_want,
        &|i| prompt_bound[i],
        &|i| i / ROW == at,
    )
}

/// Rows 512..1,024 of the 1,207-row prompt (row 700 among them) computed in chunks starting at
/// 0 (the whole prompt), 100 (rows 100..1,207) and 512 (rows 512..1,024): bit-identical, because
/// key tiles are aligned to absolute positions and a fully masked tile changes nothing.
pub(super) fn attention_prefill_chunk_start_invariance(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    chunk_start_invariance(gpu, Kind::Prefill)
}

/// [`attention_prefill_chunk_start_invariance`] for either prefill kernel.
pub(super) fn chunk_start_invariance(gpu: &Gpu, kind: Kind) -> Result<(), String> {
    let name = kind.name();
    let pool = Pool::random(gpu, 20, BLOCKS)?;
    let prompt = Request::new(300, 0, PROMPT, BLOCKS);
    let (lo, hi) = (512usize, 1024usize);
    let mut outputs = Vec::new();
    for (first, rows) in [(0usize, PROMPT), (100, PROMPT - 100), (512, 512)] {
        let part = Launch::of(&[chunk(&prompt, first, rows)]);
        let got = run(gpu, kind, &pool, &part, None, None)?;
        outputs.push((first, got[(lo - first) * ROW..(hi - first) * ROW].to_vec()));
    }
    let row_700 = (700 - lo) * ROW;
    for (first, got) in &outputs[1..] {
        if got[row_700..][..ROW] != outputs[0].1[row_700..][..ROW] {
            return Err(format!(
                "{name}: row 700 differs between chunks starting at 0 and {first}"
            ));
        }
        if let Some(at) = first_difference(&outputs[0].1, got) {
            return Err(format!(
                "{name}: chunks starting at 0 and {first}, rows from {lo}: {at}"
            ));
        }
    }
    println!(
        "INFO {name}: rows {lo}..{hi} (row 700 among them) bit-identical in chunks starting at \
         0, 100 and 512 ({} values)",
        outputs[0].1.len()
    );
    Ok(())
}
