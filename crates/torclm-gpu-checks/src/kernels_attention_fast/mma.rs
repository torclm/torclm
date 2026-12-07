//! The tensor-core prefill kernel's own checks. The tiled kernel's checks run on it (against
//! the float64 reference within `bounds::attention_mma`, and the chunk-start invariance), and
//! so do these: the prompt shapes at its tile edges (M4a plan, review focus 4), and the faults a
//! tensor-core kernel can make, planted so the comparator must fail at the planted place: a
//! swapped head, a shifted table entry, a skipped key tile.

use std::path::Path;

use torclm_gpu::Gpu;

use super::prefill::{BLOCKS, PROMPT, chunk, chunk_start_invariance, matches_cpu};
use super::{Kind, Launch, Pool, Request, first_difference, run, want_of};
use crate::kernels_attention::{HEAD_DIM, HEADS, SLOT, report_fp32_part};
use crate::kit::{expect_pass, expect_planted};

/// Values of one row of the output.
const ROW: usize = HEADS * HEAD_DIM;

/// The prompt lengths at the edges of the 64-row and 64-key tiles, and the checks' 1,207.
const LENGTHS: [usize; 7] = [1, 15, 17, 63, 64, 65, PROMPT];

/// The tiled kernel's comparison (whole prompt, chunks, three requests, a key from the future)
/// on the tensor-core kernel; each prompt length of [`LENGTHS`] alone and all of them in one
/// launch; and the planted faults ([`planted`]).
pub(super) fn attention_prefill_mma_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    matches_cpu(gpu, Kind::PrefillMma)?;
    let pool = Pool::random(gpu, 30, BLOCKS)?;
    let requests: Vec<Request> = LENGTHS
        .iter()
        .map(|&n| Request::new(1100 + n as u64, 0, n, BLOCKS))
        .collect();
    let (want, bound) = want_of(&pool, &requests, Kind::PrefillMma);
    let mut at = 0usize;
    for (r, &n) in requests.iter().zip(&LENGTHS) {
        let got = run(
            gpu,
            Kind::PrefillMma,
            &pool,
            &Launch::of(std::slice::from_ref(r)),
            None,
            None,
        )?;
        let what = format!("attention_prefill_mma, a prompt of {n} rows");
        expect_pass(&what, &got, &want[at..][..got.len()], &|i| bound[at + i])?;
        at += got.len();
    }
    let got = run(
        gpu,
        Kind::PrefillMma,
        &pool,
        &Launch::of(&requests),
        None,
        None,
    )?;
    let what =
        "attention_prefill_mma, prompts of 1, 15, 17, 63, 64, 65 and 1,207 rows in one launch";
    expect_pass(what, &got, &want, &|i| bound[i])?;
    report_fp32_part(what, &got, &want, &|i| bound[i]);
    planted(gpu)
}

/// Faults planted in the inputs of a 300-row prompt (five key tiles), each held to the
/// reference of the true inputs, which must fail at the planted place:
/// - **a swapped head**: row 150's queries of heads 3 and 4 (two key/value heads) exchanged;
///   only that row and those heads may fail;
/// - **a shifted table entry**: entry 5 (positions 80-95) given entry 6's block on the device;
///   only rows at 80 and after may fail;
/// - **a skipped key tile**: the keys of positions 128-191 made -100 on the device, with queries
///   of non-negative values, so every score of that tile is below -500 and its weights are
///   exactly 0, which is what skipping the tile computes; only rows at 128 and after may fail.
fn planted(gpu: &Gpu) -> Result<(), String> {
    const N: usize = 300;
    let kind = Kind::PrefillMma;
    let pool = Pool::random(gpu, 40, BLOCKS)?;
    let mut prompt = Request::new(1300, 0, N, BLOCKS);
    prompt.q.iter_mut().for_each(|x| *x = x.abs());
    let (want, bound) = want_of(&pool, std::slice::from_ref(&prompt), kind);
    let head_of = |i: usize| i / HEAD_DIM % HEADS;

    let mut swapped = Launch::of(std::slice::from_ref(&prompt));
    let (three, four) = (150 * ROW + 3 * HEAD_DIM, 150 * ROW + 4 * HEAD_DIM);
    for d in 0..HEAD_DIM {
        swapped.q.swap(three + d, four + d);
    }
    let got = run(gpu, kind, &pool, &swapped, None, None)?;
    expect_planted(
        "attention_prefill_mma planted swapped heads (row 150, heads 3 and 4)",
        &got,
        &want,
        &|i| bound[i],
        &|i| i / ROW == 150 && matches!(head_of(i), 3 | 4),
    )?;

    let mut shifted = Launch::of(std::slice::from_ref(&prompt));
    shifted.tables[0][5] = shifted.tables[0][6];
    let got = run(gpu, kind, &pool, &shifted, None, None)?;
    expect_planted(
        "attention_prefill_mma planted table entry (entry 5 given entry 6's block)",
        &got,
        &want,
        &|i| bound[i],
        &|i| i / ROW >= 80,
    )?;

    let mut k = pool.k.clone();
    for position in 128..192 {
        let block = prompt.table[position / 16] as usize;
        k[(block * 16 + position % 16) * SLOT..][..SLOT].fill(-100.0);
    }
    let skipped = Pool::new(gpu, BLOCKS, k, pool.v.clone())?;
    let got = run(
        gpu,
        kind,
        &skipped,
        &Launch::of(std::slice::from_ref(&prompt)),
        None,
        None,
    )?;
    expect_planted(
        "attention_prefill_mma planted skipped key tile (positions 128-191)",
        &got,
        &want,
        &|i| bound[i],
        &|i| i / ROW >= 128,
    )
}

/// The tiled kernel's invariance check on the tensor-core kernel, then review focus 4: for
/// prompts of each length of [`LENGTHS`], the rows from `s` computed as a chunk of their own (a
/// warm prefix hit of `s` tokens) get the bits they get in the whole prompt, for `s` = 16 and 48
/// (a 16-position block boundary inside a 64-key tile), 100 (not a multiple of 64), and the last
/// row alone. And the 1,207-row prompt in a launch with another request: the same bits.
pub(super) fn attention_prefill_mma_chunk_start_invariance(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    chunk_start_invariance(gpu, Kind::PrefillMma)?;
    let kind = Kind::PrefillMma;
    let pool = Pool::random(gpu, 50, BLOCKS)?;
    let mut compared = 0usize;
    for &n in &LENGTHS {
        let prompt = Request::new(1400 + n as u64, 0, n, BLOCKS);
        let whole = run(
            gpu,
            kind,
            &pool,
            &Launch::of(std::slice::from_ref(&prompt)),
            None,
            None,
        )?;
        let mut starts: Vec<usize> = [16usize, 48, 100].into_iter().filter(|&s| s < n).collect();
        if n > 1 {
            starts.push(n - 1);
        }
        for s in starts {
            let part = Launch::of(&[chunk(&prompt, s, n - s)]);
            let got = run(gpu, kind, &pool, &part, None, None)?;
            if let Some(at) = first_difference(&whole[s * ROW..], &got) {
                return Err(format!(
                    "attention_prefill_mma: a prompt of {n} rows, rows from {s} as their own \
                     chunk: {at} (row counted from {s})"
                ));
            }
            compared += got.len();
        }
        if n == PROMPT {
            let other = Request::new(1500, 300, 130, BLOCKS);
            let both = run(gpu, kind, &pool, &Launch::of(&[other, prompt]), None, None)?;
            if let Some(at) = first_difference(&whole, &both[130 * ROW..]) {
                return Err(format!(
                    "attention_prefill_mma: the 1,207-row prompt beside another request: {at}"
                ));
            }
            compared += whole.len();
        }
    }
    println!(
        "INFO attention_prefill_mma: prompts of 1 to 1,207 rows, chunks from 16, 48, 100 and the \
         last row, and beside another request: bit-identical to the whole prompt ({compared} \
         values)"
    );
    Ok(())
}
