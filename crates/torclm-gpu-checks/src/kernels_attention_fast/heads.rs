//! The prompt attention kernels at the head counts of the other served sizes. Every check above
//! runs 32 query heads over 8 key/value heads (the 4B and 8B checkpoints): a group of four, which
//! is exactly one block of `attention_prefill_mma_flash` with every warp live. The other sizes
//! take the kernel's other paths: 40 heads (14B, a group of five) need a second block a key/value
//! head with one live head and three idle ones, 16 (0.6B and 1.7B, a group of two) one block with
//! two idle heads, 64 (32B, a group of eight) two full blocks. Each is
//! held to the float64 reference within its bound (both prefill kernels), with a planted swap of
//! the last head of one group and the first of the next, and its rows are held bit for bit
//! whatever chunk they come in.

use std::path::Path;

use torclm_gpu::Gpu;

use super::prefill::chunk;
use super::{Kind, Launch, Pool, Request, first_difference_in, run, want_of};
use crate::kernels_attention::{HEAD_DIM, KV_HEADS};
use crate::kit::{expect_pass, expect_planted};

/// The query heads of the other served sizes, over [`KV_HEADS`] key/value heads.
const SHAPES: [(usize, &str); 3] = [
    (40, "the 14B size"),
    (16, "the 0.6B and 1.7B sizes"),
    (64, "the 32B size"),
];

/// Blocks of the pool: 2,048 positions.
const BLOCKS: usize = 128;

/// The prompt lengths: one row, a row past a 16-position block, a row past a 64-row tile, and
/// five key tiles.
const LENGTHS: [usize; 4] = [1, 17, 65, 300];

/// For each shape of [`SHAPES`]: prompts of [`LENGTHS`] rows in one launch on both prefill
/// kernels, within their bounds; then, on the tensor-core kernel, the 300-row prompt with row
/// 150's queries of heads `group - 1` and `group` exchanged (the last head of key/value head 0,
/// in the second block for 40 and 64 heads, and the first of key/value head 1): only that row
/// and those heads may fail.
pub(super) fn attention_prefill_mma_head_groups(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    for (i, &(heads, size)) in SHAPES.iter().enumerate() {
        let pool = Pool::random(gpu, 60 + 2 * i as u64, BLOCKS)?;
        let requests: Vec<Request> = LENGTHS
            .iter()
            .enumerate()
            .map(|(j, &n)| Request::with_heads(1600 + 10 * j as u64, 100 * j, n, BLOCKS, heads))
            .collect();
        for kind in [Kind::Prefill, Kind::PrefillMma] {
            let (want, bound) = want_of(&pool, &requests, kind);
            let got = run(gpu, kind, &pool, &Launch::of(&requests), None, None)?;
            let what = format!(
                "{}, {heads} heads over {KV_HEADS} ({size}), prompts of 1, 17, 65 and 300 rows",
                kind.name()
            );
            expect_pass(&what, &got, &want, &|i| bound[i])?;
        }

        let kind = Kind::PrefillMma;
        let row = heads * HEAD_DIM;
        let group = heads / KV_HEADS;
        let prompt = &requests[LENGTHS.len() - 1];
        let (want, bound) = want_of(&pool, std::slice::from_ref(prompt), kind);
        let mut swapped = Launch::of(std::slice::from_ref(prompt));
        let (a, b) = (
            150 * row + (group - 1) * HEAD_DIM,
            150 * row + group * HEAD_DIM,
        );
        for d in 0..HEAD_DIM {
            swapped.q.swap(a + d, b + d);
        }
        let got = run(gpu, kind, &pool, &swapped, None, None)?;
        expect_planted(
            &format!(
                "attention_prefill_mma, {heads} heads, planted swapped heads (row 150, heads {} \
                 and {group})",
                group - 1
            ),
            &got,
            &want,
            &|i| bound[i],
            &|i| i / row == 150 && (group - 1..=group).contains(&(i / HEAD_DIM % heads)),
        )?;
    }
    Ok(())
}

/// For each shape of [`SHAPES`], on the tensor-core kernel: the rows of a 300-row prompt from 16,
/// 48 (block boundaries inside a key tile), 100 and the last row, each as a chunk of its own, and
/// the whole prompt beside another request, bit-identical to the whole prompt alone.
pub(super) fn attention_prefill_mma_head_groups_chunk_start_invariance(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    let kind = Kind::PrefillMma;
    let n = 300;
    let mut compared = 0usize;
    for (i, &(heads, _)) in SHAPES.iter().enumerate() {
        let pool = Pool::random(gpu, 70 + 2 * i as u64, BLOCKS)?;
        let row = heads * HEAD_DIM;
        let prompt = Request::with_heads(1700 + i as u64, 0, n, BLOCKS, heads);
        let whole = run(
            gpu,
            kind,
            &pool,
            &Launch::of(std::slice::from_ref(&prompt)),
            None,
            None,
        )?;
        for s in [16, 48, 100, n - 1] {
            let got = run(
                gpu,
                kind,
                &pool,
                &Launch::of(&[chunk(&prompt, s, n - s)]),
                None,
                None,
            )?;
            if let Some(at) = first_difference_in(&whole[s * row..], &got, heads) {
                return Err(format!(
                    "attention_prefill_mma, {heads} heads: a prompt of {n} rows, rows from {s} as \
                     their own chunk: {at} (row counted from {s})"
                ));
            }
            compared += got.len();
        }
        let other = Request::with_heads(1750 + i as u64, 400, 70, BLOCKS, heads);
        let both = run(gpu, kind, &pool, &Launch::of(&[other, prompt]), None, None)?;
        if let Some(at) = first_difference_in(&whole, &both[70 * row..], heads) {
            return Err(format!(
                "attention_prefill_mma, {heads} heads: the {n}-row prompt beside another \
                 request: {at}"
            ));
        }
        compared += whole.len();
    }
    println!(
        "INFO attention_prefill_mma: 40, 16 and 64 heads over 8, a 300-row prompt's chunks from \
         16, 48, 100 and the last row, and beside another request: bit-identical to the whole \
         prompt ({compared} values)"
    );
    Ok(())
}

/// The reduced case the sanitizer runs with `attention_fast_small` (`--only attention_fast_small`
/// selects both): the same 3-request prefill (70 rows from 0, 30 from 100, 9 from 1,000) at each
/// head count of [`SHAPES`], on both prefill kernels, each within its bound.
pub(super) fn attention_fast_small_head_groups(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let pool = Pool::random(gpu, 50, BLOCKS)?;
    for &(heads, size) in &SHAPES {
        let prompts = [
            Request::with_heads(400, 0, 70, BLOCKS, heads),
            Request::with_heads(410, 100, 30, BLOCKS, heads),
            Request::with_heads(420, 1000, 9, BLOCKS, heads),
        ];
        for kind in [Kind::Prefill, Kind::PrefillMma] {
            let (want, bound) = want_of(&pool, &prompts, kind);
            let got = run(gpu, kind, &pool, &Launch::of(&prompts), None, None)?;
            expect_pass(
                &format!("attention_fast_small, {kind:?}, {heads} heads ({size})"),
                &got,
                &want,
                &|i| bound[i],
            )?;
        }
    }
    Ok(())
}
