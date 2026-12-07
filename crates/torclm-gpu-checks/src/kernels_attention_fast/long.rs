//! The fast attention kernels at the contexts YaRN serves: 65,536 and 131,072 keys (design note
//! of 5 December, §3.5), against the float64 reference with the same bounds as the shorter
//! contexts (their depth and rescales follow the context).

use std::path::Path;

use torclm_gpu::Gpu;

use super::{Kind, Launch, Pool, Request, run, want_of};
use crate::kernels_attention::report_fp32_part;
use crate::kit::expect_pass;

/// The contexts checked: twice and four times the original 32,768.
const CONTEXTS: [usize; 2] = [65_536, 131_072];
/// The pool: room for one 131,072-position table (8,192 blocks) and the free block.
const BLOCKS: usize = 8193;
/// The prompt rows of each prefill request: the last 8 positions of its context.
const PROMPT_ROWS: usize = 8;

/// Decode: one row at the last position of each context (alone, then both in one launch);
/// prefill, on both kernels: the last 8 rows of a prompt at each context (both requests in one
/// launch). Every output within its kernel's bound.
pub(super) fn attention_long_contexts_match_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let pool = Pool::random(gpu, 50, BLOCKS)?;
    let decode: Vec<Request> = CONTEXTS
        .iter()
        .enumerate()
        .map(|(i, &c)| Request::new(7000 + i as u64, c - 1, 1, BLOCKS))
        .collect();
    let (want, bound) = want_of(&pool, &decode, Kind::Decode);
    let row = want.len() / decode.len();
    for (i, request) in decode.iter().enumerate() {
        let got = run(
            gpu,
            Kind::Decode,
            &pool,
            &Launch::of(std::slice::from_ref(request)),
            None,
            None,
        )?;
        let what = format!("attention_decode, one row at context {}", CONTEXTS[i]);
        let at = i * row;
        expect_pass(&what, &got, &want[at..][..row], &|j| bound[at + j])?;
        report_fp32_part(&what, &got, &want[at..][..row], &|j| bound[at + j]);
    }
    let got = run(gpu, Kind::Decode, &pool, &Launch::of(&decode), None, None)?;
    expect_pass(
        "attention_decode, the rows at 65,536 and 131,072 in one launch",
        &got,
        &want,
        &|j| bound[j],
    )?;

    let prefill: Vec<Request> = CONTEXTS
        .iter()
        .enumerate()
        .map(|(i, &c)| Request::new(8000 + i as u64, c - PROMPT_ROWS, PROMPT_ROWS, BLOCKS))
        .collect();
    for kind in [Kind::Prefill, Kind::PrefillMma] {
        let (want, bound) = want_of(&pool, &prefill, kind);
        let got = run(gpu, kind, &pool, &Launch::of(&prefill), None, None)?;
        let what = format!(
            "{}, the last 8 rows at contexts 65,536 and 131,072",
            kind.name()
        );
        expect_pass(&what, &got, &want, &|j| bound[j])?;
        report_fp32_part(&what, &got, &want, &|j| bound[j]);
    }
    Ok(())
}
