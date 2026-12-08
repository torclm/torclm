//! The decode kernels against the float64 reference, and their batch invariance.

use std::path::Path;

use torclm_gpu::Gpu;

use super::{Kind, Launch, Pool, Request, first_difference, run, want_of};
use crate::kernels_attention::{HEAD_DIM, HEADS, report_fp32_part};
use crate::kit::{expect_pass, expect_planted};

/// The decode contexts: one key, around the first block (15, 16, 17), around the first split
/// boundary (511, 512, 513), the M2 cap (4,096) and the M3 default cap (32,768).
pub(super) const CONTEXTS: [usize; 9] = [1, 15, 16, 17, 511, 512, 513, 4096, 32_768];
/// The pool: room for a 32,768-position table (2,048 blocks) and the free block.
pub(super) const BLOCKS: usize = 2304;
/// Values of one row of the output.
const ROW: usize = HEADS * HEAD_DIM;

/// `n` decode rows, row `i` a request of its own at context `CONTEXTS[(i + shift) % 9]`.
fn decode_rows(seed: u64, n: usize, shift: usize) -> Vec<Request> {
    (0..n)
        .map(|i| {
            let context = CONTEXTS[(i + shift) % CONTEXTS.len()];
            Request::new(seed + 10 * i as u64, context - 1, 1, BLOCKS)
        })
        .collect()
}

/// Launches of 1 row (context 32,768), 7 rows (contexts 1 to 513), 40 rows (every context;
/// three groups of 16, 16 and 8) and 1 row at 17 and at 513 (one or two splits: one query head a
/// split block, `attention_decode::heads_per_block`), every output within `bounds::attention_rescaled` (depth 10, one
/// rescale past 512 keys). Planted, through the same comparator: one table entry of the row at
/// 4,096 (block 100, positions 1,600 to 1,615) points at the pool's free block; that row fails.
pub(super) fn attention_decode_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let pool = Pool::random(gpu, 30, BLOCKS)?;
    for (n, shift, seed) in [
        (1usize, 8usize, 1001u64),
        (7, 0, 1007),
        (40, 0, 1040),
        (1, 3, 1101),
        (1, 6, 1102),
    ] {
        let requests = decode_rows(seed, n, shift);
        let launch = Launch::of(&requests);
        let (want, bound) = want_of(&pool, &requests, Kind::Decode);
        let got = run(gpu, Kind::Decode, &pool, &launch, None, None)?;
        let contexts: Vec<usize> = requests
            .iter()
            .map(|r| r.positions[0] as usize + 1)
            .collect();
        let what = format!("attention_decode, {n} rows at contexts {contexts:?}");
        expect_pass(&what, &got, &want, &|i| bound[i])?;
        report_fp32_part(&what, &got, &want, &|i| bound[i]);
        if n == 40 {
            // The planted table entry, in the row at 4,096 (row 7).
            let row = 7;
            if contexts[row] != 4096 {
                return Err(format!("row {row} is at context {}", contexts[row]));
            }
            let mut faulty = launch;
            faulty.tables[row][100] = (BLOCKS - 1) as u32;
            let got = run(gpu, Kind::Decode, &pool, &faulty, None, None)?;
            expect_planted(
                "attention_decode planted table entry (row 7, block 100)",
                &got,
                &want,
                &|i| bound[i],
                &|i| i / ROW == row,
            )?;
        }
    }
    Ok(())
}

/// A row computed alone, then as row 7 of 16 rows of other contexts and tables, then as row 20 of
/// 40 (the second group of 16): bit-identical, because its splits are aligned to absolute
/// positions and merged in split order whatever the batch, and a head's arithmetic does not depend
/// on how many heads its split block takes. Rows at contexts 4,096 (four heads a block alone and
/// in a batch), 19 and 600 (one head a block alone, four in a batch).
pub(super) fn attention_decode_batch_invariance(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let pool = Pool::random(gpu, 40, BLOCKS)?;
    for (context, seed) in [(4096usize, 5000u64), (19, 5010), (600, 5020)] {
        let target = || Request::new(seed, context - 1, 1, BLOCKS);
        let alone = run(
            gpu,
            Kind::Decode,
            &pool,
            &Launch::of(&[target()]),
            None,
            None,
        )?;
        for (n, at) in [(16usize, 7usize), (40, 20)] {
            let mut requests = decode_rows(6000 + n as u64, n - 1, 3);
            requests.insert(at, target());
            let got = run(gpu, Kind::Decode, &pool, &Launch::of(&requests), None, None)?;
            if let Some(diff) = first_difference(&alone, &got[at * ROW..][..ROW]) {
                return Err(format!(
                    "attention_decode: the row at {context} alone and as row {at} of {n}: {diff}"
                ));
            }
        }
    }
    println!(
        "INFO attention_decode: the rows at contexts 4,096, 19 and 600 are bit-identical alone, \
         as row 7 of 16 and as row 20 of 40"
    );
    Ok(())
}
