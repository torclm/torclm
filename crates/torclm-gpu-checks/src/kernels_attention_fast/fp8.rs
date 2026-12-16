//! Checks of the tensor-core prompt attention over an FP8 pool (0.4.0 K4,
//! `attention_prefill_mma_flash_fp8`, `AttentionPrefillMmaKernels::attention_fp8`) and of the
//! block that serves it (`blocks::attention` on an FP8 pool).
//!
//! The bounds, committed before the kernel first ran, and never loosened:
//!
//! - **Against the BF16 kernel: zero.** Over an FP8 pool the output must equal, bit for bit,
//!   `attention_prefill_mma_flash` over the pool `kv_fp8_dequantize` makes of it (which the CPU's
//!   `kv_read` gives too), for chunks starting at 0, 1, 63, 64, 65 and 1,000, rows at contexts up
//!   to 32,768, three requests in one row set with a row left alone, and the other served head
//!   counts (40, 16 and 64 query heads over 8).
//! - **Against float64: the BF16 kernel's own bound, on the dequantized values.**
//!   `bounds::attention_mma` with the tensor-core kernel's depths and rescales, the reference
//!   computed on the CPU's reading of the codes; the exact-input case (equal scores, integers
//!   that the FP8 rows hold exactly) at zero.
//! - **Chunk-start invariance: zero.** A prompt row gets the same bits whatever chunk it came in,
//!   over a fixed FP8 pool.
//! - **The block: zero** (`fp8_chunk_reads_its_own_rounded_rows`, design §3's chunk rule). One
//!   prompt stored and attended through `blocks::qk_norm_rope_and_store` and `blocks::attention`
//!   on an FP8 pool, in one chunk, in chunks of 17, 64 and 1,000, and after a 1,024-token prefix
//!   written by an earlier request: every output bit-identical, and equal to the BF16 kernel's
//!   attention over `round_trip_bf16_row` of every stored row. And a mixed step
//!   (`fp8_mixed_step_through_the_blocks`, 0.4.0 K7): a decode row beside another request's
//!   prompt rows, each output equal to the BF16 decode or prompt kernel over the rounded rows.
//! - **Planted faults** (`attention_prefill_mma_fp8_planted`, Review Focus 1), each of which must
//!   fail the float64 comparator at the planted rows and key/value head and nowhere else: a key
//!   tile's scales shifted by one position, and the neighbour head's scales, for the keys and for
//!   the values.
//! - **Refusals** (`attention_prefill_mma_fp8_refuses_bad_shapes`), with nothing launched; rows
//!   the kernel must ignore keep their marker; and an FP8 pool's prompt rows under
//!   `attention_p=f32` refused by the block before any attention kernel launches.
//! - **The sanitizer's reduced case** (`attention_prefill_mma_fp8_small`).

mod block;
mod refusals;

use std::path::Path;

use torclm_gpu::Gpu;
use torclm_kernels::attention_prefill::PrefillRows;
use torclm_kernels::attention_prefill_mma::AttentionPrefillMmaKernels;
use torclm_kernels::kv_fp8::{KvFp8Kernels, ROW};
use torclm_kernels::mma_probe;
use torclm_kernels::paged::{BLOCK_SIZE, PagedRows};
use torclm_reference::compare::bounds;

use super::edges::{exact_reference, run_with_scale};
use super::prefill::chunk;
use super::{Kind, Launch, Pool, Request, first_difference_in, run, want_of};
use crate::checks::Check;
use crate::kernels_attention::{HEAD_DIM, HEADS, KV_HEADS, SLOT, report_fp32_part, scale};
use crate::kernels_kv_fp8::{Fp8Pool, varied_pool};
use crate::kernels_rows::{ceiling_gb_s, text, zeroed};
use crate::kit::{
    bench_line, download, expect_pass, expect_planted_only, small_integers, time_median, upload,
};

/// Every check of the FP8 prompt attention, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        (
            "attention_prefill_mma_fp8_equals_bf16_on_dequantized",
            attention_prefill_mma_fp8_equals_bf16_on_dequantized,
        ),
        (
            "attention_prefill_mma_fp8_matches_cpu",
            attention_prefill_mma_fp8_matches_cpu,
        ),
        (
            "attention_prefill_mma_fp8_chunk_start_invariance",
            attention_prefill_mma_fp8_chunk_start_invariance,
        ),
        (
            "attention_prefill_mma_fp8_planted",
            attention_prefill_mma_fp8_planted,
        ),
        (
            "attention_prefill_mma_fp8_small",
            attention_prefill_mma_fp8_small,
        ),
        (
            "attention_prefill_mma_fp8_refuses_bad_shapes",
            refusals::attention_prefill_mma_fp8_refuses_bad_shapes,
        ),
        (
            "fp8_chunk_reads_its_own_rounded_rows",
            block::fp8_chunk_reads_its_own_rounded_rows,
        ),
        (
            "fp8_mixed_step_through_the_blocks",
            block::fp8_mixed_step_through_the_blocks,
        ),
        (
            "attention_prefill_mma_fp8_bench",
            attention_prefill_mma_fp8_bench,
        ),
    ]
}

/// A [`varied_pool`] of `blocks` blocks quantized by `kv_fp8_quantize`, and the pool
/// `kv_fp8_dequantize` reads back from it (equal, bit for bit, to the CPU's `kv_read`, which
/// gives its host values).
fn pools(gpu: &Gpu, seed: u64, blocks: usize) -> Result<(Fp8Pool, Pool), String> {
    let kernels = KvFp8Kernels::load(gpu.context()).map_err(text)?;
    let fp8 = {
        let bf16 = varied_pool(gpu, seed, blocks)?;
        Fp8Pool::quantized(gpu, &kernels, blocks, (&bf16.k_device, &bf16.v_device))?
    };
    let dequantized = fp8.dequantized(gpu, &kernels)?;
    Ok((fp8, dequantized))
}

/// The FP8 prompt attention over `fp8` for the rows `rows` of `launch` (every row when `None`),
/// with the softmax scale `softmax_scale`, into an output that starts as `marker` (zeros when
/// `None`); returns the output.
pub(super) fn run_fp8(
    gpu: &Gpu,
    fp8: &Fp8Pool,
    launch: &Launch,
    rows: Option<&[u32]>,
    marker: Option<&[f64]>,
    softmax_scale: f32,
) -> Result<Vec<f64>, String> {
    let s = gpu.stream();
    let (matrix, width) = crate::kernels_attention::table_matrix(&launch.tables);
    let paged = PagedRows::new(
        s,
        &launch.positions,
        &launch.seq,
        &matrix,
        width,
        fp8.blocks,
    )
    .map_err(text)?;
    let all: Vec<u32> = (0..launch.rows() as u32).collect();
    let set = PrefillRows::new(s, rows.unwrap_or(&all), &launch.seq).map_err(text)?;
    let kernels = AttentionPrefillMmaKernels::load(gpu.context()).map_err(text)?;
    let q = upload(gpu, &launch.q)?;
    let mut out = match marker {
        Some(m) => upload(gpu, m)?,
        None => zeroed(gpu, launch.q.len())?,
    };
    kernels
        .attention_fp8(
            s,
            &q,
            fp8.view(),
            &paged,
            &set,
            launch.heads,
            KV_HEADS,
            HEAD_DIM,
            softmax_scale,
            &mut out,
        )
        .map_err(text)?;
    download(gpu, &out)
}

/// The FP8 kernel and the BF16 kernel over the dequantized pool on the same launch and rows:
/// every bit equal, or the first difference named.
fn same_as_bf16(
    gpu: &Gpu,
    (fp8, dequantized): (&Fp8Pool, &Pool),
    launch: &Launch,
    rows: Option<&[u32]>,
    marker: Option<&[f64]>,
    what: &str,
) -> Result<usize, String> {
    let want = run(gpu, Kind::PrefillMma, dequantized, launch, rows, marker)?;
    let got = run_fp8(gpu, fp8, launch, rows, marker, scale())?;
    match first_difference_in(&want, &got, launch.heads) {
        Some(diff) => Err(format!(
            "attention_prefill_mma_fp8, {what}, against attention_prefill_mma on the dequantized \
             pool: {diff}"
        )),
        None => Ok(got.len()),
    }
}

/// The pool of the long-context launches: 32,768 positions (2,048 blocks) and the free block.
const LONG_BLOCKS: usize = 2049;
/// The chunk starts of design §3's edges: the first row, one past it, around the first key tile
/// (63, 64, 65) and a start inside a later tile.
const STARTS: [usize; 6] = [0, 1, 63, 64, 65, 1000];

/// Chunks of 200 rows starting at each of [`STARTS`]; the last 64 rows at context 4,096 and the
/// last 128 (two row tiles) at 32,768; three requests in one row set (70 rows from 0, 130 from
/// 300, 40 from 1,000) with a row of a fourth left alone (its marker kept); and prompts of 1, 17,
/// 65 and 300 rows at 40, 16 and 64 query heads over 8. Each bit-identical to the BF16 kernel on
/// the dequantized pool.
fn attention_prefill_mma_fp8_equals_bf16_on_dequantized(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    let (fp8, dequantized) = pools(gpu, 150, LONG_BLOCKS)?;
    let both = (&fp8, &dequantized);
    let mut compared = 0usize;
    for (i, &start) in STARTS.iter().enumerate() {
        let launch = Launch::of(&[Request::new(1700 + i as u64, start, 200, LONG_BLOCKS)]);
        let what = format!("rows {start}..{} as one chunk", start + 200);
        compared += same_as_bf16(gpu, both, &launch, None, None, &what)?;
    }
    for (rows, context, seed) in [(64usize, 4096usize, 1710u64), (128, 32_768, 1711)] {
        let launch = Launch::of(&[Request::new(seed, context - rows, rows, LONG_BLOCKS)]);
        let what = format!("the last {rows} rows at context {context}");
        compared += same_as_bf16(gpu, both, &launch, None, None, &what)?;
    }
    let requests = [
        Request::new(1720, 0, 70, LONG_BLOCKS),
        Request::new(1721, 300, 130, LONG_BLOCKS),
        Request::new(1722, 777, 1, LONG_BLOCKS),
        Request::new(1723, 1000, 40, LONG_BLOCKS),
    ];
    let launch = Launch::of(&requests);
    let alone = 70 + 130;
    let rows: Vec<u32> = (0..launch.rows() as u32)
        .filter(|&r| r as usize != alone)
        .collect();
    let marker = crate::kit::random_bf16(1724, launch.q.len(), 1.0);
    let what = "three requests in one row set, a row left alone";
    compared += same_as_bf16(gpu, both, &launch, Some(&rows), Some(&marker), what)?;
    for (i, heads) in [40usize, 16, 64].into_iter().enumerate() {
        let requests: Vec<Request> = [1usize, 17, 65, 300]
            .iter()
            .enumerate()
            .map(|(j, &n)| {
                let seed = 1730 + 10 * i as u64 + j as u64;
                Request::with_heads(seed, 100 * j, n, LONG_BLOCKS, heads)
            })
            .collect();
        let what = format!("{heads} heads over {KV_HEADS}, prompts of 1, 17, 65 and 300 rows");
        compared += same_as_bf16(gpu, both, &Launch::of(&requests), None, None, &what)?;
    }
    println!(
        "INFO attention_prefill_mma_fp8: bit-identical to attention_prefill_mma on the \
         dequantized pool: chunks from 0, 1, 63, 64, 65 and 1,000, rows at 4,096 and 32,768, three \
         requests with a row left alone, 40, 16 and 64 heads ({compared} values)"
    );
    Ok(())
}

/// The prefill checks' pool: 1,024 blocks.
const BLOCKS: usize = 1024;
/// The prompt the chunks are cut from.
const PROMPT: usize = 1207;

/// Against float64 on the CPU's reading of the codes, within `bounds::attention_mma`: the
/// 1,207-row prompt whole and as chunks from 100 and 512, and three requests in one launch. Then
/// the exact-input case at bound zero.
fn attention_prefill_mma_fp8_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let (fp8, dequantized) = pools(gpu, 160, BLOCKS)?;
    let prompt = Request::new(1800, 0, PROMPT, BLOCKS);
    let (want, bound) = want_of(
        &dequantized,
        std::slice::from_ref(&prompt),
        Kind::PrefillMma,
    );
    let row = HEADS * HEAD_DIM;
    for first in [0usize, 100, 512] {
        let part = chunk(&prompt, first, PROMPT - first);
        let got = run_fp8(gpu, &fp8, &Launch::of(&[part]), None, None, scale())?;
        let at = first * row;
        let what = format!("attention_prefill_mma_fp8, rows {first}..{PROMPT} of the prompt");
        expect_pass(&what, &got, &want[at..][..got.len()], &|i| bound[at + i])?;
        report_fp32_part(&what, &got, &want[at..][..got.len()], &|i| bound[at + i]);
    }
    let requests = [
        Request::new(1810, 0, 70, BLOCKS),
        Request::new(1811, 300, 130, BLOCKS),
        Request::new(1812, 1000, 40, BLOCKS),
    ];
    let (want, bound) = want_of(&dequantized, &requests, Kind::PrefillMma);
    let got = run_fp8(gpu, &fp8, &Launch::of(&requests), None, None, scale())?;
    let what = "attention_prefill_mma_fp8, three requests in one launch";
    expect_pass(what, &got, &want, &|i| bound[i])?;
    exact_inputs(gpu)
}

/// Every score equal makes the softmax exact: each key/value head holds the same key at every
/// position. Keys and values are integers up to 7 in magnitude with a 7 in each row, so each
/// row's scale is `7 / 448 = 2^-6` and every code holds `64 x` exactly: the pool reads back the
/// integers. Queries are small integers, the softmax scale one half, and the rows at 0, 1, 63,
/// 1,023 and 4,095: each output is the exact mean of the visible values, rounded once to BF16
/// (as for the BF16 kernel, whose check this reuses). Bound zero.
fn exact_inputs(gpu: &Gpu) -> Result<(), String> {
    let blocks = 257;
    let row_of_seven = |seed: u64, n: usize| {
        let mut values = small_integers(seed, n, 7);
        for row in values.chunks_mut(ROW) {
            row[0] = 7.0;
        }
        values
    };
    let key = row_of_seven(520, SLOT);
    let k: Vec<f64> = (0..blocks * BLOCK_SIZE)
        .flat_map(|_| key.iter().copied())
        .collect();
    let v = row_of_seven(521, blocks * BLOCK_SIZE * SLOT);
    let pool = Pool::new(gpu, blocks, k, v)?;
    let kernels = KvFp8Kernels::load(gpu.context()).map_err(text)?;
    let fp8 = Fp8Pool::quantized(gpu, &kernels, blocks, (&pool.k_device, &pool.v_device))?;
    let read = fp8.dequantized(gpu, &kernels)?;
    if read.k != pool.k || read.v != pool.v {
        return Err(
            "attention_prefill_mma_fp8 exact inputs: the FP8 pool does not read back the integers"
                .to_string(),
        );
    }
    let mut r = Request::at(720, vec![0, 1, 63, 1023, 4095], blocks);
    r.q = small_integers(620, 5 * HEADS * HEAD_DIM, 8);
    let requests = [r];
    let want = exact_reference(&pool, &requests);
    let launch = Launch::of(&requests);
    let got = run_fp8(gpu, &fp8, &launch, None, None, 0.5)?;
    expect_pass(
        "attention_prefill_mma_fp8 exact inputs, contexts 1, 2, 64, 1,024, 4,096",
        &got,
        &want,
        &|_| bounds::exact(),
    )?;
    // And the BF16 kernel on the same integers gives the same bits.
    let bf16 = run_with_scale(gpu, Kind::PrefillMma, &pool, &launch, 0.5)?;
    if let Some(diff) = first_difference_in(&bf16, &got, HEADS) {
        return Err(format!(
            "attention_prefill_mma_fp8 exact inputs, against the BF16 kernel: {diff}"
        ));
    }
    Ok(())
}

/// Over one FP8 pool, the 1,207-row prompt whole, then its rows from 16, 48 (a block boundary
/// inside a key tile), 100, 512 and the last row each as a chunk of their own, and the whole
/// prompt beside another request: every row bit-identical to the whole prompt's.
fn attention_prefill_mma_fp8_chunk_start_invariance(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    let (fp8, _) = pools(gpu, 170, BLOCKS)?;
    let prompt = Request::new(1900, 0, PROMPT, BLOCKS);
    let row = HEADS * HEAD_DIM;
    let whole = run_fp8(
        gpu,
        &fp8,
        &Launch::of(std::slice::from_ref(&prompt)),
        None,
        None,
        scale(),
    )?;
    let mut compared = 0usize;
    for start in [16usize, 48, 100, 512, PROMPT - 1] {
        let part = Launch::of(&[chunk(&prompt, start, PROMPT - start)]);
        let got = run_fp8(gpu, &fp8, &part, None, None, scale())?;
        if let Some(at) = first_difference_in(&whole[start * row..], &got, HEADS) {
            return Err(format!(
                "attention_prefill_mma_fp8: rows from {start} as their own chunk: {at} (row \
                 counted from {start})"
            ));
        }
        compared += got.len();
    }
    let other = Request::new(1910, 300, 130, BLOCKS);
    let both = run_fp8(
        gpu,
        &fp8,
        &Launch::of(&[other, prompt]),
        None,
        None,
        scale(),
    )?;
    if let Some(at) = first_difference_in(&whole, &both[130 * row..], HEADS) {
        return Err(format!(
            "attention_prefill_mma_fp8: the 1,207-row prompt beside another request: {at}"
        ));
    }
    compared += whole.len();
    println!(
        "INFO attention_prefill_mma_fp8: the 1,207-row prompt's rows from 16, 48, 100, 512 and \
         the last row as chunks of their own, and beside another request: bit-identical to the \
         whole prompt ({compared} values)"
    );
    Ok(())
}

/// The planted prompt: 300 rows from 0 over a pool of 64 blocks; the faults are in key tile 2
/// (positions 128 to 191) of key/value head 3.
const PLANTED_ROWS: usize = 300;
const TILE: std::ops::Range<usize> = 128..192;
const HEAD_AT: usize = 3;

/// A scale read for the wrong row (Review Focus 1), planted in a 300-row prompt over a pool whose
/// rows are scaled by powers of two from `2^-6` to `2^2` (so neighbouring scales differ), for the
/// keys and for the values: the scales of key tile 2 (positions 128 to 191) of key/value head 3
/// shifted by one position (each takes the next position's), and the same tile's scales taken
/// from key/value head 4 of the same slots. Each must fail the float64 comparator at rows from
/// 128 and at the 4 query heads of key/value head 3, and nowhere else.
fn attention_prefill_mma_fp8_planted(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let blocks = 64;
    let (fp8, dequantized) = pools(gpu, 180, blocks)?;
    let prompt = Request::new(2000, 0, PLANTED_ROWS, blocks);
    let launch = Launch::of(std::slice::from_ref(&prompt));
    let (want, bound) = want_of(
        &dequantized,
        std::slice::from_ref(&prompt),
        Kind::PrefillMma,
    );
    let got = run_fp8(gpu, &fp8, &launch, None, None, scale())?;
    expect_pass(
        "attention_prefill_mma_fp8_planted, no fault",
        &got,
        &want,
        &|i| bound[i],
    )?;
    let pool_row = |position: usize| {
        let slot =
            prompt.table[position / BLOCK_SIZE] as usize * BLOCK_SIZE + position % BLOCK_SIZE;
        slot * KV_HEADS + HEAD_AT
    };
    let row = HEADS * HEAD_DIM;
    let planted = |i: usize| {
        let (r, head) = (i / row, i / HEAD_DIM % HEADS);
        r >= TILE.start && head / (HEADS / KV_HEADS) == HEAD_AT
    };
    type Fault = fn(&mut [f32], &[f32], usize, usize);
    let faults: [(&str, Fault); 2] = [
        ("shifted by one position", |scales, original, at, next| {
            scales[at] = original[next];
        }),
        (
            "taken from the neighbour head",
            |scales, original, at, _| {
                scales[at] = original[at + 1];
            },
        ),
    ];
    for (which, name) in ["key", "value"].into_iter().enumerate() {
        for (what, fault) in faults {
            let mut scales = [fp8.k_scales.clone(), fp8.v_scales.clone()];
            let original = scales[which].clone();
            for position in TILE {
                fault(
                    &mut scales[which],
                    &original,
                    pool_row(position),
                    pool_row(position + 1),
                );
            }
            let [ks, vs] = scales;
            let faulty = Fp8Pool::from_host(gpu, blocks, (fp8.k.clone(), ks), (fp8.v.clone(), vs))?;
            let got = run_fp8(gpu, &faulty, &launch, None, None, scale())?;
            expect_planted_only(
                &format!(
                    "attention_prefill_mma_fp8_planted, {name} scales of positions 128-191 {what} \
                     (key/value head {HEAD_AT})"
                ),
                &got,
                &want,
                &|i| bound[i],
                &planted,
            )?;
        }
    }
    println!(
        "INFO attention_prefill_mma_fp8_planted: 4 faults (a key tile's scales shifted by one \
         position, the neighbour head's scales; keys and values) each fail at rows from 128, \
         key/value head {HEAD_AT} only"
    );
    Ok(())
}

/// The sanitizer's reduced case: a pool of 80 blocks; three requests (70 rows from 0, 30 from
/// 100, one row at 5) in one launch, then the 30 rows alone: bit-identical to the BF16 kernel on
/// the dequantized pool.
fn attention_prefill_mma_fp8_small(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let blocks = 80;
    let (fp8, dequantized) = pools(gpu, 190, blocks)?;
    let requests = [
        Request::new(2100, 0, 70, blocks),
        Request::new(2101, 100, 30, blocks),
        Request::new(2102, 5, 1, blocks),
    ];
    let both = (&fp8, &dequantized);
    same_as_bf16(
        gpu,
        both,
        &Launch::of(&requests),
        None,
        None,
        "three requests",
    )?;
    let one = Launch::of(&requests[1..2]);
    same_as_bf16(gpu, both, &one, None, None, "30 rows from 100")?;
    Ok(())
}

/// Kernel time of a whole prompt from 0 at 4,096 and 32,768 rows, on the FP8 pool and on the BF16
/// kernel over the dequantized pool (the same keys): the `INFO bench` lines, and the ratio of the
/// two times (0.4.0 K4's target: within 3 % of the BF16 kernel), each the mean of two medians
/// taken in the order BF16, FP8, FP8, BF16. Bytes are the pool's rows read
/// once (132 a row in FP8, 256 in BF16); the work, `q . k` and `p . v` for every visible key.
fn attention_prefill_mma_fp8_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let (fp8, dequantized) = pools(gpu, 200, LONG_BLOCKS)?;
    let s = gpu.stream();
    let ceiling = ceiling_gb_s(gpu)?;
    let peak = mma_probe::measure_peak(gpu).map_err(text)?.tflop_s;
    let kernels = AttentionPrefillMmaKernels::load(gpu.context()).map_err(text)?;
    for rows in [4096usize, 32_768] {
        let launch = Launch::of(&[Request::new(2200, 0, rows, LONG_BLOCKS)]);
        let (matrix, width) = crate::kernels_attention::table_matrix(&launch.tables);
        let paged = PagedRows::new(
            s,
            &launch.positions,
            &launch.seq,
            &matrix,
            width,
            LONG_BLOCKS,
        )
        .map_err(text)?;
        let all: Vec<u32> = (0..rows as u32).collect();
        let set = PrefillRows::new(s, &all, &launch.seq).map_err(text)?;
        let q = upload(gpu, &launch.q)?;
        drop(launch);
        let mut out = zeroed(gpu, rows * HEADS * HEAD_DIM)?;
        let keys_seen: u64 = (1..=rows as u64).sum();
        let flops = 2 * 2 * (HEADS * HEAD_DIM) as u64 * keys_seen;
        let bf16_what = format!("attention_prefill_mma_flash {rows} rows from 0 (BF16 pool)");
        let fp8_what = format!("attention_prefill_mma_flash_fp8 {rows} rows from 0 (FP8 pool)");
        // A-B-B-A: each kernel timed twice, its mean the figure, so a drift of the clocks
        // over the four medians weighs on both alike.
        let mut times = [0.0f64; 2];
        for fp8_turn in [false, true, true, false] {
            let micros = if fp8_turn {
                time_median(gpu, &fp8_what, &mut || {
                    kernels.attention_fp8(
                        s,
                        &q,
                        fp8.view(),
                        &paged,
                        &set,
                        HEADS,
                        KV_HEADS,
                        HEAD_DIM,
                        scale(),
                        &mut out,
                    )
                })?
            } else {
                time_median(gpu, &bf16_what, &mut || {
                    kernels.attention(
                        s,
                        &q,
                        &dequantized.k_device,
                        &dequantized.v_device,
                        &paged,
                        &set,
                        HEADS,
                        KV_HEADS,
                        HEAD_DIM,
                        scale(),
                        &mut out,
                    )
                })?
            };
            times[usize::from(fp8_turn)] += micros / 2.0;
        }
        let [bf16, fp8_time] = times;
        for (what, micros, row_bytes) in [
            (&bf16_what, bf16, 2 * SLOT),
            (&fp8_what, fp8_time, SLOT + 4 * KV_HEADS),
        ] {
            let bytes = (2 * rows * row_bytes) as u64;
            let tflop_s = flops as f64 / (micros * 1e-6) / 1e12;
            println!(
                "{}, {:.1}% of the tensor-core peak ({peak:.1} TFLOP/s)",
                bench_line(what, micros, bytes, flops, ceiling),
                tflop_s / peak * 100.0
            );
        }
        println!(
            "INFO attention_prefill_mma_fp8 {rows} rows from 0: FP8 / BF16 kernel time {:.3}",
            fp8_time / bf16
        );
    }
    Ok(())
}
