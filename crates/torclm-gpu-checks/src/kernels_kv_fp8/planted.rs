//! A scale read for the wrong row gives fluent, wrong text (Review Focus 1). Planted in the FP8
//! pool of four decode rows whose tables share no block, each fault must fail the float64
//! comparator at the planted row and at the query heads of the planted key/value head, and
//! nowhere else.

use std::path::Path;

use torclm_gpu::Gpu;
use torclm_kernels::kv_fp8::{KvFp8Kernels, ROW};
use torclm_kernels::paged::BLOCK_SIZE;

use super::{Fp8Pool, row_of, run_fp8};
use crate::kernels_attention::{HEADS, KV_HEADS, SLOT, slot_of};
use crate::kernels_attention_fast::{Kind, Launch, Pool, Request, want_of};
use crate::kernels_rows::text;
use crate::kit::{expect_pass, expect_planted_only, random_bf16, splitmix};

/// The pool's blocks.
const BLOCKS: usize = 512;
/// The rows' contexts; row 1, the planted one, is short, so one key's weight is large.
const CONTEXTS: [usize; 4] = [600, 40, 4096, 17];
/// The planted row, key/value head and positions: the row scaled down (position 20), its
/// previous position (19, same block), and a row at its natural size (position 25).
const ROW_AT: usize = 1;
const HEAD_AT: usize = 3;
const SCALED: usize = 20;
const NATURAL: usize = 25;

/// Tables for [`CONTEXTS`] over distinct blocks of a shuffled pool.
fn disjoint_tables(seed: u64) -> Vec<Vec<u32>> {
    let mut blocks: Vec<u32> = (0..BLOCKS as u32).collect();
    let mut state = seed;
    for i in (1..blocks.len()).rev() {
        blocks.swap(i, (splitmix(&mut state) % (i as u64 + 1)) as usize);
    }
    let mut free = blocks.into_iter();
    CONTEXTS
        .iter()
        .map(|&c| free.by_ref().take(c.div_ceil(BLOCK_SIZE)).collect())
        .collect()
}

/// The faults: what each does to a copy of the pool's host contents (key codes, key scales,
/// value codes, value scales), given the planted row's index (slot · 8 + head) at positions
/// `SCALED`, `SCALED - 1` and `NATURAL`.
type Fault = fn(&mut [Vec<u8>; 2], &mut [Vec<f32>; 2], usize, (usize, usize, usize));

/// The index of the largest magnitude code in a row (where a flipped bit moves the value most).
fn largest_code(codes: &[u8]) -> usize {
    (0..ROW).max_by_key(|&i| codes[i] & 0x7f).unwrap_or(0)
}

/// Planted, for the keys (`which` 0) and the values (1): the neighbour head's scale (head 4 of
/// the same slot), the previous position's scale (position 19 of the same head), the scale
/// inverted (`1 / s`), and the sign bit of the row's largest code flipped (at position 25, a row
/// at its natural size). Position 20's row of head 3 is scaled down by 16 before quantization,
/// so its neighbours' scales are 16 times its own.
pub(super) fn kv_fp8_planted(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let tables = disjoint_tables(9000);
    let n = BLOCKS * BLOCK_SIZE * SLOT;
    let (mut k, mut v) = (random_bf16(9001, n, 1.0), random_bf16(9002, n, 2.0));
    let scaled = slot_of(&tables[ROW_AT], SCALED) as usize * KV_HEADS + HEAD_AT;
    for x in k[scaled * ROW..][..ROW]
        .iter_mut()
        .chain(v[scaled * ROW..][..ROW].iter_mut())
    {
        *x /= 16.0;
    }
    let bf16 = Pool::new(gpu, BLOCKS, k, v)?;
    let kernels = KvFp8Kernels::load(gpu.context()).map_err(text)?;
    let fp8 = Fp8Pool::quantized(gpu, &kernels, BLOCKS, (&bf16.k_device, &bf16.v_device))?;
    drop(bf16);
    let read = fp8.dequantized(gpu, &kernels)?;
    let requests: Vec<Request> = CONTEXTS
        .iter()
        .zip(&tables)
        .enumerate()
        .map(|(i, (&c, table))| {
            let mut r = Request::new(9100 + 10 * i as u64, c - 1, 1, BLOCKS);
            r.table = table.clone();
            r
        })
        .collect();
    let launch = Launch::of(&requests);
    let (want, bound) = want_of(&read, &requests, Kind::Decode);
    let got = run_fp8(gpu, &fp8, &launch, None, None)?;
    expect_pass("kv_fp8_planted, no fault", &got, &want, &|i| bound[i])?;
    let previous = slot_of(&tables[ROW_AT], SCALED - 1) as usize * KV_HEADS + HEAD_AT;
    let natural = slot_of(&tables[ROW_AT], NATURAL) as usize * KV_HEADS + HEAD_AT;
    let faults: [(&str, Fault); 4] = [
        (
            "the neighbour head's scale",
            |_, scales, which, (at, _, _)| {
                scales[which][at] = scales[which][at + 1];
            },
        ),
        (
            "the previous position's scale",
            |_, scales, which, (at, previous, _)| {
                scales[which][at] = scales[which][previous];
            },
        ),
        ("an inverted scale", |_, scales, which, (at, _, _)| {
            scales[which][at] = 1.0 / scales[which][at];
        }),
        (
            "one code byte flipped",
            |codes, _, which, (_, _, natural)| {
                let row = &mut codes[which][natural * ROW..][..ROW];
                let i = largest_code(row);
                row[i] ^= 0x80;
            },
        ),
    ];
    let planted = |i: usize| {
        let (row, head) = row_of(i);
        row == ROW_AT && head / (HEADS / KV_HEADS) == HEAD_AT
    };
    for (which, name) in ["key", "value"].into_iter().enumerate() {
        for (what, fault) in faults {
            let mut codes = [fp8.k.clone(), fp8.v.clone()];
            let mut scales = [fp8.k_scales.clone(), fp8.v_scales.clone()];
            fault(&mut codes, &mut scales, which, (scaled, previous, natural));
            let [kc, vc] = codes;
            let [ks, vs] = scales;
            let faulty = Fp8Pool::from_host(gpu, BLOCKS, (kc, ks), (vc, vs))?;
            let got = run_fp8(gpu, &faulty, &launch, None, None)?;
            expect_planted_only(
                &format!("kv_fp8_planted, {name}s: {what} (row {ROW_AT}, head {HEAD_AT})"),
                &got,
                &want,
                &|i| bound[i],
                &planted,
            )?;
        }
    }
    println!(
        "INFO kv_fp8_planted: 8 faults (neighbour head's scale, previous position's scale, \
         inverted scale, flipped code; keys and values) each fail at row {ROW_AT}, key/value head \
         {HEAD_AT} only"
    );
    Ok(())
}
