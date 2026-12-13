//! The decode attention over an FP8 pool: against the BF16 kernel on the dequantized pool (bit for
//! bit), against float64 (the BF16 kernel's bound, on the dequantized values; the exact-input case
//! at zero), and its batch invariance.

use std::path::Path;

use torclm_gpu::Gpu;
use torclm_kernels::kv_fp8::{KvFp8Kernels, ROW};
use torclm_kernels::paged::BLOCK_SIZE;
use torclm_reference::bf16;
use torclm_reference::compare::bounds;

use super::{Fp8Pool, run_fp8, varied_pool};
use crate::kernels_attention::{HEAD_DIM, HEADS, SLOT, report_fp32_part};
use crate::kernels_attention_fast::{Kind, Launch, Pool, Request, first_difference, run, want_of};
use crate::kernels_rows::text;
use crate::kit::{expect_pass, small_integers};

/// The decode contexts of the BF16 kernel's checks: one key, around the first block (15, 16, 17),
/// around the first split boundary (511, 512, 513), 4,096 and 32,768.
const CONTEXTS: [usize; 9] = [1, 15, 16, 17, 511, 512, 513, 4096, 32_768];
/// The pool: room for a 32,768-position table (2,048 blocks) and the free block.
const BLOCKS: usize = 2304;
/// Values of one row of the output.
const OUT_ROW: usize = HEADS * HEAD_DIM;

/// `n` decode rows, row `i` a request of its own at context `CONTEXTS[(i + shift) % 9]`.
fn decode_rows(seed: u64, n: usize, shift: usize) -> Vec<Request> {
    (0..n)
        .map(|i| {
            let context = CONTEXTS[(i + shift) % CONTEXTS.len()];
            Request::new(seed + 10 * i as u64, context - 1, 1, BLOCKS)
        })
        .collect()
}

/// A [`varied_pool`] quantized by `kv_fp8_quantize`, and the pool `kv_fp8_dequantize` reads back
/// from it (equal, bit for bit, to the CPU's `kv_read`, which gives its host values).
fn pools(gpu: &Gpu, seed: u64) -> Result<(Fp8Pool, Pool), String> {
    let kernels = KvFp8Kernels::load(gpu.context()).map_err(text)?;
    let fp8 = {
        let bf16 = varied_pool(gpu, seed, BLOCKS)?;
        Fp8Pool::quantized(gpu, &kernels, BLOCKS, (&bf16.k_device, &bf16.v_device))?
    };
    let dequantized = fp8.dequantized(gpu, &kernels)?;
    Ok((fp8, dequantized))
}

/// One row at each of the nine contexts alone, then batches of 2 to 16 rows over the contexts in
/// turn (one group, one query head a split block for the smallest launches, four for the
/// others): the FP8 kernel's output equals `attention_decode`'s over the dequantized pool, every
/// bit.
pub(super) fn attention_decode_fp8_equals_bf16_on_dequantized(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    let (fp8, dequantized) = pools(gpu, 50)?;
    let mut launches: Vec<Vec<Request>> = (0..CONTEXTS.len())
        .map(|c| decode_rows(3000 + 10 * c as u64, 1, c))
        .collect();
    launches.extend((2..=16).map(|n| decode_rows(3100 + 100 * n as u64, n, n)));
    for requests in &launches {
        let launch = Launch::of(requests);
        let want = run(gpu, Kind::Decode, &dequantized, &launch, None, None)?;
        let got = run_fp8(gpu, &fp8, &launch, None, None)?;
        if let Some(diff) = first_difference(&want, &got) {
            let contexts: Vec<u32> = launch.positions.iter().map(|p| p + 1).collect();
            return Err(format!(
                "attention_decode_fp8, {} rows at contexts {contexts:?}, against attention_decode \
                 on the dequantized pool: {diff}",
                launch.rows()
            ));
        }
    }
    println!(
        "INFO attention_decode_fp8: bit-identical to attention_decode on the dequantized pool at \
         contexts 1, 15, 16, 17, 511, 512, 513, 4,096 and 32,768 alone and in batches of 2 to 16"
    );
    Ok(())
}

/// Against float64 on the CPU's reading of the codes, with the BF16 kernel's bound
/// (`bounds::attention_rescaled`, depth 10, one rescale past 512 keys): launches of 1 row
/// (32,768), 7 rows (1 to 513), 40 rows (every context; groups of 16, 16 and 8) and 1 row at 17
/// and at 513. Then the exact-input case at bound zero.
pub(super) fn attention_decode_fp8_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let (fp8, dequantized) = pools(gpu, 60)?;
    for (n, shift, seed) in [
        (1usize, 8usize, 4001u64),
        (7, 0, 4007),
        (40, 0, 4040),
        (1, 3, 4101),
        (1, 6, 4102),
    ] {
        let requests = decode_rows(seed, n, shift);
        let launch = Launch::of(&requests);
        let (want, bound) = want_of(&dequantized, &requests, Kind::Decode);
        let got = run_fp8(gpu, &fp8, &launch, None, None)?;
        let contexts: Vec<u32> = launch.positions.iter().map(|p| p + 1).collect();
        let what = format!("attention_decode_fp8, {n} rows at contexts {contexts:?}");
        expect_pass(&what, &got, &want, &|i| bound[i])?;
        report_fp32_part(&what, &got, &want, &|i| bound[i]);
    }
    exact_inputs(gpu)
}

/// Every score equal makes the softmax exact (`exp(0)` is 1, every split weight is 1): each
/// key/value head holds the same key at every position. Keys and values are integers up to 7 in
/// magnitude with 7 in each row, so each row's scale is `7 / 448 = 2^-6` and every code holds
/// `64 x` exactly: the pool reads back the integers. Queries are small integers, the scale one
/// half, and the contexts powers of two (1, 2, 64, 1,024, 4,096): the output is the exact mean
/// of the visible values, rounded once to BF16. Bound zero.
fn exact_inputs(gpu: &Gpu) -> Result<(), String> {
    let blocks = 257;
    let row_of_seven = |seed: u64, n: usize| {
        let mut values = small_integers(seed, n, 7);
        for row in values.chunks_mut(ROW) {
            row[0] = 7.0;
        }
        values
    };
    let key = row_of_seven(510, SLOT);
    let k: Vec<f64> = (0..blocks * BLOCK_SIZE)
        .flat_map(|_| key.iter().copied())
        .collect();
    let v = row_of_seven(511, blocks * BLOCK_SIZE * SLOT);
    let pool = Pool::new(gpu, blocks, k, v)?;
    let kernels = KvFp8Kernels::load(gpu.context()).map_err(text)?;
    let fp8 = Fp8Pool::quantized(gpu, &kernels, blocks, (&pool.k_device, &pool.v_device))?;
    let read = fp8.dequantized(gpu, &kernels)?;
    if read.k != pool.k || read.v != pool.v {
        return Err(
            "attention_decode_fp8 exact inputs: the FP8 pool does not read back the \
                    integers"
                .to_string(),
        );
    }
    let positions = [0u32, 1, 63, 1023, 4095];
    let q = small_integers(610, positions.len() * OUT_ROW, 8);
    let requests: Vec<Request> = positions
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let mut r = Request::at(710 + i as u64, vec![p], blocks);
            r.q = q[i * OUT_ROW..][..OUT_ROW].to_vec();
            r
        })
        .collect();
    let mut want = Vec::new();
    for r in &requests {
        let held = r.positions[0] as usize + 1;
        let (_, values) = pool.gather(&r.table, held);
        for head in 0..HEADS {
            let kv = head / (HEADS / crate::kernels_attention::KV_HEADS);
            for d in 0..HEAD_DIM {
                let sum: f64 = (0..held)
                    .map(|p| values[p * SLOT + kv * HEAD_DIM + d])
                    .sum();
                want.push(bf16::round(sum / held as f64));
            }
        }
    }
    let got = run_fp8(gpu, &fp8, &Launch::of(&requests), None, Some(0.5))?;
    expect_pass(
        "attention_decode_fp8 exact inputs, contexts 1, 2, 64, 1,024, 4,096",
        &got,
        &want,
        &|_| bounds::exact(),
    )?;
    Ok(())
}

/// A row alone, then as row 7 of 16 rows of other contexts and tables, then as row 20 of 40:
/// bit-identical, as for the BF16 kernel. Rows at contexts 4,096, 19 and 600.
pub(super) fn attention_decode_fp8_batch_invariance(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    let (fp8, _) = pools(gpu, 70)?;
    for (context, seed) in [(4096usize, 5100u64), (19, 5110), (600, 5120)] {
        let target = || Request::new(seed, context - 1, 1, BLOCKS);
        let alone = run_fp8(gpu, &fp8, &Launch::of(&[target()]), None, None)?;
        for (n, at) in [(16usize, 7usize), (40, 20)] {
            let mut requests = decode_rows(6100 + n as u64, n - 1, 3);
            requests.insert(at, target());
            let got = run_fp8(gpu, &fp8, &Launch::of(&requests), None, None)?;
            if let Some(diff) = first_difference(&alone, &got[at * OUT_ROW..][..OUT_ROW]) {
                return Err(format!(
                    "attention_decode_fp8: the row at {context} alone and as row {at} of {n}: \
                     {diff}"
                ));
            }
        }
    }
    println!(
        "INFO attention_decode_fp8: the rows at contexts 4,096, 19 and 600 are bit-identical \
         alone, as row 7 of 16 and as row 20 of 40"
    );
    Ok(())
}
