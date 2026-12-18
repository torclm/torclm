//! The fast attention kernels at their edges: a reduced case for the sanitizer, exact inputs, a
//! huge score, refused launches and rows the kernels must ignore.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Arena, Gpu, GpuError, Region};
use torclm_kernels::Bf16;
use torclm_kernels::attention_decode::AttentionDecodeKernels;
use torclm_kernels::attention_prefill::{AttentionPrefillKernels, PrefillRows};
use torclm_kernels::attention_prefill_mma::AttentionPrefillMmaKernels;
use torclm_kernels::paged::{BLOCK_SIZE, PagedRows, RowSet};
use torclm_reference::compare::bounds;

use super::{
    Kind, Launch, Pool, Request, decode_scratch, exact_splits, reference, run, run_paged, want_of,
};
use crate::kernels_attention::{HEAD_DIM, HEADS, KV_HEADS, SLOT, table_matrix};
use crate::kernels_rows::{text, zeroed};
use crate::kit::{expect_pass, random_bf16, small_integers, upload};

/// Values of one row of the output.
const ROW: usize = HEADS * HEAD_DIM;

/// The reduced case the sanitizer runs (`--only attention_fast_small`): a prefill of three
/// requests (70 rows from 0, 30 from 100 and 9 from 1,000) on both prefill kernels, and decode
/// rows at contexts 1, 17, 600 and 1,100 (two and three splits) in one launch (4 heads a split
/// block), then the row at 600 alone (one head a block), each within its bound.
pub(super) fn attention_fast_small(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let pool = Pool::random(gpu, 50, 128)?;
    let prompts = [
        Request::new(400, 0, 70, 128),
        Request::new(410, 100, 30, 128),
        Request::new(420, 1000, 9, 128),
    ];
    let decodes: Vec<Request> = [1usize, 17, 600, 1100]
        .iter()
        .enumerate()
        .map(|(i, &c)| Request::new(430 + 10 * i as u64, c - 1, 1, 128))
        .collect();
    for (kind, requests) in [
        (Kind::Prefill, &prompts[..]),
        (Kind::PrefillMma, &prompts[..]),
        (Kind::Decode, &decodes[..]),
        (Kind::Decode, &decodes[2..3]),
    ] {
        let launch = Launch::of(requests);
        let (want, bound) = want_of(&pool, requests, kind);
        let got = run(gpu, kind, &pool, &launch, None, None)?;
        expect_pass(
            &format!("attention_fast_small, {kind:?}"),
            &got,
            &want,
            &|i| bound[i],
        )?;
    }
    Ok(())
}

/// Every score equal makes softmax exact (`exp(0)` is 1, the running maximum never grows, every
/// split weight is 1): each key/value head holds the same key at every position, queries and
/// values are small integers, the scale is one half, and the contexts are powers of two (1, 2, 64,
/// 1,024, 4,096). Planted: a key from the future at position 2,047, which bound zero must catch
/// (M4a S2 review, M3). The output is the exact mean of the visible values: bound zero, for the
/// tensor-core kernel too (a weight of 1 is exact in BF16, the products are exact and the sums
/// of small integers are exact whether the tensor cores truncate or not). Prefill: the five rows
/// in one tile of one request (positions 0, 1, 63, 1,023, 4,095); decode: five rows.
pub(super) fn attention_fast_exact_inputs(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let blocks = 257;
    let key = small_integers(500, SLOT, 8);
    let k: Vec<f64> = (0..blocks * BLOCK_SIZE)
        .flat_map(|_| key.iter().copied())
        .collect();
    let v = small_integers(501, blocks * BLOCK_SIZE * SLOT, 200);
    let pool = Pool::new(gpu, blocks, k, v)?;
    let positions: Vec<u32> = vec![0, 1, 63, 1023, 4095];
    let q = small_integers(600, positions.len() * ROW, 8);
    for kind in [Kind::Prefill, Kind::PrefillMma, Kind::Decode] {
        let mut requests = Vec::new();
        if kind != Kind::Decode {
            let mut r = Request::at(700, positions.clone(), blocks);
            r.q = q.clone();
            requests.push(r);
        } else {
            for (i, &p) in positions.iter().enumerate() {
                let mut r = Request::at(700 + i as u64, vec![p], blocks);
                r.q = q[i * ROW..][..ROW].to_vec();
                requests.push(r);
            }
        }
        let launch = Launch::of(&requests);
        let want = exact_reference(&pool, &requests);
        let got = run_with_scale(gpu, kind, &pool, &launch, 0.5)?;
        expect_pass(
            &format!("attention_fast exact inputs, {kind:?}, contexts 1, 2, 64, 1,024, 4,096"),
            &got,
            &want,
            &|_| bounds::exact(),
        )?;
    }
    // Planted at a long position, where the bound of random inputs would hide one key among
    // thousands: the row at 2,047 (context 2,048, an exact mean) given position 2,048 on the
    // device sees one key of its future, and bound zero must catch it, on both prefill kernels.
    for kind in [Kind::Prefill, Kind::PrefillMma] {
        let mut leaked = Request::at(710, vec![2048], blocks);
        leaked.q = q[..ROW].to_vec();
        let truth = Request {
            positions: vec![2047],
            table: leaked.table.clone(),
            q: leaked.q.clone(),
            heads: HEADS,
        };
        let want = exact_reference(&pool, std::slice::from_ref(&truth));
        let got = run_with_scale(gpu, kind, &pool, &Launch::of(&[leaked]), 0.5)?;
        crate::kit::expect_planted(
            &format!("attention_fast exact inputs, {kind:?}, planted key from the future at 2,047"),
            &got,
            &want,
            &|_| bounds::exact(),
            &|_| true,
        )?;
    }
    Ok(())
}

/// The exact mean of the visible values of each (row, head): every score is equal.
pub(super) fn exact_reference(pool: &Pool, requests: &[Request]) -> Vec<f64> {
    let mut want = Vec::new();
    for r in requests {
        let (_, v) = pool.gather(
            &r.table,
            r.positions.iter().max().map_or(0, |&p| p as usize + 1),
        );
        for &p in &r.positions {
            let context = p as usize + 1;
            for head in 0..HEADS {
                let kv = head / (HEADS / KV_HEADS);
                for d in 0..HEAD_DIM {
                    let sum: f64 = (0..context).map(|j| v[j * SLOT + kv * HEAD_DIM + d]).sum();
                    want.push(torclm_reference::bf16::round(sum / context as f64));
                }
            }
        }
    }
    want
}

/// [`run`] with another scale (the exact case's one half).
pub(super) fn run_with_scale(
    gpu: &Gpu,
    kind: Kind,
    pool: &Pool,
    launch: &Launch,
    scale: f32,
) -> Result<Vec<f64>, String> {
    let (matrix, width) = table_matrix(&launch.tables);
    let s = gpu.stream();
    let paged = PagedRows::new(
        s,
        &launch.positions,
        &launch.seq,
        &matrix,
        width,
        pool.blocks,
    )
    .map_err(text)?;
    let all: Vec<u32> = (0..launch.rows() as u32).collect();
    let q = upload(gpu, &launch.q)?;
    let mut out = zeroed(gpu, launch.q.len())?;
    let (k, v) = (&pool.k_device, &pool.v_device);
    match kind {
        Kind::Prefill => AttentionPrefillKernels::load(gpu.context())
            .map_err(text)?
            .attention(
                s,
                &q,
                k,
                v,
                &paged,
                &PrefillRows::new(s, &all, &launch.seq).map_err(text)?,
                HEADS,
                KV_HEADS,
                HEAD_DIM,
                scale,
                &mut out,
            ),
        Kind::PrefillMma => AttentionPrefillMmaKernels::load(gpu.context())
            .map_err(text)?
            .attention(
                s,
                &q,
                k,
                v,
                &paged,
                &PrefillRows::new(s, &all, &launch.seq).map_err(text)?,
                HEADS,
                KV_HEADS,
                HEAD_DIM,
                scale,
                &mut out,
            ),
        Kind::Decode => AttentionDecodeKernels::load(gpu.context())
            .map_err(text)?
            .attention(
                s,
                &q,
                k,
                v,
                &paged,
                &RowSet::new(s, &all, launch.rows()).map_err(text)?,
                HEADS,
                KV_HEADS,
                HEAD_DIM,
                scale,
                &mut decode_scratch(gpu, paged.positions_end())?,
                &mut out,
                exact_splits(&paged),
            ),
    }
    .map_err(text)?;
    crate::kit::download(gpu, &out)
}

/// A score of about 10^4 on one key: the maximum subtracted first keeps every weight finite, the
/// key's weight is exactly 1 and every other one 0, so the output is exactly that key's value.
/// Prefill: a row at context 31 (the key at 7) and one at context 100 (the key at 70, in the
/// second key tile, where it raises the running maximum); decode: the same two, and context
/// 1,100 with the key at 600 (in the second of three splits).
pub(super) fn attention_fast_survives_a_huge_score(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    let cases = [(31usize, 7usize), (100, 70), (1100, 600)];
    for kind in [Kind::Prefill, Kind::PrefillMma, Kind::Decode] {
        for &(context, huge) in &cases[..if kind == Kind::Decode { 3 } else { 2 }] {
            let blocks = context.div_ceil(BLOCK_SIZE) + 1;
            // The identity table: position p is slot p.
            let mut k = random_bf16(700, blocks * BLOCK_SIZE * SLOT, 1.0);
            k[huge * SLOT..][..SLOT].fill(100.0);
            let v = random_bf16(701, blocks * BLOCK_SIZE * SLOT, 2.0);
            let pool = Pool::new(gpu, blocks, k, v)?;
            let request = Request {
                positions: vec![(context - 1) as u32],
                table: (0..context.div_ceil(BLOCK_SIZE) as u32).collect(),
                q: vec![8.0; ROW],
                heads: HEADS,
            };
            let what = format!("attention_fast huge score, {kind:?}, context {context}");
            let (want, bound) = reference(&pool, &request, kind);
            let got = run(gpu, kind, &pool, &Launch::of(&[request]), None, None)?;
            if let Some(i) = got.iter().position(|v| !v.is_finite()) {
                return Err(format!("{what}: output {i} is {}", got[i]));
            }
            expect_pass(&what, &got, &want, &|i| bound[i])?;
            let value: Vec<f64> = (0..ROW)
                .map(|i| {
                    let (head, d) = (i / HEAD_DIM, i % HEAD_DIM);
                    pool.v[huge * SLOT + (head / (HEADS / KV_HEADS)) * HEAD_DIM + d]
                })
                .collect();
            expect_pass(&format!("{what}, the key's value"), &got, &value, &|_| {
                bounds::exact()
            })?;
        }
    }
    Ok(())
}

/// A launch whose sizes or values are wrong is refused with `KernelLaunch`, before anything runs:
/// short buffers, a pool larger than the cache, a row set of another launch, head size 64, heads
/// not a multiple of the key/value heads, zero heads, a NaN scale, `q` or a cache 2 bytes past a
/// 16-byte boundary, and (decode) a scratch too short for the context. A valid launch passes.
pub(super) fn attention_fast_refuses_bad_launches(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    // Two rows of two heads, one key/value head, a pool of one block (16 slots).
    let s = gpu.stream();
    let buf = |n: usize| upload(gpu, &random_bf16(80, n, 1.0));
    let q = buf(2 * 2 * HEAD_DIM)?;
    let cache = buf(16 * HEAD_DIM)?;
    let short = buf(HEAD_DIM)?;
    let one_block: Vec<u32> = vec![0];
    let paged = PagedRows::new(s, &[0, 1], &[0, 0], &one_block, 1, 1).map_err(text)?;
    let bigger_pool = PagedRows::new(s, &[0, 1], &[0, 0], &[0, 1], 2, 2).map_err(text)?;
    let three = PagedRows::new(s, &[0, 1, 2], &[0, 0, 0], &one_block, 1, 1).map_err(text)?;
    let arena = Arena::new(gpu, 1 << 20).map_err(text)?;
    let view = |offset: u64, values: usize| {
        let region = Region {
            offset,
            bytes: 2 * values as u64,
        };
        arena.view_as::<Bf16>(gpu, &region).map_err(text)
    };
    let (q_bad, cache_bad) = (
        view(4096 + 2, 4 * HEAD_DIM)?,
        view(65_536 + 2, 16 * HEAD_DIM)?,
    );
    let prefill = AttentionPrefillKernels::load(gpu.context()).map_err(text)?;
    let prefill_mma = AttentionPrefillMmaKernels::load(gpu.context()).map_err(text)?;
    let decode = AttentionDecodeKernels::load(gpu.context()).map_err(text)?;
    let p_rows = PrefillRows::new(s, &[0, 1], &[0, 0]).map_err(text)?;
    let d_rows = RowSet::new(s, &[0, 1], 2).map_err(text)?;
    let mut out = zeroed(gpu, 2 * 2 * HEAD_DIM)?;
    let mut short_out = zeroed(gpu, HEAD_DIM)?;
    let mut scratch = decode_scratch(gpu, 16)?;
    let mut short_scratch = DeviceBuffer::<f32>::zeroed(s, 16).map_err(text)?;
    type Shape = (usize, usize, usize, f32);
    /// What, q, the caches, the paged rows, the shape, a short output, a short scratch.
    type Case<'a> = (
        &'a str,
        &'a DeviceBuffer<Bf16>,
        &'a DeviceBuffer<Bf16>,
        &'a PagedRows,
        Shape,
        bool,
        bool,
    );
    let good: Shape = (2, 1, HEAD_DIM, 0.5);
    let cases: [Case; 13] = [
        ("a valid launch", &q, &cache, &paged, good, false, false),
        ("q too short", &short, &cache, &paged, good, false, false),
        ("cache too short", &q, &short, &paged, good, false, false),
        ("output too short", &q, &cache, &paged, good, true, false),
        (
            "a pool beyond the cache",
            &q,
            &cache,
            &bigger_pool,
            good,
            false,
            false,
        ),
        (
            "a row set of another launch",
            &q,
            &cache,
            &three,
            good,
            false,
            false,
        ),
        (
            "head_dim 64",
            &q,
            &cache,
            &paged,
            (2, 1, 64, 0.5),
            false,
            false,
        ),
        (
            "heads not a multiple",
            &q,
            &cache,
            &paged,
            (3, 2, HEAD_DIM, 0.5),
            false,
            false,
        ),
        (
            "zero heads",
            &q,
            &cache,
            &paged,
            (0, 1, HEAD_DIM, 0.5),
            false,
            false,
        ),
        (
            "NaN scale",
            &q,
            &cache,
            &paged,
            (2, 1, HEAD_DIM, f32::NAN),
            false,
            false,
        ),
        ("q misaligned", &q_bad, &cache, &paged, good, false, false),
        (
            "cache misaligned",
            &q,
            &cache_bad,
            &paged,
            good,
            false,
            false,
        ),
        (
            "decode scratch too short",
            &q,
            &cache,
            &paged,
            good,
            false,
            true,
        ),
    ];
    for (i, (what, q, cache, paged, (heads, kv, hd, sc), short_o, short_s)) in
        cases.into_iter().enumerate()
    {
        let out = if short_o { &mut short_out } else { &mut out };
        let (p, pm) = if short_s {
            (Ok(()), Ok(()))
        } else {
            (
                prefill.attention(s, q, cache, cache, paged, &p_rows, heads, kv, hd, sc, out),
                prefill_mma.attention(s, q, cache, cache, paged, &p_rows, heads, kv, hd, sc, out),
            )
        };
        let scratch = if short_s {
            &mut short_scratch
        } else {
            &mut scratch
        };
        let d = decode.attention(
            s,
            q,
            cache,
            cache,
            paged,
            &d_rows,
            heads,
            kv,
            hd,
            sc,
            scratch,
            out,
            exact_splits(paged),
        );
        for (kernel, result) in [("prefill", p), ("prefill_mma", pm), ("decode", d)] {
            match (i == 0 || (short_s && kernel != "decode"), result) {
                (true, Ok(())) | (false, Err(GpuError::KernelLaunch { .. })) => {}
                (true, Err(e)) => return Err(format!("{kernel}, {what}: refused: {e}")),
                (false, Ok(())) => return Err(format!("{kernel}, {what}: was accepted")),
                (false, Err(e)) => return Err(format!("{kernel}, {what}: wrong error: {e}")),
            }
        }
        s.synchronize().map_err(text)?;
    }
    Ok(())
}

/// Rows the kernels must ignore write nothing, and the rows beside them are right. Only the
/// constructor that exists to test this lets them through (`PagedRows::new` refuses them): a row
/// whose table has an entry outside the pool, a row whose sequence has no table, a row past its
/// table's width. Prefill: each bad row is the first row of a tile of its own, between two good
/// tiles; decode: the bad rows between good ones.
pub(super) fn attention_fast_ignores_bad_tables(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let blocks = 64;
    let pool = Pool::random(gpu, 60, blocks)?;
    // Sequence 0: good, rows at 20 and 21 (prefill: 0..22); sequence 1: an entry outside the pool.
    for kind in [Kind::Prefill, Kind::PrefillMma, Kind::Decode] {
        let good = if kind != Kind::Decode {
            Request::new(800, 0, 22, blocks)
        } else {
            Request::new(800, 20, 2, blocks)
        };
        let n_good = good.positions.len();
        let mut bad_table = super::random_table(810, 1, blocks);
        bad_table[0] = blocks as u32;
        let tables = vec![good.table.clone(), bad_table];
        // Rows: the good ones, then entry outside the pool, no table (sequence 2), past the width.
        let mut positions = good.positions.clone();
        positions.extend([0, 0, 2 * BLOCK_SIZE as u32]);
        let mut seq = vec![0u32; n_good];
        seq.extend([1, 2, 1]);
        let (matrix, width) = table_matrix(&tables);
        if PagedRows::new(gpu.stream(), &positions, &seq, &matrix, width, blocks).is_ok() {
            return Err("rows outside the pool were accepted".to_string());
        }
        let paged = PagedRows::new_allowing_out_of_range(
            gpu.stream(),
            &positions,
            &seq,
            &matrix,
            width,
            blocks,
        )
        .map_err(text)?;
        let rows = positions.len();
        let mut q = random_bf16(820, rows * ROW, 1.0);
        q[..n_good * ROW].copy_from_slice(&good.q);
        let launch = Launch {
            q,
            positions,
            seq,
            tables,
            heads: HEADS,
        };
        let marker = random_bf16(830, rows * ROW, 1.0);
        let (want_good, bound_good) = reference(&pool, &good, kind);
        let mut want = marker.clone();
        want[..n_good * ROW].copy_from_slice(&want_good);
        let mut bound = vec![0.0; want.len()];
        bound[..n_good * ROW].copy_from_slice(&bound_good);
        let got = run_paged(gpu, kind, &pool, &launch, &paged, None, Some(&marker))?;
        expect_pass(
            &format!("attention_fast with bad tables, {kind:?}"),
            &got,
            &want,
            &|i| bound[i],
        )?;
    }
    Ok(())
}
