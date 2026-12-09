//! The kit of `qk_norm_rope_store` against the float64 reference: the bound derived from the
//! chain's (`bounds::rope_of_norm`), the exact-input case and the planted faults.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::qk_norm_rope::QkNormRopeKernels;
use torclm_kernels::rope::RopeRows;
use torclm_reference::compare::bounds;
use torclm_reference::ops;

use super::qk::{
    HALF, Inputs, KV_WIDTH, Outputs, Q_WIDTH, ROW, SERVED, SLOTS, fused, positions_and_slots,
    qkv_rows, table, to_bf16,
};
use crate::kernels_attention::{HEAD_DIM, HEADS, KV_HEADS, SLOT, rows_of_table, scatter};
use crate::kernels_rows::{EPS, mean_square_four_rows, text};
use crate::kit::{download, expect_pass, expect_planted, random_bf16, small_integers, upload};

/// The float64 reference: the queries' and keys' heads of `qkv` normalized (`ops::rms_norm`) and
/// rotated (`ops::rope`), and the bound of each output (`bounds::rope_of_norm`), for the rows'
/// table rows. Returns (queries, their bounds, keys, their bounds), `[row][head][head_dim]`.
fn reference(
    qkv: &[f64],
    (q_w, k_w): (&[f64], &[f64]),
    eps: f64,
    table_rows: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let part = |from: usize, width: usize| -> Vec<f64> {
        qkv.chunks(ROW)
            .flat_map(|r| r[from..from + width].iter().copied())
            .collect()
    };
    let one = |x: Vec<f64>, heads: usize, weight: &[f64]| {
        let normed = ops::rms_norm(&x, HEAD_DIM, weight, eps);
        let want = ops::rope(&normed, heads, HEAD_DIM, table_rows);
        let bound = (0..want.len())
            .map(|idx| {
                let (t, j) = (idx / (heads * HEAD_DIM), idx % HEAD_DIM);
                let (base, i) = (idx - j, j % HALF);
                let (c, s) = (
                    table_rows[t * HEAD_DIM + i],
                    table_rows[t * HEAD_DIM + HALF + i],
                );
                let (first, second) = (normed[base + i], normed[base + HALF + i]);
                let (x, y) = if j < HALF {
                    (first, second)
                } else {
                    (second, first)
                };
                let err = |v: f64| (v, bounds::rms_norm(v));
                bounds::rope_of_norm(want[idx], err(x), err(y), c, s)
            })
            .collect();
        (want, bound)
    };
    let (q, q_bound) = one(part(0, Q_WIDTH), HEADS, q_w);
    let (k, k_bound) = one(part(Q_WIDTH, KV_WIDTH), KV_HEADS, k_w);
    (q, q_bound, k, k_bound)
}

/// One launch on host values: the three outputs as float64, from caches of `SLOTS` slots that
/// start as `cache_start`.
fn run_f64(
    gpu: &Gpu,
    kernels: &QkNormRopeKernels,
    (qkv, q_w, k_w): (&[f64], &[f64], &[f64]),
    (positions, slots): (&[u32], &[u32]),
    (table, eps): (&DeviceBuffer<Bf16>, f32),
    cache_start: &[f64],
) -> Result<[Vec<f64>; 3], String> {
    let (qkv, q_w, k_w) = (upload(gpu, qkv)?, upload(gpu, q_w)?, upload(gpu, k_w)?);
    let input = Inputs {
        qkv: &qkv,
        q_w: &q_w,
        k_w: &k_w,
        table,
        eps,
        heads: SERVED,
    };
    let rows = RopeRows::new(
        gpu.stream(),
        positions,
        slots,
        table.len() / HEAD_DIM,
        SLOTS,
    )
    .map_err(text)?;
    let cache = to_bf16(cache_start);
    let q_start = vec![Bf16::from_f32(0.0); positions.len() * Q_WIDTH];
    let mut out = Outputs::new(gpu, (&q_start, &cache, &cache))?;
    fused(gpu, kernels, &input, &rows, &mut out)?;
    Ok([
        download(gpu, &out.q_out)?,
        download(gpu, &out.k_cache)?,
        download(gpu, &out.v_cache)?,
    ])
}

/// The values of `qkv`'s rows (`[row][kv_head][head_dim]`).
fn values(qkv: &[f64]) -> Vec<f64> {
    qkv.chunks(ROW)
        .flat_map(|r| r[Q_WIDTH + KV_WIDTH..].iter().copied())
        .collect()
}

pub(super) fn matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = QkNormRopeKernels::load(gpu.context()).map_err(text)?;
    let positions_max = 4096;
    let host_table = table(positions_max);
    let table = upload(gpu, &host_table)?;
    let cache_start = random_bf16(540, SLOTS * SLOT, 4.0);
    let check =
        |what: &str, n: usize, qkv: &[f64], weights: (&[f64], &[f64]), eps: f32, exact: bool| {
            let (positions, slots) = positions_and_slots(n, 550 + n as u64, positions_max);
            let [q, k, v] = run_f64(
                gpu,
                &kernels,
                (qkv, weights.0, weights.1),
                (&positions, &slots),
                (&table, eps),
                &cache_start,
            )?;
            let table_rows = rows_of_table(&host_table, &positions);
            let (want_q, q_bound, want_k, k_bound) =
                reference(qkv, weights, f64::from(eps), &table_rows);
            let want_k = scatter(&cache_start, &want_k, &slots);
            let k_bound = scatter(&vec![0.0; cache_start.len()], &k_bound, &slots);
            let want_v = scatter(&cache_start, &values(qkv), &slots);
            let pick = |b: &[f64], i: usize| if exact { bounds::exact() } else { b[i] };
            expect_pass(&format!("{what}, Q"), &q, &want_q, &|i| pick(&q_bound, i))?;
            expect_pass(&format!("{what}, K cache"), &k, &want_k, &|i| {
                pick(&k_bound, i)
            })?;
            expect_pass(&format!("{what}, V cache"), &v, &want_v, &|_| {
                bounds::exact()
            })?;
            Ok::<_, String>(())
        };
    let (q_w, k_w) = (
        random_bf16(560, HEAD_DIM, 2.0),
        random_bf16(561, HEAD_DIM, 2.0),
    );
    for n in [1, 17, 1143] {
        let qkv = qkv_rows(n, 570 + n as u64);
        check(
            &format!("qk_norm_rope {n} rows"),
            n,
            &qkv,
            (&q_w, &k_w),
            EPS,
            false,
        )?;
    }
    // The exact-input case: every head with mean square 4 (`ops::rms_norm`'s exact rows), `eps =
    // 0` and integer weights make each norm output exact, and the rotation is exact on its
    // inputs: bound zero everywhere.
    let n = 17;
    let q_heads = mean_square_four_rows(n * HEADS, HEAD_DIM, 580);
    let k_heads = mean_square_four_rows(n * KV_HEADS, HEAD_DIM, 581);
    let v = random_bf16(582, n * KV_WIDTH, 4.0);
    let qkv: Vec<f64> = (0..n)
        .flat_map(|t| {
            let q = &q_heads[t * Q_WIDTH..(t + 1) * Q_WIDTH];
            let k = &k_heads[t * KV_WIDTH..(t + 1) * KV_WIDTH];
            let v = &v[t * KV_WIDTH..(t + 1) * KV_WIDTH];
            q.iter().chain(k).chain(v).copied().collect::<Vec<_>>()
        })
        .collect();
    let (q_int, k_int) = (
        small_integers(583, HEAD_DIM, 8),
        small_integers(584, HEAD_DIM, 8),
    );
    check(
        "qk_norm_rope exact inputs",
        n,
        &qkv,
        (&q_int, &k_int),
        0.0,
        true,
    )?;
    // Planted faults, each caught where it was planted: a query weight negated (its column and
    // the column it pairs with, in every query head), a key weight negated (the same in the K
    // cache), one value changed (its place in the V cache).
    let qkv = qkv_rows(n, 590);
    let (positions, slots) = positions_and_slots(n, 550 + n as u64, positions_max);
    let table_rows = rows_of_table(&host_table, &positions);
    let (want_q, q_bound, want_k, k_bound) =
        reference(&qkv, (&q_w, &k_w), f64::from(EPS), &table_rows);
    let want_k = scatter(&cache_start, &want_k, &slots);
    let k_bound = scatter(&vec![0.0; cache_start.len()], &k_bound, &slots);
    let launch = |qkv: &[f64], q_w: &[f64], k_w: &[f64]| {
        run_f64(
            gpu,
            &kernels,
            (qkv, q_w, k_w),
            (&positions, &slots),
            (&table, EPS),
            &cache_start,
        )
    };
    let mut faulty = q_w.clone();
    faulty[5] = -q_w[5];
    let [q, ..] = launch(&qkv, &faulty, &k_w)?;
    expect_planted(
        "qk_norm_rope planted query weight",
        &q,
        &want_q,
        &|i| q_bound[i],
        &|i| matches!(i % HEAD_DIM, 5 | 69),
    )?;
    let mut faulty = k_w.clone();
    faulty[100] = -k_w[100];
    let [_, k, _] = launch(&qkv, &q_w, &faulty)?;
    expect_planted(
        "qk_norm_rope planted key weight",
        &k,
        &want_k,
        &|i| k_bound[i],
        &|i| matches!(i % HEAD_DIM, 36 | 100),
    )?;
    let at = 7 * ROW + Q_WIDTH + KV_WIDTH + 2 * HEAD_DIM + 9;
    let mut faulty = qkv.clone();
    faulty[at] = 64.0;
    let [_, _, v] = launch(&faulty, &q_w, &k_w)?;
    let want_v = scatter(&cache_start, &values(&qkv), &slots);
    let planted = slots[7] as usize * SLOT + 2 * HEAD_DIM + 9;
    expect_planted(
        "qk_norm_rope planted value",
        &v,
        &want_v,
        &|_| bounds::exact(),
        &|i| i == planted,
    )
}
