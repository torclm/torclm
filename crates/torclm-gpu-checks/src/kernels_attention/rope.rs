//! Checks of `rope_apply_and_store`.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::rope::{RopeKernels, RopeRows};
use torclm_kernels::{Bf16, Strided};
use torclm_reference::compare::bounds;
use torclm_reference::ops;

use super::{CAPACITY, HEAD_DIM, HEADS, KV_HEADS, SLOT, full_table, rows_of_table, scatter};
use crate::kernels_rows::{ceiling_gb_s, text, zeroed};
use crate::kit::{
    bench, download, expect_pass, expect_planted, random_bf16, small_integers, upload,
};

/// What one launch gave: the three outputs.
pub(super) struct Run {
    pub(super) q_out: Vec<f64>,
    pub(super) k_cache: Vec<f64>,
    pub(super) v_cache: Vec<f64>,
}

/// Checked rows for a table of `CAPACITY` positions and a cache of `slot_capacity` slots, or,
/// when some are out of range (to check the kernel's own range checks), the constructor that
/// lets those through.
fn rows_for(
    gpu: &Gpu,
    positions: &[u32],
    slots: &[u32],
    slot_capacity: usize,
) -> Result<RopeRows, String> {
    let in_range = positions.iter().all(|&p| (p as usize) < CAPACITY)
        && slots.iter().all(|&s| (s as usize) < slot_capacity);
    if in_range {
        RopeRows::new(gpu.stream(), positions, slots, CAPACITY, slot_capacity)
    } else {
        RopeRows::new_allowing_out_of_range(gpu.stream(), positions, slots, CAPACITY, slot_capacity)
    }
    .map_err(text)
}

/// Values of a fused q/k/v row, and where its values start: the layout `run` gives the kernel.
const FUSED_ROW: usize = (HEADS + 2 * KV_HEADS) * HEAD_DIM;
const FUSED_V: usize = (HEADS + KV_HEADS) * HEAD_DIM;
/// What fills the queries' and keys' places of the fused rows: a BF16 value no check's `v` holds
/// (they stay within 200), so a value read from the wrong place shows in the V cache.
const NOT_V: f64 = 12_288.0;

/// `v`'s rows (of [`SLOT`] values) placed where a fused q/k/v output holds them, the rest
/// [`NOT_V`]: the layout the engine passes.
pub(super) fn fused_v(v: &[f64]) -> Vec<f64> {
    v.chunks(SLOT)
        .flat_map(|row| std::iter::repeat_n(NOT_V, FUSED_V).chain(row.iter().copied()))
        .collect()
}

/// Where [`fused_v`] put the values.
pub(super) const FUSED_V_AT: Strided = Strided {
    offset: FUSED_V,
    stride: FUSED_ROW,
};

/// Runs the kernel on rows at `positions` stored at `slots`, over caches and `q_out` that start
/// as given (the caches' length sets the slot capacity). `v` is read where the engine reads it,
/// inside fused q/k/v rows ([`fused_v`]).
pub(super) fn run(
    gpu: &Gpu,
    kernels: &RopeKernels,
    (q, k, v): (&[f64], &[f64], &[f64]),
    (positions, slots): (&[u32], &[u32]),
    table: &DeviceBuffer<Bf16>,
    (q_out0, k_cache0, v_cache0): (&[f64], &[f64], &[f64]),
) -> Result<Run, String> {
    let (mut q_out, mut k_cache, mut v_cache) = (
        upload(gpu, q_out0)?,
        upload(gpu, k_cache0)?,
        upload(gpu, v_cache0)?,
    );
    let rows = rows_for(gpu, positions, slots, k_cache0.len() / SLOT)?;
    kernels
        .apply_and_store(
            gpu.stream(),
            &upload(gpu, q)?,
            &upload(gpu, k)?,
            (&upload(gpu, &fused_v(v))?, FUSED_V_AT),
            &rows,
            table,
            positions.len(),
            HEADS,
            KV_HEADS,
            HEAD_DIM,
            &mut q_out,
            &mut k_cache,
            &mut v_cache,
        )
        .map_err(text)?;
    Ok(Run {
        q_out: download(gpu, &q_out)?,
        k_cache: download(gpu, &k_cache)?,
        v_cache: download(gpu, &v_cache)?,
    })
}

/// What the reference says for tokens at `positions` stored at `slots`, with the caches starting
/// as `bases`; `q_out` is written whole, so it needs no base.
pub(super) fn expected(
    table: &[f64],
    (q, k, v): (&[f64], &[f64], &[f64]),
    (positions, slots): (&[u32], &[u32]),
    (k_base, v_base): (&[f64], &[f64]),
) -> Run {
    let rows = rows_of_table(table, positions);
    Run {
        q_out: ops::rope(q, HEADS, HEAD_DIM, &rows),
        k_cache: scatter(k_base, &ops::rope(k, KV_HEADS, HEAD_DIM, &rows), slots),
        v_cache: scatter(v_base, v, slots),
    }
}

pub(super) fn check_run(what: &str, got: &Run, want: &Run) -> Result<(), String> {
    // RoPE must match the reference bit for bit: three roundings, each exact in FP32.
    expect_pass(&format!("{what}, Q"), &got.q_out, &want.q_out, &|_| {
        bounds::rope()
    })?;
    expect_pass(
        &format!("{what}, K cache"),
        &got.k_cache,
        &want.k_cache,
        &|_| bounds::rope(),
    )?;
    // V is a copy.
    expect_pass(
        &format!("{what}, V cache"),
        &got.v_cache,
        &want.v_cache,
        &|_| bounds::exact(),
    )?;
    Ok(())
}

/// Position sets: the four the engine's first requests would meet, and a spread that crosses
/// the powers of two of the table and the last slot.
const SETS: [&[u32]; 2] = [
    &[0, 1, 1206, 4095],
    &[
        0, 1, 2, 3, 63, 64, 65, 255, 256, 1000, 1206, 2047, 2048, 3000, 4093, 4094, 4095,
    ],
];

pub(super) fn rope_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = RopeKernels::load(gpu.context()).map_err(text)?;
    let table = full_table();
    let table_device = upload(gpu, &table)?;
    let zeros_q = |rows: usize| vec![0.0; rows * HEADS * HEAD_DIM];
    let zeros_cache = vec![0.0; CAPACITY * SLOT];
    for (n, positions) in SETS.iter().enumerate() {
        let rows = positions.len();
        let seed = 10 * (n as u64 + 1);
        let q = random_bf16(seed, rows * HEADS * HEAD_DIM, 4.0);
        let k = random_bf16(seed + 1, rows * SLOT, 4.0);
        let v = random_bf16(seed + 2, rows * SLOT, 4.0);
        let base = (&zeros_q(rows)[..], &zeros_cache[..], &zeros_cache[..]);
        let want = expected(
            &table,
            (&q, &k, &v),
            (positions, positions),
            (&zeros_cache, &zeros_cache),
        );
        let got = run(
            gpu,
            &kernels,
            (&q, &k, &v),
            (positions, positions),
            &table_device,
            base,
        )?;
        check_run(&format!("rope {rows} rows"), &got, &want)?;
    }
    // A second input distribution, integers up to 200 (the table's cos and sin are not integers,
    // so this is not an exactness case: the zero bound holds for the reason in the kernel's
    // module doc). Wide magnitudes make the sums cancel and the exponents far apart.
    let positions = SETS[0];
    let rows = positions.len();
    let q = small_integers(40, rows * HEADS * HEAD_DIM, 200);
    let k = small_integers(41, rows * SLOT, 200);
    let v = small_integers(42, rows * SLOT, 200);
    let base = (&zeros_q(rows)[..], &zeros_cache[..], &zeros_cache[..]);
    let want = expected(
        &table,
        (&q, &k, &v),
        (positions, positions),
        (&zeros_cache, &zeros_cache),
    );
    let got = run(
        gpu,
        &kernels,
        (&q, &k, &v),
        (positions, positions),
        &table_device,
        base,
    )?;
    check_run("rope integer inputs", &got, &want)?;

    // The planted fault: the device is given position 1207 (and slot 1207) for the row that is at
    // 1206. That row's Q is rotated by the wrong angle, and its K lands in the wrong slot; the
    // rows before it are untouched, so the first mismatch of each comparison is in that row.
    let rows = positions.len();
    let q = random_bf16(50, rows * HEADS * HEAD_DIM, 4.0);
    let k = random_bf16(51, rows * SLOT, 4.0);
    let v = random_bf16(52, rows * SLOT, 4.0);
    let base = (&zeros_q(rows)[..], &zeros_cache[..], &zeros_cache[..]);
    let want = expected(
        &table,
        (&q, &k, &v),
        (positions, positions),
        (&zeros_cache, &zeros_cache),
    );
    let mut faulty = positions.to_vec();
    let planted_row = positions.iter().position(|&p| p == 1206).unwrap_or(0);
    faulty[planted_row] = 1207;
    let got = run(
        gpu,
        &kernels,
        (&q, &k, &v),
        (&faulty, &faulty),
        &table_device,
        base,
    )?;
    expect_planted(
        "rope planted position, Q",
        &got.q_out,
        &want.q_out,
        &|_| bounds::rope(),
        &|i| i / (HEADS * HEAD_DIM) == planted_row,
    )?;
    expect_planted(
        "rope planted position, K cache",
        &got.k_cache,
        &want.k_cache,
        &|_| bounds::rope(),
        &|i| i / SLOT == 1206,
    )
}

/// A position past the angle table or a slot past the cache writes nothing: not the caches, not
/// that row's Q. The rows the kernel must ignore come only from the constructor that exists to
/// test this; the CPU refuses them otherwise (`rope_refuses_a_slot_twice`).
pub(super) fn rope_refuses_past_capacity(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = RopeKernels::load(gpu.context()).map_err(text)?;
    let table = full_table();
    let table_device = upload(gpu, &table)?;
    // Caches and Q start full of values, so "unchanged" means something.
    let k_cache0 = random_bf16(60, CAPACITY * SLOT, 1.0);
    let v_cache0 = random_bf16(61, CAPACITY * SLOT, 1.0);
    let start = |rows: usize| random_bf16(62, rows * HEADS * HEAD_DIM, 1.0);

    // Bad rows between good ones (the good rows are 0 and 3): a position at the table's end
    // with a good slot, a good position with a slot at the cache's end, and both at the largest
    // value a u32 holds. The good rows are right; the bad ones leave Q and the caches as they
    // were. The first launch has a single bad row, so nothing at all may change.
    let cases: [(&[u32], &[u32], &[usize]); 2] = [
        (&[CAPACITY as u32], &[3], &[]),
        (
            &[5, CAPACITY as u32, 9, 7, u32::MAX],
            &[5, 20, CAPACITY as u32, 7, u32::MAX],
            &[0, 3],
        ),
    ];
    for (n, (positions, slots, good)) in cases.into_iter().enumerate() {
        let rows = positions.len();
        let seed = 66 + 10 * n as u64;
        let q = random_bf16(seed, rows * HEADS * HEAD_DIM, 4.0);
        let k = random_bf16(seed + 1, rows * SLOT, 4.0);
        let v = random_bf16(seed + 2, rows * SLOT, 4.0);
        let q_out0 = start(rows);
        let got = run(
            gpu,
            &kernels,
            (&q, &k, &v),
            (positions, slots),
            &table_device,
            (&q_out0, &k_cache0, &v_cache0),
        )?;
        // The reference of the good rows, laid over what the buffers held.
        let pick = |x: &[f64], width: usize| -> Vec<f64> {
            good.iter()
                .flat_map(|&r| x[r * width..][..width].iter().copied())
                .collect()
        };
        let good_positions: Vec<u32> = good.iter().map(|&r| positions[r]).collect();
        let good_slots: Vec<u32> = good.iter().map(|&r| slots[r]).collect();
        let good_rows = rows_of_table(&table, &good_positions);
        let q_good = ops::rope(&pick(&q, HEADS * HEAD_DIM), HEADS, HEAD_DIM, &good_rows);
        let mut want_q = q_out0.clone();
        for (i, &r) in good.iter().enumerate() {
            want_q[r * HEADS * HEAD_DIM..][..HEADS * HEAD_DIM]
                .copy_from_slice(&q_good[i * HEADS * HEAD_DIM..][..HEADS * HEAD_DIM]);
        }
        let want = Run {
            q_out: want_q,
            k_cache: scatter(
                &k_cache0,
                &ops::rope(&pick(&k, SLOT), KV_HEADS, HEAD_DIM, &good_rows),
                &good_slots,
            ),
            v_cache: scatter(&v_cache0, &pick(&v, SLOT), &good_slots),
        };
        check_run(
            &format!("rope with rows out of range, case {n}"),
            &got,
            &want,
        )?;
    }
    Ok(())
}

pub(super) fn rope_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = RopeKernels::load(gpu.context()).map_err(text)?;
    let table = upload(gpu, &full_table())?;
    let mut k_cache = zeroed(gpu, CAPACITY * SLOT)?;
    let mut v_cache = zeroed(gpu, CAPACITY * SLOT)?;
    for rows in [1usize, 1207] {
        let positions: Vec<u32> = (0..rows as u32).collect();
        let q = upload(gpu, &random_bf16(1, rows * HEADS * HEAD_DIM, 4.0))?;
        let k = upload(gpu, &random_bf16(2, rows * SLOT, 4.0))?;
        let v = upload(gpu, &fused_v(&random_bf16(3, rows * SLOT, 4.0)))?;
        let ids = RopeRows::new(gpu.stream(), &positions, &positions, CAPACITY, CAPACITY)
            .map_err(text)?;
        let mut q_out = zeroed(gpu, rows * HEADS * HEAD_DIM)?;
        // Q, K and V are read and Q, K and V are written (the table's few values aside).
        let bytes = 2 * 2 * (rows * (HEADS + 2 * KV_HEADS) * HEAD_DIM) as u64;
        bench(
            gpu,
            &format!("rope_apply_and_store {rows} rows"),
            bytes,
            0,
            ceiling_gb_s(gpu)?,
            &mut || {
                kernels.apply_and_store(
                    gpu.stream(),
                    &q,
                    &k,
                    (&v, FUSED_V_AT),
                    &ids,
                    &table,
                    rows,
                    HEADS,
                    KV_HEADS,
                    HEAD_DIM,
                    &mut q_out,
                    &mut k_cache,
                    &mut v_cache,
                )?;
                Ok(())
            },
        )?;
    }
    Ok(())
}
