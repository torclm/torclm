//! Checks of `rope_apply_and_store`.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::Bf16;
use torclm_kernels::rope::RopeKernels;
use torclm_reference::compare::bounds;
use torclm_reference::ops;

use super::{
    CAPACITY, HEAD_DIM, HEADS, KV_HEADS, SLOT, bf16_bits, full_table, rows_of_table, scatter,
};
use crate::kernels_rows::{ceiling_gb_s, text, upload_ids, zeroed};
use crate::kit::{
    bench, download, expect_pass, expect_planted, random_bf16, small_integers, upload,
};

/// What one launch got and gave: the inputs, the positions it ran with, and the three outputs.
struct Run {
    q_out: Vec<f64>,
    k_cache: Vec<f64>,
    v_cache: Vec<f64>,
}

/// Runs the kernel on `device_positions` over caches and `q_out` that start as given.
#[allow(clippy::too_many_arguments)]
fn run(
    gpu: &Gpu,
    kernels: &RopeKernels,
    (q, k, v): (&[f64], &[f64], &[f64]),
    device_positions: &[u32],
    table: &DeviceBuffer<Bf16>,
    (q_out0, k_cache0, v_cache0): (&[f64], &[f64], &[f64]),
) -> Result<Run, String> {
    let (mut q_out, mut k_cache, mut v_cache) = (
        upload(gpu, q_out0)?,
        upload(gpu, k_cache0)?,
        upload(gpu, v_cache0)?,
    );
    kernels
        .apply_and_store(
            gpu.stream(),
            &upload(gpu, q)?,
            &upload(gpu, k)?,
            &upload(gpu, v)?,
            &upload_ids(gpu, device_positions)?,
            table,
            device_positions.len(),
            HEADS,
            KV_HEADS,
            HEAD_DIM,
            &mut q_out,
            &mut k_cache,
            &mut v_cache,
            CAPACITY,
        )
        .map_err(text)?;
    Ok(Run {
        q_out: download(gpu, &q_out)?,
        k_cache: download(gpu, &k_cache)?,
        v_cache: download(gpu, &v_cache)?,
    })
}

/// What the reference says for tokens at `positions` with the caches starting as `bases`; `q_out`
/// is written whole, so it needs no base.
fn expected(
    table: &[f64],
    (q, k, v): (&[f64], &[f64], &[f64]),
    positions: &[u32],
    (k_base, v_base): (&[f64], &[f64]),
) -> Run {
    let rows = rows_of_table(table, positions);
    Run {
        q_out: ops::rope(q, HEADS, HEAD_DIM, &rows),
        k_cache: scatter(k_base, &ops::rope(k, KV_HEADS, HEAD_DIM, &rows), positions),
        v_cache: scatter(v_base, v, positions),
    }
}

fn check_run(what: &str, got: &Run, want: &Run) -> Result<(), String> {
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
            positions,
            (&zeros_cache, &zeros_cache),
        );
        let got = run(gpu, &kernels, (&q, &k, &v), positions, &table_device, base)?;
        check_run(&format!("rope {rows} rows"), &got, &want)?;
    }
    // The exact-input case: small integers in, so every product, rounded or not, is the same
    // integer in FP32 and float64; the bound is the same zero.
    let positions = SETS[0];
    let rows = positions.len();
    let q = small_integers(40, rows * HEADS * HEAD_DIM, 200);
    let k = small_integers(41, rows * SLOT, 200);
    let v = small_integers(42, rows * SLOT, 200);
    let base = (&zeros_q(rows)[..], &zeros_cache[..], &zeros_cache[..]);
    let want = expected(
        &table,
        (&q, &k, &v),
        positions,
        (&zeros_cache, &zeros_cache),
    );
    let got = run(gpu, &kernels, (&q, &k, &v), positions, &table_device, base)?;
    check_run("rope exact inputs", &got, &want)?;

    // The planted fault: the device is given position 1207 for the row that is at 1206. That
    // row's Q is rotated by the wrong angle, and its K lands in the wrong slot; the rows
    // before it are untouched, so the first mismatch of each comparison is in that row.
    let rows = positions.len();
    let q = random_bf16(50, rows * HEADS * HEAD_DIM, 4.0);
    let k = random_bf16(51, rows * SLOT, 4.0);
    let v = random_bf16(52, rows * SLOT, 4.0);
    let base = (&zeros_q(rows)[..], &zeros_cache[..], &zeros_cache[..]);
    let want = expected(
        &table,
        (&q, &k, &v),
        positions,
        (&zeros_cache, &zeros_cache),
    );
    let mut faulty = positions.to_vec();
    let planted_row = positions.iter().position(|&p| p == 1206).unwrap_or(0);
    faulty[planted_row] = 1207;
    let got = run(gpu, &kernels, (&q, &k, &v), &faulty, &table_device, base)?;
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

/// A position at or past the capacity writes nothing: not the caches, not that row's Q.
pub(super) fn rope_refuses_past_capacity(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = RopeKernels::load(gpu.context()).map_err(text)?;
    let table = full_table();
    let table_device = upload(gpu, &table)?;
    // Caches and Q start full of values, so "unchanged" means something.
    let k_cache0 = random_bf16(60, CAPACITY * SLOT, 1.0);
    let v_cache0 = random_bf16(61, CAPACITY * SLOT, 1.0);
    let start = |rows: usize| random_bf16(62, rows * HEADS * HEAD_DIM, 1.0);

    // One row, at the capacity itself: everything stays as it was, compared bit for bit with a
    // copy of the device buffers made before the launch.
    let positions = [CAPACITY as u32];
    let q = random_bf16(63, HEADS * HEAD_DIM, 4.0);
    let k = random_bf16(64, SLOT, 4.0);
    let v = random_bf16(65, SLOT, 4.0);
    let q_out0 = start(1);
    let (mut q_out, mut k_cache, mut v_cache) = (
        upload(gpu, &q_out0)?,
        upload(gpu, &k_cache0)?,
        upload(gpu, &v_cache0)?,
    );
    let before = (
        bf16_bits(gpu, &q_out)?,
        bf16_bits(gpu, &k_cache)?,
        bf16_bits(gpu, &v_cache)?,
    );
    kernels
        .apply_and_store(
            gpu.stream(),
            &upload(gpu, &q)?,
            &upload(gpu, &k)?,
            &upload(gpu, &v)?,
            &upload_ids(gpu, &positions)?,
            &table_device,
            1,
            HEADS,
            KV_HEADS,
            HEAD_DIM,
            &mut q_out,
            &mut k_cache,
            &mut v_cache,
            CAPACITY,
        )
        .map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    let after = (
        bf16_bits(gpu, &q_out)?,
        bf16_bits(gpu, &k_cache)?,
        bf16_bits(gpu, &v_cache)?,
    );
    if before != after {
        return Err("a position equal to the capacity wrote to the caches or to Q".into());
    }

    // Bad rows between good ones: the good rows are right, the bad rows leave Q and the caches
    // as they were (the largest position a u32 holds included).
    let positions = [5, CAPACITY as u32, u32::MAX, 7];
    let rows = positions.len();
    let q = random_bf16(66, rows * HEADS * HEAD_DIM, 4.0);
    let k = random_bf16(67, rows * SLOT, 4.0);
    let v = random_bf16(68, rows * SLOT, 4.0);
    let q_out0 = start(rows);
    let got = run(
        gpu,
        &kernels,
        (&q, &k, &v),
        &positions,
        &table_device,
        (&q_out0, &k_cache0, &v_cache0),
    )?;
    // The reference of the two good rows, laid over what the buffers held.
    let good = [0usize, 3];
    let good_positions = [positions[0], positions[3]];
    let pick = |x: &[f64], width: usize| -> Vec<f64> {
        good.iter()
            .flat_map(|&r| x[r * width..][..width].iter().copied())
            .collect()
    };
    let good_rows = rows_of_table(&table, &good_positions);
    let q_good = ops::rope(&pick(&q, HEADS * HEAD_DIM), HEADS, HEAD_DIM, &good_rows);
    let mut want_q = q_out0.clone();
    for (n, &r) in good.iter().enumerate() {
        want_q[r * HEADS * HEAD_DIM..][..HEADS * HEAD_DIM]
            .copy_from_slice(&q_good[n * HEADS * HEAD_DIM..][..HEADS * HEAD_DIM]);
    }
    let want = Run {
        q_out: want_q,
        k_cache: scatter(
            &k_cache0,
            &ops::rope(&pick(&k, SLOT), KV_HEADS, HEAD_DIM, &good_rows),
            &good_positions,
        ),
        v_cache: scatter(&v_cache0, &pick(&v, SLOT), &good_positions),
    };
    check_run("rope with positions past the capacity", &got, &want)
}

/// A launch whose sizes are wrong is refused with `KernelLaunch`, before anything runs.
pub(super) fn rope_refuses_bad_launches(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = RopeKernels::load(gpu.context()).map_err(text)?;
    // Two heads, one key/value head, head_dim 4, a capacity of 3, two rows.
    let (heads, kv, hd, capacity, rows) = (2usize, 1usize, 4usize, 3usize, 2usize);
    let buf = |n: usize| upload(gpu, &random_bf16(70, n, 1.0));
    let (q, k, v) = (
        buf(rows * heads * hd)?,
        buf(rows * kv * hd)?,
        buf(rows * kv * hd)?,
    );
    let table = buf(capacity * hd)?;
    let positions = upload_ids(gpu, &[0, 1])?;
    let mut q_out = zeroed(gpu, rows * heads * hd)?;
    let mut caches = (
        zeroed(gpu, capacity * kv * hd)?,
        zeroed(gpu, capacity * kv * hd)?,
    );
    let mut launch = |what: &str,
                      q: &DeviceBuffer<Bf16>,
                      table: &DeviceBuffer<Bf16>,
                      positions: &DeviceBuffer<u32>,
                      heads: usize,
                      kv: usize,
                      hd: usize,
                      capacity: usize|
     -> Result<bool, String> {
        let result = kernels.apply_and_store(
            gpu.stream(),
            q,
            &k,
            &v,
            positions,
            table,
            rows,
            heads,
            kv,
            hd,
            &mut q_out,
            &mut caches.0,
            &mut caches.1,
            capacity,
        );
        match result {
            Ok(()) => Ok(true),
            Err(GpuError::KernelLaunch { .. }) => Ok(false),
            Err(other) => Err(format!("{what}: wrong error: {other}")),
        }
    };
    if !launch(
        "a valid launch",
        &q,
        &table,
        &positions,
        heads,
        kv,
        hd,
        capacity,
    )? {
        return Err("a valid launch was refused".into());
    }
    let short_q = buf(3)?;
    let short_table = buf(capacity * hd - 1)?;
    let one_position = upload_ids(gpu, &[0])?;
    let cases: [(&str, bool); 8] = [
        (
            "q too short",
            launch(
                "q too short",
                &short_q,
                &table,
                &positions,
                heads,
                kv,
                hd,
                capacity,
            )?,
        ),
        (
            "table too short",
            launch(
                "table too short",
                &q,
                &short_table,
                &positions,
                heads,
                kv,
                hd,
                capacity,
            )?,
        ),
        (
            "caches too short for the capacity",
            launch(
                "capacity",
                &q,
                &table,
                &positions,
                heads,
                kv,
                hd,
                capacity + 1,
            )?,
        ),
        (
            "positions of the wrong count",
            launch(
                "positions",
                &q,
                &table,
                &one_position,
                heads,
                kv,
                hd,
                capacity,
            )?,
        ),
        (
            "odd head_dim",
            launch(
                "odd head_dim",
                &q,
                &table,
                &positions,
                heads,
                kv,
                3,
                capacity,
            )?,
        ),
        (
            "zero head_dim",
            launch(
                "zero head_dim",
                &q,
                &table,
                &positions,
                heads,
                kv,
                0,
                capacity,
            )?,
        ),
        (
            "zero heads",
            launch("zero heads", &q, &table, &positions, 0, kv, hd, capacity)?,
        ),
        (
            "zero key/value heads",
            launch("zero kv", &q, &table, &positions, heads, 0, hd, capacity)?,
        ),
    ];
    for (what, accepted) in cases {
        if accepted {
            return Err(format!("rope, {what}: was accepted"));
        }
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
        let v = upload(gpu, &random_bf16(3, rows * SLOT, 4.0))?;
        let ids = upload_ids(gpu, &positions)?;
        let mut q_out = zeroed(gpu, rows * HEADS * HEAD_DIM)?;
        // Q, K and V are read and Q, K and V are written (the table's few values aside).
        let bytes = 2 * 2 * (rows * (HEADS + 2 * KV_HEADS) * HEAD_DIM) as u64;
        bench(
            &format!("rope_apply_and_store {rows} rows"),
            bytes,
            0,
            ceiling_gb_s(gpu)?,
            &mut || {
                kernels.apply_and_store(
                    gpu.stream(),
                    &q,
                    &k,
                    &v,
                    &ids,
                    &table,
                    rows,
                    HEADS,
                    KV_HEADS,
                    HEAD_DIM,
                    &mut q_out,
                    &mut k_cache,
                    &mut v_cache,
                    CAPACITY,
                )?;
                gpu.stream()
                    .synchronize()
                    .map_err(GpuError::driver("waiting for a benchmark run"))
            },
        )?;
    }
    Ok(())
}
