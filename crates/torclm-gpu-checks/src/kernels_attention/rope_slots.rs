//! `rope_writes_by_slot`: the RoPE store through block tables scattered over the pool.

use std::path::Path;

use torclm_gpu::Gpu;
use torclm_kernels::rope::RopeKernels;
use torclm_reference::compare::bounds;

use super::rope::{check_run, expected, run};
use super::{HEAD_DIM, HEADS, POOL_SLOTS, SLOT, full_table, scattered_tables, slot_of};
use crate::kernels_rows::text;
use crate::kit::{expect_planted, random_bf16, upload};

/// Three requests in one launch, each with its own table scattered over the pool: a prompt
/// chunk at positions 0 to 39, a decode row at 1,206, and a chunk at 30 to 34 (positions the
/// first request also has: only slots must differ). Q and K must match the reference bit for
/// bit, V exactly, each key and value at its slot. Planted: the row with the lowest slot is given
/// a free slot instead (the pool's last, past every used one); its key and value land there, so
/// the cache comparisons fail first at that row's own slot.
pub(super) fn rope_writes_by_slot(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = RopeKernels::load(gpu.context()).map_err(text)?;
    let table = full_table();
    let table_device = upload(gpu, &table)?;
    // (first position, rows) of each request, and the tokens each table must cover.
    let requests = [(0usize, 40usize), (1206, 1), (30, 5)];
    let held: Vec<usize> = requests.iter().map(|&(f, n)| f + n).collect();
    let tables = scattered_tables(7, &held);
    let (mut positions, mut slots) = (Vec::new(), Vec::new());
    for (&(first, n), t) in requests.iter().zip(&tables) {
        for p in first..first + n {
            positions.push(p as u32);
            slots.push(slot_of(t, p));
        }
    }
    let rows = positions.len();
    let q = random_bf16(80, rows * HEADS * HEAD_DIM, 4.0);
    let k = random_bf16(81, rows * SLOT, 4.0);
    let v = random_bf16(82, rows * SLOT, 4.0);
    let q_out0 = vec![0.0; rows * HEADS * HEAD_DIM];
    let k0 = random_bf16(83, POOL_SLOTS * SLOT, 1.0);
    let v0 = random_bf16(84, POOL_SLOTS * SLOT, 1.0);
    let want = expected(&table, (&q, &k, &v), (&positions, &slots), (&k0, &v0));
    let got = run(
        gpu,
        &kernels,
        (&q, &k, &v),
        (&positions, &slots),
        &table_device,
        (&q_out0, &k0, &v0),
    )?;
    check_run(&format!("rope {rows} rows by slot, 3 tables"), &got, &want)?;

    let (planted_row, &true_slot) = slots
        .iter()
        .enumerate()
        .min_by_key(|&(_, &s)| s)
        .ok_or("no rows")?;
    let mut faulty = slots.clone();
    faulty[planted_row] = (POOL_SLOTS - 1) as u32;
    let got = run(
        gpu,
        &kernels,
        (&q, &k, &v),
        (&positions, &faulty),
        &table_device,
        (&q_out0, &k0, &v0),
    )?;
    let at_true_slot = |i: usize| i / SLOT == true_slot as usize;
    expect_planted(
        "rope planted slot, K cache",
        &got.k_cache,
        &want.k_cache,
        &|_| bounds::rope(),
        &at_true_slot,
    )?;
    expect_planted(
        "rope planted slot, V cache",
        &got.v_cache,
        &want.v_cache,
        &|_| bounds::exact(),
        &at_true_slot,
    )
}
