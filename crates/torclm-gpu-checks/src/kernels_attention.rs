//! Checks of RoPE with the KV-cache write, and of the reference attention, over the paged pool.
//!
//! Positions, slots and causality decide whether the model reads the right tokens, so both
//! kernels are run at the positions the engine serves (the first, the second, mid-context and the
//! last of a 4,096-token context) and through block tables scattered over the pool, against the
//! float64 reference, through the kit's comparator. RoPE is held
//! to zero (it must match bit for bit), attention to `bounds::attention`. Each has a planted
//! fault the same comparator must catch at the planted place, an exact-input case where the
//! arithmetic allows one, and an `INFO` micro-benchmark.

mod attn;
mod paged;
mod rope;
mod rope_refusals;
mod rope_slots;

pub(crate) use attn::{report_fp32_part, scale};

use torclm_gpu::Gpu;
use torclm_kernels::paged::{BLOCK_SIZE, NO_BLOCK, PagedRows};
use torclm_reference::ops;

use crate::checks::Check;
use crate::kernels_rows::text;
use crate::kit::splitmix;

/// The served shapes: 32 query heads, 8 key/value heads of 128, a 4,096-token cache.
pub(crate) const HEADS: usize = 32;
pub(crate) const KV_HEADS: usize = 8;
pub(crate) const HEAD_DIM: usize = 128;
pub(crate) const CAPACITY: usize = 4096;
/// The checkpoint's `rope_theta`.
pub(crate) const THETA: f64 = 1_000_000.0;
/// Values of one cache slot (all key/value heads of one position).
pub(crate) const SLOT: usize = KV_HEADS * HEAD_DIM;
/// Blocks of the pool the paged checks scatter their tables over (16,384 slots, 32 MiB a cache).
pub(crate) const POOL_BLOCKS: usize = 1024;
/// Slots of that pool.
pub(crate) const POOL_SLOTS: usize = POOL_BLOCKS * BLOCK_SIZE;

/// Every check of RoPE and attention, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        ("rope_matches_cpu", rope::rope_matches_cpu),
        ("rope_writes_by_slot", rope_slots::rope_writes_by_slot),
        (
            "rope_refuses_past_capacity",
            rope::rope_refuses_past_capacity,
        ),
        (
            "rope_refuses_bad_launches",
            rope_refusals::rope_refuses_bad_launches,
        ),
        (
            "rope_refuses_a_slot_twice",
            rope_refusals::rope_refuses_a_slot_twice,
        ),
        ("rope_bench", rope::rope_bench),
        ("attention_matches_cpu", paged::attention_matches_cpu),
        (
            "attention_layout_invariance",
            paged::attention_layout_invariance,
        ),
        ("attention_exact_inputs", attn::attention_exact_inputs),
        (
            "attention_survives_a_huge_score",
            attn::attention_survives_a_huge_score,
        ),
        (
            "attention_refuses_bad_launches",
            attn::attention_refuses_bad_launches,
        ),
        (
            "attention_ignores_bad_tables",
            paged::attention_ignores_bad_tables,
        ),
        ("attention_bench", attn::attention_bench),
    ]
}

/// The whole cos/sin table of the cache, the one definition (`ops::rope_table`), built on the
/// CPU: the kernel reads exactly these values.
pub(crate) fn full_table() -> Vec<f64> {
    let positions: Vec<usize> = (0..CAPACITY).collect();
    ops::rope_table(HEAD_DIM, THETA, &positions)
}

/// The table rows of the given positions, one per token, for `ops::rope`.
pub(crate) fn rows_of_table(table: &[f64], positions: &[u32]) -> Vec<f64> {
    positions
        .iter()
        .flat_map(|&p| table[p as usize * HEAD_DIM..][..HEAD_DIM].iter().copied())
        .collect()
}

/// A cache of `base` with each row of `rows` (one slot of `SLOT` values) written at its slot.
pub(crate) fn scatter(base: &[f64], rows: &[f64], slots: &[u32]) -> Vec<f64> {
    let mut cache = base.to_vec();
    for (row, &slot) in rows.chunks(SLOT).zip(slots) {
        cache[slot as usize * SLOT..][..SLOT].copy_from_slice(row);
    }
    cache
}

/// Block tables for requests holding `tokens[i]` tokens each, scattered over a pool of
/// `POOL_BLOCKS` blocks: distinct blocks in a random order made from `seed`, never the pool's
/// last block (kept free, for a planted fault to point at).
pub(crate) fn scattered_tables(seed: u64, tokens: &[usize]) -> Vec<Vec<u32>> {
    let mut blocks: Vec<u32> = (0..POOL_BLOCKS as u32 - 1).collect();
    let mut state = seed;
    // Fisher-Yates with splitmix64.
    for i in (1..blocks.len()).rev() {
        let j = (splitmix(&mut state) % (i as u64 + 1)) as usize;
        blocks.swap(i, j);
    }
    let mut free = blocks.into_iter();
    tokens
        .iter()
        .map(|&t| free.by_ref().take(t.div_ceil(BLOCK_SIZE)).collect())
        .collect()
}

/// The slot of position `p` in `table`.
pub(crate) fn slot_of(table: &[u32], p: usize) -> u32 {
    table[p / BLOCK_SIZE] * BLOCK_SIZE as u32 + (p % BLOCK_SIZE) as u32
}

/// The tables as one matrix, `[sequence][width]`, padded with `NO_BLOCK`, and its width.
pub(crate) fn table_matrix(tables: &[Vec<u32>]) -> (Vec<u32>, usize) {
    let width = tables.iter().map(Vec::len).max().unwrap_or(0).max(1);
    let matrix = tables
        .iter()
        .flat_map(|t| {
            t.iter()
                .copied()
                .chain(std::iter::repeat_n(NO_BLOCK, width - t.len()))
        })
        .collect();
    (matrix, width)
}

/// Rows at `positions` of one request whose table is the identity over `capacity` slots
/// (position `p` in slot `p`), M2's contiguous cache.
pub(crate) fn identity_rows(
    gpu: &Gpu,
    positions: &[u32],
    capacity: usize,
) -> Result<PagedRows, String> {
    let tables: Vec<u32> = (0..(capacity / BLOCK_SIZE) as u32).collect();
    let seq = vec![0; positions.len()];
    PagedRows::new(
        gpu.stream(),
        positions,
        &seq,
        &tables,
        tables.len(),
        capacity / BLOCK_SIZE,
    )
    .map_err(text)
}
