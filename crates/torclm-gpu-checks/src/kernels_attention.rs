//! Checks of RoPE with the KV-cache write, and of the reference attention.
//!
//! Positions and causality decide whether the model reads the right tokens, so both kernels are
//! run at the positions the engine serves (the first, the second, mid-context and the last of a
//! 4,096-token cache) against the float64 reference, through the kit's comparator. RoPE is held
//! to zero (it must match bit for bit), attention to `bounds::attention`. Each has a planted
//! fault the same comparator must catch at the planted place, an exact-input case where the
//! arithmetic allows one, and an `INFO` micro-benchmark.

mod attn;
mod rope;
mod rope_refusals;

use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_reference::ops;

use crate::checks::Check;
use crate::kernels_rows::text;

/// The served shapes: 32 query heads, 8 key/value heads of 128, a 4,096-token cache.
pub(crate) const HEADS: usize = 32;
pub(crate) const KV_HEADS: usize = 8;
pub(crate) const HEAD_DIM: usize = 128;
pub(crate) const CAPACITY: usize = 4096;
/// The checkpoint's `rope_theta`.
pub(crate) const THETA: f64 = 1_000_000.0;
/// Values of one cache slot (all key/value heads of one position).
pub(crate) const SLOT: usize = KV_HEADS * HEAD_DIM;

/// Every check of RoPE and attention, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        ("rope_matches_cpu", rope::rope_matches_cpu),
        (
            "rope_refuses_past_capacity",
            rope::rope_refuses_past_capacity,
        ),
        (
            "rope_refuses_bad_launches",
            rope_refusals::rope_refuses_bad_launches,
        ),
        (
            "rope_positions_refuse_duplicates_and_out_of_range",
            rope_refusals::rope_positions_refuse_duplicates_and_out_of_range,
        ),
        ("rope_bench", rope::rope_bench),
        ("attention_matches_cpu", attn::attention_matches_cpu),
        ("attention_exact_inputs", attn::attention_exact_inputs),
        (
            "attention_survives_a_huge_score",
            attn::attention_survives_a_huge_score,
        ),
        (
            "attention_refuses_bad_launches",
            attn::attention_refuses_bad_launches,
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

/// A cache of `base` with each row of `rows` (one slot of `SLOT` values) written at its position.
pub(crate) fn scatter(base: &[f64], rows: &[f64], positions: &[u32]) -> Vec<f64> {
    let mut cache = base.to_vec();
    for (row, &p) in rows.chunks(SLOT).zip(positions) {
        cache[p as usize * SLOT..][..SLOT].copy_from_slice(row);
    }
    cache
}

pub(crate) fn bf16_bits(
    gpu: &Gpu,
    buffer: &cuda_core::DeviceBuffer<Bf16>,
) -> Result<Vec<u16>, String> {
    let host = buffer.to_host_vec(gpu.stream()).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(host.iter().map(|v| v.to_bits()).collect())
}
