//! Checks that `rope_apply_and_store` refuses what it cannot run: launches of the wrong sizes,
//! and positions twice or out of range.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::Bf16;
use torclm_kernels::rope::{RopeKernels, RopePositions};

use super::CAPACITY;
use crate::kernels_rows::{text, zeroed};
use crate::kit::{random_bf16, upload};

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
    let stream = gpu.stream();
    let positions = RopePositions::new(stream, &[0, 1], capacity).map_err(text)?;
    let positions_bigger = RopePositions::new(stream, &[0, 1], capacity + 1).map_err(text)?;
    let mut q_out = zeroed(gpu, rows * heads * hd)?;
    let mut caches = (
        zeroed(gpu, capacity * kv * hd)?,
        zeroed(gpu, capacity * kv * hd)?,
    );
    let mut launch = |what: &str,
                      q: &DeviceBuffer<Bf16>,
                      table: &DeviceBuffer<Bf16>,
                      positions: &RopePositions,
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
    let one_position = RopePositions::new(stream, &[0], capacity).map_err(text)?;
    let cases: [(&str, bool); 9] = [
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
            "positions checked against another capacity",
            launch(
                "capacity mismatch",
                &q,
                &table,
                &positions_bigger,
                heads,
                kv,
                hd,
                capacity,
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

/// The positions of a launch are checked before anything is uploaded: a duplicate and a position
/// at or past the capacity are refused with the index and the value; the in-range constructor
/// still refuses duplicates.
pub(super) fn rope_positions_refuse_duplicates_and_out_of_range(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    let stream = gpu.stream();
    let refused =
        |what: &str, result: Result<RopePositions, GpuError>, expect: &[&str]| match result {
            Err(GpuError::KernelLaunch { detail, .. }) => {
                if expect.iter().all(|e| detail.contains(e)) {
                    Ok(())
                } else {
                    Err(format!(
                        "{what}: the message {detail:?} lacks one of {expect:?}"
                    ))
                }
            }
            Err(other) => Err(format!("{what}: wrong error: {other}")),
            Ok(_) => Err(format!("{what}: was accepted")),
        };
    refused(
        "a duplicate",
        RopePositions::new(stream, &[5, 9, 7, 9], CAPACITY),
        &["position 9", "indices 1 and 3"],
    )?;
    refused(
        "the capacity itself",
        RopePositions::new(stream, &[0, CAPACITY as u32], CAPACITY),
        &["position 4096", "index 1"],
    )?;
    refused(
        "u32::MAX",
        RopePositions::new(stream, &[u32::MAX], CAPACITY),
        &["index 0"],
    )?;
    refused(
        "a duplicate past the capacity",
        RopePositions::new_allowing_out_of_range(stream, &[1, 1], CAPACITY),
        &["position 1"],
    )?;
    refused(
        "two equal positions past the capacity",
        RopePositions::new_allowing_out_of_range(
            stream,
            &[CAPACITY as u32, CAPACITY as u32],
            CAPACITY,
        ),
        &["position 4096"],
    )?;
    let ok = RopePositions::new(stream, &[4095, 0, 17], CAPACITY).map_err(text)?;
    if ok.len() != 3 || ok.capacity() != CAPACITY {
        return Err("valid positions were not kept".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use torclm_kernels::rope::check_positions;

    #[test]
    fn positions_are_checked_on_the_cpu() {
        assert!(check_positions(&[], 4).is_ok());
        assert!(check_positions(&[3, 0, 2], 4).is_ok());
        let err = check_positions(&[0, 4], 4).unwrap_err();
        assert!(err.contains("position 4 at index 1"), "{err}");
        let err = check_positions(&[2, 7, 2], 8).unwrap_err();
        assert!(
            err.contains("position 2 appears at indices 0 and 2"),
            "{err}"
        );
        // The range is judged first, and u32::MAX does not wrap on a 64-bit usize.
        assert!(
            check_positions(&[1, 1, u32::MAX], 8)
                .unwrap_err()
                .contains("index 2")
        );
    }
}
