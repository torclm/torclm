//! Checks that `rope_apply_and_store` refuses what it cannot run: launches of the wrong sizes,
//! and rows with a slot twice or out of range.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::rope::{RopeKernels, RopeRows};
use torclm_kernels::{Bf16, Strided};

use super::{CAPACITY, POOL_SLOTS};
use crate::kernels_rows::{text, zeroed};
use crate::kit::{random_bf16, upload};

/// A launch whose sizes are wrong is refused with `KernelLaunch`, before anything runs.
pub(super) fn rope_refuses_bad_launches(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = RopeKernels::load(gpu.context()).map_err(text)?;
    // Two heads, one key/value head, head_dim 4, a table of 3 positions, 5 slots, two rows.
    let (heads, kv, hd, positions, slots, rows) = (2usize, 1usize, 4usize, 3usize, 5usize, 2usize);
    let buf = |n: usize| upload(gpu, &random_bf16(70, n, 1.0));
    let (q, k, v) = (
        buf(rows * heads * hd)?,
        buf(rows * kv * hd)?,
        buf(rows * kv * hd)?,
    );
    let table = buf(positions * hd)?;
    let stream = gpu.stream();
    let good = RopeRows::new(stream, &[0, 1], &[4, 2], positions, slots).map_err(text)?;
    let more_slots = RopeRows::new(stream, &[0, 1], &[4, 2], positions, slots + 1).map_err(text)?;
    let more_positions =
        RopeRows::new(stream, &[0, 1], &[4, 2], positions + 1, slots).map_err(text)?;
    let one_row = RopeRows::new(stream, &[0], &[0], positions, slots).map_err(text)?;
    let mut q_out = zeroed(gpu, rows * heads * hd)?;
    let mut caches = (zeroed(gpu, slots * kv * hd)?, zeroed(gpu, slots * kv * hd)?);
    // The values inside fused rows of 2 + 1 + 1 heads of 4 (offset 12, stride 16): two rows
    // need 12 + 16 + 4 = 32 values.
    let fused = Strided {
        offset: 12,
        stride: 16,
    };
    let (v_fused, v_short) = (buf(32)?, buf(31)?);
    let plain = Strided::contiguous(kv * hd);
    let mut launch_v = |what: &str,
                        q: &DeviceBuffer<Bf16>,
                        rope_rows: &RopeRows,
                        (heads, kv, hd): (usize, usize, usize),
                        v_at: (&DeviceBuffer<Bf16>, Strided)|
     -> Result<bool, String> {
        let result = kernels.apply_and_store(
            gpu.stream(),
            q,
            &k,
            v_at,
            rope_rows,
            &table,
            rows,
            heads,
            kv,
            hd,
            &mut q_out,
            &mut caches.0,
            &mut caches.1,
        );
        match result {
            Ok(()) => Ok(true),
            Err(GpuError::KernelLaunch { .. }) => Ok(false),
            Err(other) => Err(format!("{what}: wrong error: {other}")),
        }
    };
    let shape = (heads, kv, hd);
    let mut launch = |what: &str, q: &DeviceBuffer<Bf16>, rows: &RopeRows, shape| {
        launch_v(what, q, rows, shape, (&v, plain))
    };
    if !launch("a valid launch", &q, &good, shape)? {
        return Err("a valid launch was refused".into());
    }
    let short_q = buf(3)?;
    let cases: [(&str, bool); 8] = [
        ("q too short", launch("q", &short_q, &good, shape)?),
        (
            "table too short for the rows' positions",
            launch("table", &q, &more_positions, shape)?,
        ),
        (
            "caches too short for the rows' slots",
            launch("slots", &q, &more_slots, shape)?,
        ),
        (
            "rows of the wrong count",
            launch("rows", &q, &one_row, shape)?,
        ),
        ("odd head_dim", launch("odd", &q, &good, (heads, kv, 3))?),
        (
            "zero head_dim",
            launch("zero hd", &q, &good, (heads, kv, 0))?,
        ),
        ("zero heads", launch("zero heads", &q, &good, (0, kv, hd))?),
        (
            "zero key/value heads",
            launch("zero kv", &q, &good, (heads, 0, hd))?,
        ),
    ];
    for (what, accepted) in cases {
        if accepted {
            return Err(format!("rope, {what}: was accepted"));
        }
    }
    if !launch_v("v in fused rows", &q, &good, shape, (&v_fused, fused))? {
        return Err("a valid launch with v in fused rows was refused".into());
    }
    let overlapping = Strided {
        offset: 0,
        stride: kv * hd - 1,
    };
    // The values one place too far: each row's last value would be the next row's first.
    let shifted = Strided {
        offset: 13,
        stride: 16,
    };
    for (what, v_at) in [
        ("v too short for its stride", (&v_short, fused)),
        ("v rows overlapping", (&v_fused, overlapping)),
        ("v running into the next row", (&v_fused, shifted)),
    ] {
        if launch_v(what, &q, &good, shape, v_at)? {
            return Err(format!("rope, {what}: was accepted"));
        }
    }
    Ok(())
}

/// The rows of a launch are checked before anything is uploaded, each refusal naming the row: a
/// slot twice (the kernel's writes would race), a slot past the cache, a position past the
/// table, lengths that differ. The constructor that lets out-of-range rows through (to test the
/// kernel's own checks) still refuses a slot twice. Two rows may share a position.
pub(super) fn rope_refuses_a_slot_twice(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let stream = gpu.stream();
    let refused = |what: &str, result: Result<RopeRows, GpuError>, expect: &[&str]| match result {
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
    let (table, pool) = (CAPACITY, POOL_SLOTS);
    refused(
        "a slot twice",
        RopeRows::new(stream, &[0, 1, 2, 3], &[5, 9, 7, 9], table, pool),
        &["row 3", "slot 9", "row 1"],
    )?;
    refused(
        "a slot at the pool's end",
        RopeRows::new(stream, &[0, 1], &[0, pool as u32], table, pool),
        &["row 1", &format!("slot {pool}")],
    )?;
    refused(
        "a position at the table's end",
        RopeRows::new(stream, &[0, CAPACITY as u32], &[0, 1], table, pool),
        &["row 1", "position 4096"],
    )?;
    refused(
        "u32::MAX",
        RopeRows::new(stream, &[u32::MAX], &[0], table, pool),
        &["row 0"],
    )?;
    refused(
        "fewer slots than positions",
        RopeRows::new(stream, &[0, 1], &[0], table, pool),
        &["2 positions for 1 slots"],
    )?;
    refused(
        "a slot twice past the pool",
        RopeRows::new_allowing_out_of_range(
            stream,
            &[0, 1],
            &[pool as u32, pool as u32],
            table,
            pool,
        ),
        &["row 1", &format!("slot {pool}")],
    )?;
    // Two requests at the same position in different slots, out of order: accepted.
    let ok = RopeRows::new(stream, &[17, 17, 0], &[300, 4, 9], table, pool).map_err(text)?;
    if ok.len() != 3 || ok.table_positions() != table || ok.slot_capacity() != pool {
        return Err("valid rows were not kept".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use torclm_kernels::rope::check_rope_rows;

    #[test]
    fn rope_rows_are_checked_on_the_cpu() {
        assert!(check_rope_rows(&[], &[], 4, 8).is_ok());
        assert!(check_rope_rows(&[3, 3, 0], &[1, 0, 7], 4, 8).is_ok());
        let err = check_rope_rows(&[0, 4], &[0, 1], 4, 8).unwrap_err();
        assert!(err.contains("row 1: position 4"), "{err}");
        let err = check_rope_rows(&[0, 1], &[0, 8], 4, 8).unwrap_err();
        assert!(err.contains("row 1: slot 8"), "{err}");
        let err = check_rope_rows(&[0, 1, 2], &[2, 7, 2], 4, 8).unwrap_err();
        assert!(
            err.contains("row 2: slot 2 is also the slot of row 0"),
            "{err}"
        );
        // The ranges are judged first, and u32::MAX does not wrap on a 64-bit usize.
        assert!(
            check_rope_rows(&[1, 1, 1], &[0, 0, u32::MAX], 4, 8)
                .unwrap_err()
                .contains("row 2")
        );
    }
}
