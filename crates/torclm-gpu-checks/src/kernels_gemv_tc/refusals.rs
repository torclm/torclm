//! `gemv_tc_nvfp4_refuses_bad_shapes`: what the tensor-core launcher refuses, with nothing
//! launched.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Arena, Gpu, GpuError, Region};
use torclm_kernels::gemv::MAX_ROWS;
use torclm_kernels::gemv_nvfp4::Nvfp4Weight;
use torclm_kernels::gemv_tc::GemvTc;
use torclm_kernels::{Bf16, launches};

use super::load;
use crate::kernels_gemv::scattered_bf16;
use crate::kernels_gemv_fp8::{bits, same_bits, upload_bf16};
use crate::kernels_gemv_nvfp4::{random_packed, random_scales};
use crate::kernels_rows::{text, zeroed};

/// One refused call: what it is, and its result.
type Outcome = (String, Result<(), GpuError>);

/// Every refusal: `m` 0 and 17; `n` 0, 8 and 24 (not a multiple of 16); `k` 1,088 (a multiple of
/// 16 and 64, not of 128), 896 (below 1,024) and 0; a short `packed`; block scales one short; a
/// global scale of NaN; a short `x` or `y`; explicit split counts 0, 2, 3 and 4 at `k` 1,024; then (arena views) `x` at offset 8, `packed` at
/// offset 4 (on 4 bytes, the GEMV's alignment, not 16) and `scales` at offset 1. Each gives
/// `KernelLaunch`, the launch count does not move, the output keeps its values; the same views
/// aligned are accepted, and a valid launch still runs after them all.
pub(super) fn gemv_tc_nvfp4_refuses_bad_shapes(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let tc = load(gpu)?;
    let (m, n, k) = (3usize, 256usize, 1024usize);
    let device = |v: Vec<u8>| DeviceBuffer::from_host(gpu.stream(), &v).map_err(text);
    // Room for every shape tried below (k up to 1,088, n up to 256).
    let packed = device(random_packed(7600, n * 1088 / 2))?;
    let short_packed = device(random_packed(7601, n * k / 2 - 1))?;
    let scales = device(random_scales(7602, n * k / 16))?;
    let few = device(random_scales(7603, n * k / 16 - 1))?;
    let x = upload_bf16(gpu, &scattered_bf16(7605, MAX_ROWS * 1088))?;
    let short_x = upload_bf16(gpu, &scattered_bf16(7606, m * k - 8))?;
    let sentinel = scattered_bf16(7608, MAX_ROWS * n);
    let mut y = upload_bf16(gpu, &sentinel)?;
    let mut short_y = zeroed(gpu, m * n - 1)?;
    let s = gpu.stream();
    let w = |packed, scales, global| Nvfp4Weight {
        packed,
        scales,
        global,
    };
    let good = w(&packed, &scales, 2e-4);
    let before = launches::count();
    let mut outcomes: Vec<Outcome> = Vec::new();
    let mut call = |what: &str, wt: Nvfp4Weight<'_>, (m, n, k): (usize, usize, usize)| {
        outcomes.push((what.to_string(), tc.nvfp4(s, &x, wt, m, n, k, &mut y)));
    };
    call("m 0", good, (0, n, k));
    call("m 17", good, (MAX_ROWS + 1, n, k));
    call("n 0", good, (m, 0, k));
    call("n 8", good, (m, 8, k));
    call("n 24", good, (m, 24, k));
    call("k 0", good, (m, n, 0));
    call("k 1088", good, (m, n, 1088));
    call("k 896", good, (m, n, 896));
    call("short packed", w(&short_packed, &scales, 2e-4), (m, n, k));
    call("scales one short", w(&packed, &few, 2e-4), (m, n, k));
    call("global NaN", w(&packed, &scales, f32::NAN), (m, n, k));
    outcomes.push((
        "short x".to_string(),
        tc.nvfp4(s, &short_x, good, m, n, k, &mut y),
    ));
    outcomes.push((
        "short y".to_string(),
        tc.nvfp4(s, &x, good, m, n, k, &mut short_y),
    ));
    // Explicit split counts (V14a): 3 is no entry, 2 and 4 leave warps without a super-chunk
    // at k 1,024 (eight super-chunks), 0 is none.
    for at in [0, 2, 3, 4] {
        outcomes.push((
            format!("{at} splits at k {k}"),
            tc.nvfp4_at_splits(s, &x, good, (m, n, k), &mut y, at),
        ));
    }
    expect_refused(&outcomes, before)?;
    let count = outcomes.len() + misaligned(gpu, &tc, &mut y)?;
    s.synchronize().map_err(text)?;
    let want: Vec<u16> = sentinel.iter().map(|v| v.to_bits()).collect();
    same_bits(
        "the output after the refused launches",
        &bits(gpu, &y)?,
        &want,
    )?;
    println!("INFO gemv_tc_nvfp4 refusals: {count} calls refused, none launched");
    tc.nvfp4(s, &x, good, m, n, k, &mut y).map_err(text)?;
    s.synchronize().map_err(text)
}

/// Every outcome is a `KernelLaunch` refusal, and the launch count is still `before`.
fn expect_refused(outcomes: &[Outcome], before: u64) -> Result<(), String> {
    for (what, result) in outcomes {
        if !matches!(result, Err(GpuError::KernelLaunch { .. })) {
            return Err(format!(
                "gemv_tc_nvfp4: {what} was not refused with KernelLaunch: {result:?}"
            ));
        }
    }
    match launches::count() - before {
        0 => Ok(()),
        made => Err(format!("{made} launches were made by refused calls")),
    }
}

/// Arena views give the launcher an `x` at offset 8, a `packed` at offset 4 and `scales` at
/// offset 1: refused, nothing launched. The same regions at offsets 16, 16 and 2 are accepted.
/// Returns the number of refused calls.
fn misaligned(gpu: &Gpu, tc: &GemvTc, y: &mut DeviceBuffer<Bf16>) -> Result<usize, String> {
    const MIB: u64 = 1 << 20;
    let (m, n, k) = (2usize, 16usize, 1024usize);
    let arena = Arena::new(gpu, MIB).map_err(text)?;
    let region = |offset: u64, bytes: usize| Region {
        offset,
        bytes: bytes as u64,
    };
    let x_at = |offset: u64| {
        arena
            .view_as::<Bf16>(gpu, &region(offset, 2 * m * k))
            .map_err(text)
    };
    let bytes_at =
        |offset: u64, len: usize| arena.view_as::<u8>(gpu, &region(offset, len)).map_err(text);
    let (x_ok, packed_ok, scales_ok) = (
        x_at(4096)?,
        bytes_at(65_536, n * k / 2)?,
        bytes_at(131_072, n * k / 16)?,
    );
    let w = |packed, scales| Nvfp4Weight {
        packed,
        scales,
        global: 2e-4,
    };
    let s = gpu.stream();
    let before = launches::count();
    let (x_bad, packed_bad, scales_bad) = (
        x_at(8192 + 8)?,
        bytes_at(196_608 + 4, n * k / 2)?,
        bytes_at(262_144 + 1, n * k / 16)?,
    );
    let outcomes = vec![
        (
            "x at offset 8".to_string(),
            tc.nvfp4(s, &x_bad, w(&packed_ok, &scales_ok), m, n, k, y),
        ),
        (
            "packed at offset 4".to_string(),
            tc.nvfp4(s, &x_ok, w(&packed_bad, &scales_ok), m, n, k, y),
        ),
        (
            "scales at offset 1".to_string(),
            tc.nvfp4(s, &x_ok, w(&packed_ok, &scales_bad), m, n, k, y),
        ),
    ];
    expect_refused(&outcomes, before)?;
    let (x_16, packed_16, scales_2) = (
        x_at(8192 + 16)?,
        bytes_at(196_608 + 16, n * k / 2)?,
        bytes_at(262_144 + 2, n * k / 16)?,
    );
    let mut out = zeroed(gpu, m * n)?;
    tc.nvfp4(s, &x_16, w(&packed_16, &scales_2), m, n, k, &mut out)
        .map_err(text)?;
    s.synchronize().map_err(text)?;
    Ok(outcomes.len())
}
