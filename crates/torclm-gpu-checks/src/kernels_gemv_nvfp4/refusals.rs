//! `gemv_nvfp4_refuses_bad_shapes`: what the two NVFP4 GEMV launchers refuse, with nothing
//! launched.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Arena, Gpu, GpuError, Region};
use torclm_kernels::gemv::MAX_ROWS;
use torclm_kernels::gemv_nvfp4::{MAX_GLOBAL, Nvfp4Weight};
use torclm_kernels::{Bf16, launches};

use super::{load, random_packed, random_scales};
use crate::kernels_gemv::scattered_bf16;
use crate::kernels_gemv_fp8::{bits, same_bits, upload_bf16};
use crate::kernels_rows::{text, zeroed};

/// One refused call: what it is, and its result.
type Outcome = (String, Result<(), GpuError>);

/// Every refusal: `n` 0; `k` 0, 8 or 24 (not a multiple of 16); `n · k` overflowing; a short
/// `packed`; block scales one short or one long; a global scale of 0, -1, NaN, infinity or
/// `2^100`; a short `x` or `y`; `m` 0 or 17; an `x` at offsets 2 and 8 and a `packed` at offset 2.
/// Each gives `KernelLaunch`, the launch count does not move and the output keeps its values;
/// the same buffers at aligned offsets are accepted (`packed` on 4 bytes, not 16), and a valid
/// launch still runs after them all.
pub(super) fn gemv_nvfp4_refuses_bad_shapes(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let gemv = &kernels.gemv_nvfp4;
    let (m, n, k) = (3usize, 256usize, 256usize);
    let device = |v: Vec<u8>| DeviceBuffer::from_host(gpu.stream(), &v).map_err(text);
    let packed = device(random_packed(4100, n * k / 2))?;
    let short_packed = device(random_packed(4101, n * k / 2 - 1))?;
    let scales = device(random_scales(4102, n * k / 16))?;
    let few = device(random_scales(4103, n * k / 16 - 1))?;
    let many = device(random_scales(4104, n * k / 16 + 1))?;
    let x = upload_bf16(gpu, &scattered_bf16(4105, MAX_ROWS * k + 8))?;
    let short_x = upload_bf16(gpu, &scattered_bf16(4106, m * k - 1))?;
    let short_x1 = upload_bf16(gpu, &scattered_bf16(4107, k - 8))?;
    let sentinel = scattered_bf16(4108, m * n);
    let mut y = upload_bf16(gpu, &sentinel)?;
    let mut short_y = zeroed(gpu, m * n - 1)?;
    let mut short_y1 = zeroed(gpu, n - 1)?;
    let s = gpu.stream();
    let w = |packed, scales, global| Nvfp4Weight {
        packed,
        scales,
        global,
    };
    let good = w(&packed, &scales, 2e-4);
    let before = launches::count();

    let mut outcomes: Vec<Outcome> = Vec::new();
    let mut both =
        |what: &str, wt: Nvfp4Weight<'_>, (n, k): (usize, usize), y: &mut DeviceBuffer<Bf16>| {
            outcomes.push((
                format!("gemv_nvfp4_reference: {what}"),
                gemv.reference(s, &x, wt, n, k, y),
            ));
            outcomes.push((
                format!("gemv_nvfp4_rows: {what}"),
                gemv.rows(s, &x, wt, m, n, k, y),
            ));
        };
    both("n 0", good, (0, k), &mut y);
    both("k 0", good, (n, 0), &mut y);
    both("k 8", good, (n, 8), &mut y);
    both("k 24", good, (n, 24), &mut y);
    both("n x k overflows", good, (1 << 62, k), &mut y);
    both(
        "short packed",
        w(&short_packed, &scales, 2e-4),
        (n, k),
        &mut y,
    );
    both("scales one short", w(&packed, &few, 2e-4), (n, k), &mut y);
    both("scales one long", w(&packed, &many, 2e-4), (n, k), &mut y);
    for global in [0.0, -1.0, f32::NAN, f32::INFINITY, MAX_GLOBAL] {
        both(
            &format!("global {global:e}"),
            w(&packed, &scales, global),
            (n, k),
            &mut y,
        );
    }
    outcomes.extend([
        (
            "gemv_nvfp4_reference: short x".to_string(),
            gemv.reference(s, &short_x1, good, n, k, &mut y),
        ),
        (
            "gemv_nvfp4_reference: short y".to_string(),
            gemv.reference(s, &x, good, n, k, &mut short_y1),
        ),
        (
            "gemv_nvfp4_rows: short x".to_string(),
            gemv.rows(s, &short_x, good, m, n, k, &mut y),
        ),
        (
            "gemv_nvfp4_rows: short y".to_string(),
            gemv.rows(s, &x, good, m, n, k, &mut short_y),
        ),
        (
            "gemv_nvfp4_rows: m 0".to_string(),
            gemv.rows(s, &x, good, 0, n, k, &mut y),
        ),
        (
            "gemv_nvfp4_rows: m 17".to_string(),
            gemv.rows(s, &x, good, MAX_ROWS + 1, n, k, &mut y),
        ),
    ]);
    expect_refused(&outcomes, before)?;
    let count = outcomes.len() + misaligned(gpu, &kernels.gemv_nvfp4, &mut y)?;
    s.synchronize().map_err(text)?;
    let want: Vec<u16> = sentinel.iter().map(|v| v.to_bits()).collect();
    same_bits(
        "the output after the refused launches",
        &bits(gpu, &y)?,
        &want,
    )?;
    println!("INFO gemv_nvfp4 refusals: {count} calls refused, none launched");
    gemv.reference(s, &x, good, n, k, &mut y).map_err(text)?;
    gemv.rows(s, &x, good, m, n, k, &mut y).map_err(text)?;
    s.synchronize().map_err(text)
}

/// Every outcome is a `KernelLaunch` refusal, and the launch count is still `before`.
fn expect_refused(outcomes: &[Outcome], before: u64) -> Result<(), String> {
    for (what, result) in outcomes {
        if !matches!(result, Err(GpuError::KernelLaunch { .. })) {
            return Err(format!(
                "{what} was not refused with KernelLaunch: {result:?}"
            ));
        }
    }
    match launches::count() - before {
        0 => Ok(()),
        made => Err(format!("{made} launches were made by refused calls")),
    }
}

/// Arena views give the launchers an `x` at offsets 2 and 8 (off 16 bytes) and a `packed` at
/// offset 2 (off 4 bytes): refused, nothing launched. The same regions at offset 16 (`x`) and 4
/// (`packed`) are then accepted. Returns the number of refused calls.
fn misaligned(
    gpu: &Gpu,
    gemv: &torclm_kernels::gemv_nvfp4::GemvNvfp4Kernels,
    y: &mut DeviceBuffer<Bf16>,
) -> Result<usize, String> {
    const MIB: u64 = 1 << 20;
    let (m, n, k) = (2usize, 128usize, 128usize);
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
    let packed_at = |offset: u64| {
        arena
            .view_as::<u8>(gpu, &region(offset, n * k / 2))
            .map_err(text)
    };
    let scales =
        DeviceBuffer::from_host(gpu.stream(), &random_scales(4109, n * k / 16)).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    let (x_ok, packed_ok) = (x_at(4096)?, packed_at(65_536)?);
    let w = |packed| Nvfp4Weight {
        packed,
        scales: &scales,
        global: 2e-4,
    };
    let s = gpu.stream();
    let before = launches::count();
    let mut outcomes = Vec::new();
    for offset in [2u64, 8] {
        let x_bad = x_at(8192 + offset)?;
        outcomes.push((
            format!("gemv_nvfp4_reference: x at offset {offset}"),
            gemv.reference(s, &x_bad, w(&packed_ok), n, k, y),
        ));
        outcomes.push((
            format!("gemv_nvfp4_rows: x at offset {offset}"),
            gemv.rows(s, &x_bad, w(&packed_ok), m, n, k, y),
        ));
    }
    let packed_bad = packed_at(131_072 + 2)?;
    outcomes.push((
        "gemv_nvfp4_reference: packed at offset 2".to_string(),
        gemv.reference(s, &x_ok, w(&packed_bad), n, k, y),
    ));
    outcomes.push((
        "gemv_nvfp4_rows: packed at offset 2".to_string(),
        gemv.rows(s, &x_ok, w(&packed_bad), m, n, k, y),
    ));
    expect_refused(&outcomes, before)?;
    let (x_16, packed_4) = (x_at(8192 + 16)?, packed_at(131_072 + 4)?);
    let mut out = zeroed(gpu, m * n)?;
    gemv.reference(s, &x_16, w(&packed_4), n, k, &mut out)
        .map_err(text)?;
    gemv.rows(s, &x_16, w(&packed_4), m, n, k, &mut out)
        .map_err(text)?;
    s.synchronize().map_err(text)?;
    Ok(outcomes.len())
}
