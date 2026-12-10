//! `gemv_fp8_refuses_bad_shapes`: what the three FP8 launchers refuse, with nothing launched.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Arena, Gpu, GpuError, Region};
use torclm_kernels::fp8::{ConvertRoute, grid_cells};
use torclm_kernels::gemv::MAX_ROWS;
use torclm_kernels::{Bf16, launches};

use super::{Loaded, bits, load, random_fp8, random_grid, upload_bf16};
use crate::kernels_gemv::scattered_bf16;
use crate::kernels_rows::{text, zeroed};

/// One refused call: what it is, and its result.
type Outcome = (String, Result<(), GpuError>);

/// Every refusal of the launch contracts, for `fp8_dequantize`, `gemv_fp8_reference` and
/// `gemv_fp8_rows`: `n` or `k` zero or not a multiple of 128, `n · k` overflowing, a grid of one
/// cell too few or too many, a short `w`, `x`, `y` or `out`, `m` 0 or 17, an `x` off a 16-byte
/// boundary (offsets 2 and 8) and a `w` off an 8-byte boundary (offset 4). Each gives
/// `KernelLaunch`, the launch count does not move and the outputs keep their values; the same
/// buffers at aligned offsets are accepted, and a valid launch still runs after them all.
pub(super) fn gemv_fp8_refuses_bad_shapes(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let (m, n, k) = (3usize, 256usize, 256usize);
    let cells = grid_cells(n, k);
    let device_u8 = |v: Vec<u8>| DeviceBuffer::from_host(gpu.stream(), &v).map_err(text);
    let device_f32 = |v: Vec<f32>| DeviceBuffer::from_host(gpu.stream(), &v).map_err(text);
    let w = device_u8(random_fp8(2100, n * k))?;
    let short_w = device_u8(random_fp8(2101, n * k - 1))?;
    let scales = device_f32(random_grid(2102, cells))?;
    let few = device_f32(random_grid(2103, cells - 1))?;
    let many = device_f32(random_grid(2104, cells + 1))?;
    let x = upload_bf16(gpu, &scattered_bf16(2105, MAX_ROWS * k + 8))?;
    let short_x = upload_bf16(gpu, &scattered_bf16(2106, m * k - 1))?;
    let sentinel = scattered_bf16(2107, n * k);
    let mut y = upload_bf16(gpu, &sentinel)?;
    let mut short_y = zeroed(gpu, m * n - 1)?;
    let mut short_out = zeroed(gpu, n * k - 1)?;
    let s = gpu.stream();
    let (fp8, gemv) = (&kernels.fp8, &kernels.gemv_fp8);
    let route = ConvertRoute::Cvt;
    let before = launches::count();

    let mut outcomes: Vec<Outcome> = Vec::new();
    let mut shape = |what: &str, (n, k): (usize, usize), y: &mut DeviceBuffer<Bf16>| {
        let calls = [
            (
                "fp8_dequantize",
                fp8.dequantize(s, &w, &scales, n, k, route, y),
            ),
            (
                "gemv_fp8_reference",
                gemv.reference(s, &x, &w, &scales, n, k, y),
            ),
            ("gemv_fp8_rows", gemv.rows(s, &x, &w, &scales, m, n, k, y)),
        ];
        for (kernel, result) in calls {
            outcomes.push((format!("{kernel}: {what}"), result));
        }
    };
    shape("n 0", (0, k), &mut y);
    shape("k 0", (n, 0), &mut y);
    shape("n 136", (136, k), &mut y);
    shape("k 136", (n, 136), &mut y);
    shape("n x k overflows", (1 << 62, k), &mut y);
    for (what, grid) in [
        ("a grid one cell short", &few),
        ("a grid one cell long", &many),
    ] {
        outcomes.push((
            format!("fp8_dequantize: {what}"),
            fp8.dequantize(s, &w, grid, n, k, route, &mut y),
        ));
        outcomes.push((
            format!("gemv_fp8_reference: {what}"),
            gemv.reference(s, &x, &w, grid, n, k, &mut y),
        ));
        outcomes.push((
            format!("gemv_fp8_rows: {what}"),
            gemv.rows(s, &x, &w, grid, m, n, k, &mut y),
        ));
    }
    outcomes.extend([
        (
            "fp8_dequantize: short w".to_string(),
            fp8.dequantize(s, &short_w, &scales, n, k, route, &mut y),
        ),
        (
            "fp8_dequantize: short out".to_string(),
            fp8.dequantize(s, &w, &scales, n, k, route, &mut short_out),
        ),
        (
            "gemv_fp8_reference: short w".to_string(),
            gemv.reference(s, &x, &short_w, &scales, n, k, &mut y),
        ),
        (
            "gemv_fp8_rows: short w".to_string(),
            gemv.rows(s, &x, &short_w, &scales, m, n, k, &mut y),
        ),
        (
            "gemv_fp8_rows: short x".to_string(),
            gemv.rows(s, &short_x, &w, &scales, m, n, k, &mut y),
        ),
        (
            "gemv_fp8_rows: short y".to_string(),
            gemv.rows(s, &x, &w, &scales, m, n, k, &mut short_y),
        ),
        (
            "gemv_fp8_rows: m 0".to_string(),
            gemv.rows(s, &x, &w, &scales, 0, n, k, &mut y),
        ),
        (
            "gemv_fp8_rows: m 17".to_string(),
            gemv.rows(s, &x, &w, &scales, MAX_ROWS + 1, n, k, &mut y),
        ),
    ]);
    let mut short_y1 = zeroed(gpu, n - 1)?;
    outcomes.push((
        "gemv_fp8_reference: short y".to_string(),
        gemv.reference(s, &x, &w, &scales, n, k, &mut short_y1),
    ));
    let short_x1 = upload_bf16(gpu, &scattered_bf16(2108, k - 8))?;
    outcomes.push((
        "gemv_fp8_reference: short x".to_string(),
        gemv.reference(s, &short_x1, &w, &scales, n, k, &mut y),
    ));
    expect_refused(&outcomes, before)?;
    let count = outcomes.len() + misaligned(gpu, &kernels, &mut y)?;
    s.synchronize().map_err(text)?;
    let want: Vec<u16> = sentinel.iter().map(|v| v.to_bits()).collect();
    super::same_bits(
        "the output after the refused launches",
        &bits(gpu, &y)?,
        &want,
    )?;
    println!("INFO gemv_fp8 refusals: {count} calls refused, none launched");
    // And valid launches still run.
    fp8.dequantize(s, &w, &scales, n, k, route, &mut y)
        .map_err(text)?;
    gemv.reference(s, &x, &w, &scales, n, k, &mut y)
        .map_err(text)?;
    gemv.rows(s, &x, &w, &scales, m, n, k, &mut y)
        .map_err(text)?;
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

/// Hand-built arena regions give the launchers an `x` at offsets 2 and 8 (off 16 bytes) and a `w`
/// at offset 4 (off 8 bytes): refused, nothing launched. The same regions at offset 16 (`x`) and 8
/// (`w`) are then accepted. Returns the number of refused calls.
fn misaligned(gpu: &Gpu, kernels: &Loaded, y: &mut DeviceBuffer<Bf16>) -> Result<usize, String> {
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
    let w_at = |offset: u64| {
        arena
            .view_as::<u8>(gpu, &region(offset, n * k))
            .map_err(text)
    };
    let scales = DeviceBuffer::from_host(gpu.stream(), &random_grid(2109, grid_cells(n, k)))
        .map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    let (x_ok, w_ok) = (x_at(4096)?, w_at(65_536)?);
    let s = gpu.stream();
    let (fp8, gemv) = (&kernels.fp8, &kernels.gemv_fp8);
    let before = launches::count();
    let mut outcomes = Vec::new();
    for offset in [2u64, 8] {
        let x_bad = x_at(8192 + offset)?;
        outcomes.push((
            format!("gemv_fp8_reference: x at offset {offset}"),
            gemv.reference(s, &x_bad, &w_ok, &scales, n, k, y),
        ));
        outcomes.push((
            format!("gemv_fp8_rows: x at offset {offset}"),
            gemv.rows(s, &x_bad, &w_ok, &scales, m, n, k, y),
        ));
    }
    let w_bad = w_at(131_072 + 4)?;
    outcomes.push((
        "fp8_dequantize: w at offset 4".to_string(),
        fp8.dequantize(s, &w_bad, &scales, n, k, ConvertRoute::Cvt, y),
    ));
    outcomes.push((
        "gemv_fp8_reference: w at offset 4".to_string(),
        gemv.reference(s, &x_ok, &w_bad, &scales, n, k, y),
    ));
    outcomes.push((
        "gemv_fp8_rows: w at offset 4".to_string(),
        gemv.rows(s, &x_ok, &w_bad, &scales, m, n, k, y),
    ));
    expect_refused(&outcomes, before)?;
    // Accepted: `x` on 16 bytes, `w` on 8 (not 16).
    let (x_16, w_8) = (x_at(8192 + 16)?, w_at(131_072 + 8)?);
    let mut out = zeroed(gpu, m * n)?;
    gemv.reference(s, &x_16, &w_8, &scales, n, k, &mut out)
        .map_err(text)?;
    gemv.rows(s, &x_16, &w_8, &scales, m, n, k, &mut out)
        .map_err(text)?;
    s.synchronize().map_err(text)?;
    Ok(outcomes.len())
}
