//! `gemv_tc_fp8_refuses_bad_shapes`: what the FP8 tensor-core launcher refuses, with nothing
//! launched.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Arena, Gpu, GpuError, Region};
use torclm_kernels::fp8::grid_cells;
use torclm_kernels::gemv::MAX_ROWS;
use torclm_kernels::gemv_tc::GemvTc;
use torclm_kernels::{Bf16, launches};

use super::super::load;
use crate::kernels_gemv::scattered_bf16;
use crate::kernels_gemv_fp8::{bits, random_fp8, same_bits, upload_bf16};
use crate::kernels_rows::{text, zeroed};

/// One refused call: what it is, and its result.
type Outcome = (String, Result<(), GpuError>);

/// Every outcome is a `KernelLaunch` refusal, and the launch count is still `before`.
fn expect_refused(outcomes: &[Outcome], before: u64) -> Result<(), String> {
    for (what, result) in outcomes {
        if !matches!(result, Err(GpuError::KernelLaunch { .. })) {
            return Err(format!(
                "gemv_tc_fp8: {what} was not refused with KernelLaunch: {result:?}"
            ));
        }
    }
    match launches::count() - before {
        0 => Ok(()),
        made => Err(format!("{made} launches were made by refused calls")),
    }
}

/// Every refusal: `m` 0 and 17; `n` 0, 16 and 136 (multiples of 16 or 8, not of 128); `k` 0,
/// 1,088 (not a multiple of 128) and 896 (below 1,024); a short `w`; a grid one cell short; a
/// short `x` or `y`; then (arena views) `x` at offset 8 and `w` at offset 8 (the GEMV's alignment,
/// not 16). Each gives `KernelLaunch`, the launch count does not move, the output keeps its
/// values; the same views on 16 bytes are accepted, and a valid launch still runs after them.
pub(super) fn gemv_tc_fp8_refuses_bad_shapes(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let tc = load(gpu)?;
    let (m, n, k) = (3usize, 256usize, 1024usize);
    let device = |v: Vec<u8>| DeviceBuffer::from_host(gpu.stream(), &v).map_err(text);
    let grid = |cells: usize| DeviceBuffer::from_host(gpu.stream(), &vec![0.01f32; cells]);
    let w = device(random_fp8(9600, n * 1088))?;
    let short_w = device(random_fp8(9601, n * k - 1))?;
    let scales = grid(grid_cells(n, k)).map_err(text)?;
    let few = grid(grid_cells(n, k) - 1).map_err(text)?;
    let x = upload_bf16(gpu, &scattered_bf16(9605, MAX_ROWS * 1088))?;
    let short_x = upload_bf16(gpu, &scattered_bf16(9606, m * k - 8))?;
    let sentinel = scattered_bf16(9608, MAX_ROWS * n);
    let mut y = upload_bf16(gpu, &sentinel)?;
    let mut short_y = zeroed(gpu, m * n - 1)?;
    let s = gpu.stream();
    let before = launches::count();
    let mut outcomes: Vec<Outcome> = Vec::new();
    for (what, (mm, nn, kk)) in [
        ("m 0", (0, n, k)),
        ("m 17", (MAX_ROWS + 1, n, k)),
        ("n 0", (m, 0, k)),
        ("n 16", (m, 16, k)),
        ("n 136", (m, 136, k)),
        ("k 0", (m, n, 0)),
        ("k 1088", (m, n, 1088)),
        ("k 896", (m, n, 896)),
    ] {
        let cells = grid(grid_cells(nn, kk).max(1)).map_err(text)?;
        let sc = if (nn, kk) == (n, k) { &scales } else { &cells };
        outcomes.push((what.to_string(), tc.fp8(s, &x, &w, sc, mm, nn, kk, &mut y)));
    }
    outcomes.push((
        "short w".to_string(),
        tc.fp8(s, &x, &short_w, &scales, m, n, k, &mut y),
    ));
    outcomes.push((
        "grid one cell short".to_string(),
        tc.fp8(s, &x, &w, &few, m, n, k, &mut y),
    ));
    outcomes.push((
        "short x".to_string(),
        tc.fp8(s, &short_x, &w, &scales, m, n, k, &mut y),
    ));
    outcomes.push((
        "short y".to_string(),
        tc.fp8(s, &x, &w, &scales, m, n, k, &mut short_y),
    ));
    expect_refused(&outcomes, before)?;
    let count = outcomes.len() + misaligned(gpu, &tc, &mut y)?;
    s.synchronize().map_err(text)?;
    let want: Vec<u16> = sentinel.iter().map(|v| v.to_bits()).collect();
    same_bits(
        "the output after the refused launches",
        &bits(gpu, &y)?,
        &want,
    )?;
    println!("INFO gemv_tc_fp8 refusals: {count} calls refused, none launched");
    tc.fp8(s, &x, &w, &scales, m, n, k, &mut y).map_err(text)?;
    s.synchronize().map_err(text)
}

/// Arena views give the launcher an `x` at offset 8 and a `w` at offset 8: refused, nothing
/// launched. The same regions at offset 16 are accepted. Returns the number of refused calls.
fn misaligned(gpu: &Gpu, tc: &GemvTc, y: &mut DeviceBuffer<Bf16>) -> Result<usize, String> {
    const MIB: u64 = 1 << 20;
    let (m, n, k) = (2usize, 128usize, 1024usize);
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
    let scales =
        DeviceBuffer::from_host(gpu.stream(), &vec![0.01f32; grid_cells(n, k)]).map_err(text)?;
    let (x_ok, w_ok) = (x_at(4096)?, w_at(262_144)?);
    let s = gpu.stream();
    let before = launches::count();
    let (x_bad, w_bad) = (x_at(8192 + 8)?, w_at(524_288 + 8)?);
    let outcomes = vec![
        (
            "x at offset 8".to_string(),
            tc.fp8(s, &x_bad, &w_ok, &scales, m, n, k, y),
        ),
        (
            "w at offset 8".to_string(),
            tc.fp8(s, &x_ok, &w_bad, &scales, m, n, k, y),
        ),
    ];
    expect_refused(&outcomes, before)?;
    let (x_16, w_16) = (x_at(8192 + 16)?, w_at(524_288 + 16)?);
    let mut out = zeroed(gpu, m * n)?;
    tc.fp8(s, &x_16, &w_16, &scales, m, n, k, &mut out)
        .map_err(text)?;
    s.synchronize().map_err(text)?;
    Ok(outcomes.len())
}

/// `fp8_at_splits` at `splits` (every shape valid otherwise): the outcomes, the launch count
/// unmoved and the output unchanged; then the same shape at 1 split still launches. NVFP4's
/// explicit-split refusals (`gemv_tc_nvfp4_refuses_bad_shapes`) mirrored on FP8.
fn at_splits_refused(gpu: &Gpu, k: usize, refused: &[usize]) -> Result<usize, String> {
    let tc = load(gpu)?;
    let (m, n) = (3usize, 256usize);
    let w = DeviceBuffer::from_host(gpu.stream(), &random_fp8(9620, n * k)).map_err(text)?;
    let scales =
        DeviceBuffer::from_host(gpu.stream(), &vec![0.01f32; grid_cells(n, k)]).map_err(text)?;
    let x = upload_bf16(gpu, &scattered_bf16(9621, m * k))?;
    let sentinel = scattered_bf16(9622, m * n);
    let mut y = upload_bf16(gpu, &sentinel)?;
    let s = gpu.stream();
    let before = launches::count();
    let outcomes: Vec<Outcome> = refused
        .iter()
        .map(|&at| {
            (
                format!("{at} splits at k {k}"),
                tc.fp8_at_splits(s, &x, (&w, &scales), (m, n, k), &mut y, at),
            )
        })
        .collect();
    expect_refused(&outcomes, before)?;
    s.synchronize().map_err(text)?;
    let want: Vec<u16> = sentinel.iter().map(|v| v.to_bits()).collect();
    same_bits(
        "the output after the refused launches",
        &bits(gpu, &y)?,
        &want,
    )?;
    tc.fp8_at_splits(s, &x, (&w, &scales), (m, n, k), &mut y, 1)
        .map_err(text)?;
    s.synchronize().map_err(text)?;
    Ok(outcomes.len())
}

/// Split counts that are no entry: 0, 3, 5 and 8 at `k` 4,096 (32 super-chunks, enough for
/// eight warps on four blocks, so only the count itself is wrong). Each gives `KernelLaunch`,
/// nothing launched, the output kept.
pub(super) fn fp8_at_splits_refuses_bad_split(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let count = at_splits_refused(gpu, 4096, &[0, 3, 5, 8])?;
    println!("INFO fp8_at_splits: {count} bad split counts refused, none launched");
    Ok(())
}

/// Split counts of the entry set that `k` cannot feed: 2 and 4 at `k` 1,024 (eight
/// super-chunks; 2 or 4 blocks of eight warps would leave warps without one). Each gives
/// `KernelLaunch`, nothing launched, the output kept; 1 at the same `k` launches.
pub(super) fn fp8_at_splits_refuses_splits_k_cannot_feed(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    let count = at_splits_refused(gpu, 1024, &[2, 4])?;
    println!("INFO fp8_at_splits: {count} split counts k 1,024 cannot feed refused, none launched");
    Ok(())
}
