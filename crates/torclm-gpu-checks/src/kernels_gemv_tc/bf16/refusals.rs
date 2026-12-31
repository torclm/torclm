//! What the BF16 tensor-core kernel refuses, with nothing launched.

use super::*;

/// One refused call: what it is, and its result.
type Outcome = (String, Result<(), GpuError>);

/// Every outcome is a `KernelLaunch` refusal, and the launch count is still `before`.
fn expect_refused(outcomes: &[Outcome], before: u64) -> Result<(), String> {
    for (what, result) in outcomes {
        if !matches!(result, Err(GpuError::KernelLaunch { .. })) {
            return Err(format!(
                "gemv_tc_bf16: {what} was not refused with KernelLaunch: {result:?}"
            ));
        }
    }
    match launches::count() - before {
        0 => Ok(()),
        made => Err(format!("{made} launches were made by refused calls")),
    }
}

/// Every refusal: `m` 0 and 17; `n` 0, 8 and 4,104 (not multiples of 16); `k` 0, 1,088 (not a
/// multiple of 128) and 896 (below 1,024); a short `w`, `x` or `y`; then (arena views) `x` and
/// `w` at offset 8. Each gives `KernelLaunch`, the launch count does not move, the output keeps
/// its values; the same views on 16 bytes are accepted, and a valid launch still runs after them.
pub(super) fn gemv_tc_bf16_refuses_bad_shapes(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let tc = load(gpu)?;
    let (m, n, k) = (3usize, 256usize, 1024usize);
    let w = upload_bf16(gpu, &scattered_bf16(13_200, 4104 * 1088))?;
    let short_w = upload_bf16(gpu, &scattered_bf16(13_201, n * k - 1))?;
    let x = upload_bf16(gpu, &scattered_bf16(13_205, MAX_ROWS * 1088))?;
    let short_x = upload_bf16(gpu, &scattered_bf16(13_206, m * k - 8))?;
    let sentinel = scattered_bf16(13_208, MAX_ROWS * 4104);
    let mut y = upload_bf16(gpu, &sentinel)?;
    let mut short_y = zeroed(gpu, m * n - 1)?;
    let s = gpu.stream();
    let before = launches::count();
    let mut outcomes: Vec<Outcome> = Vec::new();
    for (what, (mm, nn, kk)) in [
        ("m 0", (0, n, k)),
        ("m 17", (MAX_ROWS + 1, n, k)),
        ("n 0", (m, 0, k)),
        ("n 8", (m, 8, k)),
        ("n 4104", (m, 4104, k)),
        ("k 0", (m, n, 0)),
        ("k 1088", (m, n, 1088)),
        ("k 896", (m, n, 896)),
    ] {
        outcomes.push((what.to_string(), tc.bf16(s, &x, &w, mm, nn, kk, &mut y)));
    }
    outcomes.push((
        "short w".to_string(),
        tc.bf16(s, &x, &short_w, m, n, k, &mut y),
    ));
    outcomes.push((
        "short x".to_string(),
        tc.bf16(s, &short_x, &w, m, n, k, &mut y),
    ));
    outcomes.push((
        "short y".to_string(),
        tc.bf16(s, &x, &w, m, n, k, &mut short_y),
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
    println!("INFO gemv_tc_bf16 refusals: {count} calls refused, none launched");
    tc.bf16(s, &x, &w, m, n, k, &mut y).map_err(text)?;
    s.synchronize().map_err(text)
}

/// Arena views give the launcher an `x` at offset 8 and a `w` at offset 8: refused, nothing
/// launched. The same regions at offset 16 are accepted. Returns the number of refused calls.
fn misaligned(gpu: &Gpu, tc: &GemvTc, y: &mut DeviceBuffer<Bf16>) -> Result<usize, String> {
    const MIB: u64 = 1 << 20;
    let (m, n, k) = (2usize, 128usize, 1024usize);
    let arena = Arena::new(gpu, 2 * MIB).map_err(text)?;
    let region = |offset: u64, values: usize| Region {
        offset,
        bytes: 2 * values as u64,
    };
    let view = |offset: u64, values: usize| {
        arena
            .view_as::<Bf16>(gpu, &region(offset, values))
            .map_err(text)
    };
    let (x_ok, w_ok) = (view(4096, m * k)?, view(262_144, n * k)?);
    let s = gpu.stream();
    let before = launches::count();
    let (x_bad, w_bad) = (view(8192 + 8, m * k)?, view(786_432 + 8, n * k)?);
    let outcomes = vec![
        (
            "x at offset 8".to_string(),
            tc.bf16(s, &x_bad, &w_ok, m, n, k, y),
        ),
        (
            "w at offset 8".to_string(),
            tc.bf16(s, &x_ok, &w_bad, m, n, k, y),
        ),
    ];
    expect_refused(&outcomes, before)?;
    let (x_16, w_16) = (view(8192 + 16, m * k)?, view(786_432 + 16, n * k)?);
    let mut out = zeroed(gpu, m * n)?;
    tc.bf16(s, &x_16, &w_16, m, n, k, &mut out).map_err(text)?;
    s.synchronize().map_err(text)?;
    Ok(outcomes.len())
}
