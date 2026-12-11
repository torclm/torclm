//! `gemm_mma_fp8_refuses_bad_shapes`: what the two FP8 GEMM launchers refuse, with nothing
//! launched.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Arena, Gpu, GpuError, Region};
use torclm_kernels::fp8::grid_cells;
use torclm_kernels::gemm::MAX_ROWS;
use torclm_kernels::{Bf16, launches};

use super::{Kernel, Loaded, load};
use crate::kernels_gemv::scattered_bf16;
use crate::kernels_gemv_fp8::{bits, random_fp8, random_grid, same_bits, upload_bf16};
use crate::kernels_rows::{text, zeroed};

/// One call: what it is, a fragment of the reason it must be refused for, and its result.
type Outcome = (String, &'static str, Result<(), GpuError>);

/// One launch of `kernel` with explicit buffers and sizes.
#[allow(clippy::too_many_arguments)]
fn launch(
    kernels: &Loaded,
    gpu: &Gpu,
    kernel: Kernel,
    x: &DeviceBuffer<Bf16>,
    (w, scales): (&DeviceBuffer<u8>, &DeviceBuffer<f32>),
    (m, n, k): (usize, usize, usize),
    y: &mut DeviceBuffer<Bf16>,
) -> Result<(), GpuError> {
    let s = gpu.stream();
    match kernel {
        Kernel::Reference => kernels.gemm.matmul_t_fp8(s, x, w, scales, m, n, k, y),
        Kernel::Mma => kernels.mma_fp8.matmul_t(s, x, w, scales, m, n, k, y),
    }
}

/// Every refusal of the host checks, for `gemm_fp8_reference` and `gemm_mma_fp8` (at 7 rows,
/// `gemm_mma_fp8_small`, and 17, `gemm_mma_fp8_large`): `n` or `k` zero or not a multiple of
/// 128, `n · k` overflowing, a grid of one cell too few or too many, a short `w`, `x` or `y`, `m`
/// above `MAX_ROWS`; then, on hand-built arena regions, a `w` off an 8-byte boundary (offset 4)
/// for both, and for `gemm_mma_fp8` (which copies 16-byte chunks of both) an `x` at offsets 2 and
/// 8 and a `w` at offset 8. Each gives `KernelLaunch`, the launch count does not move and the
/// output keeps its values. Each refusal must give its own reason (a fragment of the detail): the
/// `MAX_ROWS + 1` call has `x` and `y` long enough for its rows, so only the row limit can refuse
/// it. `m` 0 is accepted with nothing launched; the same regions at aligned offsets are accepted,
/// and a valid launch still runs after them all.
pub(super) fn gemm_mma_fp8_refuses_bad_shapes(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let (n, k) = (256usize, 256usize);
    let cells = grid_cells(n, k);
    let device_u8 = |v: Vec<u8>| DeviceBuffer::from_host(gpu.stream(), &v).map_err(text);
    let device_f32 = |v: Vec<f32>| DeviceBuffer::from_host(gpu.stream(), &v).map_err(text);
    let w = device_u8(random_fp8(3300, n * k))?;
    let short_w = device_u8(random_fp8(3301, n * k - 1))?;
    let scales = device_f32(random_grid(3302, cells))?;
    let few = device_f32(random_grid(3303, cells - 1))?;
    let many = device_f32(random_grid(3304, cells + 1))?;
    let x = upload_bf16(gpu, &scattered_bf16(3305, 17 * k))?;
    let sentinel = scattered_bf16(3306, n * k);
    let mut y = upload_bf16(gpu, &sentinel)?;
    // Long enough for MAX_ROWS + 1 rows (2 x 268 MB), so their lengths cannot refuse that call.
    let rows = MAX_ROWS + 1;
    let (tall_x, mut tall_y) = (zeroed(gpu, rows * k)?, zeroed(gpu, rows * n)?);
    let before = launches::count();

    let mut outcomes: Vec<Outcome> = Vec::new();
    for (kernel, m) in [
        (Kernel::Reference, 17usize),
        (Kernel::Mma, 7),
        (Kernel::Mma, 17),
    ] {
        let name = kernel.name(m, n, k);
        let short_x = upload_bf16(gpu, &scattered_bf16(3307, m * k - 1))?;
        let mut short_y = zeroed(gpu, m * n - 1)?;
        let mut call = |what: &str, reason, x, ws, shape, y: &mut DeviceBuffer<Bf16>| {
            let result = launch(&kernels, gpu, kernel, x, ws, shape, y);
            outcomes.push((format!("{name} m {m}: {what}"), reason, result));
        };
        let ok = (&w, &scales);
        call("n 0", "n is 0;", &x, ok, (m, 0, k), &mut y);
        call("k 0", "k is 0;", &x, ok, (m, n, 0), &mut y);
        call("n 136", "n is 136;", &x, ok, (m, 136, k), &mut y);
        call("k 136", "k is 136;", &x, ok, (m, n, 136), &mut y);
        let over = (m, 1 << 62, k);
        call("n x k overflows", "values overflow", &x, ok, over, &mut y);
        let (shape, grid) = ((m, n, k), "scales holds");
        call("a grid one cell short", grid, &x, (&w, &few), shape, &mut y);
        call("a grid one cell long", grid, &x, (&w, &many), shape, &mut y);
        call("short w", "w holds", &x, (&short_w, &scales), shape, &mut y);
        call("short x", "x holds", &short_x, ok, shape, &mut y);
        call("short y", "y holds", &x, ok, shape, &mut short_y);
        let tall = (rows, n, k);
        let limit = "a launch computes at most";
        call("m above MAX_ROWS", limit, &tall_x, ok, tall, &mut tall_y);
    }
    expect_refused(&outcomes, before)?;
    // Nothing to compute: accepted, nothing launched.
    for kernel in [Kernel::Reference, Kernel::Mma] {
        launch(&kernels, gpu, kernel, &x, (&w, &scales), (0, n, k), &mut y).map_err(text)?;
    }
    expect_refused(&[], before)?;
    let count = outcomes.len() + misaligned(gpu, &kernels, &mut y)?;
    gpu.stream().synchronize().map_err(text)?;
    let want: Vec<u16> = sentinel.iter().map(|v| v.to_bits()).collect();
    same_bits(
        "the output after the refused launches",
        &bits(gpu, &y)?,
        &want,
    )?;
    println!("INFO gemm_mma_fp8 refusals: {count} calls refused, none launched");
    // And valid launches still run.
    for (kernel, m) in [(Kernel::Reference, 17), (Kernel::Mma, 7), (Kernel::Mma, 17)] {
        launch(&kernels, gpu, kernel, &x, (&w, &scales), (m, n, k), &mut y).map_err(text)?;
    }
    gpu.stream().synchronize().map_err(text)
}

/// Every outcome is a `KernelLaunch` refusal for its own reason (its detail holds the fragment),
/// and the launch count is still `before`.
fn expect_refused(outcomes: &[Outcome], before: u64) -> Result<(), String> {
    for (what, reason, result) in outcomes {
        match result {
            Err(GpuError::KernelLaunch { detail, .. }) if detail.contains(reason) => {}
            other => {
                return Err(format!(
                    "{what} was not refused with KernelLaunch for \"{reason}\": {other:?}"
                ));
            }
        }
    }
    match launches::count() - before {
        0 => Ok(()),
        made => Err(format!("{made} launches were made by refused calls")),
    }
}

/// Hand-built arena regions: a `w` at offset 4 (off 8 bytes) for both launchers, and for
/// `gemm_mma_fp8` an `x` at offsets 2 and 8 and a `w` at offset 8 (off 16 bytes): refused,
/// nothing launched. Then `x` at 16 and `w` at 16 are accepted by both, and `w` at 8 by the
/// reference. Returns the number of refused calls.
fn misaligned(gpu: &Gpu, kernels: &Loaded, y: &mut DeviceBuffer<Bf16>) -> Result<usize, String> {
    const MIB: u64 = 1 << 20;
    let (n, k) = (128usize, 128usize);
    let arena = Arena::new(gpu, MIB).map_err(text)?;
    let region = |offset: u64, bytes: usize| Region {
        offset,
        bytes: bytes as u64,
    };
    let x_at = |offset: u64, m: usize| {
        arena
            .view_as::<Bf16>(gpu, &region(offset, 2 * m * k))
            .map_err(text)
    };
    let w_at = |offset: u64| {
        arena
            .view_as::<u8>(gpu, &region(offset, n * k))
            .map_err(text)
    };
    let scales = DeviceBuffer::from_host(gpu.stream(), &random_grid(3308, grid_cells(n, k)))
        .map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    let before = launches::count();
    let mut outcomes = Vec::new();
    for (kernel, m) in [
        (Kernel::Reference, 17usize),
        (Kernel::Mma, 7),
        (Kernel::Mma, 17),
    ] {
        let name = kernel.name(m, n, k);
        let (x_ok, w_ok) = (x_at(4096, m)?, w_at(65_536)?);
        let w_bad = w_at(131_072 + 4)?;
        outcomes.push((
            format!("{name} m {m}: w at offset 4"),
            "w starts at an address that is not a multiple of 8",
            launch(kernels, gpu, kernel, &x_ok, (&w_bad, &scales), (m, n, k), y),
        ));
        if kernel == Kernel::Mma {
            for offset in [2u64, 8] {
                let x_bad = x_at(8192 + offset, m)?;
                outcomes.push((
                    format!("{name} m {m}: x at offset {offset}"),
                    "x starts at an address that is not a multiple of 16",
                    launch(kernels, gpu, kernel, &x_bad, (&w_ok, &scales), (m, n, k), y),
                ));
            }
            let w_8 = w_at(131_072 + 8)?;
            outcomes.push((
                format!("{name} m {m}: w at offset 8"),
                "w starts at an address that is not a multiple of 16",
                launch(kernels, gpu, kernel, &x_ok, (&w_8, &scales), (m, n, k), y),
            ));
        }
    }
    expect_refused(&outcomes, before)?;
    // Accepted: `x` and `w` on 16 bytes for both; `w` on 8 (not 16) for the reference.
    for (kernel, m) in [(Kernel::Reference, 17usize), (Kernel::Mma, 17)] {
        let (x_16, w_16) = (x_at(8192 + 16, m)?, w_at(131_072 + 16)?);
        let mut out = zeroed(gpu, m * n)?;
        launch(
            kernels,
            gpu,
            kernel,
            &x_16,
            (&w_16, &scales),
            (m, n, k),
            &mut out,
        )
        .map_err(text)?;
    }
    let (x_8, w_8) = (x_at(8192 + 8, 17)?, w_at(131_072 + 8)?);
    let mut out = zeroed(gpu, 17 * n)?;
    launch(
        kernels,
        gpu,
        Kernel::Reference,
        &x_8,
        (&w_8, &scales),
        (17, n, k),
        &mut out,
    )
    .map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(outcomes.len())
}
