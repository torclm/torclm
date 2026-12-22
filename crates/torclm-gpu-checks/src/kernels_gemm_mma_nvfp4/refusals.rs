//! `gemm_mma_nvfp4_refuses_bad_shapes`: what the two NVFP4 GEMM launchers refuse, with nothing
//! launched.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Arena, Gpu, GpuError, Region};
use torclm_kernels::gemm::MAX_ROWS;
use torclm_kernels::gemv_nvfp4::{MAX_GLOBAL, Nvfp4Weight};
use torclm_kernels::{Bf16, launches};

use super::{Kernel, Loaded, load};
use crate::kernels_gemv::scattered_bf16;
use crate::kernels_gemv_fp8::{bits, same_bits, upload_bf16};
use crate::kernels_gemv_nvfp4::{random_packed, random_scales};
use crate::kernels_rows::{text, zeroed};

/// One call: what it is, a fragment of the reason it must be refused for, and its result.
type Outcome = (String, &'static str, Result<(), GpuError>);

/// One launch of `kernel` with explicit buffers and sizes.
fn launch(
    kernels: &Loaded,
    gpu: &Gpu,
    kernel: Kernel,
    x: &DeviceBuffer<Bf16>,
    w: Nvfp4Weight<'_>,
    (m, n, k): (usize, usize, usize),
    y: &mut DeviceBuffer<Bf16>,
) -> Result<(), GpuError> {
    let s = gpu.stream();
    match kernel {
        Kernel::Reference => kernels.gemm.matmul_t_nvfp4(s, x, w, m, n, k, y),
        Kernel::Mma => kernels.mma_nvfp4.matmul_t(s, x, w, m, n, k, y),
    }
}

/// Every refusal of the host checks, for `gemm_nvfp4_reference` and `gemm_mma_nvfp4` (at 7 rows,
/// `gemm_mma_nvfp4_small`, and 17, `gemm_mma_nvfp4_large`): `n` 0; `k` 0 or 24 (not a multiple
/// of 16); `n · k` overflowing; a short `packed`; block scales one short or one long; a global
/// scale of 0, -1, NaN, infinity or `2^100`; a short `x` or `y`; `m` above `MAX_ROWS`; and for
/// `gemm_mma_nvfp4` a `k` of 48 (a multiple of 16, not of 32: the reference takes it). Then, on
/// hand-built arena regions, for `gemm_mma_nvfp4` (which copies 16-byte chunks of both) an `x` at
/// offsets 2 and 8 and a `packed` at offset 4 and 8; the reference refuses a `packed` at offset 2.
/// Each gives `KernelLaunch` for its own reason (a fragment of the detail; the `MAX_ROWS + 1`
/// call has `x` and `y` long enough for its rows), the launch count does not move and the output
/// keeps its values. `m` 0 is accepted with nothing launched, the same regions at aligned offsets
/// are accepted, `k` 48 runs on the reference, and a valid launch still runs after them all.
pub(super) fn gemm_mma_nvfp4_refuses_bad_shapes(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let (n, k) = (256usize, 256usize);
    let device = |v: Vec<u8>| DeviceBuffer::from_host(gpu.stream(), &v).map_err(text);
    let packed = device(random_packed(6300, n * k / 2))?;
    let short_packed = device(random_packed(6301, n * k / 2 - 1))?;
    let scales = device(random_scales(6302, n * k / 16))?;
    let few = device(random_scales(6303, n * k / 16 - 1))?;
    let many = device(random_scales(6304, n * k / 16 + 1))?;
    // Scales for the k 48 calls: n * 48 / 16 bytes.
    let scales_48 = device(random_scales(6309, n * 3))?;
    let x = upload_bf16(gpu, &scattered_bf16(6305, 17 * k))?;
    let sentinel = scattered_bf16(6306, n * k);
    let mut y = upload_bf16(gpu, &sentinel)?;
    // Long enough for MAX_ROWS + 1 rows (2 x 268 MB), so their lengths cannot refuse that call.
    let rows = MAX_ROWS + 1;
    let (tall_x, mut tall_y) = (zeroed(gpu, rows * k)?, zeroed(gpu, rows * n)?);
    let w = |packed, scales, global| Nvfp4Weight {
        packed,
        scales,
        global,
    };
    let good = w(&packed, &scales, 2e-4);
    let before = launches::count();

    let mut outcomes: Vec<Outcome> = Vec::new();
    for (kernel, m) in [
        (Kernel::Reference, 17usize),
        (Kernel::Mma, 7),
        (Kernel::Mma, 17),
    ] {
        let name = kernel.name(m, n, k);
        let short_x = upload_bf16(gpu, &scattered_bf16(6307, m * k - 1))?;
        let mut short_y = zeroed(gpu, m * n - 1)?;
        let mut call = |what: &str, reason, x, wt, shape, y: &mut DeviceBuffer<Bf16>| {
            let result = launch(&kernels, gpu, kernel, x, wt, shape, y);
            outcomes.push((format!("{name} m {m}: {what}"), reason, result));
        };
        call("n 0", "n is 0;", &x, good, (m, 0, k), &mut y);
        call("k 0", "k is 0;", &x, good, (m, n, 0), &mut y);
        call("k 24", "k is 24;", &x, good, (m, n, 24), &mut y);
        call(
            "n x k overflows",
            "values overflow",
            &x,
            good,
            (m, 1 << 62, k),
            &mut y,
        );
        let shape = (m, n, k);
        let short = w(&short_packed, &scales, 2e-4);
        call("short packed", "packed holds", &x, short, shape, &mut y);
        let (one_short, one_long) = (w(&packed, &few, 2e-4), w(&packed, &many, 2e-4));
        call(
            "scales one short",
            "scales holds",
            &x,
            one_short,
            shape,
            &mut y,
        );
        call(
            "scales one long",
            "scales holds",
            &x,
            one_long,
            shape,
            &mut y,
        );
        for global in [0.0, -1.0, f32::NAN, f32::INFINITY, MAX_GLOBAL] {
            let what = format!("global {global:e}");
            call(
                &what,
                "the global scale is",
                &x,
                w(&packed, &scales, global),
                shape,
                &mut y,
            );
        }
        call("short x", "x holds", &short_x, good, shape, &mut y);
        call("short y", "y holds", &x, good, shape, &mut short_y);
        let limit = "a launch computes at most";
        call(
            "m above MAX_ROWS",
            limit,
            &tall_x,
            good,
            (rows, n, k),
            &mut tall_y,
        );
        if kernel == Kernel::Mma {
            let k48 = w(&packed, &scales_48, 2e-4);
            call("k 48", "k is 48;", &x, k48, (m, n, 48), &mut y);
        }
    }
    expect_refused(&outcomes, before)?;
    // Nothing to compute: accepted, nothing launched.
    for kernel in [Kernel::Reference, Kernel::Mma] {
        launch(&kernels, gpu, kernel, &x, good, (0, n, k), &mut y).map_err(text)?;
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
    println!("INFO gemm_mma_nvfp4 refusals: {count} calls refused, none launched");
    // And valid launches still run, `k` 48 on the reference.
    let k48 = w(&packed, &scales_48, 2e-4);
    launch(
        &kernels,
        gpu,
        Kernel::Reference,
        &x,
        k48,
        (17, n, 48),
        &mut y,
    )
    .map_err(text)?;
    for (kernel, m) in [(Kernel::Reference, 17), (Kernel::Mma, 7), (Kernel::Mma, 17)] {
        launch(&kernels, gpu, kernel, &x, good, (m, n, k), &mut y).map_err(text)?;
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

/// Hand-built arena regions: for `gemm_mma_nvfp4` an `x` at offsets 2 and 8 and a `packed` at
/// offsets 4 and 8 (off 16 bytes); for both a `packed` at offset 2 (off 4 bytes): refused,
/// nothing launched. Then `x` and `packed` at 16 are accepted by both, and `packed` at 4 by the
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
    let packed_at = |offset: u64| {
        arena
            .view_as::<u8>(gpu, &region(offset, n * k / 2))
            .map_err(text)
    };
    let scales =
        DeviceBuffer::from_host(gpu.stream(), &random_scales(6308, n * k / 16)).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    fn weight<'a>(packed: &'a DeviceBuffer<u8>, scales: &'a DeviceBuffer<u8>) -> Nvfp4Weight<'a> {
        Nvfp4Weight {
            packed,
            scales,
            global: 2e-4,
        }
    }
    let before = launches::count();
    let mut outcomes = Vec::new();
    for (kernel, m) in [
        (Kernel::Reference, 17usize),
        (Kernel::Mma, 7),
        (Kernel::Mma, 17),
    ] {
        let name = kernel.name(m, n, k);
        let (x_ok, packed_ok) = (x_at(4096, m)?, packed_at(65_536)?);
        let packed_2 = packed_at(131_072 + 2)?;
        outcomes.push((
            format!("{name} m {m}: packed at offset 2"),
            "packed starts at an address that is not a multiple of 4",
            launch(
                kernels,
                gpu,
                kernel,
                &x_ok,
                weight(&packed_2, &scales),
                (m, n, k),
                y,
            ),
        ));
        if kernel == Kernel::Mma {
            for offset in [2u64, 8] {
                let x_bad = x_at(8192 + offset, m)?;
                outcomes.push((
                    format!("{name} m {m}: x at offset {offset}"),
                    "x starts at an address that is not a multiple of 16",
                    launch(
                        kernels,
                        gpu,
                        kernel,
                        &x_bad,
                        weight(&packed_ok, &scales),
                        (m, n, k),
                        y,
                    ),
                ));
            }
            for offset in [4u64, 8] {
                let packed_bad = packed_at(131_072 + offset)?;
                outcomes.push((
                    format!("{name} m {m}: packed at offset {offset}"),
                    "packed starts at an address that is not a multiple of 16",
                    launch(
                        kernels,
                        gpu,
                        kernel,
                        &x_ok,
                        weight(&packed_bad, &scales),
                        (m, n, k),
                        y,
                    ),
                ));
            }
        }
    }
    expect_refused(&outcomes, before)?;
    // Accepted: `x` and `packed` on 16 bytes for both; `packed` on 4 (not 16) for the reference.
    for (kernel, m) in [(Kernel::Reference, 17usize), (Kernel::Mma, 17)] {
        let (x_16, packed_16) = (x_at(8192 + 16, m)?, packed_at(131_072 + 16)?);
        let mut out = zeroed(gpu, m * n)?;
        launch(
            kernels,
            gpu,
            kernel,
            &x_16,
            weight(&packed_16, &scales),
            (m, n, k),
            &mut out,
        )
        .map_err(text)?;
    }
    let (x_8, packed_4) = (x_at(8192 + 8, 17)?, packed_at(131_072 + 4)?);
    let mut out = zeroed(gpu, 17 * n)?;
    launch(
        kernels,
        gpu,
        Kernel::Reference,
        &x_8,
        weight(&packed_4, &scales),
        (17, n, k),
        &mut out,
    )
    .map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(outcomes.len())
}
