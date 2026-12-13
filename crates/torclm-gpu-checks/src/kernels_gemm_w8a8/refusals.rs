//! `gemm_w8a8_refuses_bad_shapes`: what the W8A8 launchers refuse, with nothing launched; and
//! `gemm_w8a8_small`, the sanitizer's reduced case.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Arena, Gpu, GpuError, Region};
use torclm_kernels::fp8::grid_cells;
use torclm_kernels::gemm::MAX_ROWS;
use torclm_kernels::{Bf16, launches};
use torclm_reference::fp8_rows::quantize_activations;

use super::{Acts, Kernel, Loaded, Outputs, load};
use crate::kernels_gemv::scattered_bf16;
use crate::kernels_gemv_fp8::{Fp8Matrix, bits, random_fp8, random_grid, same_bits, upload_bf16};
use crate::kernels_kv_fp8::to_host;
use crate::kernels_rows::{text, zeroed};

/// One call: what it is, a fragment of the reason it must be refused for, and its result.
type Outcome = (String, &'static str, Result<(), GpuError>);

/// One product launch of `kernel` with explicit buffers and sizes.
#[allow(clippy::too_many_arguments)]
fn launch(
    kernels: &Loaded,
    gpu: &Gpu,
    kernel: Kernel,
    a: (&DeviceBuffer<u8>, &DeviceBuffer<f32>),
    w: (&DeviceBuffer<u8>, &DeviceBuffer<f32>),
    (m, n, k): (usize, usize, usize),
    y: &mut DeviceBuffer<Bf16>,
) -> Result<(), GpuError> {
    let s = gpu.stream();
    match kernel {
        Kernel::Reference => kernels.w8a8.reference(s, a, w, m, n, k, y),
        Kernel::Mma => kernels.w8a8.matmul_t(s, a, w, m, n, k, y),
    }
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

fn device<T: cuda_core::DeviceCopy>(gpu: &Gpu, host: &[T]) -> Result<DeviceBuffer<T>, String> {
    let buffer = DeviceBuffer::from_host(gpu.stream(), host).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(buffer)
}

/// Every refusal of the host checks. The product, for the reference and the configurations (at 7
/// rows, `gemm_w8a8_small`, and 17, `gemm_w8a8_large`): `n` or `k` zero or not a multiple of
/// 128, `n · k` overflowing, `a_scales` one value short or long (not `m · k / 128`), the grid one
/// cell short or long, a short `a`, `w` or `y`, `m` above `MAX_ROWS` (with buffers long enough
/// for its rows, so only the limit can refuse it). The quantizer: `k` zero or not a multiple of
/// 128, a short `x`, `codes` or `scales`. Then, on hand-built arena regions, `a`, `w` and `x` 8
/// bytes off a 16-byte boundary. Each gives `KernelLaunch` for its own reason, the launch count
/// does not move and the outputs keep their values; `m` 0 is accepted with nothing launched; the
/// same regions on 16 bytes are accepted, and valid launches still run after them all.
pub(super) fn gemm_w8a8_refuses_bad_shapes(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let (n, k) = (256usize, 256usize);
    let cells = grid_cells(n, k);
    let w = device(gpu, &random_fp8(6200, n * k))?;
    let short_w = device(gpu, &random_fp8(6201, n * k - 1))?;
    let grid = device(gpu, &random_grid(6202, cells))?;
    let few = device(gpu, &random_grid(6203, cells - 1))?;
    let many = device(gpu, &random_grid(6204, cells + 1))?;
    let sentinel = scattered_bf16(6205, 17 * n);
    let mut y = upload_bf16(gpu, &sentinel)?;
    let rows = MAX_ROWS + 1;
    let tall_a = DeviceBuffer::<u8>::zeroed(gpu.stream(), rows * k).map_err(text)?;
    let tall_scales = DeviceBuffer::<f32>::zeroed(gpu.stream(), rows * k / 128).map_err(text)?;
    let mut tall_y = zeroed(gpu, rows * n)?;
    let before = launches::count();

    let mut outcomes: Vec<Outcome> = Vec::new();
    for (kernel, m) in [
        (Kernel::Reference, 17usize),
        (Kernel::Mma, 7),
        (Kernel::Mma, 17),
    ] {
        let name = kernel.name(m, n, k);
        let a = device(gpu, &random_fp8(6206, m * k))?;
        let short_a = device(gpu, &random_fp8(6207, m * k - 1))?;
        let scales = device(gpu, &vec![1.0f32; m * k / 128])?;
        let scales_short = device(gpu, &vec![1.0f32; m * k / 128 - 1])?;
        let scales_long = device(gpu, &vec![1.0f32; m * k / 128 + 1])?;
        let mut short_y = zeroed(gpu, m * n - 1)?;
        let mut call = |what: &str, reason, a, ws, shape, y: &mut DeviceBuffer<Bf16>| {
            let result = launch(&kernels, gpu, kernel, a, ws, shape, y);
            outcomes.push((format!("{name} m {m}: {what}"), reason, result));
        };
        let (ok_a, ok_w, shape) = ((&a, &scales), (&w, &grid), (m, n, k));
        call("n 0", "n is 0;", ok_a, ok_w, (m, 0, k), &mut y);
        call("k 0", "k is 0;", ok_a, ok_w, (m, n, 0), &mut y);
        call("n 136", "n is 136;", ok_a, ok_w, (m, 136, k), &mut y);
        call("k 136", "k is 136;", ok_a, ok_w, (m, n, 136), &mut y);
        call(
            "n x k overflows",
            "values overflow",
            ok_a,
            ok_w,
            (m, 1 << 62, k),
            &mut y,
        );
        let s = "a_scales holds";
        call(
            "a_scales one short",
            s,
            (&a, &scales_short),
            ok_w,
            shape,
            &mut y,
        );
        call(
            "a_scales one long",
            s,
            (&a, &scales_long),
            ok_w,
            shape,
            &mut y,
        );
        call(
            "a grid one cell short",
            "grid holds",
            ok_a,
            (&w, &few),
            shape,
            &mut y,
        );
        call(
            "a grid one cell long",
            "grid holds",
            ok_a,
            (&w, &many),
            shape,
            &mut y,
        );
        call(
            "short a",
            "a holds",
            (&short_a, &scales),
            ok_w,
            shape,
            &mut y,
        );
        call("short w", "w holds", ok_a, (&short_w, &grid), shape, &mut y);
        call("short y", "y holds", ok_a, ok_w, shape, &mut short_y);
        let limit = "a launch computes at most";
        let tall = (&tall_a, &tall_scales);
        call(
            "m above MAX_ROWS",
            limit,
            tall,
            ok_w,
            (rows, n, k),
            &mut tall_y,
        );
    }
    // The quantizer.
    let x = upload_bf16(gpu, &scattered_bf16(6208, 17 * k))?;
    let code_sentinel = vec![0x5au8; 17 * k];
    let mut codes = device(gpu, &code_sentinel)?;
    let mut scales = device(gpu, &vec![-7.0f32; 17 * k / 128])?;
    let mut short_codes = device(gpu, &vec![0u8; 17 * k - 1])?;
    let mut short_scales = device(gpu, &vec![0f32; 17 * k / 128 - 1])?;
    // One exact contract with the product (K5b's Minor 1, in K6): a longer buffer is refused too.
    let mut long_scales = device(gpu, &vec![0f32; 17 * k / 128 + 1])?;
    let mut no_scales = device::<f32>(gpu, &[])?;
    let short_x = upload_bf16(gpu, &scattered_bf16(6209, 17 * k - 1))?;
    let q = |x, m, k, codes: &mut DeviceBuffer<u8>, scales: &mut DeviceBuffer<f32>| {
        kernels.w8a8.quantize(gpu.stream(), x, m, k, codes, scales)
    };
    let name = "gemm_w8a8_quantize m 17";
    for (what, reason, result) in [
        ("k 0", "k is 0;", q(&x, 17, 0, &mut codes, &mut scales)),
        (
            "k 192",
            "k is 192;",
            q(&x, 17, 192, &mut codes, &mut scales),
        ),
        (
            "short x",
            "x holds",
            q(&short_x, 17, k, &mut codes, &mut scales),
        ),
        (
            "short codes",
            "codes holds",
            q(&x, 17, k, &mut short_codes, &mut scales),
        ),
        (
            "short scales",
            "scales holds",
            q(&x, 17, k, &mut codes, &mut short_scales),
        ),
        (
            "long scales",
            "has exactly",
            q(&x, 17, k, &mut codes, &mut long_scales),
        ),
    ] {
        outcomes.push((format!("{name}: {what}"), reason, result));
    }
    expect_refused(&outcomes, before)?;
    // Nothing to compute: accepted, nothing launched.
    let (empty_a, empty_s) = (device(gpu, &[0u8; 16])?, device::<f32>(gpu, &[])?);
    for kernel in [Kernel::Reference, Kernel::Mma] {
        launch(
            &kernels,
            gpu,
            kernel,
            (&empty_a, &empty_s),
            (&w, &grid),
            (0, n, k),
            &mut y,
        )
        .map_err(text)?;
    }
    q(&x, 0, k, &mut codes, &mut no_scales).map_err(text)?;
    expect_refused(&[], before)?;
    let count = outcomes.len() + misaligned(gpu, &kernels)?;
    gpu.stream().synchronize().map_err(text)?;
    let want: Vec<u16> = sentinel.iter().map(|v| v.to_bits()).collect();
    same_bits(
        "the output after the refused launches",
        &bits(gpu, &y)?,
        &want,
    )?;
    if to_host(gpu, &codes)? != code_sentinel {
        return Err("the codes changed after the refused quantizes".to_string());
    }
    println!("INFO gemm_w8a8 refusals: {count} calls refused, none launched");
    // And valid launches still run.
    let a = device(gpu, &random_fp8(6210, 17 * k))?;
    let a_scales = device(gpu, &vec![1.0f32; 17 * k / 128])?;
    for (kernel, m) in [(Kernel::Reference, 17), (Kernel::Mma, 7), (Kernel::Mma, 17)] {
        let a_scales = if m == 17 {
            &a_scales
        } else {
            &device(gpu, &vec![1.0f32; m * k / 128])?
        };
        launch(
            &kernels,
            gpu,
            kernel,
            (&a, a_scales),
            (&w, &grid),
            (m, n, k),
            &mut y,
        )
        .map_err(text)?;
    }
    q(&x, 17, k, &mut codes, &mut scales).map_err(text)?;
    gpu.stream().synchronize().map_err(text)
}

/// Hand-built arena regions: `a` and `w` 8 bytes off a 16-byte boundary for the three product
/// launches, and `x` 8 bytes off for the quantizer: refused, nothing launched. Then the same
/// regions on 16 bytes are accepted. Returns the number of refused calls.
fn misaligned(gpu: &Gpu, kernels: &Loaded) -> Result<usize, String> {
    const MIB: u64 = 1 << 20;
    let (n, k) = (128usize, 128usize);
    let arena = Arena::new(gpu, MIB).map_err(text)?;
    let region = |offset: u64, bytes: usize| Region {
        offset,
        bytes: bytes as u64,
    };
    let bytes_at =
        |offset: u64, len: usize| arena.view_as::<u8>(gpu, &region(offset, len)).map_err(text);
    let grid = device(gpu, &random_grid(6211, grid_cells(n, k)))?;
    let before = launches::count();
    let mut outcomes = Vec::new();
    for (kernel, m) in [
        (Kernel::Reference, 17usize),
        (Kernel::Mma, 7),
        (Kernel::Mma, 17),
    ] {
        let name = kernel.name(m, n, k);
        let scales = device(gpu, &vec![1.0f32; m * k / 128])?;
        let mut y = zeroed(gpu, m * n)?;
        let (a_ok, w_ok) = (bytes_at(4096, m * k)?, bytes_at(65_536, n * k)?);
        let (a_bad, w_bad) = (bytes_at(8192 + 8, m * k)?, bytes_at(131_072 + 8, n * k)?);
        let shape = (m, n, k);
        outcomes.push((
            format!("{name} m {m}: a at offset 8"),
            "a starts at an address that is not a multiple of 16",
            launch(
                kernels,
                gpu,
                kernel,
                (&a_bad, &scales),
                (&w_ok, &grid),
                shape,
                &mut y,
            ),
        ));
        outcomes.push((
            format!("{name} m {m}: w at offset 8"),
            "w starts at an address that is not a multiple of 16",
            launch(
                kernels,
                gpu,
                kernel,
                (&a_ok, &scales),
                (&w_bad, &grid),
                shape,
                &mut y,
            ),
        ));
    }
    let x_bad = arena
        .view_as::<Bf16>(gpu, &region(196_608 + 8, 2 * 17 * k))
        .map_err(text)?;
    let mut codes = DeviceBuffer::<u8>::zeroed(gpu.stream(), 17 * k).map_err(text)?;
    let mut scales = DeviceBuffer::<f32>::zeroed(gpu.stream(), 17 * k / 128).map_err(text)?;
    outcomes.push((
        "gemm_w8a8_quantize m 17: x at offset 8".to_string(),
        "x starts at an address that is not a multiple of 16",
        kernels
            .w8a8
            .quantize(gpu.stream(), &x_bad, 17, k, &mut codes, &mut scales),
    ));
    expect_refused(&outcomes, before)?;
    for (kernel, m) in [(Kernel::Reference, 17usize), (Kernel::Mma, 17)] {
        let scales = device(gpu, &vec![1.0f32; m * k / 128])?;
        let mut y = zeroed(gpu, m * n)?;
        let (a_16, w_16) = (bytes_at(8192 + 16, m * k)?, bytes_at(131_072 + 16, n * k)?);
        launch(
            kernels,
            gpu,
            kernel,
            (&a_16, &scales),
            (&w_16, &grid),
            (m, n, k),
            &mut y,
        )
        .map_err(text)?;
    }
    let x_16 = arena
        .view_as::<Bf16>(gpu, &region(196_608 + 16, 2 * 17 * k))
        .map_err(text)?;
    kernels
        .w8a8
        .quantize(gpu.stream(), &x_16, 17, k, &mut codes, &mut scales)
        .map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(outcomes.len())
}

/// The sanitizer's reduced case: the quantizer on 20 rows of 256, then each kernel on a small
/// shape (small 3 x 128 x 256, large 20 x 256 x 256, deep 1,024 x 128 x 384, the reference 20 x
/// 256 x 256), each against the CPU model bit for bit.
pub(super) fn gemm_w8a8_small(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let s = gpu.stream();
    let (m, k) = (20usize, 256usize);
    let x = scattered_bf16(6300, m * k);
    let x_bits: Vec<u16> = x.iter().map(|v| v.to_bits()).collect();
    let x = upload_bf16(gpu, &x)?;
    let mut codes = DeviceBuffer::<u8>::zeroed(s, m * k).map_err(text)?;
    let mut scales = DeviceBuffer::<f32>::zeroed(s, m * k / 128).map_err(text)?;
    kernels
        .w8a8
        .quantize(s, &x, m, k, &mut codes, &mut scales)
        .map_err(text)?;
    let (want_codes, want_scales) = quantize_activations(&x_bits, m, k)?;
    if to_host(gpu, &codes)? != want_codes
        || to_host(gpu, &scales)?
            .iter()
            .zip(&want_scales)
            .any(|(a, b)| a.to_bits() != b.to_bits())
    {
        return Err("gemm_w8a8_quantize m 20 k 256: not the CPU's codes and scales".to_string());
    }
    for (kernel, (m, n, k)) in [
        (Kernel::Mma, (3usize, 128usize, 256usize)),
        (Kernel::Mma, (20, 256, 256)),
        (Kernel::Mma, (1024, 128, 384)),
        (Kernel::Reference, (20, 256, 256)),
    ] {
        let w = Fp8Matrix::random(gpu, 6310 + n as u64, (n, k))?;
        let acts = Acts::random(6320 + k as u64, m, k)?;
        let outputs = Outputs::new(m, n, k);
        let got = kernels.run_bits(gpu, kernel, &acts, &w, m)?;
        same_bits(
            &format!(
                "{} m {m} n {n} k {k} against the CPU model",
                kernel.name(m, n, k)
            ),
            &outputs.pick(&got, n),
            &outputs.model(&acts, &w),
        )?;
    }
    println!("INFO gemm_w8a8_small: the quantizer and the four kernels give the CPU's bits");
    Ok(())
}
