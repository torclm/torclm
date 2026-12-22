//! `gemm_w4a4_refuses_bad_shapes`: what the two W4A4 launchers refuse, with nothing launched
//! and the output untouched; `m` 0 launches nothing; a valid launch still runs after them.

use std::path::Path;

use torclm_gpu::Gpu;
use torclm_kernels::gemm_w4a4::GemmW4a4Kernels;
use torclm_kernels::{Bf16, launches};

use super::{activations, bits_of, device_u8};
use crate::kernels_gemv_fp8::{bits, same_bits, upload_bf16};
use crate::kernels_rows::{text, zeroed};

pub(super) fn gemm_w4a4_refuses_bad_shapes(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let w4a4 = GemmW4a4Kernels::load(gpu.context()).map_err(text)?;
    let (m, n, k) = (17usize, 256usize, 256usize);
    let x = upload_bf16(gpu, &activations(7700, m, k, 1.0))?;
    let buf = |len: usize| device_u8(gpu, &vec![0x38; len]);
    let (a, sa, b, sb) = (
        buf(m * k / 2)?,
        buf(m * k / 16)?,
        buf(n * k / 2)?,
        buf(n * k / 16)?,
    );
    let (short_a, short_sb) = (buf(m * k / 2 - 1)?, buf(n * k / 16 - 1)?);
    let sentinel: Vec<Bf16> = (0..m * n).map(|i| Bf16::from_bits(i as u16)).collect();
    let mut y = upload_bf16(gpu, &sentinel)?;
    let before = launches::count();
    let s = gpu.stream();
    let mut outcomes: Vec<(&str, &str, Result<(), torclm_gpu::GpuError>)> = Vec::new();
    {
        let (mut p, mut q) = (buf(m * k / 2)?, buf(m * k / 16)?);
        outcomes.push((
            "quantize k 64",
            "multiples of 128",
            w4a4.quantize(s, &x, m, 64, 0.1, &mut p, &mut q),
        ));
        outcomes.push((
            "quantize input_scale 0",
            "input_scale",
            w4a4.quantize(s, &x, m, k, 0.0, &mut p, &mut q),
        ));
        outcomes.push((
            "quantize input_scale NaN",
            "input_scale",
            w4a4.quantize(s, &x, m, k, f32::NAN, &mut p, &mut q),
        ));
        outcomes.push((
            "quantize x short",
            "x holds",
            w4a4.quantize(s, &x, m + 1, k, 0.1, &mut p, &mut q),
        ));
        let mut short = buf(m * k / 2 - 1)?;
        outcomes.push((
            "quantize packed short",
            "packed holds",
            w4a4.quantize(s, &x, m, k, 0.1, &mut short, &mut q),
        ));
    }
    outcomes.push((
        "n 192",
        "output columns",
        w4a4.matmul_t(s, (&a, &sa), (&b, &sb), 0.1, m, 192, k, &mut y),
    ));
    outcomes.push((
        "k 64",
        "multiples of 128",
        w4a4.matmul_t(s, (&a, &sa), (&b, &sb), 0.1, m, n, 64, &mut y),
    ));
    outcomes.push((
        "alpha 0",
        "alpha",
        w4a4.matmul_t(s, (&a, &sa), (&b, &sb), 0.0, m, n, k, &mut y),
    ));
    outcomes.push((
        "alpha inf",
        "alpha",
        w4a4.matmul_t(s, (&a, &sa), (&b, &sb), f32::INFINITY, m, n, k, &mut y),
    ));
    outcomes.push((
        "a short",
        "a holds",
        w4a4.matmul_t(s, (&short_a, &sa), (&b, &sb), 0.1, m, n, k, &mut y),
    ));
    outcomes.push((
        "b_scales short",
        "b_scales holds",
        w4a4.matmul_t(s, (&a, &sa), (&b, &short_sb), 0.1, m, n, k, &mut y),
    ));
    let mut short_y = zeroed(gpu, m * n - 1)?;
    outcomes.push((
        "y short",
        "y holds",
        w4a4.matmul_t(s, (&a, &sa), (&b, &sb), 0.1, m, n, k, &mut short_y),
    ));
    for (what, why, result) in outcomes {
        match result {
            Err(torclm_gpu::GpuError::KernelLaunch { detail, .. }) if detail.contains(why) => {}
            other => {
                return Err(format!(
                    "{what}: expected a refusal naming `{why}`, got {other:?}"
                ));
            }
        }
    }
    if launches::count() != before {
        return Err("a refused call launched a kernel".into());
    }
    same_bits("y after the refusals", &bits(gpu, &y)?, &bits_of(&sentinel))?;
    // `m` 0: accepted, nothing launched; then a valid launch runs.
    w4a4.matmul_t(s, (&a, &sa), (&b, &sb), 0.1, 0, n, k, &mut y)
        .map_err(text)?;
    if launches::count() != before {
        return Err("m 0 launched a kernel".into());
    }
    w4a4.matmul_t(s, (&a, &sa), (&b, &sb), 0.1, m, n, k, &mut y)
        .map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(())
}
