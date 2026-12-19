//! The order checks of the GEMV kernels, BF16 and FP8 weights: one row (`*_reference`) and five
//! (`*_rows`), the served model's hidden width, 1,024 outputs (the weights outside the carving).

use cuda_core::{CudaStream, DeviceBuffer};
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::registry::Kernels;

use super::{Extra, Fixed, Order, Part, Parts, Setup, check, values, weight};
use crate::checks::Check;
use crate::kernels_rows::text;

/// The reduction width (`k`).
const K: usize = 4096;
/// The outputs (`n`): weight rows.
const N: usize = 1024;
/// Rows of `x` of the `*_rows` cases.
const M: usize = 5;

pub(super) fn all() -> Vec<Check> {
    vec![
        ("pdl_order_gemv_reference", check::<GemvReference>),
        ("pdl_order_gemv_rows", check::<GemvRows>),
        ("pdl_order_gemv_fp8_reference", check::<GemvFp8Reference>),
        ("pdl_order_gemv_fp8_rows", check::<GemvFp8Rows>),
    ]
}

/// `x` of `m` rows and `y`.
fn parts(m: usize) -> Vec<Part> {
    vec![
        Part::Bf16(values(20 + m as u64, m * K)),
        Part::Bf16(vec![Default::default(); m * N]),
    ]
}

fn bf16_weights(gpu: &Gpu) -> Result<Fixed, String> {
    Ok((vec![weight(gpu, 21, N * K)?], (Vec::new(), Vec::new())))
}

/// FP8 codes (no NaN code: `0x7f` and `0xff` avoided) and positive block scales.
fn fp8_weights(gpu: &Gpu) -> Result<Fixed, String> {
    let mut state = 22u64;
    let codes: Vec<u8> = (0..N * K)
        .map(|_| {
            let c = (crate::kit::splitmix(&mut state) & 0xff) as u8;
            if c & 0x7f == 0x7f { c ^ 1 } else { c }
        })
        .collect();
    let scales: Vec<f32> = (0..(N / 128) * (K / 128))
        .map(|i| 1.0 / 64.0 + (i % 7) as f32 / 512.0)
        .collect();
    let s = gpu.stream();
    Ok((
        Vec::new(),
        (
            vec![DeviceBuffer::from_host(s, &codes).map_err(text)?],
            vec![DeviceBuffer::from_host(s, &scales).map_err(text)?],
        ),
    ))
}

struct GemvReference;
impl Order for GemvReference {
    const KERNEL: &'static str = "gemv_reference";
    const GRAPH: bool = true;
    fn build(gpu: &Gpu) -> Result<Setup, String> {
        Ok(Setup {
            parts: parts(1),
            fixed: bf16_weights(gpu)?,
            extra: Extra::default(),
        })
    }
    fn launch(
        k: &Kernels,
        s: &CudaStream,
        p: &mut Parts,
        f: &Fixed,
        _: &Extra,
    ) -> Result<(), GpuError> {
        let (x, y) = p.0.0.split_at_mut(1);
        k.gemv.reference(s, &x[0], &f.0[0], N, K, &mut y[0])
    }
}

struct GemvRows;
impl Order for GemvRows {
    const KERNEL: &'static str = "gemv_rows";
    const GRAPH: bool = true;
    fn build(gpu: &Gpu) -> Result<Setup, String> {
        Ok(Setup {
            parts: parts(M),
            fixed: bf16_weights(gpu)?,
            extra: Extra::default(),
        })
    }
    fn launch(
        k: &Kernels,
        s: &CudaStream,
        p: &mut Parts,
        f: &Fixed,
        _: &Extra,
    ) -> Result<(), GpuError> {
        let (x, y) = p.0.0.split_at_mut(1);
        k.gemv.rows(s, &x[0], &f.0[0], M, N, K, &mut y[0])
    }
}

struct GemvFp8Reference;
impl Order for GemvFp8Reference {
    const KERNEL: &'static str = "gemv_fp8_reference";
    const GRAPH: bool = true;
    fn build(gpu: &Gpu) -> Result<Setup, String> {
        Ok(Setup {
            parts: parts(1),
            fixed: fp8_weights(gpu)?,
            extra: Extra::default(),
        })
    }
    fn launch(
        k: &Kernels,
        s: &CudaStream,
        p: &mut Parts,
        f: &Fixed,
        _: &Extra,
    ) -> Result<(), GpuError> {
        let (x, y) = p.0.0.split_at_mut(1);
        let (codes, scales) = (&f.1.0[0], &f.1.1[0]);
        k.gemv_fp8
            .reference(s, &x[0], codes, scales, N, K, &mut y[0])
    }
}

struct GemvFp8Rows;
impl Order for GemvFp8Rows {
    const KERNEL: &'static str = "gemv_fp8_rows";
    const GRAPH: bool = true;
    fn build(gpu: &Gpu) -> Result<Setup, String> {
        Ok(Setup {
            parts: parts(M),
            fixed: fp8_weights(gpu)?,
            extra: Extra::default(),
        })
    }
    fn launch(
        k: &Kernels,
        s: &CudaStream,
        p: &mut Parts,
        f: &Fixed,
        _: &Extra,
    ) -> Result<(), GpuError> {
        let (x, y) = p.0.0.split_at_mut(1);
        let (codes, scales) = (&f.1.0[0], &f.1.1[0]);
        k.gemv_fp8.rows(s, &x[0], codes, scales, M, N, K, &mut y[0])
    }
}
