//! The order checks of the GEMV kernels, BF16, FP8 and NVFP4 weights: one row (`*_reference`) and
//! five (`*_rows`, and the tensor-core `gemv_tc_nvfp4`, `gemv_tc_fp8` and `gemv_tc_bf16`), the
//! served model's
//! hidden width, 1,024 outputs (the weights outside the carving).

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
        (
            "pdl_order_gemv_nvfp4_reference",
            check::<GemvNvfp4Reference>,
        ),
        ("pdl_order_gemv_nvfp4_rows", check::<GemvNvfp4Rows>),
        ("pdl_order_gemv_tc_nvfp4", check::<GemvTcNvfp4<1024>>),
        ("pdl_order_gemv_tc_nvfp4_split2", check::<GemvTcNvfp4<2048>>),
        ("pdl_order_gemv_tc_nvfp4_split4", check::<GemvTcNvfp4<4096>>),
        ("pdl_order_gemv_tc_fp8", check::<GemvTcFp8<1024>>),
        ("pdl_order_gemv_tc_fp8_split2", check::<GemvTcFp8<2048>>),
        ("pdl_order_gemv_tc_fp8_split4", check::<GemvTcFp8<4096>>),
        ("pdl_order_gemv_tc_bf16", check::<GemvTcBf16<1024>>),
        ("pdl_order_gemv_tc_bf16_split2", check::<GemvTcBf16<2048>>),
        ("pdl_order_gemv_tc_bf16_split4", check::<GemvTcBf16<4096>>),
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
    fp8_weights_k(gpu, K)
}

/// [`fp8_weights`] at reduction width `k`.
fn fp8_weights_k(gpu: &Gpu, k: usize) -> Result<Fixed, String> {
    let mut state = 22u64;
    let codes: Vec<u8> = (0..N * k)
        .map(|_| {
            let c = (crate::kit::splitmix(&mut state) & 0xff) as u8;
            if c & 0x7f == 0x7f { c ^ 1 } else { c }
        })
        .collect();
    let scales: Vec<f32> = (0..(N / 128) * (k / 128))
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

/// NVFP4 packed codes (every code) and positive block scales, both in the `u8` buffers.
fn nvfp4_weights(gpu: &Gpu) -> Result<Fixed, String> {
    let packed = crate::kernels_gemv_nvfp4::random_packed(23, N * K / 2);
    let scales = crate::kernels_gemv_nvfp4::random_scales(24, N * K / 16);
    let s = gpu.stream();
    Ok((
        Vec::new(),
        (
            vec![
                DeviceBuffer::from_host(s, &packed).map_err(text)?,
                DeviceBuffer::from_host(s, &scales).map_err(text)?,
            ],
            Vec::new(),
        ),
    ))
}

/// The global scale of the NVFP4 cases.
const NVFP4_GLOBAL: f32 = 2.1307e-4;

fn nvfp4(f: &Fixed) -> torclm_kernels::gemv_nvfp4::Nvfp4Weight<'_> {
    torclm_kernels::gemv_nvfp4::Nvfp4Weight {
        packed: &f.1.0[0],
        scales: &f.1.0[1],
        global: NVFP4_GLOBAL,
    }
}

struct GemvNvfp4Reference;
impl Order for GemvNvfp4Reference {
    const KERNEL: &'static str = "gemv_nvfp4_reference";
    const GRAPH: bool = true;
    fn build(gpu: &Gpu) -> Result<Setup, String> {
        Ok(Setup {
            parts: parts(1),
            fixed: nvfp4_weights(gpu)?,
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
        k.gemv_nvfp4.reference(s, &x[0], nvfp4(f), N, K, &mut y[0])
    }
}

struct GemvNvfp4Rows;
impl Order for GemvNvfp4Rows {
    const KERNEL: &'static str = "gemv_nvfp4_rows";
    const GRAPH: bool = true;
    fn build(gpu: &Gpu) -> Result<Setup, String> {
        Ok(Setup {
            parts: parts(M),
            fixed: nvfp4_weights(gpu)?,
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
        k.gemv_nvfp4.rows(s, &x[0], nvfp4(f), M, N, K, &mut y[0])
    }
}

/// The tensor-core kernel at `k` 1,024, 2,048 and 4,096 (`n` 1,024): one, two and four blocks a
/// tile (`gemv_tc::splits`), so each of its three kernels (and their twins) runs.
struct GemvTcNvfp4<const KK: usize>;
impl<const KK: usize> Order for GemvTcNvfp4<KK> {
    const KERNEL: &'static str = match KK {
        1024 => "gemv_tc_nvfp4",
        2048 => "gemv_tc_nvfp4_split2",
        _ => "gemv_tc_nvfp4_split4",
    };
    const GRAPH: bool = true;
    fn build(gpu: &Gpu) -> Result<Setup, String> {
        let packed = crate::kernels_gemv_nvfp4::random_packed(25, N * KK / 2);
        let scales = crate::kernels_gemv_nvfp4::random_scales(26, N * KK / 16);
        let s = gpu.stream();
        Ok(Setup {
            parts: vec![
                Part::Bf16(values(30 + KK as u64, M * KK)),
                Part::Bf16(vec![Default::default(); M * N]),
            ],
            fixed: (
                Vec::new(),
                (
                    vec![
                        DeviceBuffer::from_host(s, &packed).map_err(text)?,
                        DeviceBuffer::from_host(s, &scales).map_err(text)?,
                    ],
                    Vec::new(),
                ),
            ),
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
        k.gemv_tc.nvfp4(s, &x[0], nvfp4(f), M, N, KK, &mut y[0])
    }
}

/// The FP8 tensor-core kernel at `k` 1,024, 2,048 and 4,096 (`n` 1,024): one, two and four blocks
/// a tile (`gemv_tc::splits`), so each of its three serving kernels (and their twins) runs.
struct GemvTcFp8<const KK: usize>;
impl<const KK: usize> Order for GemvTcFp8<KK> {
    const KERNEL: &'static str = match KK {
        1024 => "gemv_tc_fp8",
        2048 => "gemv_tc_fp8_split2",
        _ => "gemv_tc_fp8_split4",
    };
    const GRAPH: bool = true;
    fn build(gpu: &Gpu) -> Result<Setup, String> {
        Ok(Setup {
            parts: vec![
                Part::Bf16(values(40 + KK as u64, M * KK)),
                Part::Bf16(vec![Default::default(); M * N]),
            ],
            fixed: fp8_weights_k(gpu, KK)?,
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
        k.gemv_tc.fp8(s, &x[0], codes, scales, M, N, KK, &mut y[0])
    }
}

/// The BF16 tensor-core kernel at `k` 1,024, 2,048 and 4,096 (`n` 1,024): one, two and four
/// blocks a tile (`gemv_tc::splits`), so each of its three serving kernels (and their twins) runs.
struct GemvTcBf16<const KK: usize>;
impl<const KK: usize> Order for GemvTcBf16<KK> {
    const KERNEL: &'static str = match KK {
        1024 => "gemv_tc_bf16",
        2048 => "gemv_tc_bf16_split2",
        _ => "gemv_tc_bf16_split4",
    };
    const GRAPH: bool = true;
    fn build(gpu: &Gpu) -> Result<Setup, String> {
        Ok(Setup {
            parts: vec![
                Part::Bf16(values(60 + KK as u64, M * KK)),
                Part::Bf16(vec![Default::default(); M * N]),
            ],
            fixed: (vec![weight(gpu, 61, N * KK)?], (Vec::new(), Vec::new())),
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
        k.gemv_tc.bf16(s, &x[0], &f.0[0], M, N, KK, &mut y[0])
    }
}
