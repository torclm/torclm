//! The order checks of the row kernels: the embedding and logit gather, the norms, SwiGLU (BF16
//! and quantized for W8A8), the residual add and the greedy choice, at three decode rows of the served model's widths (the
//! intermediate width cut to 1,024 to keep the carving small).

use cuda_core::CudaStream;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::registry::Kernels;

use super::{Extra, Fixed, Order, Part, Parts, Setup, check, values, weight};
use crate::checks::Check;

/// Decode rows of a step.
const ROWS: usize = 3;
/// The hidden width.
const WIDTH: usize = 4096;
/// The intermediate width of the SwiGLU cases (a multiple of 128).
const INTER: usize = 1024;
/// Rows of the gathered table (the logit gather's hidden rows).
const TABLE_ROWS: usize = 8;
const EPS: f32 = 1e-6;

pub(super) fn all() -> Vec<Check> {
    vec![
        ("pdl_order_embed_gather_rows", check::<EmbedGatherRows>),
        ("pdl_order_rmsnorm_rows", check::<RmsnormRows>),
        ("pdl_order_add_rmsnorm_rows", check::<AddRmsnormRows>),
        ("pdl_order_add_rmsnorm_rows_a8", check::<AddRmsnormRowsA8>),
        ("pdl_order_swiglu_apply", check::<SwigluApply>),
        ("pdl_order_swiglu_apply_a8", check::<SwigluApplyA8>),
        ("pdl_order_add_apply", check::<AddApply>),
        ("pdl_order_argmax_rows", check::<ArgmaxRows>),
        ("pdl_order_argmax_rows_f32", check::<ArgmaxRowsF32>),
    ]
}

fn no_fixed() -> Fixed {
    (Vec::new(), (Vec::new(), Vec::new()))
}

fn norm_weight(gpu: &Gpu) -> Result<Fixed, String> {
    Ok((vec![weight(gpu, 7, WIDTH)?], (Vec::new(), Vec::new())))
}

/// The logit gather: rows `ids` of the step's hidden rows.
struct EmbedGatherRows;
impl Order for EmbedGatherRows {
    const KERNEL: &'static str = "embed_gather_rows";
    const GRAPH: bool = true;
    fn build(_gpu: &Gpu) -> Result<Setup, String> {
        Ok(Setup {
            parts: vec![
                Part::Bf16(values(1, TABLE_ROWS * WIDTH)),
                Part::Bf16(vec![Default::default(); ROWS * WIDTH]),
                Part::U32(vec![6, 1, 3]),
            ],
            fixed: no_fixed(),
            extra: Extra::default(),
        })
    }
    fn launch(
        k: &Kernels,
        s: &CudaStream,
        p: &mut Parts,
        _: &Fixed,
        _: &Extra,
    ) -> Result<(), GpuError> {
        let ((bf, _), (_, ids)) = p;
        let (table, out) = bf.split_at_mut(1);
        k.embed
            .gather_rows(s, &table[0], WIDTH, TABLE_ROWS, &ids[0], &mut out[0])
    }
}

struct RmsnormRows;
impl Order for RmsnormRows {
    const KERNEL: &'static str = "rmsnorm_rows";
    const GRAPH: bool = true;
    fn build(gpu: &Gpu) -> Result<Setup, String> {
        Ok(Setup {
            parts: vec![
                Part::Bf16(values(2, ROWS * WIDTH)),
                Part::Bf16(vec![Default::default(); ROWS * WIDTH]),
            ],
            fixed: norm_weight(gpu)?,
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
        let (x, out) = p.0.0.split_at_mut(1);
        k.rmsnorm
            .rmsnorm(s, &x[0], &f.0[0], &mut out[0], ROWS, WIDTH, EPS)
    }
}

/// The parts of the fused add and norm: `a`, `b`, `sum`, `out`.
fn add_norm_parts() -> Vec<Part> {
    vec![
        Part::Bf16(values(3, ROWS * WIDTH)),
        Part::Bf16(values(4, ROWS * WIDTH)),
        Part::Bf16(vec![Default::default(); ROWS * WIDTH]),
        Part::Bf16(vec![Default::default(); ROWS * WIDTH]),
    ]
}

struct AddRmsnormRows;
impl Order for AddRmsnormRows {
    const KERNEL: &'static str = "add_rmsnorm_rows";
    const GRAPH: bool = true;
    fn build(gpu: &Gpu) -> Result<Setup, String> {
        Ok(Setup {
            parts: add_norm_parts(),
            fixed: norm_weight(gpu)?,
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
        let [a, b, sum, out] = &mut p.0.0[..] else {
            unreachable!("four parts")
        };
        k.add_rmsnorm
            .add_rmsnorm(s, (a, b), &f.0[0], sum, out, ROWS, WIDTH, EPS)
    }
}

struct AddRmsnormRowsA8;
impl Order for AddRmsnormRowsA8 {
    const KERNEL: &'static str = "add_rmsnorm_rows_a8";
    const GRAPH: bool = true;
    fn build(gpu: &Gpu) -> Result<Setup, String> {
        let mut parts = add_norm_parts();
        parts.push(Part::U8(vec![0; ROWS * WIDTH]));
        parts.push(Part::F32(vec![0.0; ROWS * WIDTH / 128]));
        Ok(Setup {
            parts,
            fixed: norm_weight(gpu)?,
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
        let ((bf, codes), (scales, _)) = p;
        let [a, b, sum, out] = &mut bf[..] else {
            unreachable!("four parts")
        };
        k.add_rmsnorm.add_rmsnorm_a8(
            s,
            (a, b),
            &f.0[0],
            (sum, out),
            (&mut codes[0], &mut scales[0]),
            ROWS,
            WIDTH,
            EPS,
        )
    }
}

struct SwigluApply;
impl Order for SwigluApply {
    const KERNEL: &'static str = "swiglu_apply";
    const GRAPH: bool = true;
    fn build(_gpu: &Gpu) -> Result<Setup, String> {
        Ok(Setup {
            parts: vec![
                Part::Bf16(values(5, ROWS * 2 * INTER)),
                Part::Bf16(vec![Default::default(); ROWS * INTER]),
            ],
            fixed: no_fixed(),
            extra: Extra::default(),
        })
    }
    fn launch(
        k: &Kernels,
        s: &CudaStream,
        p: &mut Parts,
        _: &Fixed,
        _: &Extra,
    ) -> Result<(), GpuError> {
        let (gate_up, out) = p.0.0.split_at_mut(1);
        k.swiglu.swiglu(s, &gate_up[0], &mut out[0], ROWS, INTER)
    }
}

struct SwigluApplyA8;
impl Order for SwigluApplyA8 {
    const KERNEL: &'static str = "swiglu_apply_a8";
    const GRAPH: bool = true;
    fn build(_gpu: &Gpu) -> Result<Setup, String> {
        Ok(Setup {
            parts: vec![
                Part::Bf16(values(6, ROWS * 2 * INTER)),
                Part::U8(vec![0; ROWS * INTER]),
                Part::F32(vec![0.0; ROWS * INTER / 128]),
            ],
            fixed: no_fixed(),
            extra: Extra::default(),
        })
    }
    fn launch(
        k: &Kernels,
        s: &CudaStream,
        p: &mut Parts,
        _: &Fixed,
        _: &Extra,
    ) -> Result<(), GpuError> {
        let ((gate_up, codes), (scales, _)) = p;
        k.swiglu
            .swiglu_a8(s, &gate_up[0], (&mut codes[0], &mut scales[0]), ROWS, INTER)
    }
}

struct AddApply;
impl Order for AddApply {
    const KERNEL: &'static str = "add_apply";
    const GRAPH: bool = true;
    fn build(_gpu: &Gpu) -> Result<Setup, String> {
        Ok(Setup {
            parts: vec![
                Part::Bf16(values(8, ROWS * WIDTH)),
                Part::Bf16(values(9, ROWS * WIDTH)),
                Part::Bf16(vec![Default::default(); ROWS * WIDTH]),
            ],
            fixed: no_fixed(),
            extra: Extra::default(),
        })
    }
    fn launch(
        k: &Kernels,
        s: &CudaStream,
        p: &mut Parts,
        _: &Fixed,
        _: &Extra,
    ) -> Result<(), GpuError> {
        let [a, b, out] = &mut p.0.0[..] else {
            unreachable!("three parts")
        };
        k.add.add(s, a, b, out, ROWS * WIDTH)
    }
}

/// Rows of logits of the argmax cases: a vocabulary of the served model's order of size, cut to
/// keep the carving small.
const VOCAB: usize = 8192;

/// The greedy choice over BF16 logit rows.
struct ArgmaxRows;
impl Order for ArgmaxRows {
    const KERNEL: &'static str = "argmax_rows";
    const GRAPH: bool = true;
    fn build(_gpu: &Gpu) -> Result<Setup, String> {
        Ok(Setup {
            parts: vec![
                Part::Bf16(values(11, ROWS * VOCAB)),
                Part::U32(vec![0; ROWS]),
            ],
            fixed: no_fixed(),
            extra: Extra::default(),
        })
    }
    fn launch(
        k: &Kernels,
        s: &CudaStream,
        p: &mut Parts,
        _: &Fixed,
        _: &Extra,
    ) -> Result<(), GpuError> {
        let ((x, _), (_, out)) = p;
        k.argmax.argmax_rows(s, &x[0], ROWS, VOCAB, &mut out[0])
    }
}

/// The greedy choice over FP32 rows.
struct ArgmaxRowsF32;
impl Order for ArgmaxRowsF32 {
    const KERNEL: &'static str = "argmax_rows_f32";
    const GRAPH: bool = true;
    fn build(_gpu: &Gpu) -> Result<Setup, String> {
        Ok(Setup {
            parts: vec![
                Part::F32(
                    values(12, ROWS * VOCAB)
                        .iter()
                        .map(|v| v.to_f32())
                        .collect(),
                ),
                Part::U32(vec![0; ROWS]),
            ],
            fixed: no_fixed(),
            extra: Extra::default(),
        })
    }
    fn launch(
        k: &Kernels,
        s: &CudaStream,
        p: &mut Parts,
        _: &Fixed,
        _: &Extra,
    ) -> Result<(), GpuError> {
        let (_, (x, out)) = p;
        k.argmax.argmax_rows_f32(s, &x[0], ROWS, VOCAB, &mut out[0])
    }
}
