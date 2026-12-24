//! Checks of `gemm_mma_large_swiglu` (0.7.0 V4b): the BF16 `gate_up` product with SwiGLU in its
//! epilogue.
//!
//! **The bound: zero.** Each output is the accumulator `gemm_mma` makes for the same `gate_up`
//! value (one accumulator, `k` ascending in steps of 16, whatever the tile or configuration),
//! rounded once, then `swiglu_apply`'s two roundings: the bits of `matmul_t` then `swiglu`
//! (`gemm_mma_matches_cpu` ties `matmul_t` to the float64 CPU product). Every case is exact.
//!
//! - `gemm_mma_swiglu_equals_unfused`: rows 1, 16, 17, 128, 1,143, 2,048 and 4,096 of the served
//!   shape (`inter` 12,288, `k` 4,096), 24 rows of the tiny model's (1,024, 512) and 300 rows of
//!   an `inter` that is a multiple of 64 but not of 128 (320, `k` 256); nothing written past `y`.
//! - `gemm_mma_swiglu_planted_weight`: one up row and one gate row of the weight changed: only
//!   their activation column moves, in every row (the pairing of gate and up rows).
//! - `gemm_mma_swiglu_refuses_bad_shapes`: refusals, nothing launched.
//! - `gemm_mma_swiglu_small`: the sanitizer's reduced case. `gemm_mma_swiglu_bench`: information.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::gemm_mma::GemmMmaKernels;
use torclm_kernels::launches;
use torclm_kernels::swiglu::SwigluKernels;

use crate::checks::Check;
use crate::kernels_gemm_w8a8::bench::{repeated, time};
use crate::kernels_kv_fp8::to_host;
use crate::kernels_rows::text;
use crate::kit::{random_bf16, upload};

/// Every check of the fused gate_up and SwiGLU kernel, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        (
            "gemm_mma_swiglu_equals_unfused",
            gemm_mma_swiglu_equals_unfused,
        ),
        (
            "gemm_mma_swiglu_planted_weight",
            gemm_mma_swiglu_planted_weight,
        ),
        (
            "gemm_mma_swiglu_refuses_bad_shapes",
            gemm_mma_swiglu_refuses_bad_shapes,
        ),
        ("gemm_mma_swiglu_small", gemm_mma_swiglu_small),
        ("gemm_mma_swiglu_bench", gemm_mma_swiglu_bench),
    ]
}

const ROWS: [usize; 7] = [1, 16, 17, 128, 1143, 2048, 4096];
const INTER: usize = 12_288;
const HIDDEN: usize = 4096;
/// Values past `y` that must keep their sentinel.
const TAIL: usize = 64;
const SENTINEL: f32 = -3.5;

struct Loaded {
    mma: GemmMmaKernels,
    swiglu: SwigluKernels,
}

fn load(gpu: &Gpu) -> Result<Loaded, String> {
    Ok(Loaded {
        mma: GemmMmaKernels::load(gpu.context()).map_err(text)?,
        swiglu: SwigluKernels::load(gpu.context()).map_err(text)?,
    })
}

/// The fused kernel's output on `x` and `w` (`rows x inter`, bits), its tail checked.
fn fused(
    gpu: &Gpu,
    k: &Loaded,
    (x, w): (&DeviceBuffer<Bf16>, &DeviceBuffer<Bf16>),
    (rows, inter, kk): (usize, usize, usize),
) -> Result<Vec<u16>, String> {
    let s = gpu.stream();
    let values = rows * inter;
    let mut y =
        DeviceBuffer::from_host(s, &vec![Bf16::from_f32(SENTINEL); values + TAIL]).map_err(text)?;
    k.mma
        .matmul_swiglu(s, x, w, rows, inter, kk, &mut y)
        .map_err(text)?;
    let mut got: Vec<u16> = to_host(gpu, &y)?.iter().map(|v| v.to_bits()).collect();
    if got[values..]
        .iter()
        .any(|&b| b != Bf16::from_f32(SENTINEL).to_bits())
    {
        return Err(format!("{rows} x {inter}: wrote past y"));
    }
    got.truncate(values);
    Ok(got)
}

/// `matmul_t` then `swiglu` on the same operands (bits).
fn unfused(
    gpu: &Gpu,
    k: &Loaded,
    (x, w): (&DeviceBuffer<Bf16>, &DeviceBuffer<Bf16>),
    (rows, inter, kk): (usize, usize, usize),
) -> Result<Vec<u16>, String> {
    let s = gpu.stream();
    let mut gate_up = DeviceBuffer::<Bf16>::zeroed(s, rows * 2 * inter).map_err(text)?;
    let mut act = DeviceBuffer::<Bf16>::zeroed(s, rows * inter).map_err(text)?;
    k.mma
        .matmul_t(s, x, w, rows, 2 * inter, kk, &mut gate_up)
        .map_err(text)?;
    k.swiglu
        .swiglu(s, &gate_up, &mut act, rows, inter)
        .map_err(text)?;
    Ok(to_host(gpu, &act)?.iter().map(|v| v.to_bits()).collect())
}

/// One case: random `x` and stacked weight, the fused output against the unfused one.
fn case(gpu: &Gpu, k: &Loaded, shape: (usize, usize, usize), seed: u64) -> Result<(), String> {
    let (rows, inter, kk) = shape;
    let x = upload(gpu, &random_bf16(seed, rows * kk, 2.0))?;
    let w = upload(gpu, &random_bf16(seed + 1, 2 * inter * kk, 0.05))?;
    let (got, want) = (
        fused(gpu, k, (&x, &w), shape)?,
        unfused(gpu, k, (&x, &w), shape)?,
    );
    if let Some(i) = (0..want.len()).find(|&i| got[i] != want[i]) {
        return Err(format!(
            "gemm_mma_large_swiglu {rows} x {inter} (k {kk}): row {}, column {}: bits {:#06x}, \
             gemm_mma then swiglu_apply give {:#06x}",
            i / inter,
            i % inter,
            got[i],
            want[i]
        ));
    }
    Ok(())
}

fn gemm_mma_swiglu_equals_unfused(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = load(gpu)?;
    let shapes: Vec<(usize, usize, usize)> = ROWS
        .iter()
        .map(|&r| (r, INTER, HIDDEN))
        .chain([(24, 1024, 512), (300, 320, 256)])
        .collect();
    for (i, &shape) in shapes.iter().enumerate() {
        case(gpu, &k, shape, 0x5e_1000 + 10 * i as u64)?;
    }
    println!(
        "INFO gemm_mma_large_swiglu: {} shapes (rows {ROWS:?} of inter {INTER}, k {HIDDEN}; 24 of \
         1024, k 512; 300 of 320, k 256): gemm_mma then swiglu_apply's bits, nothing written past \
         y",
        shapes.len()
    );
    Ok(())
}

/// One up row and one gate row changed: only their columns move, in every row.
fn gemm_mma_swiglu_planted_weight(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = load(gpu)?;
    let shape @ (rows, inter, kk) = (130usize, 384usize, 256usize);
    let x = upload(gpu, &random_bf16(0x5e_2000, rows * kk, 2.0))?;
    let values = random_bf16(0x5e_2001, 2 * inter * kk, 0.05);
    let base = fused(gpu, &k, (&x, &upload(gpu, &values)?), shape)?;
    for (name, weight_row, column) in [("up", inter + 70, 70usize), ("gate", 201, 201)] {
        let mut planted = values.clone();
        for v in &mut planted[weight_row * kk..(weight_row + 1) * kk] {
            *v = -*v * 2.0;
        }
        let got = fused(gpu, &k, (&x, &upload(gpu, &planted)?), shape)?;
        let moved: Vec<usize> = (0..got.len()).filter(|&i| got[i] != base[i]).collect();
        if let Some(&i) = moved.iter().find(|&&i| i % inter != column) {
            return Err(format!(
                "planted {name} row {weight_row}: column {} of row {} moved, only {column} may",
                i % inter,
                i / inter
            ));
        }
        if moved.len() < rows * 9 / 10 {
            return Err(format!(
                "planted {name} row {weight_row}: column {column} moved in {} of {rows} rows",
                moved.len()
            ));
        }
    }
    println!(
        "INFO gemm_mma_swiglu_planted_weight: an up row and a gate row changed move only their \
         activation column"
    );
    Ok(())
}

/// Each refusal names its cause and launches nothing.
fn gemm_mma_swiglu_refuses_bad_shapes(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = load(gpu)?;
    let s = gpu.stream();
    let (rows, inter, kk) = (20usize, 128usize, 64usize);
    let bf = |n| DeviceBuffer::<Bf16>::zeroed(s, n).map_err(text);
    let (x, w) = (bf(rows * kk)?, bf(2 * inter * kk)?);
    let before = launches::count();
    let mut refused = Vec::new();
    let cases: [(&str, usize, usize, usize, usize, &str); 5] = [
        ("k 48", rows, inter, 48, rows * inter, "multiple of 32"),
        ("inter 96", rows, 96, kk, rows * inter, "multiple of 64"),
        ("short y", rows, inter, kk, rows * inter - 1, "y holds"),
        (
            "short x",
            rows + 1,
            inter,
            kk,
            (rows + 1) * inter,
            "x holds",
        ),
        ("short w", rows, 2 * inter, kk, rows * 2 * inter, "w holds"),
    ];
    for (name, m, n, depth, y_len, why) in cases {
        let mut y = bf(y_len)?;
        let err = k
            .mma
            .matmul_swiglu(s, &x, &w, m, n, depth, &mut y)
            .err()
            .ok_or(format!("{name}: not refused"))?
            .to_string();
        if !err.contains(why) {
            return Err(format!("{name}: {err}"));
        }
        refused.push(name);
    }
    let mut y = bf(rows * inter)?;
    k.mma
        .matmul_swiglu(s, &x, &w, 0, inter, kk, &mut y)
        .map_err(text)?;
    if launches::count() != before {
        return Err("a refused launch, or a launch of 0 rows, was recorded".to_string());
    }
    println!(
        "INFO gemm_mma_swiglu refusals, nothing launched: {}",
        refused.join(", ")
    );
    Ok(())
}

/// The sanitizer's reduced case.
fn gemm_mma_swiglu_small(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = load(gpu)?;
    case(gpu, &k, (130, 128, 64), 0x5e_3000)?;
    println!("INFO gemm_mma_swiglu_small: 130 x 128 (k 64) gives the unfused bits");
    Ok(())
}

/// Information: the fused kernel against `matmul_t` then `swiglu` at the served shape.
fn gemm_mma_swiglu_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = load(gpu)?;
    let s = gpu.stream();
    let block: Vec<Bf16> = random_bf16(6700, 4096, 1.0)
        .iter()
        .map(|&v| Bf16::from_f32(v as f32))
        .collect();
    let most = 4096;
    let x = repeated(gpu, &block, most * HIDDEN)?;
    let w = repeated(gpu, &block[3..], 2 * INTER * HIDDEN)?;
    let zero = |n| DeviceBuffer::<Bf16>::zeroed(s, n).map_err(text);
    let (mut gate_up, mut act) = (zero(most * 2 * INTER)?, zero(most * INTER)?);
    for m in [1024usize, 4096] {
        let unfused = time(gpu, &mut || {
            k.mma
                .matmul_t(s, &x, &w, m, 2 * INTER, HIDDEN, &mut gate_up)?;
            k.swiglu.swiglu(s, &gate_up, &mut act, m, INTER)
        })?;
        let fused = time(gpu, &mut || {
            k.mma.matmul_swiglu(s, &x, &w, m, INTER, HIDDEN, &mut act)
        })?;
        let flops = 2.0 * m as f64 * 2.0 * INTER as f64 * HIDDEN as f64;
        println!(
            "INFO bench gemm_mma_swiglu m {m} inter {INTER} k {HIDDEN}: fused {fused:.1} µs \
             ({:.1} TFLOP/s), unfused (gemm_mma + swiglu_apply) {unfused:.1} µs, unfused / fused \
             {:.3}",
            flops / fused / 1e6,
            unfused / fused
        );
    }
    Ok(())
}
