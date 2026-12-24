//! Checks of the kernels that quantize a W4A4 projection's input to NVFP4 as they write it (0.7.0
//! V4b): `add_rmsnorm_rows_a4` (the residual add and norm before `qkv` and `gate_up`) and
//! `swiglu_apply_a4` (SwiGLU before `down`).
//!
//! **The bound: zero.** Each variant's packed codes and E4M3 scales are bit for bit
//! `gemm_w4a4_quantize`'s on the BF16 values the plain kernel writes, with the same static input
//! scale (both call `gemm_w4a4::quantize_block16`; `gemm_w4a4_quantize_equals_reference` ties the
//! standalone quantizer to the CPU's rule), and `add_rmsnorm_rows_a4`'s `sum` and `out` are the
//! plain kernel's, bit for bit. Every case is an exact case.
//!
//! - `add_rmsnorm_a4_equals_standalone_quantize`, `swiglu_a4_equals_standalone_quantize`: rows 1,
//!   16, 17, 512, 1,024 and 4,096 of the served widths (4,096 and 12,288), the tiny model's (512
//!   and 1,024) at 24 rows, each with a checkpoint-like input scale; then 300 rows with each of the
//!   `gemm_w4a4` checks' input scales (those that clamp the block scale at both ends included);
//!   nothing written past the outputs.
//! - `fused_a4_planted`: the comparison must fail at the planted place: a code nibble flipped,
//!   a scale of the next block, the quantization made with another input scale.
//! - `fused_a4_refuses_bad_shapes`: refusals, nothing launched.
//! - `fused_a4_small`: the sanitizer's reduced case. `fused_a4_bench`: information.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::add_rmsnorm::AddRmsnormKernels;
use torclm_kernels::gemm_w4a4::GemmW4a4Kernels;
use torclm_kernels::launches;
use torclm_kernels::swiglu::SwigluKernels;

use crate::checks::Check;
use crate::kernels_gemm_w8a8::bench::{repeated, time};
use crate::kernels_kv_fp8::to_host;
use crate::kernels_rows::{EPS, text};
use crate::kit::{random_bf16, upload};

/// Every check of the fused W4A4 producers, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        (
            "add_rmsnorm_a4_equals_standalone_quantize",
            add_rmsnorm_a4_equals_standalone_quantize,
        ),
        (
            "swiglu_a4_equals_standalone_quantize",
            swiglu_a4_equals_standalone_quantize,
        ),
        ("fused_a4_planted", fused_a4_planted),
        ("fused_a4_refuses_bad_shapes", fused_a4_refuses_bad_shapes),
        ("fused_a4_small", fused_a4_small),
        ("fused_a4_bench", fused_a4_bench),
    ]
}

/// Row counts of the equality checks.
const ROWS: [usize; 6] = [1, 16, 17, 512, 1024, 4096];
/// The served model's hidden and intermediate sizes, and the tiny model's.
const HIDDEN: usize = 4096;
const INTER: usize = 12_288;
const TINY: (usize, usize) = (512, 1024);
/// A checkpoint-like input scale (an FP32 value that is not a BF16 value), and the `gemm_w4a4`
/// checks' set: checkpoint-like ones and two that clamp the block scale at both ends.
const SCALE: f32 = 0.012_3;
const SCALES: [f32; 5] = [0.012_3, 2.531e-3, 0.071_7, 1e-7, 40.0];

/// Bytes past the outputs that must keep their sentinel, and the sentinel.
const TAIL: usize = 64;
const SENTINEL: u8 = 0x5a;

/// The kernels the checks run.
struct Loaded {
    add_rmsnorm: AddRmsnormKernels,
    swiglu: SwigluKernels,
    w4a4: GemmW4a4Kernels,
}

fn load(gpu: &Gpu) -> Result<Loaded, String> {
    let ctx = gpu.context();
    Ok(Loaded {
        add_rmsnorm: AddRmsnormKernels::load(ctx).map_err(text)?,
        swiglu: SwigluKernels::load(ctx).map_err(text)?,
        w4a4: GemmW4a4Kernels::load(ctx).map_err(text)?,
    })
}

/// Packed codes (`values / 2` bytes) and scales (`values / 16`), each followed by [`TAIL`]
/// sentinels, on the device.
struct Outputs {
    codes: DeviceBuffer<u8>,
    scales: DeviceBuffer<u8>,
    values: usize,
}

/// A quantization read back: packed codes and scale bytes.
type Quantized = (Vec<u8>, Vec<u8>);

impl Outputs {
    fn new(gpu: &Gpu, values: usize) -> Result<Outputs, String> {
        let s = gpu.stream();
        let fill = |n: usize| DeviceBuffer::from_host(s, &vec![SENTINEL; n + TAIL]).map_err(text);
        let out = Outputs {
            codes: fill(values / 2)?,
            scales: fill(values / 16)?,
            values,
        };
        s.synchronize().map_err(text)?;
        Ok(out)
    }

    /// The codes and scales written, the tails checked untouched.
    fn read(&self, gpu: &Gpu, what: &str) -> Result<Quantized, String> {
        let (mut codes, mut scales) = (to_host(gpu, &self.codes)?, to_host(gpu, &self.scales)?);
        let (c, b) = (self.values / 2, self.values / 16);
        if codes[c..].iter().any(|&v| v != SENTINEL) || scales[b..].iter().any(|&v| v != SENTINEL) {
            return Err(format!("{what}: wrote past its codes or scales"));
        }
        codes.truncate(c);
        scales.truncate(b);
        Ok((codes, scales))
    }
}

/// The first difference of two quantizations of rows of `k` values, a scale (by its block) before
/// a code byte (by its two values).
fn first_difference(got: &Quantized, want: &Quantized, k: usize) -> Option<String> {
    let blocks = k / 16;
    if let Some(i) = (0..want.1.len()).find(|&i| got.1[i] != want.1[i]) {
        return Some(format!(
            "row {}, block {}: scale {:#04x}, the standalone quantizer's {:#04x}",
            i / blocks,
            i % blocks,
            got.1[i],
            want.1[i]
        ));
    }
    (0..want.0.len()).find(|&i| got.0[i] != want.0[i]).map(|i| {
        format!(
            "row {}, values {}-{}: codes {:#04x}, the standalone quantizer's {:#04x}",
            2 * i / k,
            2 * i % k,
            2 * i % k + 1,
            got.0[i],
            want.0[i]
        )
    })
}

/// `x` (`rows x width` BF16) through `gemm_w4a4_quantize` with `scale`.
fn standalone(
    gpu: &Gpu,
    k: &Loaded,
    x: &DeviceBuffer<Bf16>,
    (rows, width): (usize, usize),
    scale: f32,
) -> Result<Quantized, String> {
    let mut out = Outputs::new(gpu, rows * width)?;
    k.w4a4
        .quantize(
            gpu.stream(),
            x,
            rows,
            width,
            scale,
            &mut out.codes,
            &mut out.scales,
        )
        .map_err(text)?;
    out.read(gpu, "gemm_w4a4_quantize")
}

/// The raw bits of a BF16 buffer.
fn bits(gpu: &Gpu, b: &DeviceBuffer<Bf16>) -> Result<Vec<u16>, String> {
    Ok(to_host(gpu, b)?.iter().map(|v| v.to_bits()).collect())
}

/// One `add_rmsnorm_rows_a4` case: its `sum` and `out` against the plain kernel's, its codes and
/// scales against the standalone quantizer's on the plain `out` with the same input scale.
/// Returns both quantizations and the plain `out`, for the planted check.
fn add_rmsnorm_case(
    gpu: &Gpu,
    k: &Loaded,
    (rows, width): (usize, usize),
    scale: f32,
    seed: u64,
) -> Result<(Quantized, Quantized, DeviceBuffer<Bf16>), String> {
    let values = rows * width;
    let (a, b, weight) = (
        upload(gpu, &random_bf16(seed, values, 4.0))?,
        upload(gpu, &random_bf16(seed + 1, values, 4.0))?,
        upload(gpu, &random_bf16(seed + 2, width, 2.0))?,
    );
    let s = gpu.stream();
    let zero = |n| DeviceBuffer::<Bf16>::zeroed(s, n).map_err(text);
    let (mut sum0, mut out0, mut sum1, mut out1) =
        (zero(values)?, zero(values)?, zero(values)?, zero(values)?);
    k.add_rmsnorm
        .add_rmsnorm(s, (&a, &b), &weight, &mut sum0, &mut out0, rows, width, EPS)
        .map_err(text)?;
    let mut fused = Outputs::new(gpu, values)?;
    k.add_rmsnorm
        .add_rmsnorm_a4(
            s,
            (&a, &b),
            &weight,
            (&mut sum1, &mut out1),
            (&mut fused.codes, &mut fused.scales),
            scale,
            rows,
            width,
            EPS,
        )
        .map_err(text)?;
    let what = format!("add_rmsnorm_rows_a4 {rows} x {width}, input scale {scale:e}");
    for (name, got, want) in [("sum", &sum1, &sum0), ("out", &out1, &out0)] {
        let (got, want) = (bits(gpu, got)?, bits(gpu, want)?);
        if let Some(i) = (0..values).find(|&i| got[i] != want[i]) {
            return Err(format!(
                "{what}: {name} value {i} has bits {:#06x}, add_rmsnorm_rows' {:#06x}",
                got[i], want[i]
            ));
        }
    }
    let got = fused.read(gpu, &what)?;
    let want = standalone(gpu, k, &out0, (rows, width), scale)?;
    if let Some(at) = first_difference(&got, &want, width) {
        return Err(format!("{what}, {at}"));
    }
    Ok((got, want, out0))
}

/// One `swiglu_apply_a4` case, as [`add_rmsnorm_case`]: against `swiglu_apply` then the
/// standalone quantizer.
fn swiglu_case(
    gpu: &Gpu,
    k: &Loaded,
    (rows, inter): (usize, usize),
    scale: f32,
    seed: u64,
) -> Result<(Quantized, Quantized, DeviceBuffer<Bf16>), String> {
    let values = rows * inter;
    let gate_up = upload(gpu, &random_bf16(seed, 2 * values, 6.0))?;
    let s = gpu.stream();
    let mut act = DeviceBuffer::<Bf16>::zeroed(s, values).map_err(text)?;
    k.swiglu
        .swiglu(s, &gate_up, &mut act, rows, inter)
        .map_err(text)?;
    let mut fused = Outputs::new(gpu, values)?;
    k.swiglu
        .swiglu_a4(
            s,
            &gate_up,
            (&mut fused.codes, &mut fused.scales),
            scale,
            rows,
            inter,
        )
        .map_err(text)?;
    let what = format!("swiglu_apply_a4 {rows} x {inter}, input scale {scale:e}");
    let got = fused.read(gpu, &what)?;
    let want = standalone(gpu, k, &act, (rows, inter), scale)?;
    if let Some(at) = first_difference(&got, &want, inter) {
        return Err(format!("{what}, {at}"));
    }
    Ok((got, want, act))
}

/// The shapes and scales of the equality checks for a width (`hidden` or `inter`) and the tiny
/// model's.
fn cases(width: usize, tiny: usize) -> Vec<((usize, usize), f32)> {
    ROWS.iter()
        .map(|&r| ((r, width), SCALE))
        .chain([((24, tiny), SCALE)])
        .chain(SCALES.iter().map(|&s| ((300, width), s)))
        .collect()
}

fn add_rmsnorm_a4_equals_standalone_quantize(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = load(gpu)?;
    let cases = cases(HIDDEN, TINY.0);
    for (i, &(shape, scale)) in cases.iter().enumerate() {
        add_rmsnorm_case(gpu, &k, shape, scale, 0xa4_1000 + 10 * i as u64)?;
    }
    println!(
        "INFO add_rmsnorm_rows_a4: {} cases (rows {ROWS:?} of {HIDDEN}, 24 of {}, 300 of {HIDDEN} \
         at input scales {SCALES:?}): sum and out the plain kernel's bits, codes and scales \
         gemm_w4a4_quantize's, nothing written past them",
        cases.len(),
        TINY.0
    );
    Ok(())
}

fn swiglu_a4_equals_standalone_quantize(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = load(gpu)?;
    let cases = cases(INTER, TINY.1);
    for (i, &(shape, scale)) in cases.iter().enumerate() {
        swiglu_case(gpu, &k, shape, scale, 0xa4_2000 + 10 * i as u64)?;
    }
    println!(
        "INFO swiglu_apply_a4: {} cases (rows {ROWS:?} of {INTER}, 24 of {}, 300 of {INTER} at \
         input scales {SCALES:?}): codes and scales gemm_w4a4_quantize's on swiglu_apply's output, \
         nothing written past them",
        cases.len(),
        TINY.1
    );
    Ok(())
}

/// Each planted fault must be found, at its place.
fn fused_a4_planted(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = load(gpu)?;
    let (rows, width) = (17usize, 512usize);
    let (got, want, out) = add_rmsnorm_case(gpu, &k, (rows, width), SCALE, 0xa4_3000)?;
    let blocks = width / 16;
    let row = 9;
    let mut found = Vec::new();
    // A code nibble flipped in row 9.
    let mut codes = got.clone();
    codes.0[row * width / 2 + 5] ^= 0x10;
    // A scale of the next block written in its place.
    let mut next = got.clone();
    let b = row * blocks + 3;
    next.1[b] = next.1[b + 1];
    if next.1[b] == got.1[b] {
        next.1[b] ^= 1;
    }
    for (name, planted) in [("code", codes), ("scale", next)] {
        match first_difference(&planted, &want, width) {
            Some(at) if at.starts_with(&format!("row {row},")) => found.push(name),
            other => return Err(format!("planted {name} not found in row {row}: {other:?}")),
        }
    }
    // The quantization made with another input scale differs from the fused one.
    let other = standalone(gpu, &k, &out, (rows, width), SCALE * 2.0)?;
    if first_difference(&got, &other, width).is_none() {
        return Err("a quantization with twice the input scale was not told apart".to_string());
    }
    found.push("input scale");
    println!("INFO fused_a4_planted: found {}", found.join(", "));
    Ok(())
}

/// Each refusal names its cause and launches nothing.
fn fused_a4_refuses_bad_shapes(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = load(gpu)?;
    let s = gpu.stream();
    let (rows, width) = (4usize, 256usize);
    let values = rows * width;
    let bf = |n| DeviceBuffer::<Bf16>::zeroed(s, n).map_err(text);
    let u8s = |n| DeviceBuffer::<u8>::zeroed(s, n).map_err(text);
    let (a, b, weight) = (bf(values)?, bf(values)?, bf(width)?);
    let (mut sum, mut out) = (bf(values)?, bf(values)?);
    let gate_up = bf(2 * values)?;
    let mut refused = Vec::new();
    let before = launches::count();
    let norm_cases: [(&str, usize, usize, usize, f32, &str); 5] = [
        (
            "width 192",
            192,
            values / 2,
            values / 16,
            SCALE,
            "multiple of 128",
        ),
        (
            "input scale 0",
            width,
            values / 2,
            values / 16,
            0.0,
            "input_scale",
        ),
        (
            "input scale NaN",
            width,
            values / 2,
            values / 16,
            f32::NAN,
            "input_scale",
        ),
        (
            "short codes",
            width,
            values / 2 - 1,
            values / 16,
            SCALE,
            "codes holds",
        ),
        (
            "short scales",
            width,
            values / 2,
            values / 16 - 1,
            SCALE,
            "scales holds",
        ),
    ];
    for (name, w, nc, ns, scale, why) in norm_cases {
        let (mut codes, mut scales) = (u8s(nc)?, u8s(ns)?);
        let err = k
            .add_rmsnorm
            .add_rmsnorm_a4(
                s,
                (&a, &b),
                &weight,
                (&mut sum, &mut out),
                (&mut codes, &mut scales),
                scale,
                rows,
                w,
                EPS,
            )
            .err()
            .ok_or(format!("add_rmsnorm_a4 {name}: not refused"))?
            .to_string();
        if !err.contains(why) {
            return Err(format!("add_rmsnorm_a4 {name}: {err}"));
        }
        refused.push(format!("add_rmsnorm_a4 {name}"));
        let err = k
            .swiglu
            .swiglu_a4(s, &gate_up, (&mut codes, &mut scales), scale, rows, w)
            .err()
            .ok_or(format!("swiglu_a4 {name}: not refused"))?
            .to_string();
        if !err.contains(why) {
            return Err(format!("swiglu_a4 {name}: {err}"));
        }
        refused.push(format!("swiglu_a4 {name}"));
    }
    let (mut codes, mut scales) = (u8s(values / 2)?, u8s(values / 16)?);
    k.add_rmsnorm
        .add_rmsnorm_a4(
            s,
            (&a, &b),
            &weight,
            (&mut sum, &mut out),
            (&mut codes, &mut scales),
            SCALE,
            0,
            width,
            EPS,
        )
        .map_err(text)?;
    k.swiglu
        .swiglu_a4(s, &gate_up, (&mut codes, &mut scales), SCALE, 0, width)
        .map_err(text)?;
    if launches::count() != before {
        return Err("a refused launch, or a launch of 0 rows, was recorded".to_string());
    }
    s.synchronize().map_err(text)?;
    println!(
        "INFO fused_a4 refusals, nothing launched: {}",
        refused.join(", ")
    );
    Ok(())
}

/// The sanitizer's reduced case: each kernel on a few rows, against the standalone quantizer.
fn fused_a4_small(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = load(gpu)?;
    add_rmsnorm_case(gpu, &k, (3, 256), SCALE, 0xa4_4000)?;
    swiglu_case(gpu, &k, (3, 384), SCALE, 0xa4_4100)?;
    println!("INFO fused_a4_small: both kernels on 3 rows give the standalone quantizer's bits");
    Ok(())
}

/// Information: each fused producer against the plain producer then `gemm_w4a4_quantize`, at
/// 1,024 and 4,096 rows of the served widths (the W4A4 GEMM after either is the same launch).
fn fused_a4_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = load(gpu)?;
    let s = gpu.stream();
    let block: Vec<Bf16> = random_bf16(6600, 4096, 1.0)
        .iter()
        .map(|&v| Bf16::from_f32(v as f32))
        .collect();
    let most = 4096;
    let (a, b) = (
        repeated(gpu, &block, most * HIDDEN)?,
        repeated(gpu, &block[7..], most * HIDDEN)?,
    );
    let weight = repeated(gpu, &block, HIDDEN)?;
    let gate_up = repeated(gpu, &block, most * 2 * INTER)?;
    let zero = |n| DeviceBuffer::<Bf16>::zeroed(s, n).map_err(text);
    let (mut sum, mut normed, mut act) = (
        zero(most * HIDDEN)?,
        zero(most * HIDDEN)?,
        zero(most * INTER)?,
    );
    let mut codes = DeviceBuffer::<u8>::zeroed(s, most * INTER / 2).map_err(text)?;
    let mut scales = DeviceBuffer::<u8>::zeroed(s, most * INTER / 16).map_err(text)?;
    for m in [1024usize, 4096] {
        let unfused = time(gpu, &mut || {
            k.add_rmsnorm.add_rmsnorm(
                s,
                (&a, &b),
                &weight,
                &mut sum,
                &mut normed,
                m,
                HIDDEN,
                EPS,
            )?;
            k.w4a4
                .quantize(s, &normed, m, HIDDEN, SCALE, &mut codes, &mut scales)
        })?;
        let fused = time(gpu, &mut || {
            k.add_rmsnorm.add_rmsnorm_a4(
                s,
                (&a, &b),
                &weight,
                (&mut sum, &mut normed),
                (&mut codes, &mut scales),
                SCALE,
                m,
                HIDDEN,
                EPS,
            )
        })?;
        println!(
            "INFO bench fused_a4 add_rmsnorm m {m} width {HIDDEN}: fused {fused:.1} µs, unfused \
             (add_rmsnorm + gemm_w4a4_quantize) {unfused:.1} µs, unfused / fused {:.3}",
            unfused / fused
        );
        let unfused = time(gpu, &mut || {
            k.swiglu.swiglu(s, &gate_up, &mut act, m, INTER)?;
            k.w4a4
                .quantize(s, &act, m, INTER, SCALE, &mut codes, &mut scales)
        })?;
        let fused = time(gpu, &mut || {
            k.swiglu
                .swiglu_a4(s, &gate_up, (&mut codes, &mut scales), SCALE, m, INTER)
        })?;
        println!(
            "INFO bench fused_a4 swiglu m {m} inter {INTER}: fused {fused:.1} µs, unfused \
             (swiglu + gemm_w4a4_quantize) {unfused:.1} µs, unfused / fused {:.3}",
            unfused / fused
        );
    }
    Ok(())
}
