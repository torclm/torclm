//! Checks of the kernels that quantize a W8A8 projection's input as they write it (0.4.0 K6):
//! `add_rmsnorm_rows_a8` (the residual add and norm before `qkv` and `gate_up`) and
//! `swiglu_apply_a8` (SwiGLU before `down`).
//!
//! **The bound: zero.** Each variant's codes and scales are bit for bit `gemm_w8a8_quantize`'s
//! on the BF16 values the plain kernel writes (the rule `fp8_rows::quantize_activations`, which
//! K2b's references model), and its BF16 outputs are the plain kernel's, bit for bit; so every
//! case is an exact case.
//!
//! - `add_rmsnorm_a8_equals_standalone_quantize`, `swiglu_a8_equals_standalone_quantize`: at
//!   rows 1, 16, 17, 512, 1,024 and 4,096 of the served widths (4,096 and 12,288), and of the
//!   tiny model's (512 and 1,024) at 24 rows; the codes and scales against the plain kernel then
//!   `gemm_w8a8_quantize`, and against the CPU's rule; nothing written past the outputs (the
//!   scales are a view of exactly `rows · width / 128` values over a longer buffer).
//! - `fused_a8_planted`: the comparison must fail at the planted place, a row's scales written
//!   for the neighbour row.
//! - `fused_a8_refuses_bad_shapes`: refusals, nothing launched.
//! - `fused_a8_small`: the sanitizer's reduced case. `fused_a8_bench` (in `bench`): information.

mod bench;

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Gpu, prefix_mut};
use torclm_kernels::Bf16;
use torclm_kernels::add_rmsnorm::AddRmsnormKernels;
use torclm_kernels::gemm_w8a8::GemmW8a8Kernels;
use torclm_kernels::launches;
use torclm_kernels::swiglu::SwigluKernels;
use torclm_reference::fp8_rows::quantize_activations;

use crate::checks::Check;
use crate::kernels_kv_fp8::to_host;
use crate::kernels_rows::{EPS, text};
use crate::kit::{random_bf16, upload};

/// Every check of the fused W8A8 producers, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        (
            "add_rmsnorm_a8_equals_standalone_quantize",
            add_rmsnorm_a8_equals_standalone_quantize,
        ),
        (
            "swiglu_a8_equals_standalone_quantize",
            swiglu_a8_equals_standalone_quantize,
        ),
        ("fused_a8_planted", fused_a8_planted),
        ("fused_a8_refuses_bad_shapes", fused_a8_refuses_bad_shapes),
        ("fused_a8_small", fused_a8_small),
        ("fused_a8_bench", bench::fused_a8_bench),
    ]
}

/// Row counts of the equality checks, as the task gives them.
const ROWS: [usize; 6] = [1, 16, 17, 512, 1024, 4096];
/// The served model's hidden and intermediate sizes, and the tiny model's.
const HIDDEN: usize = 4096;
const INTER: usize = 12_288;
const TINY: [(usize, usize); 1] = [(512, 1024)];

/// Codes past the outputs that must keep their sentinel, and the sentinels.
const TAIL: usize = 64;
const CODE_SENTINEL: u8 = 0x5a;
const SCALE_SENTINEL: f32 = -7.0;

/// The kernels the checks run.
struct Loaded {
    add_rmsnorm: AddRmsnormKernels,
    swiglu: SwigluKernels,
    w8a8: GemmW8a8Kernels,
}

fn load(gpu: &Gpu) -> Result<Loaded, String> {
    let ctx = gpu.context();
    Ok(Loaded {
        add_rmsnorm: AddRmsnormKernels::load(ctx).map_err(text)?,
        swiglu: SwigluKernels::load(ctx).map_err(text)?,
        w8a8: GemmW8a8Kernels::load(ctx).map_err(text)?,
    })
}

/// Codes (`values` of them, then [`TAIL`] sentinels) and scales (`values / 128`, then a tail),
/// on the device; the launches take the scales through an exact-length view.
struct Outputs {
    codes: DeviceBuffer<u8>,
    scales: DeviceBuffer<f32>,
    values: usize,
}

impl Outputs {
    fn new(gpu: &Gpu, values: usize) -> Result<Outputs, String> {
        let s = gpu.stream();
        let codes =
            DeviceBuffer::from_host(s, &vec![CODE_SENTINEL; values + TAIL]).map_err(text)?;
        let scales =
            DeviceBuffer::from_host(s, &vec![SCALE_SENTINEL; values / 128 + TAIL]).map_err(text)?;
        s.synchronize().map_err(text)?;
        Ok(Outputs {
            codes,
            scales,
            values,
        })
    }

    /// The codes and scales written, the tails checked untouched.
    fn read(&self, gpu: &Gpu, what: &str) -> Result<(Vec<u8>, Vec<f32>), String> {
        let (mut codes, mut scales) = (to_host(gpu, &self.codes)?, to_host(gpu, &self.scales)?);
        let blocks = self.values / 128;
        if codes[self.values..].iter().any(|&c| c != CODE_SENTINEL)
            || scales[blocks..].iter().any(|&v| v != SCALE_SENTINEL)
        {
            return Err(format!("{what}: wrote past its codes or scales"));
        }
        codes.truncate(self.values);
        scales.truncate(blocks);
        Ok((codes, scales))
    }
}

/// The first difference of two quantizations of `rows x k` values, as `(row, place, text)`: a
/// scale (place = its block) before a code (place = its value).
fn first_difference(
    (codes, scales): (&[u8], &[f32]),
    (want_codes, want_scales): (&[u8], &[f32]),
    k: usize,
) -> Option<(usize, usize, String)> {
    let blocks = k / 128;
    if let Some(i) =
        (0..want_scales.len()).find(|&i| scales[i].to_bits() != want_scales[i].to_bits())
    {
        return Some((
            i / blocks,
            i % blocks,
            format!(
                "row {}, block {}: scale bits {:#010x}, the standalone quantizer's {:#010x}",
                i / blocks,
                i % blocks,
                scales[i].to_bits(),
                want_scales[i].to_bits()
            ),
        ));
    }
    (0..want_codes.len())
        .find(|&i| codes[i] != want_codes[i])
        .map(|i| {
            (
                i / k,
                i % k,
                format!(
                    "row {}, value {}: code {:#04x}, the standalone quantizer's {:#04x}",
                    i / k,
                    i % k,
                    codes[i],
                    want_codes[i]
                ),
            )
        })
}

/// `x` (`rows x k` BF16) through `gemm_w8a8_quantize`, checked against the CPU's rule.
fn standalone(
    gpu: &Gpu,
    k: &Loaded,
    x: &DeviceBuffer<Bf16>,
    (rows, width): (usize, usize),
) -> Result<(Vec<u8>, Vec<f32>), String> {
    let values = rows * width;
    let mut out = Outputs::new(gpu, values)?;
    {
        let mut scales = prefix_mut(&mut out.scales, values / 128).map_err(text)?;
        k.w8a8
            .quantize(gpu.stream(), x, rows, width, &mut out.codes, &mut scales)
            .map_err(text)?;
    }
    let (codes, scales) = out.read(gpu, "gemm_w8a8_quantize")?;
    let bits: Vec<u16> = to_host(gpu, x)?[..values]
        .iter()
        .map(|v| v.to_bits())
        .collect();
    let cpu = quantize_activations(&bits, rows, width)?;
    if let Some((_, _, at)) = first_difference((&codes, &scales), (&cpu.0, &cpu.1), width) {
        return Err(format!("gemm_w8a8_quantize against the CPU, {at}"));
    }
    Ok((codes, scales))
}

/// The raw bits of a BF16 buffer.
fn bits(gpu: &Gpu, b: &DeviceBuffer<Bf16>) -> Result<Vec<u16>, String> {
    Ok(to_host(gpu, b)?.iter().map(|v| v.to_bits()).collect())
}

/// One `add_rmsnorm_rows_a8` case of `rows x width`: its `sum` and `out` against the plain
/// kernel's, its codes and scales against the standalone quantizer's on the plain `out`. Returns
/// the codes and scales of both, for the planted check.
#[allow(clippy::type_complexity)]
fn add_rmsnorm_case(
    gpu: &Gpu,
    k: &Loaded,
    (rows, width): (usize, usize),
    seed: u64,
) -> Result<((Vec<u8>, Vec<f32>), (Vec<u8>, Vec<f32>)), String> {
    let values = rows * width;
    let (a, b) = (
        upload(gpu, &random_bf16(seed, values, 4.0))?,
        upload(gpu, &random_bf16(seed + 1, values, 4.0))?,
    );
    let weight = upload(gpu, &random_bf16(seed + 2, width, 2.0))?;
    let s = gpu.stream();
    let zero = |n| DeviceBuffer::<Bf16>::zeroed(s, n).map_err(text);
    let (mut sum0, mut out0, mut sum1, mut out1) =
        (zero(values)?, zero(values)?, zero(values)?, zero(values)?);
    k.add_rmsnorm
        .add_rmsnorm(s, (&a, &b), &weight, &mut sum0, &mut out0, rows, width, EPS)
        .map_err(text)?;
    let mut fused = Outputs::new(gpu, values)?;
    {
        let mut scales = prefix_mut(&mut fused.scales, values / 128).map_err(text)?;
        k.add_rmsnorm
            .add_rmsnorm_a8(
                s,
                (&a, &b),
                &weight,
                (&mut sum1, &mut out1),
                (&mut fused.codes, &mut scales),
                rows,
                width,
                EPS,
            )
            .map_err(text)?;
    }
    let what = format!("add_rmsnorm_rows_a8 {rows} x {width}");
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
    let want = standalone(gpu, k, &out0, (rows, width))?;
    if let Some((_, _, at)) = first_difference((&got.0, &got.1), (&want.0, &want.1), width) {
        return Err(format!("{what}, {at}"));
    }
    Ok((got, want))
}

/// One `swiglu_apply_a8` case of `rows x inter`, as [`add_rmsnorm_case`].
#[allow(clippy::type_complexity)]
fn swiglu_case(
    gpu: &Gpu,
    k: &Loaded,
    (rows, inter): (usize, usize),
    seed: u64,
) -> Result<((Vec<u8>, Vec<f32>), (Vec<u8>, Vec<f32>)), String> {
    let values = rows * inter;
    let gate_up = upload(gpu, &random_bf16(seed, 2 * values, 6.0))?;
    let s = gpu.stream();
    let mut act = DeviceBuffer::<Bf16>::zeroed(s, values).map_err(text)?;
    k.swiglu
        .swiglu(s, &gate_up, &mut act, rows, inter)
        .map_err(text)?;
    let mut fused = Outputs::new(gpu, values)?;
    {
        let mut scales = prefix_mut(&mut fused.scales, values / 128).map_err(text)?;
        k.swiglu
            .swiglu_a8(s, &gate_up, (&mut fused.codes, &mut scales), rows, inter)
            .map_err(text)?;
    }
    let what = format!("swiglu_apply_a8 {rows} x {inter}");
    let got = fused.read(gpu, &what)?;
    let want = standalone(gpu, k, &act, (rows, inter))?;
    if let Some((_, _, at)) = first_difference((&got.0, &got.1), (&want.0, &want.1), inter) {
        return Err(format!("{what}, {at}"));
    }
    Ok((got, want))
}

fn add_rmsnorm_a8_equals_standalone_quantize(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = load(gpu)?;
    let shapes = ROWS
        .iter()
        .map(|&r| (r, HIDDEN))
        .chain(TINY.iter().map(|&(h, _)| (24, h)));
    let mut cases = 0;
    for (i, shape) in shapes.enumerate() {
        add_rmsnorm_case(gpu, &k, shape, 0xa8_1000 + 10 * i as u64)?;
        cases += 1;
    }
    println!(
        "INFO add_rmsnorm_rows_a8: {cases} shapes (rows {ROWS:?} of {HIDDEN}, 24 of 512): sum \
         and out the plain kernel's bits, codes and scales gemm_w8a8_quantize's (and the CPU's), \
         nothing written past them"
    );
    Ok(())
}

fn swiglu_a8_equals_standalone_quantize(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = load(gpu)?;
    let shapes = ROWS
        .iter()
        .map(|&r| (r, INTER))
        .chain(TINY.iter().map(|&(_, i)| (24, i)));
    let mut cases = 0;
    for (i, shape) in shapes.enumerate() {
        swiglu_case(gpu, &k, shape, 0xa8_2000 + 10 * i as u64)?;
        cases += 1;
    }
    println!(
        "INFO swiglu_apply_a8: {cases} shapes (rows {ROWS:?} of {INTER}, 24 of 1024): codes and \
         scales gemm_w8a8_quantize's on swiglu_apply's output (and the CPU's), nothing written \
         past them"
    );
    Ok(())
}

/// Each kernel's scales with row `r`'s written for row `r + 1` (its neighbour's in its place):
/// the comparison must fail at row `r`, block 0.
fn fused_a8_planted(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = load(gpu)?;
    let (rows, plant) = (17usize, 9usize);
    let cases = [
        (
            "add_rmsnorm_rows_a8",
            HIDDEN,
            add_rmsnorm_case(gpu, &k, (rows, HIDDEN), 0xa8_3000)?,
        ),
        (
            "swiglu_apply_a8",
            INTER,
            swiglu_case(gpu, &k, (rows, INTER), 0xa8_3100)?,
        ),
    ];
    for (name, width, ((codes, scales), want)) in cases {
        let blocks = width / 128;
        let mut planted = scales.clone();
        planted[plant * blocks..][..blocks]
            .copy_from_slice(&scales[(plant + 1) * blocks..][..blocks]);
        match first_difference((&codes, &planted), (&want.0, &want.1), width) {
            Some((row, 0, at)) if row == plant => {
                println!(
                    "INFO {name}, planted (row {plant}'s scales written for row {}): caught at {at}",
                    plant + 1
                );
            }
            Some((_, _, at)) => {
                return Err(format!(
                    "{name}: the planted fault was caught elsewhere: {at}"
                ));
            }
            None => return Err(format!("{name}: the planted fault passed the comparison")),
        }
    }
    Ok(())
}

/// Every refusal, with nothing launched and the outputs untouched; then a valid launch.
fn fused_a8_refuses_bad_shapes(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = load(gpu)?;
    let s = gpu.stream();
    let (rows, width, inter) = (4usize, 256usize, 384usize);
    let zero = |n| DeviceBuffer::<Bf16>::zeroed(s, n).map_err(text);
    let (a, b, weight) = (zero(rows * width)?, zero(rows * width)?, zero(width)?);
    let (mut sum, mut out) = (zero(rows * width)?, zero(rows * width)?);
    let gate_up = zero(2 * rows * inter)?;
    let mut refused = Vec::new();
    let before = launches::count();
    // add_rmsnorm_rows_a8: a width that is not a multiple of 128, short codes, scales short and
    // long by one.
    for (w, codes_len, scales_len, why) in [
        (192, rows * 192, rows * 192 / 128 + 1, "multiple of 128"),
        (width, rows * width - 1, rows * width / 128, "codes holds"),
        (width, rows * width, rows * width / 128 - 1, "exactly"),
        (width, rows * width, rows * width / 128 + 1, "exactly"),
    ] {
        let mut codes = DeviceBuffer::<u8>::zeroed(s, codes_len).map_err(text)?;
        let mut scales = DeviceBuffer::<f32>::zeroed(s, scales_len).map_err(text)?;
        let err = k
            .add_rmsnorm
            .add_rmsnorm_a8(s, (&a, &b), &weight, (&mut sum, &mut out), (&mut codes, &mut scales), rows, w, EPS)
            .err()
            .ok_or_else(|| format!("add_rmsnorm_rows_a8 width {w}, codes {codes_len}, scales {scales_len}: launched"))?
            .to_string();
        if !err.contains(why) {
            return Err(format!(
                "add_rmsnorm_rows_a8: refused for another reason: {err}"
            ));
        }
        refused.push(format!("add_rmsnorm_rows_a8 ({why})"));
    }
    // swiglu_apply_a8: the same four.
    for (i, codes_len, scales_len, why) in [
        (192, rows * 192, rows * 192 / 128 + 1, "multiple of 128"),
        (inter, rows * inter - 1, rows * inter / 128, "codes holds"),
        (inter, rows * inter, rows * inter / 128 - 1, "exactly"),
        (inter, rows * inter, rows * inter / 128 + 1, "exactly"),
    ] {
        let mut codes = DeviceBuffer::<u8>::zeroed(s, codes_len).map_err(text)?;
        let mut scales = DeviceBuffer::<f32>::zeroed(s, scales_len).map_err(text)?;
        let err = k
            .swiglu
            .swiglu_a8(s, &gate_up, (&mut codes, &mut scales), rows, i)
            .err()
            .ok_or_else(|| {
                format!(
                    "swiglu_apply_a8 inter {i}, codes {codes_len}, scales {scales_len}: launched"
                )
            })?
            .to_string();
        if !err.contains(why) {
            return Err(format!(
                "swiglu_apply_a8: refused for another reason: {err}"
            ));
        }
        refused.push(format!("swiglu_apply_a8 ({why})"));
    }
    // The quantizer's scales too (K5b's Minor 1: one exact contract for the pair).
    let mut codes = DeviceBuffer::<u8>::zeroed(s, rows * width).map_err(text)?;
    let mut scales = DeviceBuffer::<f32>::zeroed(s, rows * width / 128 + 1).map_err(text)?;
    let err = k
        .w8a8
        .quantize(s, &out, rows, width, &mut codes, &mut scales)
        .err()
        .ok_or("gemm_w8a8_quantize with a longer scale buffer: launched")?
        .to_string();
    if !err.contains("exactly") {
        return Err(format!(
            "gemm_w8a8_quantize: refused for another reason: {err}"
        ));
    }
    refused.push("gemm_w8a8_quantize (scales one longer)".to_string());
    if launches::count() != before {
        return Err(format!(
            "{} launches recorded by refused calls",
            launches::count() - before
        ));
    }
    if bits(gpu, &sum)?
        .iter()
        .chain(&bits(gpu, &out)?)
        .any(|&v| v != 0)
    {
        return Err("a refused call wrote its outputs".to_string());
    }
    // Rows of 0 launch nothing; valid launches after.
    let mut codes = DeviceBuffer::<u8>::zeroed(s, rows * inter).map_err(text)?;
    let mut scales = DeviceBuffer::<f32>::zeroed(s, rows * inter / 128).map_err(text)?;
    let mut none = DeviceBuffer::<f32>::zeroed(s, 0).map_err(text)?;
    k.swiglu
        .swiglu_a8(s, &gate_up, (&mut codes, &mut none), 0, inter)
        .map_err(text)?;
    if launches::count() != before {
        return Err("a launch of 0 rows was recorded".to_string());
    }
    k.swiglu
        .swiglu_a8(s, &gate_up, (&mut codes, &mut scales), rows, inter)
        .map_err(text)?;
    s.synchronize().map_err(text)?;
    println!(
        "INFO fused_a8 refusals, nothing launched: {}",
        refused.join(", ")
    );
    Ok(())
}

/// The sanitizer's reduced case: each kernel on a few rows, against the standalone quantizer.
fn fused_a8_small(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let k = load(gpu)?;
    add_rmsnorm_case(gpu, &k, (3, 256), 0xa8_4000)?;
    swiglu_case(gpu, &k, (3, 384), 0xa8_4100)?;
    println!("INFO fused_a8_small: both kernels on 3 rows give the standalone quantizer's bits");
    Ok(())
}
