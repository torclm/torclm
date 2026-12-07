//! Checks of the decode GEMV, `gemv_reference`: `y = w . x`, BF16 in, FP32 accumulation, BF16
//! out. M2 has no fast variant (`docs/kernels.md` says why).
//!
//! The kernel is held to the float64 reference over the five served shapes
//! (`gemv_matches_cpu`) through the kit's comparator and `bounds::dot_output` with
//! `gemv::accumulation_depth`, and to a CPU model of its own order of additions with bound zero
//! (`gemv_equals_the_cpu_order`). Every output of every shape is compared: the weight of the
//! biggest shape, `lm_head` (151,936 x 4,096, 1.2 GB in BF16), is generated in chunks of rows
//! and each chunk is multiplied by `x` in float64 before it is dropped, so no float64 copy of it
//! exists.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Arena, Gpu, GpuError, Region};
use torclm_kernels::Bf16;
use torclm_kernels::bandwidth::{StreamingConfig, measure_streaming};
use torclm_kernels::gemv::{GemvKernels, accumulation_depth};
use torclm_reference::bf16;
use torclm_reference::compare::bounds;
use torclm_reference::ops::matmul_t;

use crate::checks::Check;
use crate::kernels_rows::{ceiling_gb_s, text, zeroed};
use crate::kit::{bench_line, download, exact_in_fp32, expect_pass, expect_planted};
use crate::kit::{random_bf16, small_integers, splitmix, upload};

/// Values generated and converted at a time, so no float64 copy of a big matrix exists.
const CHUNK_VALUES: usize = 1 << 22;

/// The five projections of the served model, as `(n, k)`: the fused q/k/v (6144 x 4096), the
/// output (4096 x 4096), the fused gate/up (24576 x 4096), down (4096 x 12288), and `lm_head`.
const SHAPES: [(usize, usize); 5] = [
    (6144, 4096),
    (4096, 4096),
    (24_576, 4096),
    (4096, 12_288),
    (151_936, 4096),
];

/// Edge sizes: one row, a row count that is not a multiple of the 8 rows of a block, a `k` whose
/// 513 words leave lane 0 with one more than the others, the smallest `k` (one word, so 31 lanes
/// add nothing), and a `k` of three words.
const EDGES: [(usize, usize); 5] = [(1, 4096), (33, 4096), (33, 4104), (5, 8), (7, 24)];

/// Every check of the GEMV, in the order they run.
pub fn all() -> Vec<Check> {
    vec![
        ("gemv_matches_cpu", gemv_matches_cpu),
        ("gemv_exact_inputs", gemv_exact_inputs),
        ("gemv_equals_the_cpu_order", gemv_equals_the_cpu_order),
        ("gemv_planted_weight", gemv_planted_weight),
        ("gemv_refuses_bad_shapes", gemv_refuses_bad_shapes),
        (
            "gemv_measurement_refuses_a_small_weight",
            gemv_measurement_refuses_a_small_weight,
        ),
        ("gemv_bench", gemv_bench),
    ]
}

/// The kernel as a function value, so a second one (M3/M4) joins the checks by one line.
type Launch = fn(
    &GemvKernels,
    &cuda_core::CudaStream,
    &DeviceBuffer<Bf16>,
    &DeviceBuffer<Bf16>,
    usize,
    usize,
    &mut DeviceBuffer<Bf16>,
) -> Result<(), GpuError>;

const KERNELS: [(&str, Launch); 1] = [("gemv_reference", GemvKernels::reference)];

/// Runs one kernel and returns its `n` outputs.
fn run(
    gpu: &Gpu,
    launch: Launch,
    kernels: &GemvKernels,
    x: &DeviceBuffer<Bf16>,
    w: &DeviceBuffer<Bf16>,
    (n, k): (usize, usize),
) -> Result<Vec<f64>, String> {
    let mut y = zeroed(gpu, n)?;
    launch(kernels, gpu.stream(), x, w, n, k, &mut y).map_err(text)?;
    download(gpu, &y)
}

fn to_bf16(values: &[f64]) -> Vec<Bf16> {
    // A BF16-exact value converts to FP32 and to BF16 without a change.
    values.iter().map(|&v| Bf16::from_f32(v as f32)).collect()
}

/// A random `x` of `k` values, a random weight of `n x k` on the device, and the float64
/// outputs `want` with each output's sum of magnitudes `sum_abs`; the weight is generated and
/// multiplied a chunk of rows at a time.
struct Problem {
    x: DeviceBuffer<Bf16>,
    w: DeviceBuffer<Bf16>,
    want: Vec<f64>,
    sum_abs: Vec<f64>,
}

impl Problem {
    fn random(gpu: &Gpu, seed: u64, (n, k): (usize, usize)) -> Result<Self, String> {
        let x = random_bf16(seed, k, 1.0);
        let chunk_rows = (CHUNK_VALUES / k).max(1);
        let mut host = Vec::with_capacity(n * k);
        let (mut want, mut sum_abs) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for (chunk, first) in (0..n).step_by(chunk_rows).enumerate() {
            let rows = chunk_rows.min(n - first);
            let fresh = random_bf16(
                seed.wrapping_mul(1_000_003).wrapping_add(chunk as u64 + 1),
                rows * k,
                1.0,
            );
            host.extend(to_bf16(&fresh));
            let (y, abs) = matmul_t(&x, &fresh, 1, k, rows);
            want.extend(y);
            sum_abs.extend(abs);
        }
        let w = DeviceBuffer::from_host(gpu.stream(), &host).map_err(text)?;
        gpu.stream().synchronize().map_err(text)?;
        Ok(Self {
            x: upload(gpu, &x)?,
            w,
            want,
            sum_abs,
        })
    }
}

fn gemv_matches_cpu(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = GemvKernels::load(gpu.context()).map_err(text)?;
    for (case, shape) in SHAPES.into_iter().chain(EDGES).enumerate() {
        let (n, k) = shape;
        let p = Problem::random(gpu, 100 + case as u64, shape)?;
        for (name, launch) in KERNELS {
            let got = run(gpu, launch, &kernels, &p.x, &p.w, shape)?;
            expect_pass(
                &format!("{name} n {n} k {k} (all {n} outputs)"),
                &got,
                &p.want,
                &|i| bounds::dot_output(p.want[i], accumulation_depth(k), p.sum_abs[i]),
            )?;
        }
    }
    Ok(())
}

/// The exact-input case: integers up to 32 with `k` up to 12,288 keep every product and every
/// partial sum below 2^24, so FP32 adds them without a rounding in any order and the output must
/// equal the BF16 rounding of the exact sum, bound zero. One 16-byte word dropped or added twice
/// moves the sum by 8 products, which the random case's bound at this `k` would let pass.
fn gemv_exact_inputs(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    const MAX: u32 = 32;
    let kernels = GemvKernels::load(gpu.context()).map_err(text)?;
    for (n, k) in [(200usize, 12_288usize), (33, 4104), (3, 8)] {
        if !exact_in_fp32(k, MAX) {
            return Err(format!(
                "k {k} is not exact in FP32 for integers up to {MAX}"
            ));
        }
        let x = small_integers(31, k, MAX);
        let w = small_integers(32, n * k, MAX);
        let (want, _) = matmul_t(&x, &w, 1, k, n);
        let (x, w) = (upload(gpu, &x)?, upload(gpu, &w)?);
        for (name, launch) in KERNELS {
            expect_pass(
                &format!("{name} exact inputs n {n} k {k}"),
                &run(gpu, launch, &kernels, &x, &w, (n, k))?,
                &want,
                &|_| bounds::exact(),
            )?;
        }
    }
    Ok(())
}

/// Values of every size and sign, cheap to make: BF16 with the exponent in `2^-7 .. 2^0` and a
/// random mantissa. Sums of these round differently in different orders, which is what the
/// bit-for-bit check needs; it does not need a float64 reference, so it avoids the cost of one.
pub(crate) fn scattered_bf16(seed: u64, n: usize) -> Vec<Bf16> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            let r = splitmix(&mut state);
            let (sign, exponent, mantissa) = (r >> 63, 0x78 + (r >> 8) % 8, r & 0x7f);
            Bf16::from_bits((sign << 15 | exponent << 7 | mantissa) as u16)
        })
        .collect()
}

/// What the kernel computes for one output, on the CPU in FP32, in the order the kernels add:
/// lane `l` adds the products of words `l`, `l + 32`, ... (eight values a word, in order), then
/// the lanes are added by the butterfly (xor 16, 8, 4, 2, 1).
fn lane_order_sum(x: &[Bf16], w_row: &[Bf16]) -> f32 {
    let words = x.len() / 8;
    let mut lanes = [0.0f32; 32];
    for (lane, acc) in lanes.iter_mut().enumerate() {
        for word in (lane..words).step_by(32) {
            for j in word * 8..word * 8 + 8 {
                *acc += w_row[j].to_f32() * x[j].to_f32();
            }
        }
    }
    for mask in [16, 8, 4, 2, 1] {
        lanes = std::array::from_fn(|l| lanes[l] + lanes[l ^ mask]);
    }
    lanes[0]
}

/// The kernel's outputs are the bits of the CPU model of its order (`lane_order_sum`): bound zero
/// on every output of every served shape and every edge.
fn gemv_equals_the_cpu_order(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = GemvKernels::load(gpu.context()).map_err(text)?;
    for (case, shape) in SHAPES.into_iter().chain(EDGES).enumerate() {
        let (n, k) = shape;
        let x = scattered_bf16(200 + case as u64, k);
        let w = scattered_bf16(300 + case as u64, n * k);
        let want: Vec<f64> = w
            .chunks(k)
            .map(|row| f64::from(Bf16::from_f32(lane_order_sum(&x, row)).to_f32()))
            .collect();
        let x = DeviceBuffer::from_host(gpu.stream(), &x).map_err(text)?;
        let w = DeviceBuffer::from_host(gpu.stream(), &w).map_err(text)?;
        gpu.stream().synchronize().map_err(text)?;
        let got = run(gpu, GemvKernels::reference, &kernels, &x, &w, shape)?;
        expect_pass(
            &format!("gemv_reference against the CPU order n {n} k {k}"),
            &got,
            &want,
            &|_| bounds::exact(),
        )?;
    }
    Ok(())
}

/// The planted fault: after the reference was made from the weight, one value of the weight on
/// the device is overwritten. Only that weight row's output can change, and the same comparator
/// must stop at it, for each kernel.
fn gemv_planted_weight(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = GemvKernels::load(gpu.context()).map_err(text)?;
    let (n, k) = (1024usize, 4096usize);
    let row = 777usize;
    let x = random_bf16(41, k, 1.0);
    // A position past 2,000 where `x` is large, so the change moves the output well past its
    // bound whatever the seed.
    let j = (2053..k)
        .find(|&j| x[j].abs() > 0.5)
        .ok_or("no large x value")?;
    let mut w = random_bf16(42, n * k, 1.0);
    let (want, sum_abs) = matmul_t(&x, &w, 1, k, n);
    let bound = |i: usize| bounds::dot_output(want[i], accumulation_depth(k), sum_abs[i]);

    let x_device = upload(gpu, &x)?;
    let mut w_device = upload(gpu, &w)?;
    for (name, launch) in KERNELS {
        expect_pass(
            &format!("{name} before the planted weight"),
            &run(gpu, launch, &kernels, &x_device, &w_device, (n, k))?,
            &want,
            &bound,
        )?;
    }
    w[row * k + j] = bf16::round(64.0);
    w_device
        .copy_from_host(gpu.stream(), &to_bf16(&w))
        .map_err(text)?;
    for (name, launch) in KERNELS {
        expect_planted(
            &format!("{name} planted weight"),
            &run(gpu, launch, &kernels, &x_device, &w_device, (n, k))?,
            &want,
            &bound,
            &|i| i == row,
        )?;
    }
    Ok(())
}

/// A `k` that is zero or not a multiple of 8, a short buffer, an overflowing size and an `x` or
/// `w` that is not on a 16-byte boundary are refused with `KernelLaunch` and nothing runs (the
/// output keeps its values); an empty product launches nothing; and a valid launch still runs
/// after all those refusals.
fn gemv_refuses_bad_shapes(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = GemvKernels::load(gpu.context()).map_err(text)?;
    let (n, k) = (6usize, 16usize);
    let x = upload(gpu, &random_bf16(61, k, 1.0))?;
    let w = upload(gpu, &random_bf16(62, n * k, 1.0))?;
    let short_x = upload(gpu, &random_bf16(63, k - 1, 1.0))?;
    let short_w = upload(gpu, &random_bf16(64, n * k - 1, 1.0))?;
    let sentinel = random_bf16(65, n, 1.0);
    let mut short_y = zeroed(gpu, n - 1)?;
    let s = gpu.stream();
    for (name, launch) in KERNELS {
        let mut y = upload(gpu, &sentinel)?;
        let refused = |what: &str, result: Result<(), GpuError>| match result {
            Err(GpuError::KernelLaunch { .. }) => Ok(()),
            other => Err(format!(
                "{name}: {what} was not refused with KernelLaunch: {other:?}"
            )),
        };
        refused("k 0", launch(&kernels, s, &x, &w, n, 0, &mut y))?;
        refused("k 12", launch(&kernels, s, &x, &w, n, 12, &mut y))?;
        refused("short x", launch(&kernels, s, &short_x, &w, n, k, &mut y))?;
        refused("short w", launch(&kernels, s, &x, &short_w, n, k, &mut y))?;
        refused("short y", launch(&kernels, s, &x, &w, n, k, &mut short_y))?;
        refused(
            "n * k overflows",
            launch(&kernels, s, &x, &w, usize::MAX, k, &mut y),
        )?;
        s.synchronize().map_err(text)?;
        expect_pass(
            &format!("{name} output after the refused launches"),
            &download(gpu, &y)?,
            &sentinel,
            &|_| 0.0,
        )?;
        misaligned_views_are_refused(gpu, name, launch, &kernels, &sentinel)?;
        launch(&kernels, s, &x, &w, 0, k, &mut y).map_err(text)?;
        // And a valid launch still runs.
        launch(&kernels, s, &x, &w, n, k, &mut y).map_err(text)?;
        s.synchronize().map_err(text)?;
    }
    Ok(())
}

/// The bandwidth measurement's GEMV step needs a weight of at least one row of 4,096 BF16 values
/// (8,192 bytes): a smaller one is a configuration error, `LaunchConfig`, not a failed launch.
/// The probe step before it takes any size that divides into 16-byte vectors, so 4,096 bytes
/// reach the GEMV step.
fn gemv_measurement_refuses_a_small_weight(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let config = StreamingConfig {
        bytes: 4096,
        warmup: 0,
        runs: 1,
    };
    match measure_streaming(gpu, config) {
        Err(GpuError::LaunchConfig { kernel, detail }) => {
            if kernel != "gemv_reference" || !detail.contains("8192") {
                return Err(format!(
                    "the refusal names the wrong thing: {kernel}: {detail}"
                ));
            }
            Ok(())
        }
        other => Err(format!(
            "a 4,096-byte weight was not refused with LaunchConfig: {:?}",
            other.map(|runs| runs.len())
        )),
    }
}

/// `Region` has public fields and `Arena::view_as::<Bf16>` checks 2-byte alignment only, so a
/// hand-built region at offset 2 or 8 gives the launcher a buffer off a 16-byte boundary: for `x`
/// and for `w`, the launcher must refuse it with `KernelLaunch` and leave the output alone; the
/// same region at offset 16 is accepted.
fn misaligned_views_are_refused(
    gpu: &Gpu,
    name: &str,
    launch: Launch,
    kernels: &GemvKernels,
    sentinel: &[f64],
) -> Result<(), String> {
    const MIB: u64 = 1 << 20;
    let (n, k) = (sentinel.len(), 16usize);
    let arena = Arena::new(gpu, MIB).map_err(text)?;
    let view = |offset: u64, values: usize| {
        let region = Region {
            offset,
            bytes: 2 * values as u64,
        };
        arena.view_as::<Bf16>(gpu, &region).map_err(text)
    };
    // Aligned views of the right sizes, to put beside the misaligned one.
    let (x_ok, w_ok) = (view(1024, k)?, view(2048, n * k)?);
    let mut y = upload(gpu, sentinel)?;
    let s = gpu.stream();
    for offset in [2u64, 8] {
        let (x_bad, w_bad) = (view(4096 + offset, k)?, view(8192 + offset, n * k)?);
        for (what, result) in [
            ("x", launch(kernels, s, &x_bad, &w_ok, n, k, &mut y)),
            ("w", launch(kernels, s, &x_ok, &w_bad, n, k, &mut y)),
        ] {
            if !matches!(result, Err(GpuError::KernelLaunch { .. })) {
                return Err(format!(
                    "{name}: {what} at offset {offset} was not refused with KernelLaunch: \
                     {result:?}"
                ));
            }
        }
    }
    s.synchronize().map_err(text)?;
    expect_pass(
        &format!("{name} output after the misaligned launches"),
        &download(gpu, &y)?,
        sentinel,
        &|_| 0.0,
    )?;
    // The same regions on a 16-byte boundary are fine.
    let (x_16, w_16) = (view(4096 + 16, k)?, view(8192 + 16, n * k)?);
    launch(kernels, s, &x_16, &w_16, n, k, &mut y).map_err(text)?;
    s.synchronize().map_err(text)
}

/// Launches in a timed batch, and distinct weights the batch rotates through: more bytes than
/// the cache holds, so each launch reads the weight from memory as decode does (a layer's weights
/// are read once a token, 16 GB apart from their own next use).
const BATCH: usize = 8;
const ROTATION_BYTES: usize = 256 << 20;
const MAX_COPIES: usize = 32;
const WARMUP_BATCHES: usize = 2;
const TIMED_BATCHES: usize = 20;

/// The median over timed batches of the time of one launch, in microseconds. A batch is `BATCH`
/// launches queued back to back between two events, so the figure is the kernel's time on the
/// device and not the host's cost of a launch.
fn time_shape(gpu: &Gpu, kernels: &GemvKernels, (n, k): (usize, usize)) -> Result<f64, String> {
    let weight_bytes = 2 * n * k;
    let copies = ROTATION_BYTES.div_ceil(weight_bytes).clamp(1, MAX_COPIES);
    // Content does not change a streaming kernel's speed: one block of random values, repeated.
    let block = to_bf16(&random_bf16(71, CHUNK_VALUES.min(n * k), 1.0));
    let mut host = Vec::with_capacity(n * k);
    while host.len() < n * k {
        host.extend_from_slice(&block[..block.len().min(n * k - host.len())]);
    }
    let weights = (0..copies)
        .map(|_| DeviceBuffer::from_host(gpu.stream(), &host).map_err(text))
        .collect::<Result<Vec<_>, _>>()?;
    drop(host);
    let x = upload(gpu, &random_bf16(72, k, 1.0))?;
    let mut y = zeroed(gpu, n)?;
    gpu.stream().synchronize().map_err(text)?;
    let start = gpu.context().new_event().map_err(text)?;
    let stop = gpu.context().new_event().map_err(text)?;

    let mut times = Vec::new();
    let mut launches = 0usize;
    for batch in 0..WARMUP_BATCHES + TIMED_BATCHES {
        start.record(gpu.stream()).map_err(text)?;
        for _ in 0..BATCH {
            let w = &weights[launches % copies];
            launches += 1;
            kernels
                .reference(gpu.stream(), &x, w, n, k, &mut y)
                .map_err(text)?;
        }
        stop.record(gpu.stream()).map_err(text)?;
        let ms = start.elapsed_ms(&stop).map_err(text)?;
        if batch >= WARMUP_BATCHES {
            times.push(f64::from(ms) * 1e3 / BATCH as f64);
        }
    }
    times.sort_by(f64::total_cmp);
    Ok(times[times.len() / 2])
}

/// Information, not a verdict: the time of one launch at each served shape (median of 20 batches
/// after 2 warm-ups, weights read from memory) with GB/s and the share of the day's streaming
/// ceiling. Bytes are the weight, `x` and `y`.
fn gemv_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = GemvKernels::load(gpu.context()).map_err(text)?;
    let ceiling = ceiling_gb_s(gpu)?;
    println!("INFO bench gemv: the day's streaming ceiling is {ceiling:.1} GB/s");
    for (n, k) in SHAPES {
        let bytes = 2 * (n * k + k + n) as u64;
        let micros = time_shape(gpu, &kernels, (n, k))?;
        println!(
            "{}",
            bench_line(
                &format!("gemv_reference n {n} k {k}"),
                micros,
                bytes,
                0,
                ceiling
            )
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scattered_values_are_bf16_of_every_sign_and_a_few_binades() {
        let v = scattered_bf16(5, 4000);
        assert_eq!(v, scattered_bf16(5, 4000));
        assert!(v.iter().any(|b| b.to_f32() < 0.0) && v.iter().any(|b| b.to_f32() > 0.0));
        assert!(
            v.iter()
                .all(|b| (1.0 / 128.0..2.0).contains(&b.to_f32().abs()))
        );
    }

    /// The CPU model of the kernels' order is a different order from the serial one: on random
    /// data, many outputs differ in their last bit, so the check against the model is not vacuous
    /// (a kernel that added serially, or in another lane order, would fail it).
    #[test]
    fn the_lane_order_is_not_the_serial_order() {
        let (n, k) = (200usize, 4096usize);
        let x = scattered_bf16(1, k);
        let w = scattered_bf16(2, n * k);
        let differing = w
            .chunks(k)
            .filter(|row| {
                let serial: f32 = row
                    .iter()
                    .zip(&x)
                    .fold(0.0, |a, (w, x)| a + w.to_f32() * x.to_f32());
                serial.to_bits() != lane_order_sum(&x, row).to_bits()
            })
            .count();
        assert!(differing * 2 > n, "only {differing} of {n} rows differ");
    }

    #[test]
    fn the_lane_order_model_is_within_the_bound_of_float64() {
        let (n, k) = (50usize, 12_288usize);
        let x = random_bf16(3, k, 1.0);
        let w = random_bf16(4, n * k, 1.0);
        let (want, sum_abs) = matmul_t(&x, &w, 1, k, n);
        let (xb, wb) = (to_bf16(&x), to_bf16(&w));
        for (i, row) in wb.chunks(k).enumerate() {
            let got = f64::from(Bf16::from_f32(lane_order_sum(&xb, row)).to_f32());
            let bound = bounds::dot_output(want[i], accumulation_depth(k), sum_abs[i]);
            assert!((got - want[i]).abs() <= bound, "row {i}");
        }
    }

    #[test]
    fn the_exact_case_is_exact_at_the_largest_k() {
        assert!(exact_in_fp32(12_288, 32));
        assert!(!exact_in_fp32(12_288, 64));
    }

    #[test]
    fn the_shapes_are_the_served_ones_and_the_edges_exercise_the_loop() {
        assert!(SHAPES.iter().all(|&(_, k)| k % 8 == 0 && k >= 4096));
        assert!(EDGES.iter().all(|&(_, k)| k % 8 == 0));
        // 513 words leave lane 0 one more word than the others; 3 words leave 29 lanes none.
        assert_eq!(4104 / 8, 513);
        assert!(EDGES.iter().any(|&(n, _)| n == 1) && EDGES.iter().any(|&(n, _)| n % 8 != 0));
        assert_eq!(torclm_kernels::gemv::ROWS_PER_BLOCK, 8);
    }

    /// The exact-input case at k 12,288 changes the sum of nearly every output when one 16-byte
    /// word (eight products) is dropped or counted twice, at the first word, the last and an
    /// interior word: the check for a wrong loop.
    #[test]
    fn the_exact_case_sees_a_dropped_or_doubled_word() {
        let (n, k) = (200usize, 12_288usize);
        let x = small_integers(31, k, 32);
        let w = small_integers(32, n * k, 32);
        let words = [0usize, 767, 1535, 1535 - 96];
        let mut differ = [[0usize; 2]; 4];
        for c in 0..n {
            let word_sum = |t: usize| -> i64 {
                (t * 8..t * 8 + 8)
                    .map(|j| (x[j] * w[c * k + j]) as i64)
                    .sum()
            };
            let exact: i64 = (0..k).map(|j| (x[j] * w[c * k + j]) as i64).sum();
            let want = bf16::round(exact as f64);
            for (i, &t) in words.iter().enumerate() {
                let word = word_sum(t);
                differ[i][0] += (bf16::round((exact - word) as f64) != want) as usize;
                differ[i][1] += (bf16::round((exact + word) as f64) != want) as usize;
            }
        }
        for (i, counts) in differ.iter().enumerate() {
            for (what, count) in ["dropped", "doubled"].iter().zip(counts) {
                assert!(
                    *count * 10 > n * 9,
                    "word {} {what}: only {count} of {n} outputs differ",
                    words[i]
                );
            }
        }
    }
}
