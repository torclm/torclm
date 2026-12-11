//! The kernel test kit: the pieces every kernel check is made of, so each kernel's check is a few
//! lines and all of them judge results the same way.
//!
//! A check generates BF16-exact inputs ([`random_bf16`]), uploads them ([`upload`]), runs the
//! kernel, downloads the result ([`download`]) and hands it with the float64 reference
//! (`torclm_reference::ops`) and a bound (`torclm_reference::compare::bounds`) to
//! [`expect_pass`]. The planted fault of every kernel goes through the same comparator with
//! [`expect_planted`]: the comparison must fail, at the planted place. [`bench`] prints the
//! information line of a kernel's speed.

use std::path::Path;
use std::sync::OnceLock;

use cuda_core::DeviceBuffer;
use cuda_device::vector::U32x4;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::Bf16;
use torclm_kernels::bandwidth::{CEILING_METHOD, LARGE_BUFFER_METHOD, ceiling, measure_streaming};
use torclm_kernels::probe::{BLOCK_THREADS, ProbeKernels};
use torclm_reference::bf16;
use torclm_reference::compare::{Mismatch, Stats, compare};

use crate::checks::Check;

/// The kit's own checks: that data survives the trip to the device and back, and that the
/// benchmark helper runs a real kernel against the day's measured ceiling.
pub fn all() -> Vec<Check> {
    vec![
        ("kit_upload_download_round_trip", upload_download_round_trip),
        ("kit_bench_reports_a_kernel", bench_reports_a_kernel),
    ]
}

fn upload_download_round_trip(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    // An odd length, values of several magnitudes, and the extremes of the BF16 grid.
    let mut values = random_bf16(1, 10_001, 1000.0);
    values.extend([0.0, -0.0, 1.0, -1.0, 3.0e38, 1.0e-38, 2f64.powi(-133)].map(bf16::round));
    // The trip changes nothing: a bound of zero.
    let back = download(gpu, &upload(gpu, &values)?)?;
    expect_pass("kit round trip", &back, &values, &|_| 0.0)?;
    let same_bits = back
        .iter()
        .zip(&values)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    if !same_bits {
        return Err("a value came back with other bits (a sign of zero?)".into());
    }
    // The planted fault: one element is one BF16 step off before the upload; the same comparator
    // must stop at exactly that element.
    const PLANTED: usize = 4_321;
    let mut faulty = values.clone();
    faulty[PLANTED] += bf16::ulp(faulty[PLANTED]);
    let got = download(gpu, &upload(gpu, &faulty)?)?;
    expect_planted("kit planted fault", &got, &values, &|_| 0.0, &|i| {
        i == PLANTED
    })?;
    // The exact-input case survives the trip too, and a dot product of it is exact in FP32.
    if !exact_in_fp32(256, 16) {
        return Err("a 256-term dot of integers up to 16 should be exact in FP32".into());
    }
    let ints = small_integers(2, 4096, 16);
    let back = download(gpu, &upload(gpu, &ints)?)?;
    expect_pass("kit exact inputs", &back, &ints, &|_| 0.0)?;
    match upload(gpu, &[1.0 + 1.0 / 256.0]) {
        Err(_) => Ok(()),
        Ok(_) => Err("a value that is not a BF16 value was uploaded".into()),
    }
}

/// The day's streaming ceiling in GB/s, measured once per run of the checks by
/// [`CEILING_METHOD`], the method `torclm check` uses, so the two print the same figure.
pub(crate) fn ceiling_gb_s(gpu: &Gpu) -> Result<f64, String> {
    static CEILING: OnceLock<f64> = OnceLock::new();
    if let Some(&c) = CEILING.get() {
        return Ok(c);
    }
    let method = CEILING_METHOD;
    let runs = measure_streaming(gpu, method).map_err(|e| e.to_string())?;
    let top = ceiling(&runs).ok_or("no streaming run")?;
    let best = top.best_gb_per_s().ok_or("no streaming run")?;
    println!(
        "INFO the day's streaming ceiling: {best:.1} GB/s, from {} ({}, {} MiB a run, best of {} \
         timed runs after {} warm-ups)",
        top.kernel,
        top.blocks_per_sm.map_or_else(
            || "its own grid".to_string(),
            |b| format!("{b} blocks a SM")
        ),
        method.bytes >> 20,
        method.runs,
        method.warmup,
    );
    let large = measure_streaming(gpu, LARGE_BUFFER_METHOD).map_err(|e| e.to_string())?;
    let large_top = ceiling(&large).ok_or("no streaming run")?;
    println!(
        "INFO the same over {} MiB a run (information, not the ceiling): {:.1} GB/s, from {}",
        LARGE_BUFFER_METHOD.bytes >> 20,
        large_top.best_gb_per_s().unwrap_or(0.0),
        large_top.kernel,
    );
    Ok(*CEILING.get_or_init(|| best))
}

fn bench_reports_a_kernel(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    /// Bytes the benchmarked probe reads per launch: the ceiling's size, its own buffer.
    const BYTES: usize = CEILING_METHOD.bytes;
    let ceiling_gb_s = ceiling_gb_s(gpu)?;
    let stream = gpu.stream();
    let kernels = ProbeKernels::load(gpu.context()).map_err(|e| e.to_string())?;
    let src = DeviceBuffer::<u32>::zeroed(stream, BYTES / 4)
        .map_err(|e| e.to_string())?
        .cast_chunks::<U32x4>()
        .map_err(|_| "the buffer does not divide into 16-byte vectors".to_string())?;
    let threads = (gpu.info().sm_count * 16 * BLOCK_THREADS) as usize;
    let mut out = DeviceBuffer::<u32>::zeroed(stream, threads).map_err(|e| e.to_string())?;
    let launch = kernels
        .prepare_read_unrolled(threads)
        .map_err(|e| e.to_string())?;
    bench(
        gpu,
        "probe_read_unrolled",
        BYTES as u64,
        0,
        ceiling_gb_s,
        &mut || {
            launch.launch(stream, &src, &mut out)?;
            Ok(())
        },
    )
}

/// The next splitmix64 output.
pub(crate) fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// `n` values in `[-scale, scale]` made from `seed` (splitmix64), each rounded to BF16: the same
/// seed gives the same values on every machine.
pub fn random_bf16(seed: u64, n: usize, scale: f64) -> Vec<f64> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            // 53 random bits to [0, 1), then to [-1, 1).
            let unit = (splitmix(&mut state) >> 11) as f64 / (1u64 << 53) as f64;
            bf16::round((2.0 * unit - 1.0) * scale)
        })
        .collect()
}

/// `n` integers in `[-max_abs, max_abs]` made from `seed`: the exact-input case. Integers up to
/// 256 are BF16 values, and while [`exact_in_fp32`] holds for the dot length, every product and
/// every partial sum of any summation order is an integer below `2^24`, so FP32 computes it
/// without a single rounding. A correct kernel must then equal `round(exact result)` with a
/// bound of zero ([`expect_pass`] with `|_| 0.0`): any difference is a bug (a dropped,
/// doubled or misplaced term), not rounding. Every kernel with a dot product or sum runs this
/// case beside the random one, whose bounds are loose enough to hide a single dropped term.
///
/// # Panics
/// If `max_abs` is above 256 (not every integer is then a BF16 value).
pub fn small_integers(seed: u64, n: usize, max_abs: u32) -> Vec<f64> {
    assert!(max_abs <= 256, "integers above 256 are not all BF16 values");
    let mut state = seed;
    let span = u64::from(max_abs) * 2 + 1;
    (0..n)
        .map(|_| (splitmix(&mut state) % span) as f64 - f64::from(max_abs))
        .collect()
}

/// True when a dot product of `k` terms of `small_integers(.., max_abs)` is exact in FP32 in
/// every summation order: every partial sum is at most `k * max_abs^2`, which must stay below
/// `2^24` (the largest range of consecutive integers FP32 holds).
pub fn exact_in_fp32(k: usize, max_abs: u32) -> bool {
    (k as u64).saturating_mul(u64::from(max_abs) * u64::from(max_abs)) < 1 << 24
}

/// The BF16 bits of a BF16-exact value.
fn to_bf16(value: f64) -> Result<Bf16, String> {
    if !bf16::is_exact(value) {
        return Err(format!("{value} is not a BF16 value"));
    }
    Ok(Bf16::from_bits(((value as f32).to_bits() >> 16) as u16))
}

/// Uploads BF16-exact values and waits (GB10 copy rule: synchronize before the data is used).
pub fn upload(gpu: &Gpu, values: &[f64]) -> Result<DeviceBuffer<Bf16>, String> {
    let host = values
        .iter()
        .map(|&v| to_bf16(v))
        .collect::<Result<Vec<_>, _>>()?;
    let buffer = DeviceBuffer::from_host(gpu.stream(), &host).map_err(|e| e.to_string())?;
    gpu.stream().synchronize().map_err(|e| e.to_string())?;
    Ok(buffer)
}

/// Downloads a BF16 buffer as float64 values, after the kernels queued on the stream finished.
pub fn download(gpu: &Gpu, buffer: &DeviceBuffer<Bf16>) -> Result<Vec<f64>, String> {
    let host = buffer
        .to_host_vec(gpu.stream())
        .map_err(|e| e.to_string())?;
    gpu.stream().synchronize().map_err(|e| e.to_string())?;
    Ok(host.iter().map(|v| f64::from(v.to_f32())).collect())
}

fn describe(what: &str, m: &Mismatch) -> String {
    format!(
        "{what}: element {} is {}, the reference says {} (|difference| {:e} > bound {:e})",
        m.index,
        m.got,
        m.want,
        (m.got - m.want).abs(),
        m.bound
    )
}

/// The comparison must pass; the error names the first element outside its bound. Prints how
/// close the result came as an `INFO` line.
pub fn expect_pass(
    what: &str,
    got: &[f64],
    want: &[f64],
    bound: &dyn Fn(usize) -> f64,
) -> Result<Stats, String> {
    let stats = compare(got, want, bound).map_err(|m| describe(what, &m))?;
    println!(
        "INFO {what}: {} values within bound, largest difference {:e}, {:.1}% of the bound",
        got.len(),
        stats.max_abs,
        stats.max_ratio * 100.0
    );
    Ok(stats)
}

/// A planted fault: the comparison must fail, and its first mismatch must be at a place for
/// which `planted` is true. Otherwise the error says which of the two went wrong.
pub fn expect_planted(
    what: &str,
    got: &[f64],
    want: &[f64],
    bound: &dyn Fn(usize) -> f64,
    planted: &dyn Fn(usize) -> bool,
) -> Result<(), String> {
    match compare(got, want, bound) {
        Ok(_) => Err(format!("{what}: the comparison missed the planted fault")),
        Err(m) if planted(m.index) => Ok(()),
        Err(m) => Err(format!(
            "{what}: the comparison failed at element {}, which is not where the fault was planted ({})",
            m.index,
            describe(what, &m)
        )),
    }
}

/// A planted fault whose effect is confined to its place: [`expect_planted`], and moreover every
/// element outside its bound lies where `planted` is true (the comparator alone stops at the first
/// one). Each element is judged as `compare` judges it.
pub fn expect_planted_only(
    what: &str,
    got: &[f64],
    want: &[f64],
    bound: &dyn Fn(usize) -> f64,
    planted: &dyn Fn(usize) -> bool,
) -> Result<(), String> {
    expect_planted(what, got, want, bound, planted)?;
    let outside = (0..got.len())
        .find(|&i| !planted(i) && compare(&got[i..=i], &want[i..=i], &|_| bound(i)).is_err());
    match outside {
        None => Ok(()),
        Some(i) => Err(format!(
            "{what}: element {i}, away from the planted place, is outside its bound too \
             ({} against {}, bound {:e})",
            got[i],
            want[i],
            bound(i)
        )),
    }
}

/// The median of the values (the upper middle for an even count).
fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// The information line of a benchmark: microseconds, GB/s and TFLOP/s, and the share of the
/// day's streaming ceiling.
pub fn bench_line(what: &str, micros: f64, bytes: u64, flops: u64, ceiling_gb_s: f64) -> String {
    let seconds = micros * 1e-6;
    let gb_s = bytes as f64 / seconds / 1e9;
    let tflop_s = flops as f64 / seconds / 1e12;
    let pct = gb_s / ceiling_gb_s * 100.0;
    format!(
        "INFO bench {what}: {micros:.1} µs, {gb_s:.1} GB/s, {tflop_s:.3} TFLOP/s, {pct:.1}% of the day's ceiling"
    )
}

/// Times `launch` ([`time_median`]) and prints the `INFO bench` line. `bytes` and `flops` are
/// what one run moves and computes.
pub fn bench(
    gpu: &Gpu,
    what: &str,
    bytes: u64,
    flops: u64,
    ceiling_gb_s: f64,
    launch: &mut dyn FnMut() -> Result<(), GpuError>,
) -> Result<(), String> {
    let micros = time_median(gpu, what, launch)?;
    println!("{}", bench_line(what, micros, bytes, flops, ceiling_gb_s));
    Ok(())
}

/// The median device time of `launch` in microseconds, over 20 timed runs after 2 warm-ups: what
/// [`bench`] measures, for a check that prints its own line. `launch` queues its kernel on the
/// device's stream (`gpu.stream()`) and returns without waiting; each run is timed by two CUDA
/// events recorded on that stream around it, so the time is the device's, not the host's wait
/// for the launch and the synchronization. The host's few microseconds to queue the one launch
/// still separate the two events on an idle stream, so the shortest kernels read a little long.
pub fn time_median(
    gpu: &Gpu,
    what: &str,
    launch: &mut dyn FnMut() -> Result<(), GpuError>,
) -> Result<f64, String> {
    let fail = |e: &dyn std::fmt::Display| format!("{what}: {e}");
    let event = || gpu.context().new_event().map_err(|e| fail(&e));
    let (start, stop) = (event()?, event()?);
    let stream = gpu.stream();
    median_of_runs(&mut || {
        start.record(stream).map_err(|e| fail(&e))?;
        launch().map_err(|e| fail(&e))?;
        stop.record(stream).map_err(|e| fail(&e))?;
        let ms = start.elapsed_ms(&stop).map_err(|e| fail(&e))?;
        Ok(f64::from(ms) * 1e3)
    })
}

/// The median of 20 timed runs of `run` (each returns its own time) after 2 warm-ups.
fn median_of_runs(run: &mut dyn FnMut() -> Result<f64, String>) -> Result<f64, String> {
    for _ in 0..2 {
        run()?;
    }
    let times = (0..20).map(|_| run()).collect::<Result<Vec<_>, _>>()?;
    Ok(median(times))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_values_are_bf16_exact_bounded_and_repeatable() {
        let a = random_bf16(7, 1000, 2.0);
        assert_eq!(a, random_bf16(7, 1000, 2.0));
        assert_ne!(a, random_bf16(8, 1000, 2.0));
        assert!(a.iter().all(|&v| bf16::is_exact(v) && v.abs() <= 2.0));
        assert!(a.iter().any(|&v| v > 1.0) && a.iter().any(|&v| v < -1.0));
    }

    #[test]
    fn small_integers_are_integers_in_range_and_repeatable() {
        let a = small_integers(3, 2000, 7);
        assert_eq!(a, small_integers(3, 2000, 7));
        assert!(
            a.iter()
                .all(|&v| v == v.round() && v.abs() <= 7.0 && bf16::is_exact(v))
        );
        // Every value of the range shows up.
        for want in -7..=7 {
            assert!(a.contains(&f64::from(want)), "{want} never drawn");
        }
        assert!(bf16::is_exact(256.0) && bf16::is_exact(-255.0));
    }

    #[test]
    #[should_panic(expected = "256")]
    fn small_integers_refuse_values_that_are_not_bf16() {
        small_integers(0, 1, 257);
    }

    #[test]
    fn exact_inputs_make_any_summation_order_exact() {
        use torclm_reference::compare::bounds;
        use torclm_reference::ops::matmul_t;
        let (k, max_abs) = (4096, 63);
        assert!(exact_in_fp32(k, max_abs));
        assert!(!exact_in_fp32(k, 256), "4096 * 256^2 is past 2^24");
        let x = small_integers(11, k, max_abs);
        let w = small_integers(12, k, max_abs);
        // The reference rounds the exact integer sum to BF16.
        let (want, _) = matmul_t(&x, &w, 1, k, 1);
        let exact: i64 = x.iter().zip(&w).map(|(a, b)| (a * b) as i64).sum();
        assert_eq!(want[0], bf16::round(exact as f64));
        // FP32 sums in a serial order, a reversed one and a tree all land on the same integer.
        let products: Vec<f32> = x.iter().zip(&w).map(|(a, b)| (a * b) as f32).collect();
        let serial: f32 = products.iter().sum();
        let reversed: f32 = products.iter().rev().sum();
        let tree: f32 = products.chunks(64).map(|c| c.iter().sum::<f32>()).sum();
        for sum in [serial, reversed, tree] {
            assert_eq!(f64::from(sum), exact as f64);
            let got = [bf16::round(f64::from(sum))];
            assert!(expect_pass("exact", &got, &want, &|_| bounds::exact()).is_ok());
        }
        // A dropped last term is caught by the zero bound whenever it matters at all.
        let last = (x[k - 1] * w[k - 1]) as i64;
        let dropped = bf16::round((exact - last) as f64);
        if dropped != want[0] {
            assert!(expect_pass("dropped", &[dropped], &want, &|_| 0.0).is_err());
        }
    }

    #[test]
    fn bf16_bits_of_exact_values_only() {
        assert_eq!(to_bf16(1.0).unwrap().to_bits(), 0x3f80);
        assert_eq!(to_bf16(-3.0).unwrap().to_bits(), 0xc040);
        assert!(to_bf16(1.0 + 1.0 / 256.0).is_err());
    }

    #[test]
    fn expect_pass_names_the_first_element_outside_its_bound() {
        let err = expect_pass("k", &[1.0, 2.0, 4.0], &[1.0, 2.0, 3.0], &|_| 0.5).unwrap_err();
        assert!(err.contains("element 2"), "{err}");
        assert!(expect_pass("k", &[1.0, 2.0], &[1.0, 2.25], &|_| 0.5).is_ok());
    }

    #[test]
    fn a_planted_fault_must_fail_at_the_planted_place() {
        let want = [1.0, 2.0, 3.0, 4.0];
        let mut got = want;
        got[2] += 1.0;
        let bound = |_: usize| 0.25;
        assert!(expect_planted("k", &got, &want, &bound, &|i| i == 2).is_ok());
        // Failing somewhere else is an error, and so is not failing at all.
        let err = expect_planted("k", &got, &want, &bound, &|i| i == 3).unwrap_err();
        assert!(err.contains("not where the fault was planted"), "{err}");
        let err = expect_planted("k", &want, &want, &bound, &|_| true).unwrap_err();
        assert!(err.contains("missed"), "{err}");
    }

    #[test]
    fn bench_line_reports_units_and_share_of_the_ceiling() {
        // 1 MB in 10 µs is 100 GB/s; 1 GFLOP in 10 µs is 100 TFLOP/s.
        let line = bench_line("k", 10.0, 1_000_000, 1_000_000_000, 200.0);
        assert_eq!(
            line,
            "INFO bench k: 10.0 µs, 100.0 GB/s, 100.000 TFLOP/s, 50.0% of the day's ceiling"
        );
    }

    #[test]
    fn median_takes_the_middle() {
        assert_eq!(median(vec![5.0, 1.0, 3.0]), 3.0);
    }

    #[test]
    fn bench_runs_two_warm_ups_and_twenty_timed_runs() {
        let mut calls = 0;
        // Each run returns its call number: the median of calls 3 to 22 is the 11th, call 13.
        let median = median_of_runs(&mut || {
            calls += 1;
            Ok(f64::from(calls))
        })
        .unwrap();
        assert_eq!((calls, median), (22, 13.0));
    }
}
