//! The micro-bench of the BF16 tensor-core kernel against the BF16 GEMV it would replace.

use super::*;

/// Launches in a timed batch; weights the batch rotates through, adding up to more than the L2
/// holds, so each launch reads its weight from memory (`gemv_tc_fp8_bench`'s).
const BATCH: usize = 8;
const ROTATION_BYTES: usize = 256 << 20;
const MAX_COPIES: usize = 64;
const WARMUP_BATCHES: usize = 2;
const TIMED_BATCHES: usize = 20;
/// Row counts timed: every one, 1 to 16 (the no-ship rule is per row count).
const BENCH_ROWS: std::ops::RangeInclusive<usize> = 1..=MAX_ROWS;

/// Information, not a verdict: for each projection and `lm_head` and each row count, the median
/// time of a launch (20 batches of 8 after 2 warm-up batches, CUDA events) of the tc kernel and
/// of the BF16 GEMV it replaces (`gemv_reference` for one row, `gemv_rows` for more), timed GEMV,
/// tc, tc, GEMV and averaged per kernel, with GB/s, the share of the day's ceiling and the tc
/// kernel's time over the GEMV's. Bytes: two a weight, plus `x` and `y`.
pub(super) fn gemv_tc_bf16_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let tc = load(gpu)?;
    let gemv = GemvKernels::load(gpu.context()).map_err(text)?;
    let ceiling = ceiling_gb_s(gpu)?;
    println!("INFO bench gemv_tc_bf16: the day's streaming ceiling is {ceiling:.1} GB/s");
    let s = gpu.stream();
    let start = gpu.context().new_event().map_err(text)?;
    let stop = gpu.context().new_event().map_err(text)?;
    for (n, k) in PROJECTIONS.into_iter().chain([LM_HEAD]) {
        let stored = 2 * n * k;
        let copies = ROTATION_BYTES.div_ceil(stored).clamp(2, MAX_COPIES);
        let host = scattered_bf16(13_300, n * k);
        let weights = (0..copies)
            .map(|_| upload_bf16(gpu, &host))
            .collect::<Result<Vec<_>, String>>()?;
        let x = upload_bf16(gpu, &scattered_bf16(13_301, MAX_ROWS * k))?;
        let mut y = zeroed(gpu, MAX_ROWS * n)?;
        s.synchronize().map_err(text)?;
        let mut launches_made = 0usize;
        let mut time = |use_tc: bool, m: usize| -> Result<f64, String> {
            let mut times = Vec::with_capacity(TIMED_BATCHES);
            for batch in 0..WARMUP_BATCHES + TIMED_BATCHES {
                start.record(s).map_err(text)?;
                for _ in 0..BATCH {
                    let w = &weights[launches_made % copies];
                    launches_made += 1;
                    match (use_tc, m) {
                        (true, _) => tc.bf16(s, &x, w, m, n, k, &mut y),
                        (false, 1) => gemv.reference(s, &x, w, n, k, &mut y),
                        (false, _) => gemv.rows(s, &x, w, m, n, k, &mut y),
                    }
                    .map_err(text)?;
                }
                stop.record(s).map_err(text)?;
                let ms = start.elapsed_ms(&stop).map_err(text)?;
                if batch >= WARMUP_BATCHES {
                    times.push(f64::from(ms) * 1e3 / BATCH as f64);
                }
            }
            times.sort_by(f64::total_cmp);
            Ok(times[times.len() / 2])
        };
        for m in BENCH_ROWS {
            let g1 = time(false, m)?;
            let t1 = time(true, m)?;
            let t2 = time(true, m)?;
            let g2 = time(false, m)?;
            let (tc_us, gemv_us) = ((t1 + t2) / 2.0, (g1 + g2) / 2.0);
            let bytes = (stored + 2 * m * k + 2 * m * n) as u64;
            let gemv_name = if m == 1 {
                "gemv_reference"
            } else {
                "gemv_rows"
            };
            println!(
                "{} (weights from memory; runs {t1:.1}, {t2:.1})",
                bench_line(
                    &format!("gemv_tc_bf16 m {m} n {n} k {k} (splits {})", splits(n, k)),
                    tc_us,
                    bytes,
                    0,
                    ceiling
                )
            );
            println!(
                "{} (weights from memory; runs {g1:.1}, {g2:.1})",
                bench_line(
                    &format!("{gemv_name} m {m} n {n} k {k}"),
                    gemv_us,
                    bytes,
                    0,
                    ceiling
                )
            );
            println!(
                "INFO bench gemv_tc_bf16 m {m} n {n} k {k}: {:.3} of {gemv_name}'s time",
                tc_us / gemv_us
            );
        }
    }
    Ok(())
}
