//! `gemv_tc_nvfp4_bench`: the tensor-core kernel's time at the served projections, 1 to 16 rows,
//! against the day's streaming ceiling and against the NVFP4 GEMV it replaces
//! (`gemv_nvfp4_reference` for one row, `gemv_nvfp4_rows` for more), weights read from memory as
//! decode reads them. Bytes as stored: half a byte a weight, one a block scale, plus `x` and `y`.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::gemv::MAX_ROWS;
use torclm_kernels::gemv_nvfp4::{GemvNvfp4Kernels, Nvfp4Weight};
use torclm_kernels::gemv_tc::splits;

use super::load;
use crate::gemm_inputs::PROJECTIONS;
use crate::kernels_gemv::scattered_bf16;
use crate::kernels_gemv_fp8::upload_bf16;
use crate::kernels_gemv_nvfp4::{GLOBALS, random_packed, random_scales};
use crate::kernels_rows::{ceiling_gb_s, text, zeroed};
use crate::kit::bench_line;

/// Launches in a timed batch; weights the batch rotates through, adding up to more than the L2
/// holds, so each launch reads its weight from memory (`gemv_nvfp4_bench`'s).
const BATCH: usize = 8;
const ROTATION_BYTES: usize = 256 << 20;
const MAX_COPIES: usize = 64;
const WARMUP_BATCHES: usize = 2;
const TIMED_BATCHES: usize = 20;
/// Row counts timed.
const BENCH_ROWS: [usize; 5] = [1, 2, 4, 8, MAX_ROWS];

/// The kernel a timing launches.
#[derive(Clone, Copy, PartialEq)]
enum Which {
    Tc,
    Gemv,
}

/// Information, not a verdict: for each projection and row count, the median time of a launch
/// (20 batches of 8 after 2 warm-up batches, CUDA events) of each kernel, timed in the order
/// GEMV, tc, tc, GEMV and averaged per kernel, with GB/s, the share of the day's ceiling and the
/// tc kernel's time over the GEMV's.
pub(super) fn gemv_tc_nvfp4_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let tc = load(gpu)?;
    let gemv = GemvNvfp4Kernels::load(gpu.context()).map_err(text)?;
    let ceiling = ceiling_gb_s(gpu)?;
    println!("INFO bench gemv_tc_nvfp4: the day's streaming ceiling is {ceiling:.1} GB/s");
    let s = gpu.stream();
    let start = gpu.context().new_event().map_err(text)?;
    let stop = gpu.context().new_event().map_err(text)?;
    for (n, k) in PROJECTIONS {
        let stored = n * k / 2 + n * k / 16;
        let copies = ROTATION_BYTES.div_ceil(stored).clamp(1, MAX_COPIES);
        let packed = random_packed(7900, n * k / 2);
        let scales = random_scales(7901, n * k / 16);
        let weights = (0..copies)
            .map(|_| {
                Ok((
                    DeviceBuffer::from_host(s, &packed).map_err(text)?,
                    DeviceBuffer::from_host(s, &scales).map_err(text)?,
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let x = upload_bf16(gpu, &scattered_bf16(7902, MAX_ROWS * k))?;
        let mut y = zeroed(gpu, MAX_ROWS * n)?;
        s.synchronize().map_err(text)?;
        let mut launches = 0usize;
        let mut time = |which: Which, m: usize| -> Result<f64, String> {
            let mut times = Vec::with_capacity(TIMED_BATCHES);
            for batch in 0..WARMUP_BATCHES + TIMED_BATCHES {
                start.record(s).map_err(text)?;
                for _ in 0..BATCH {
                    let (p, sc) = &weights[launches % copies];
                    launches += 1;
                    let w = Nvfp4Weight {
                        packed: p,
                        scales: sc,
                        global: GLOBALS[0],
                    };
                    match (which, m) {
                        (Which::Tc, _) => tc.nvfp4(s, &x, w, m, n, k, &mut y),
                        (Which::Gemv, 1) => gemv.reference(s, &x, w, n, k, &mut y),
                        (Which::Gemv, _) => gemv.rows(s, &x, w, m, n, k, &mut y),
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
            let g1 = time(Which::Gemv, m)?;
            let t1 = time(Which::Tc, m)?;
            let t2 = time(Which::Tc, m)?;
            let g2 = time(Which::Gemv, m)?;
            let (tc_us, gemv_us) = ((t1 + t2) / 2.0, (g1 + g2) / 2.0);
            let bytes = (stored + 2 * m * k + 2 * m * n) as u64;
            let gemv_name = if m == 1 {
                "gemv_nvfp4_reference".to_string()
            } else {
                "gemv_nvfp4_rows".to_string()
            };
            println!(
                "{} (weights from memory; runs {t1:.1}, {t2:.1})",
                bench_line(
                    &format!("gemv_tc_nvfp4 m {m} n {n} k {k} (splits {})", splits(n, k)),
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
                "INFO bench gemv_tc_nvfp4 m {m} n {n} k {k}: {:.3} of {gemv_name}'s time",
                tc_us / gemv_us
            );
        }
    }
    Ok(())
}
