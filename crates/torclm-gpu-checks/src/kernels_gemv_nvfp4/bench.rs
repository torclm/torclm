//! `gemv_nvfp4_bench`: the NVFP4 GEMV's time at the served projections against the day's
//! streaming ceiling, counting the bytes as stored (half a byte a weight, one a block scale),
//! weights read from memory as decode reads them.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::gemv::MAX_ROWS;
use torclm_kernels::gemv_nvfp4::{GROUPS_AHEAD, KERNEL_ROUTE, Nvfp4Weight};

use super::{GLOBALS, load, random_packed, random_scales};
use crate::gemm_inputs::PROJECTIONS;
use crate::kernels_gemv::scattered_bf16;
use crate::kernels_gemv_fp8::upload_bf16;
use crate::kernels_rows::{ceiling_gb_s, text, zeroed};
use crate::kit::bench_line;

/// Launches in a timed batch; weights the batch rotates through, adding up to more than the L2
/// holds, so each launch reads its weight from memory as decode does.
const BATCH: usize = 8;
const ROTATION_BYTES: usize = 256 << 20;
const MAX_COPIES: usize = 64;
const WARMUP_BATCHES: usize = 2;
const TIMED_BATCHES: usize = 20;
/// Row counts timed: one row on `gemv_nvfp4_reference`, decode batches on `gemv_nvfp4_rows`.
const BENCH_ROWS: [usize; 5] = [1, 2, 4, 8, MAX_ROWS];

/// Information, not a verdict: the time of one launch (median of 20 batches of 8 after 2 warm-up
/// batches, CUDA events) at each served projection, with GB/s and the share of the day's
/// ceiling. Bytes: the packed weight, its block scales, `x` and `y`.
pub(super) fn gemv_nvfp4_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let kernels = load(gpu)?;
    let ceiling = ceiling_gb_s(gpu)?;
    println!(
        "INFO bench gemv_nvfp4: decode {}, {GROUPS_AHEAD} groups ahead, the day's streaming \
         ceiling is {ceiling:.1} GB/s",
        KERNEL_ROUTE.as_str()
    );
    let s = gpu.stream();
    let start = gpu.context().new_event().map_err(text)?;
    let stop = gpu.context().new_event().map_err(text)?;
    for (n, k) in PROJECTIONS {
        let stored = n * k / 2 + n * k / 16;
        let copies = ROTATION_BYTES.div_ceil(stored).clamp(1, MAX_COPIES);
        let packed = random_packed(4200, n * k / 2);
        let scales = random_scales(4201, n * k / 16);
        let weights = (0..copies)
            .map(|_| {
                Ok((
                    DeviceBuffer::from_host(s, &packed).map_err(text)?,
                    DeviceBuffer::from_host(s, &scales).map_err(text)?,
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let x = upload_bf16(gpu, &scattered_bf16(4202, MAX_ROWS * k))?;
        let mut y = zeroed(gpu, MAX_ROWS * n)?;
        s.synchronize().map_err(text)?;
        let mut launches = 0usize;
        for m in BENCH_ROWS {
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
                    let launched = if m == 1 {
                        kernels.gemv_nvfp4.reference(s, &x, w, n, k, &mut y)
                    } else {
                        kernels.gemv_nvfp4.rows(s, &x, w, m, n, k, &mut y)
                    };
                    launched.map_err(text)?;
                }
                stop.record(s).map_err(text)?;
                let ms = start.elapsed_ms(&stop).map_err(text)?;
                if batch >= WARMUP_BATCHES {
                    times.push(f64::from(ms) * 1e3 / BATCH as f64);
                }
            }
            times.sort_by(f64::total_cmp);
            let micros = times[times.len() / 2];
            let bytes = (stored + 2 * m * k + 2 * m * n) as u64;
            let kernel = if m == 1 {
                "gemv_nvfp4_reference".to_string()
            } else {
                format!("gemv_nvfp4_rows m {m}")
            };
            println!(
                "{} (weights from memory)",
                bench_line(&format!("{kernel} n {n} k {k}"), micros, bytes, 0, ceiling)
            );
        }
    }
    Ok(())
}
