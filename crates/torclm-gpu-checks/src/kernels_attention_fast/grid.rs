//! The decode attention's time at the contexts a decode step sees, with the cache cold.

use std::path::Path;

use cuda_core::DeviceBuffer;
use cuda_device::vector::U32x4;
use torclm_gpu::Gpu;
use torclm_kernels::attention_decode::AttentionDecodeKernels;
use torclm_kernels::paged::{PagedRows, RowSet};
use torclm_kernels::probe::ProbeKernels;

use super::{Launch, Pool, Request, decode_scratch};
use crate::kernels_attention::{HEAD_DIM, HEADS, KV_HEADS, SLOT, scale, table_matrix};
use crate::kernels_rows::{ceiling_gb_s, text, zeroed};
use crate::kit::upload;

/// The decode step's layers: a token's attention time is 36 of these calls.
const LAYERS: f64 = 36.0;

/// Bytes the cache-clearing read streams before each timed call: well past the L2 cache, as the
/// weights a decode step streams between two calls of one layer.
const CLEAR_BYTES: usize = 256 << 20;

/// `decode.attention` (split and merge launches) for 1, 4 and 8 rows at contexts 19, 150, 1,024
/// and 4,096, timed by CUDA events around the call alone: with the L2 cache cleared by a 256 MiB
/// read just before (as in a decode step, where the weights stream between two layers' calls) and
/// warm (the call repeated). Medians of 20 runs after 2 warm-ups. Information.
pub(super) fn attention_decode_grid(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let blocks = 2049;
    let pool = Pool::random(gpu, 90, blocks)?;
    let s = gpu.stream();
    let ceiling = ceiling_gb_s(gpu)?;
    let decode = AttentionDecodeKernels::load(gpu.context()).map_err(text)?;
    let probe = ProbeKernels::load(gpu.context()).map_err(text)?;
    let clear_src = DeviceBuffer::<u32>::zeroed(s, CLEAR_BYTES / 4)
        .map_err(text)?
        .cast_chunks::<U32x4>()
        .map_err(|_| "the buffer does not divide into 16-byte vectors".to_string())?;
    let threads = 48 * 1024;
    let mut clear_out = DeviceBuffer::<u32>::zeroed(s, threads).map_err(text)?;
    let clear = probe.prepare_read_unrolled(threads).map_err(text)?;
    let event = || gpu.context().new_event().map_err(text);
    let (start, stop) = (event()?, event()?);
    for rows in [1usize, 4, 8] {
        for context in [19usize, 150, 1024, 4096] {
            let requests: Vec<Request> = (0..rows)
                .map(|i| Request::new(3000 + 10 * i as u64, context - 1, 1, blocks))
                .collect();
            let launch = Launch::of(&requests);
            let (matrix, width) = table_matrix(&launch.tables);
            let paged = PagedRows::new(s, &launch.positions, &launch.seq, &matrix, width, blocks)
                .map_err(text)?;
            let all: Vec<u32> = (0..rows as u32).collect();
            let set = RowSet::new(s, &all, rows).map_err(text)?;
            let q = upload(gpu, &launch.q)?;
            let mut out = zeroed(gpu, launch.q.len())?;
            // The model's scratch: sized for 40,960 positions, as the workspace sizes it.
            let mut scratch = decode_scratch(gpu, 40_960)?;
            let mut time = |cold: bool| -> Result<f64, String> {
                let mut times = Vec::new();
                for run in 0..22 {
                    if cold {
                        clear.launch(s, &clear_src, &mut clear_out).map_err(text)?;
                    }
                    start.record(s).map_err(text)?;
                    decode
                        .attention(
                            s,
                            &q,
                            &pool.k_device,
                            &pool.v_device,
                            &paged,
                            &set,
                            HEADS,
                            KV_HEADS,
                            HEAD_DIM,
                            scale(),
                            &mut scratch,
                            &mut out,
                        )
                        .map_err(text)?;
                    stop.record(s).map_err(text)?;
                    let ms = start.elapsed_ms(&stop).map_err(text)?;
                    if run >= 2 {
                        times.push(f64::from(ms) * 1e3);
                    }
                }
                times.sort_by(f64::total_cmp);
                Ok(times[times.len() / 2])
            };
            let cold = time(true)?;
            let warm = time(false)?;
            let bytes = 2.0 * 2.0 * (rows * context * SLOT) as f64;
            println!(
                "INFO decode_grid rows {rows} context {context}: cold {cold:.1} us ({:.3} ms a \
                 token over {LAYERS} layers, {:.1}% of the day's ceiling {ceiling:.1} GB/s), \
                 warm {warm:.1} us",
                cold * LAYERS / 1e3,
                bytes / (cold * 1e-6) / 1e9 / ceiling * 100.0
            );
        }
    }
    Ok(())
}
