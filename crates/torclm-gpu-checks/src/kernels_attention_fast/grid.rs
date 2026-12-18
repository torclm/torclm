//! The decode attention's grid: its time at the contexts a decode step sees, with the cache cold
//! (exact grid and split bucket), and the split bucket's bit-neutrality (0.5.0 T3b).

use std::path::Path;

use cuda_core::DeviceBuffer;
use cuda_device::vector::U32x4;
use torclm_gpu::Gpu;
use torclm_kernels::attention_decode::{
    AttentionDecodeKernels, SPLIT, max_splits, scratch_len, split_bucket,
};
use torclm_kernels::kv_fp8::KvFp8Kernels;
use torclm_kernels::paged::{PagedRows, RowSet};
use torclm_kernels::probe::ProbeKernels;

use super::{Launch, Pool, Request, decode_scratch, exact_splits, first_difference};
use crate::kernels_attention::{HEAD_DIM, HEADS, KV_HEADS, SLOT, scale, table_matrix};
use crate::kernels_kv_fp8::Fp8Pool;
use crate::kernels_rows::{ceiling_gb_s, text, zeroed};
use crate::kit::{download, upload};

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
        for context in [19usize, 150, 1024, 1100, 2600, 4096, 12_000] {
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
            let exact = exact_splits(&paged);
            let bucket = split_bucket(exact, max_splits(HEADS, scratch.len()));
            let mut time = |cold: bool, splits: usize| -> Result<f64, String> {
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
                            splits,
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
            let cold = time(true, exact)?;
            let warm = time(false, exact)?;
            let bytes = 2.0 * 2.0 * (rows * context * SLOT) as f64;
            // The engine's grid, the split bucket (0.5.0 T3b): the same where `exact` is a power
            // of two, wider (the extra splits end at once) where it is not.
            let bucket_cold = time(true, bucket)?;
            println!(
                "INFO decode_grid rows {rows} context {context}: cold {cold:.1} us ({:.3} ms a \
                 token over {LAYERS} layers, {:.1}% of the day's ceiling {ceiling:.1} GB/s), \
                 warm {warm:.1} us; split bucket {bucket} (exact {exact}): cold \
                 {bucket_cold:.1} us",
                cold * LAYERS / 1e3,
                bytes / (cold * 1e-6) / 1e9 / ceiling * 100.0
            );
        }
    }
    Ok(())
}

/// The decode contexts of the bucket check: a split's edges (511, 512, 513), three splits
/// (1,025: bucket 4), the M2 cap, 32,768 and past it (33,000: 65 splits, the capped bucket of
/// 80), and the model's longest context (40,960: 80 splits, the top bucket).
const BUCKET_CONTEXTS: [usize; 9] = [1, 511, 512, 513, 1025, 4096, 32_768, 33_000, 40_960];

/// The pool of the bucket check: a 40,960-position table (2,560 blocks) and the free block.
const BUCKET_BLOCKS: usize = 2_561;

/// 0.5.0 T3b: the decode grid at the split bucket, and at the scratch's maximum (80 splits),
/// gives the exact grid's bits, every value, over a BF16 pool and an FP8 one. For each context
/// of [`BUCKET_CONTEXTS`] as the launch's longest and 1 to 16 rows (row `i` at that context less
/// `37 i`, its own random table), the same launch three times: at `ceil(positions_end / 512)`
/// splits (what 0.4.0 launched), at the split bucket, at 80. A split past a row's position
/// writes nothing and the merge reads only the row's own splits, and `heads_per_block` (which the
/// grid's width can change) does not change a head's arithmetic.
pub(super) fn decode_split_bucket_is_bit_neutral(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let s = gpu.stream();
    let bf16 = Pool::random(gpu, 7100, BUCKET_BLOCKS)?;
    let fp8_kernels = KvFp8Kernels::load(gpu.context()).map_err(text)?;
    let fp8 = Fp8Pool::quantized(
        gpu,
        &fp8_kernels,
        BUCKET_BLOCKS,
        (&bf16.k_device, &bf16.v_device),
    )?;
    let decode = AttentionDecodeKernels::load(gpu.context()).map_err(text)?;
    // The model's scratch: 40,960 positions, 80 splits a row.
    let len = scratch_len(HEADS, HEAD_DIM, 40_960).ok_or("the scratch size overflows")?;
    let mut scratch = DeviceBuffer::<f32>::zeroed(s, len).map_err(text)?;
    let top = max_splits(HEADS, len);
    let mut launches = 0usize;
    for (c, &context) in BUCKET_CONTEXTS.iter().enumerate() {
        for rows in 1..=16usize {
            let requests: Vec<Request> = (0..rows)
                .map(|i| {
                    let held = context.saturating_sub(37 * i).max(1);
                    Request::new(7200 + 100 * c as u64 + i as u64, held - 1, 1, BUCKET_BLOCKS)
                })
                .collect();
            let launch = Launch::of(&requests);
            let (matrix, width) = table_matrix(&launch.tables);
            let paged = PagedRows::new(
                s,
                &launch.positions,
                &launch.seq,
                &matrix,
                width,
                BUCKET_BLOCKS,
            )
            .map_err(text)?;
            let all: Vec<u32> = (0..rows as u32).collect();
            let set = RowSet::new(s, &all, rows).map_err(text)?;
            let q = upload(gpu, &launch.q)?;
            let exact = exact_splits(&paged);
            let bucket = split_bucket(paged.positions_end().div_ceil(SPLIT), top);
            for pool in ["bf16", "fp8"] {
                let mut outputs = Vec::new();
                for splits in [exact, bucket, top] {
                    let mut out = zeroed(gpu, launch.q.len())?;
                    match pool {
                        "bf16" => decode.attention(
                            s,
                            &q,
                            &bf16.k_device,
                            &bf16.v_device,
                            &paged,
                            &set,
                            HEADS,
                            KV_HEADS,
                            HEAD_DIM,
                            scale(),
                            &mut scratch,
                            &mut out,
                            splits,
                        ),
                        _ => decode.attention_fp8(
                            s,
                            &q,
                            fp8.view(),
                            &paged,
                            &set,
                            HEADS,
                            KV_HEADS,
                            HEAD_DIM,
                            scale(),
                            &mut scratch,
                            &mut out,
                            splits,
                        ),
                    }
                    .map_err(text)?;
                    launches += 1;
                    outputs.push((splits, download(gpu, &out)?));
                }
                let (_, want) = &outputs[0];
                for (splits, got) in &outputs[1..] {
                    if let Some(diff) = first_difference(want, got) {
                        return Err(format!(
                            "attention_decode ({pool} pool), {rows} rows to context {context}: \
                             {splits} splits against the exact {exact}: {diff}"
                        ));
                    }
                }
            }
        }
    }
    // A grid narrower than the context needs, or wider than the scratch, is refused.
    let requests = [Request::new(7900, 1024, 1, BUCKET_BLOCKS)];
    let launch = Launch::of(&requests);
    let (matrix, width) = table_matrix(&launch.tables);
    let paged = PagedRows::new(
        s,
        &launch.positions,
        &launch.seq,
        &matrix,
        width,
        BUCKET_BLOCKS,
    )
    .map_err(text)?;
    let set = RowSet::new(s, &[0], 1).map_err(text)?;
    let q = upload(gpu, &launch.q)?;
    let mut out = zeroed(gpu, launch.q.len())?;
    for splits in [2usize, top + 1] {
        let refused = decode
            .attention(
                s,
                &q,
                &bf16.k_device,
                &bf16.v_device,
                &paged,
                &set,
                HEADS,
                KV_HEADS,
                HEAD_DIM,
                scale(),
                &mut scratch,
                &mut out,
                splits,
            )
            .is_err();
        if !refused {
            return Err(format!(
                "a grid of {splits} splits for a context of 1,025 was launched"
            ));
        }
    }
    println!(
        "INFO decode_split_bucket: {launches} launches over BF16 and FP8 pools, contexts \
         {BUCKET_CONTEXTS:?}, 1 to 16 rows: the split bucket and the {top}-split grid equal the \
         exact grid bit for bit; grids of 2 and {} splits refused at 1,025 positions",
        top + 1
    );
    Ok(())
}
