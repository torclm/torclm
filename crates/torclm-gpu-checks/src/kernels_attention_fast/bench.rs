//! How far the fast kernels are from the reference kernel (information), and their speed.

use std::path::Path;

use torclm_gpu::Gpu;
use torclm_kernels::attention::AttentionKernels;
use torclm_kernels::attention_decode::AttentionDecodeKernels;
use torclm_kernels::attention_prefill::{AttentionPrefillKernels, PrefillRows};
use torclm_kernels::attention_prefill_mma::AttentionPrefillMmaKernels;
use torclm_kernels::mma_probe;
use torclm_kernels::paged::{PagedRows, RowSet};
use torclm_reference::bf16;

use super::{Kind, Launch, Pool, Request, decode_scratch, exact_splits, run};
use crate::kernels_attention::{HEAD_DIM, HEADS, KV_HEADS, SLOT, scale, table_matrix};
use crate::kernels_rows::{ceiling_gb_s, text, zeroed};
use crate::kit::{bench, bench_line, download, time_median, upload};

/// The paged rows of a launch over a pool of `blocks`.
fn paged_of(gpu: &Gpu, launch: &Launch, blocks: usize) -> Result<PagedRows, String> {
    let (matrix, width) = table_matrix(&launch.tables);
    PagedRows::new(
        gpu.stream(),
        &launch.positions,
        &launch.seq,
        &matrix,
        width,
        blocks,
    )
    .map_err(text)
}

/// The reference kernel's output for a launch.
fn reference_kernel(gpu: &Gpu, pool: &Pool, launch: &Launch) -> Result<Vec<f64>, String> {
    let kernels = AttentionKernels::load(gpu.context()).map_err(text)?;
    let mut out = zeroed(gpu, launch.q.len())?;
    kernels
        .attention(
            gpu.stream(),
            &upload(gpu, &launch.q)?,
            &pool.k_device,
            &pool.v_device,
            &paged_of(gpu, launch, pool.blocks)?,
            launch.rows(),
            HEADS,
            KV_HEADS,
            HEAD_DIM,
            scale(),
            &mut out,
        )
        .map_err(text)?;
    download(gpu, &out)
}

/// The largest difference between the fast kernels and the paged reference kernel, in BF16 steps
/// of the reference's value, and how many values differ, on the shapes of the checks: the
/// 1,207-row prompt, and 40 decode rows at contexts 1 to 32,768. Information: each kernel is held
/// to the float64 reference by its own check.
pub(super) fn attention_fast_vs_reference(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let prompt_pool = Pool::random(gpu, 70, 1024)?;
    let decode_pool = Pool::random(gpu, 71, super::decode::BLOCKS)?;
    let prompt = [Request::new(900, 0, 1207, 1024)];
    let decodes: Vec<Request> = (0..40)
        .map(|i| {
            let context = super::decode::CONTEXTS[i % super::decode::CONTEXTS.len()];
            Request::new(910 + 10 * i as u64, context - 1, 1, super::decode::BLOCKS)
        })
        .collect();
    for (kind, pool, requests, what) in [
        (
            Kind::Prefill,
            &prompt_pool,
            &prompt[..],
            "a prompt of 1,207 rows",
        ),
        (
            Kind::PrefillMma,
            &prompt_pool,
            &prompt[..],
            "a prompt of 1,207 rows",
        ),
        (
            Kind::Decode,
            &decode_pool,
            &decodes[..],
            "40 decode rows, contexts 1 to 32,768",
        ),
    ] {
        let launch = Launch::of(requests);
        let fast = run(gpu, kind, pool, &launch, None, None)?;
        let slow = reference_kernel(gpu, pool, &launch)?;
        let (mut steps, mut differ) = (0.0f64, 0usize);
        for (&f, &r) in fast.iter().zip(&slow) {
            if f != r {
                differ += 1;
                steps = steps.max((f - r).abs() / bf16::ulp(r));
            }
        }
        println!(
            "INFO attention_fast_vs_reference, {kind:?}, {what}: {differ} of {} values differ \
             from attention_reference, by at most {steps:.1} BF16 steps",
            fast.len()
        );
    }
    Ok(())
}

/// The bench lines: prefill of 1,207 and 4,000 causal rows on both prefill kernels, and of
/// 16,384 on the tensor-core one (TFLOP/s, the work being `q . k` and `p . v` for every visible
/// key; the tensor-core kernel's lines also against the day's tensor-core peak), decode of one row
/// at contexts 4,096 and 32,768 and of 16 rows at 4,096 (GB/s of the keys and values read once,
/// against the day's ceiling).
pub(super) fn attention_fast_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let blocks = 2049;
    let pool = Pool::random(gpu, 80, blocks)?;
    let s = gpu.stream();
    let ceiling = ceiling_gb_s(gpu)?;
    let peak = mma_probe::measure_peak(gpu).map_err(text)?.tflop_s;
    let prefill = AttentionPrefillKernels::load(gpu.context()).map_err(text)?;
    let prefill_mma = AttentionPrefillMmaKernels::load(gpu.context()).map_err(text)?;
    for rows in [1207usize, 4000, 16_384] {
        let launch = Launch::of(&[Request::new(1000, 0, rows, blocks)]);
        let paged = paged_of(gpu, &launch, blocks)?;
        let all: Vec<u32> = (0..rows as u32).collect();
        let set = PrefillRows::new(s, &all, &launch.seq).map_err(text)?;
        let q = upload(gpu, &launch.q)?;
        let mut out = zeroed(gpu, launch.q.len())?;
        let keys_seen: u64 = (1..=rows as u64).sum();
        let flops = 2 * 2 * (HEADS * HEAD_DIM) as u64 * keys_seen;
        let bytes = 2 * 2 * (rows * SLOT) as u64;
        let what = format!("attention_prefill_mma_flash {rows} rows from 0");
        let micros = time_median(gpu, &what, &mut || {
            prefill_mma.attention(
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
                &mut out,
            )
        })?;
        let tflop_s = flops as f64 / (micros * 1e-6) / 1e12;
        println!(
            "{}, {:.1}% of the tensor-core peak ({peak:.1} TFLOP/s)",
            bench_line(&what, micros, bytes, flops, ceiling),
            tflop_s / peak * 100.0
        );
        if rows > 4000 {
            // The tiled kernel takes about half a second here: its lines stop at 4,000 rows.
            continue;
        }
        bench(
            gpu,
            &format!("attention_prefill_tiled {rows} rows from 0"),
            bytes,
            flops,
            ceiling,
            &mut || {
                prefill.attention(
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
                    &mut out,
                )?;
                Ok(())
            },
        )?;
    }
    let decode = AttentionDecodeKernels::load(gpu.context()).map_err(text)?;
    for (rows, context) in [(1usize, 4096usize), (1, 32_768), (16, 4096)] {
        let requests: Vec<Request> = (0..rows)
            .map(|i| Request::new(2000 + 10 * i as u64, context - 1, 1, blocks))
            .collect();
        let launch = Launch::of(&requests);
        let paged = paged_of(gpu, &launch, blocks)?;
        let all: Vec<u32> = (0..rows as u32).collect();
        let set = RowSet::new(s, &all, rows).map_err(text)?;
        let q = upload(gpu, &launch.q)?;
        let mut out = zeroed(gpu, launch.q.len())?;
        let mut scratch = decode_scratch(gpu, context)?;
        let bytes = 2 * 2 * (rows * context * SLOT) as u64;
        let flops = 2 * 2 * (rows * context * HEADS * HEAD_DIM) as u64;
        bench(
            gpu,
            &format!("attention_decode {rows} rows at context {context}"),
            bytes,
            flops,
            ceiling,
            &mut || {
                decode.attention(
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
                    exact_splits(&paged),
                )?;
                Ok(())
            },
        )?;
    }
    Ok(())
}
