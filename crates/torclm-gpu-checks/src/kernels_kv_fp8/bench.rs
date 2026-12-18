//! `kv_fp8_bench`: information, never a verdict. The row kernels over 2^20 rows, the FP8 store
//! beside the BF16 one, and the decode attention over an FP8 pool beside the BF16 kernel at
//! contexts of 4,096, 32,768 and 131,072 (GB/s of the pool read once: 132 bytes a row against
//! 256, as a share of the day's ceiling).

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::attention_decode::AttentionDecodeKernels;
use torclm_kernels::kv_fp8::{KvFp8, KvFp8Kernels, KvFp8Mut, ROW, ROW_BYTES};
use torclm_kernels::paged::{BLOCK_SIZE, PagedRows, RowSet};
use torclm_kernels::qk_norm_rope::{QkNormRopeKernels, QkvAt};
use torclm_kernels::rope::RopeRows;
use torclm_reference::ops;

use crate::kernels_attention::{HEAD_DIM, HEADS, KV_HEADS, SLOT, THETA, scale, table_matrix};
use crate::kernels_attention_fast::{Launch, Request, decode_scratch, exact_splits};
use crate::kernels_rows::{EPS, ceiling_gb_s, text, zeroed};
use crate::kit::{bench, bench_line, random_bf16, splitmix, time_median, upload};

/// `n` BF16 values in `(-1, 1)` from `seed`, built from random bits (fast enough for a pool of a
/// hundred million values): a random sign, an exponent from `2^-15` to `2^-1`, a random mantissa.
fn random_bits(seed: u64, n: usize) -> Vec<Bf16> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            let r = splitmix(&mut state);
            let sign = (r as u16 & 1) << 15;
            let exponent = (0x70 + (r >> 8) % 15) as u16;
            Bf16::from_bits(sign | (exponent << 7) | ((r >> 16) as u16 & 0x7f))
        })
        .collect()
}

fn device_bf16(gpu: &Gpu, host: &[Bf16]) -> Result<DeviceBuffer<Bf16>, String> {
    let buffer = DeviceBuffer::from_host(gpu.stream(), host).map_err(text)?;
    gpu.stream().synchronize().map_err(text)?;
    Ok(buffer)
}

pub(super) fn kv_fp8_bench(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let ceiling = ceiling_gb_s(gpu)?;
    let kv = KvFp8Kernels::load(gpu.context()).map_err(text)?;
    let s = gpu.stream();
    // The row kernels: 2^20 rows (128 MiB of codes).
    let rows = 1usize << 20;
    let x = device_bf16(gpu, &random_bits(1, rows * ROW))?;
    let mut codes = DeviceBuffer::<u8>::zeroed(s, rows * ROW).map_err(text)?;
    let mut scales = DeviceBuffer::<f32>::zeroed(s, rows).map_err(text)?;
    let mut out = zeroed(gpu, rows * ROW)?;
    let moved = (rows * (2 * ROW + ROW_BYTES)) as u64;
    bench(
        gpu,
        "kv_fp8_quantize 1048576 rows",
        moved,
        2 * (rows * ROW) as u64,
        ceiling,
        &mut || kv.quantize(s, &x, rows, &mut codes, &mut scales),
    )?;
    bench(
        gpu,
        "kv_fp8_dequantize 1048576 rows",
        moved,
        (rows * ROW) as u64,
        ceiling,
        &mut || kv.dequantize(s, &codes, &scales, rows, &mut out),
    )?;
    drop((x, codes, scales, out));
    store_bench(gpu, ceiling)?;
    decode_bench(gpu, &kv, ceiling)
}

/// The FP8 store over 4,096 rows of 32 + 8 heads, beside the BF16 store on the same rows.
fn store_bench(gpu: &Gpu, ceiling: f64) -> Result<(), String> {
    let (n, slots, positions) = (4096usize, 4096usize, 40_960usize);
    let s = gpu.stream();
    let qk = QkNormRopeKernels::load(gpu.context()).map_err(text)?;
    let at = QkvAt::fused(HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    let qkv = upload(gpu, &random_bf16(10, n * at.stride, 4.0))?;
    let w = upload(gpu, &random_bf16(11, HEAD_DIM, 2.0))?;
    let all: Vec<usize> = (0..positions).collect();
    let table = upload(gpu, &ops::rope_table(HEAD_DIM, THETA, &all))?;
    let mut state = 12u64;
    let p: Vec<u32> = (0..n)
        .map(|_| (splitmix(&mut state) % positions as u64) as u32)
        .collect();
    let slot: Vec<u32> = (0..n as u32).collect();
    let rows = RopeRows::new(s, &p, &slot, positions, slots).map_err(text)?;
    let mut q_out = zeroed(gpu, n * HEADS * HEAD_DIM)?;
    let pool_rows = slots * KV_HEADS;
    let (mut k, mut v) = (
        DeviceBuffer::<u8>::zeroed(s, pool_rows * ROW).map_err(text)?,
        DeviceBuffer::<u8>::zeroed(s, pool_rows * ROW).map_err(text)?,
    );
    let (mut ks, mut vs) = (
        DeviceBuffer::<f32>::zeroed(s, pool_rows).map_err(text)?,
        DeviceBuffer::<f32>::zeroed(s, pool_rows).map_err(text)?,
    );
    let (mut kb, mut vb) = (zeroed(gpu, pool_rows * ROW)?, zeroed(gpu, pool_rows * ROW)?);
    let dims = (HEADS, KV_HEADS, HEAD_DIM);
    let outputs = n * (HEADS + KV_HEADS) * HEAD_DIM;
    let read = 2 * n * at.stride;
    let bytes = (read + 2 * n * HEADS * HEAD_DIM + 2 * n * KV_HEADS * ROW_BYTES) as u64;
    bench(
        gpu,
        "qk_norm_rope_store_fp8 4096 rows of 32 + 8 heads",
        bytes,
        9 * outputs as u64,
        ceiling,
        &mut || {
            let pool = KvFp8Mut {
                k: &mut k,
                k_scales: &mut ks,
                v: &mut v,
                v_scales: &mut vs,
            };
            qk.norm_rope_and_store_fp8(
                s,
                (&qkv, at),
                (&w, &w),
                &rows,
                &table,
                n,
                dims,
                EPS,
                &mut q_out,
                pool,
            )
        },
    )?;
    let micros = time_median(gpu, "qk_norm_rope_store", &mut || {
        qk.norm_rope_and_store(
            s,
            (&qkv, at),
            (&w, &w),
            &rows,
            &table,
            n,
            dims,
            EPS,
            &mut q_out,
            &mut kb,
            &mut vb,
        )
    })?;
    println!("INFO bench qk_norm_rope_store, the same 4096 rows into a BF16 pool: {micros:.1} µs");
    Ok(())
}

/// Decode attention over a pool of 131,088 slots: one row at 4,096, 32,768 and 131,072 positions
/// and 16 rows at 4,096, over the BF16 pool and over the FP8 pool `kv_fp8_quantize` makes of it.
fn decode_bench(gpu: &Gpu, kv: &KvFp8Kernels, ceiling: f64) -> Result<(), String> {
    let blocks = 131_072 / BLOCK_SIZE + 1;
    let s = gpu.stream();
    let values = blocks * BLOCK_SIZE * SLOT;
    let k = device_bf16(gpu, &random_bits(20, values))?;
    let v = device_bf16(gpu, &random_bits(21, values))?;
    let pool_rows = blocks * BLOCK_SIZE * KV_HEADS;
    let mut fp8 = Vec::new();
    for x in [&k, &v] {
        let mut codes = DeviceBuffer::<u8>::zeroed(s, pool_rows * ROW).map_err(text)?;
        let mut scales = DeviceBuffer::<f32>::zeroed(s, pool_rows).map_err(text)?;
        kv.quantize(s, x, pool_rows, &mut codes, &mut scales)
            .map_err(text)?;
        fp8.push((codes, scales));
    }
    let cache = KvFp8 {
        k: &fp8[0].0,
        k_scales: &fp8[0].1,
        v: &fp8[1].0,
        v_scales: &fp8[1].1,
    };
    let decode = AttentionDecodeKernels::load(gpu.context()).map_err(text)?;
    for (rows, context) in [(1usize, 4096usize), (1, 32_768), (1, 131_072), (16, 4096)] {
        let requests: Vec<Request> = (0..rows)
            .map(|i| Request::new(30 + 10 * i as u64, context - 1, 1, blocks))
            .collect();
        let launch = Launch::of(&requests);
        let (matrix, width) = table_matrix(&launch.tables);
        let paged = PagedRows::new(s, &launch.positions, &launch.seq, &matrix, width, blocks)
            .map_err(text)?;
        let all: Vec<u32> = (0..rows as u32).collect();
        let set = RowSet::new(s, &all, rows).map_err(text)?;
        let q = upload(gpu, &launch.q)?;
        let mut out = zeroed(gpu, launch.q.len())?;
        let mut scratch = decode_scratch(gpu, context)?;
        let kv_rows = (rows * context * KV_HEADS * 2) as u64;
        let flops = 2 * 2 * (rows * context * HEADS * HEAD_DIM) as u64;
        let what = format!("attention_decode {rows} rows at context {context}");
        let bf16 = time_median(gpu, &what, &mut || {
            decode.attention(
                s,
                &q,
                &k,
                &v,
                &paged,
                &set,
                HEADS,
                KV_HEADS,
                HEAD_DIM,
                scale(),
                &mut scratch,
                &mut out,
                exact_splits(&paged),
            )
        })?;
        println!(
            "{}",
            bench_line(&what, bf16, kv_rows * 2 * ROW as u64, flops, ceiling)
        );
        let what = format!("attention_decode_fp8 {rows} rows at context {context}");
        let fp8_time = time_median(gpu, &what, &mut || {
            decode.attention_fp8(
                s,
                &q,
                cache,
                &paged,
                &set,
                HEADS,
                KV_HEADS,
                HEAD_DIM,
                scale(),
                &mut scratch,
                &mut out,
                exact_splits(&paged),
            )
        })?;
        println!(
            "{}",
            bench_line(&what, fp8_time, kv_rows * ROW_BYTES as u64, flops, ceiling)
        );
        println!(
            "INFO bench attention_decode_fp8 against attention_decode, {rows} rows at context \
             {context}: {:.2} times the BF16 kernel's time for {:.2} of its bytes",
            fp8_time / bf16,
            ROW_BYTES as f64 / (2 * ROW) as f64
        );
    }
    Ok(())
}
