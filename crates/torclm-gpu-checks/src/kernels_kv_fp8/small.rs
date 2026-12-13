//! `kv_fp8_small`: the reduced case the sanitizer runs, each of the four kernels on a few rows,
//! with the checks' comparisons: the row roundings against the CPU, the store against the BF16
//! store quantized, the decode attention against the BF16 kernel on the dequantized pool.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::kv_fp8::{KvFp8Kernels, KvFp8Mut, ROW};
use torclm_kernels::qk_norm_rope::{QkNormRopeKernels, QkvAt};
use torclm_kernels::rope::RopeRows;
use torclm_reference::fp8_rows::{bf16_to_f32, quantize_row};
use torclm_reference::ops;

use super::{Fp8Pool, run_fp8, to_host, varied_pool};
use crate::kernels_attention::{HEAD_DIM, HEADS, KV_HEADS, THETA};
use crate::kernels_attention_fast::{Kind, Launch, Request, first_difference, run};
use crate::kernels_rows::{EPS, text, zeroed};
use crate::kit::{random_bf16, upload};

pub(super) fn kv_fp8_small(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let s = gpu.stream();
    let kv = KvFp8Kernels::load(gpu.context()).map_err(text)?;
    // A pool of 80 blocks, quantized; its rows against the CPU rounding.
    let blocks = 80;
    let bf16 = varied_pool(gpu, 100, blocks)?;
    let fp8 = Fp8Pool::quantized(gpu, &kv, blocks, (&bf16.k_device, &bf16.v_device))?;
    for (x, codes, scales) in [
        (&bf16.k, &fp8.k, &fp8.k_scales),
        (&bf16.v, &fp8.v, &fp8.v_scales),
    ] {
        for (r, row) in x.chunks(ROW).enumerate() {
            let widened: Vec<f32> = row.iter().map(|&v| v as f32).collect();
            let (want, scale) = quantize_row(&widened);
            if scale.to_bits() != scales[r].to_bits() || want[..] != codes[r * ROW..][..ROW] {
                return Err(format!(
                    "kv_fp8_small: row {r} is not the CPU's quantization"
                ));
            }
        }
    }
    let read = fp8.dequantized(gpu, &kv)?;
    // Decode rows at 1, 17, 600 and 1,100 in one launch, then the row at 600 alone.
    let requests: Vec<Request> = [1usize, 17, 600, 1100]
        .iter()
        .enumerate()
        .map(|(i, &c)| Request::new(110 + 10 * i as u64, c - 1, 1, blocks))
        .collect();
    for launch in [Launch::of(&requests), Launch::of(&requests[2..3])] {
        let want = run(gpu, Kind::Decode, &read, &launch, None, None)?;
        let got = run_fp8(gpu, &fp8, &launch, None, None)?;
        if let Some(diff) = first_difference(&want, &got) {
            return Err(format!(
                "kv_fp8_small, decode of {} rows: {diff}",
                launch.rows()
            ));
        }
    }
    // The store: 5 rows into a pool of 64 slots, against the BF16 store quantized.
    let (n, slots, positions) = (5usize, 64usize, 64usize);
    let qk = QkNormRopeKernels::load(gpu.context()).map_err(text)?;
    let at = QkvAt::fused(HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    let qkv = upload(gpu, &random_bf16(120, n * at.stride, 4.0))?;
    let w = upload(gpu, &random_bf16(121, HEAD_DIM, 2.0))?;
    let all: Vec<usize> = (0..positions).collect();
    let table = upload(gpu, &ops::rope_table(HEAD_DIM, THETA, &all))?;
    let rows = RopeRows::new(
        s,
        &[0, 9, 33, 34, 63],
        &[7, 0, 63, 12, 40],
        positions,
        slots,
    )
    .map_err(text)?;
    let pool_rows = slots * KV_HEADS;
    let (mut q_a, mut q_b) = (
        zeroed(gpu, n * HEADS * HEAD_DIM)?,
        zeroed(gpu, n * HEADS * HEAD_DIM)?,
    );
    let (mut kb, mut vb) = (zeroed(gpu, pool_rows * ROW)?, zeroed(gpu, pool_rows * ROW)?);
    let codes = || DeviceBuffer::<u8>::zeroed(s, pool_rows * ROW).map_err(text);
    // Scales of 1 and zero codes: an unwritten row is the quantization of a zero BF16 row.
    let scales = || DeviceBuffer::from_host(s, &vec![1.0f32; pool_rows]).map_err(text);
    let (mut k, mut ks, mut v, mut vs) = (codes()?, scales()?, codes()?, scales()?);
    let dims = (HEADS, KV_HEADS, HEAD_DIM);
    qk.norm_rope_and_store(
        s,
        (&qkv, at),
        (&w, &w),
        &rows,
        &table,
        n,
        dims,
        EPS,
        &mut q_a,
        &mut kb,
        &mut vb,
    )
    .map_err(text)?;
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
        &mut q_b,
        pool,
    )
    .map_err(text)?;
    let (qa, qb) = (to_host(gpu, &q_a)?, to_host(gpu, &q_b)?);
    if qa.iter().zip(&qb).any(|(a, b)| a.to_bits() != b.to_bits()) {
        return Err("kv_fp8_small: the FP8 store's queries differ from the BF16 store's".into());
    }
    for (cache, codes, scales) in [(&kb, &k, &ks), (&vb, &v, &vs)] {
        let x = to_host(gpu, cache)?;
        let (got_codes, got_scales) = (to_host(gpu, codes)?, to_host(gpu, scales)?);
        for (r, row) in x.chunks(ROW).enumerate() {
            let widened: Vec<f32> = row.iter().map(|b| bf16_to_f32(b.to_bits())).collect();
            let (want, scale) = quantize_row(&widened);
            if scale.to_bits() != got_scales[r].to_bits() || want[..] != got_codes[r * ROW..][..ROW]
            {
                return Err(format!(
                    "kv_fp8_small: stored row {r} is not the BF16 row quantized"
                ));
            }
        }
    }
    Ok(())
}
