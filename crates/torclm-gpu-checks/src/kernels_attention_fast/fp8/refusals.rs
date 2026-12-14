//! `attention_prefill_mma_fp8_refuses_bad_shapes`: what the FP8 prompt attention's launcher
//! refuses, with nothing launched; the rows the kernel must ignore (bad tables) write nothing, as
//! in the BF16 kernel; and the block's refusal of an FP8 pool's prompt rows under
//! `attention_p=f32`.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Arena, Gpu, Region, RegionView};
use torclm_kernels::Bf16;
use torclm_kernels::attention_prefill::PrefillRows;
use torclm_kernels::attention_prefill_mma::AttentionPrefillMmaKernels;
use torclm_kernels::kv_fp8::{KvFp8, ROW};
use torclm_kernels::paged::{BLOCK_SIZE, PagedRows};

use super::{block, pools};
use crate::kernels_attention::{HEAD_DIM, HEADS, KV_HEADS, table_matrix};
use crate::kernels_attention_fast::{Request, random_table};
use crate::kernels_fused_rows::refused;
use crate::kernels_rows::{text, zeroed};
use crate::kit::{download, random_bf16, upload};

/// Every refusal, then a valid launch, then the ignored rows, then the block's refusal.
pub(super) fn attention_prefill_mma_fp8_refuses_bad_shapes(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    let arena = Arena::new(gpu, 1 << 20).map_err(text)?;
    launcher(gpu, &arena)?;
    ignored_rows(gpu)?;
    block::f32_prompt_rows_refused(gpu)
}

fn codes(gpu: &Gpu, n: usize) -> Result<DeviceBuffer<u8>, String> {
    DeviceBuffer::<u8>::zeroed(gpu.stream(), n).map_err(text)
}

fn scales(gpu: &Gpu, n: usize) -> Result<DeviceBuffer<f32>, String> {
    DeviceBuffer::from_host(gpu.stream(), &vec![1.0f32; n]).map_err(text)
}

/// `bytes` bytes of the arena at `offset`, as codes to read.
fn codes_at<'a>(
    gpu: &Gpu,
    arena: &'a Arena,
    offset: u64,
    bytes: usize,
) -> Result<RegionView<'a, u8>, String> {
    arena
        .view_as::<u8>(
            gpu,
            &Region {
                offset,
                bytes: bytes as u64,
            },
        )
        .map_err(text)
}

/// `attention_fp8` with 2 prompt rows of 2 heads, 1 key/value head and a pool of one block (16
/// slots): head size 64, heads not a multiple of the key/value heads, no heads, a NaN scale, a
/// short `q` or output, a row set of another launch, key or value codes one byte short or one
/// block long, key or value scales one short or one block long (each side of the pool, 0.4.0
/// K7), key or value codes 4 bytes past a 16-byte boundary; then a valid launch.
fn launcher(gpu: &Gpu, arena: &Arena) -> Result<(), String> {
    let kernels = AttentionPrefillMmaKernels::load(gpu.context()).map_err(text)?;
    let s = gpu.stream();
    let q = upload(gpu, &random_bf16(5, 2 * 2 * HEAD_DIM, 1.0))?;
    let short_q = zeroed(gpu, HEAD_DIM)?;
    let paged = PagedRows::new(s, &[0, 1], &[0, 0], &[0], 1, 1).map_err(text)?;
    let set = PrefillRows::new(s, &[0, 1], &[0, 0]).map_err(text)?;
    let other_set = PrefillRows::new(s, &[0, 1], &[0, 0, 0]).map_err(text)?;
    let pool_bytes = BLOCK_SIZE * ROW;
    let (k, v) = (codes(gpu, pool_bytes)?, codes(gpu, pool_bytes)?);
    let (ks, vs) = (scales(gpu, BLOCK_SIZE)?, scales(gpu, BLOCK_SIZE)?);
    let (short, long) = (codes(gpu, pool_bytes - 1)?, codes(gpu, 2 * pool_bytes)?);
    let (short_s, long_s) = (scales(gpu, BLOCK_SIZE - 1)?, scales(gpu, 2 * BLOCK_SIZE)?);
    let (k_off, v_off) = (
        codes_at(gpu, arena, 32_768 + 4, pool_bytes)?,
        codes_at(gpu, arena, 65_536 + 4, pool_bytes)?,
    );
    let (mut out, mut short_out) = (zeroed(gpu, 2 * 2 * HEAD_DIM)?, zeroed(gpu, HEAD_DIM)?);
    let pool = |k, ks, v, vs| KvFp8 {
        k,
        k_scales: ks,
        v,
        v_scales: vs,
    };
    let good_pool = pool(&k, &ks, &v, &vs);
    type Shape = (usize, usize, usize, f32);
    let good: Shape = (2, 1, HEAD_DIM, 0.5);
    /// What, `q`, the pool, the row set, the shape, a short output.
    type Case<'a> = (
        &'a str,
        &'a DeviceBuffer<Bf16>,
        KvFp8<'a>,
        &'a PrefillRows,
        Shape,
        bool,
    );
    let cases: [Case; 18] = [
        ("head size 64", &q, good_pool, &set, (2, 1, 64, 0.5), false),
        (
            "heads not a multiple",
            &q,
            good_pool,
            &set,
            (3, 2, HEAD_DIM, 0.5),
            false,
        ),
        (
            "no heads",
            &q,
            good_pool,
            &set,
            (0, 1, HEAD_DIM, 0.5),
            false,
        ),
        (
            "NaN scale",
            &q,
            good_pool,
            &set,
            (2, 1, HEAD_DIM, f32::NAN),
            false,
        ),
        ("q too short", &short_q, good_pool, &set, good, false),
        ("output too short", &q, good_pool, &set, good, true),
        (
            "a row set of another launch",
            &q,
            good_pool,
            &other_set,
            good,
            false,
        ),
        (
            "key codes one byte short",
            &q,
            pool(&short, &ks, &v, &vs),
            &set,
            good,
            false,
        ),
        (
            "value codes one byte short",
            &q,
            pool(&k, &ks, &short, &vs),
            &set,
            good,
            false,
        ),
        (
            "key codes one block long",
            &q,
            pool(&long, &ks, &v, &vs),
            &set,
            good,
            false,
        ),
        (
            "key scales one block long",
            &q,
            pool(&k, &long_s, &v, &vs),
            &set,
            good,
            false,
        ),
        (
            "value codes one block long",
            &q,
            pool(&k, &ks, &long, &vs),
            &set,
            good,
            false,
        ),
        (
            "key scales one short",
            &q,
            pool(&k, &short_s, &v, &vs),
            &set,
            good,
            false,
        ),
        (
            "value scales one block long",
            &q,
            pool(&k, &ks, &v, &long_s),
            &set,
            good,
            false,
        ),
        (
            "key codes misaligned",
            &q,
            pool(k_off.buffer(), &ks, &v, &vs),
            &set,
            good,
            false,
        ),
        (
            "value codes misaligned",
            &q,
            pool(&k, &ks, v_off.buffer(), &vs),
            &set,
            good,
            false,
        ),
        (
            "value scales one short",
            &q,
            pool(&k, &ks, &v, &short_s),
            &set,
            good,
            false,
        ),
        ("a valid launch", &q, good_pool, &set, good, false),
    ];
    for (what, q, cache, rows, (heads, kv, hd, sc), short_o) in cases {
        let out = if short_o { &mut short_out } else { &mut out };
        let mut call = || kernels.attention_fp8(s, q, cache, &paged, rows, heads, kv, hd, sc, out);
        if what == "a valid launch" {
            call().map_err(|e| {
                format!("attention_prefill_mma_fp8, a valid launch was refused: {e}")
            })?;
        } else {
            refused(&format!("attention_prefill_mma_fp8, {what}"), &mut call)?;
        }
    }
    s.synchronize().map_err(text)
}

/// Rows the kernel must ignore write nothing and the rows beside them are right, as in the BF16
/// kernel: a row whose table has an entry outside the pool, a row whose sequence has no table and
/// a row past its table's width, after two good rows. The FP8 output equals the BF16 kernel's over
/// the dequantized pool on the same rows, every bit, the ignored rows keeping a marker.
fn ignored_rows(gpu: &Gpu) -> Result<(), String> {
    let blocks = 64;
    let (fp8, read) = pools(gpu, 95, blocks)?;
    let good = Request::new(800, 20, 2, blocks);
    let mut bad_table = random_table(810, 1, blocks);
    bad_table[0] = blocks as u32;
    let tables = vec![good.table.clone(), bad_table];
    let mut positions = good.positions.clone();
    positions.extend([0, 0, 2 * BLOCK_SIZE as u32]);
    let seq = [0u32, 0, 1, 2, 1];
    let (matrix, width) = table_matrix(&tables);
    let s = gpu.stream();
    let paged = PagedRows::new_allowing_out_of_range(s, &positions, &seq, &matrix, width, blocks)
        .map_err(text)?;
    let row = HEADS * HEAD_DIM;
    let mut q = random_bf16(820, positions.len() * row, 1.0);
    q[..2 * row].copy_from_slice(&good.q);
    let q = upload(gpu, &q)?;
    let marker = random_bf16(830, positions.len() * row, 1.0);
    let all: Vec<u32> = (0..positions.len() as u32).collect();
    let set = PrefillRows::new(s, &all, &seq).map_err(text)?;
    let kernels = AttentionPrefillMmaKernels::load(gpu.context()).map_err(text)?;
    let (mut want, mut got) = (upload(gpu, &marker)?, upload(gpu, &marker)?);
    kernels
        .attention(
            s,
            &q,
            &read.k_device,
            &read.v_device,
            &paged,
            &set,
            HEADS,
            KV_HEADS,
            HEAD_DIM,
            0.5,
            &mut want,
        )
        .map_err(text)?;
    kernels
        .attention_fp8(
            s,
            &q,
            fp8.view(),
            &paged,
            &set,
            HEADS,
            KV_HEADS,
            HEAD_DIM,
            0.5,
            &mut got,
        )
        .map_err(text)?;
    let (want, got) = (download(gpu, &want)?, download(gpu, &got)?);
    if let Some(i) = (0..want.len()).find(|&i| want[i].to_bits() != got[i].to_bits()) {
        return Err(format!(
            "attention_prefill_mma_fp8 with bad tables: value {i} (row {}) is {}, the BF16 \
             kernel's {}",
            i / row,
            got[i],
            want[i]
        ));
    }
    if got[2 * row..] != marker[2 * row..] {
        return Err(
            "attention_prefill_mma_fp8 with bad tables: an ignored row was written".to_string(),
        );
    }
    Ok(())
}
