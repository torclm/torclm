//! `kv_fp8_refuses_bad_shapes`: what the FP8 KV launchers refuse, with nothing launched; and the
//! rows the decode kernel must ignore (bad tables) write nothing, as in the BF16 kernel.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{Arena, Gpu, Region, RegionView};
use torclm_kernels::Bf16;
use torclm_kernels::attention_decode::AttentionDecodeKernels;
use torclm_kernels::kv_fp8::{KvFp8, KvFp8Kernels, KvFp8Mut, ROW};
use torclm_kernels::paged::{BLOCK_SIZE, PagedRows, RowSet};
use torclm_kernels::qk_norm_rope::{QkNormRopeKernels, QkvAt};
use torclm_kernels::rope::RopeRows;

use super::{Fp8Pool, varied_pool};
use crate::kernels_attention::{HEAD_DIM, HEADS, KV_HEADS, table_matrix};
use crate::kernels_attention_fast::{Request, decode_scratch, exact_splits, random_table};
use crate::kernels_fused_rows::refused;
use crate::kernels_rows::{EPS, text, zeroed};
use crate::kit::{download, random_bf16, upload};

/// Every refusal, then a valid launch of each launcher, then the ignored rows.
pub(super) fn kv_fp8_refuses_bad_shapes(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let arena = Arena::new(gpu, 1 << 20).map_err(text)?;
    rows(gpu, &arena)?;
    store(gpu)?;
    decode(gpu, &arena)?;
    ignored_rows(gpu)
}

fn codes(gpu: &Gpu, n: usize) -> Result<DeviceBuffer<u8>, String> {
    DeviceBuffer::<u8>::zeroed(gpu.stream(), n).map_err(text)
}

fn scales(gpu: &Gpu, n: usize) -> Result<DeviceBuffer<f32>, String> {
    DeviceBuffer::from_host(gpu.stream(), &vec![1.0f32; n]).map_err(text)
}

/// `bytes` bytes of the arena at `offset`, as codes to read (a view of the arena cannot be written
/// through, so the refusals of codes to write off a 16-byte boundary are `check_pool`'s unit tests).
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

/// `kv_fp8_quantize` and `kv_fp8_dequantize` over 2 rows: a short `x`, codes, scales or output, an
/// `x` 2 bytes and codes to read 4 bytes past a 16-byte boundary, rows whose size overflows.
fn rows(gpu: &Gpu, arena: &Arena) -> Result<(), String> {
    let kernels = KvFp8Kernels::load(gpu.context()).map_err(text)?;
    let s = gpu.stream();
    let (x, short_x) = (
        upload(gpu, &random_bf16(1, 2 * ROW, 1.0))?,
        zeroed(gpu, 2 * ROW - 1)?,
    );
    let x_off = arena
        .view_as::<Bf16>(
            gpu,
            &Region {
                offset: 4096 + 2,
                bytes: 4 * ROW as u64,
            },
        )
        .map_err(text)?;
    let (mut c, mut short_c) = (codes(gpu, 2 * ROW)?, codes(gpu, 2 * ROW - 1)?);
    let c_off = codes_at(gpu, arena, 8192 + 4, 2 * ROW)?;
    let (mut sc, mut short_sc) = (scales(gpu, 2)?, scales(gpu, 1)?);
    let (mut out, mut short_out) = (zeroed(gpu, 2 * ROW)?, zeroed(gpu, 2 * ROW - 1)?);
    let q = |name: &str| format!("kv_fp8_quantize, {name}");
    refused(&q("x too short"), || {
        kernels.quantize(s, &short_x, 2, &mut c, &mut sc)
    })?;
    refused(&q("codes too short"), || {
        kernels.quantize(s, &x, 2, &mut short_c, &mut sc)
    })?;
    refused(&q("scales too short"), || {
        kernels.quantize(s, &x, 2, &mut c, &mut short_sc)
    })?;
    refused(&q("x misaligned"), || {
        kernels.quantize(s, &x_off, 2, &mut c, &mut sc)
    })?;
    refused(&q("rows overflowing"), || {
        kernels.quantize(s, &x, usize::MAX / 64, &mut c, &mut sc)
    })?;
    let d = |name: &str| format!("kv_fp8_dequantize, {name}");
    refused(&d("codes too short"), || {
        kernels.dequantize(s, &short_c, &sc, 2, &mut out)
    })?;
    refused(&d("scales too short"), || {
        kernels.dequantize(s, &c, &short_sc, 2, &mut out)
    })?;
    refused(&d("out too short"), || {
        kernels.dequantize(s, &c, &sc, 2, &mut short_out)
    })?;
    refused(&d("codes misaligned"), || {
        kernels.dequantize(s, &c_off, &sc, 2, &mut out)
    })?;
    kernels
        .quantize(s, &x, 2, &mut c, &mut sc)
        .map_err(|e| format!("kv_fp8_quantize, a valid launch was refused: {e}"))?;
    kernels
        .dequantize(s, &c, &sc, 2, &mut out)
        .map_err(|e| format!("kv_fp8_dequantize, a valid launch was refused: {e}"))?;
    s.synchronize().map_err(text)
}

/// `qk_norm_rope_store_fp8` with 2 rows of 2 query heads and 1 key head, a pool of 4 slots and a
/// table of 8 positions: head size 64, a NaN `eps`, rows other than the RoPE rows, key or value
/// codes one byte short or one row long, key or value scales one short or one long.
fn store(gpu: &Gpu) -> Result<(), String> {
    let kernels = QkNormRopeKernels::load(gpu.context()).map_err(text)?;
    let s = gpu.stream();
    let qkv = upload(gpu, &random_bf16(2, 2 * 512, 1.0))?;
    let w = upload(gpu, &random_bf16(3, HEAD_DIM, 1.0))?;
    let table = upload(gpu, &random_bf16(4, 8 * HEAD_DIM, 1.0))?;
    let rows = RopeRows::new(s, &[0, 7], &[0, 3], 8, 4).map_err(text)?;
    let at = QkvAt::fused(256, 128);
    let mut q_out = zeroed(gpu, 2 * 256)?;
    let pool_bytes = 4 * ROW;
    let (mut k, mut v) = (codes(gpu, pool_bytes)?, codes(gpu, pool_bytes)?);
    let (mut ks, mut vs) = (scales(gpu, 4)?, scales(gpu, 4)?);
    let (mut short, mut long) = (codes(gpu, pool_bytes - 1)?, codes(gpu, pool_bytes + ROW)?);
    let mut v_short = codes(gpu, pool_bytes - 1)?;
    let (mut short_s, mut long_s) = (scales(gpu, 3)?, scales(gpu, 5)?);
    /// Which pool buffer a case replaces.
    #[derive(Clone, Copy, PartialEq)]
    enum Swap {
        None,
        KShort,
        KLong,
        VShort,
        KScalesShort,
        VScalesLong,
    }
    let mut launch = |swap: Swap, dims: (usize, usize, usize), eps: f32, n: usize| {
        let pool = KvFp8Mut {
            k: match swap {
                Swap::KShort => &mut short,
                Swap::KLong => &mut long,
                _ => &mut k,
            },
            k_scales: if swap == Swap::KScalesShort {
                &mut short_s
            } else {
                &mut ks
            },
            v: if swap == Swap::VShort {
                &mut v_short
            } else {
                &mut v
            },
            v_scales: if swap == Swap::VScalesLong {
                &mut long_s
            } else {
                &mut vs
            },
        };
        kernels.norm_rope_and_store_fp8(
            s,
            (&qkv, at),
            (&w, &w),
            &rows,
            &table,
            n,
            dims,
            eps,
            &mut q_out,
            pool,
        )
    };
    let good = (2, 1, HEAD_DIM);
    let cases = [
        ("head size 64", Swap::None, (2, 1, 64), EPS, 2),
        ("eps NaN", Swap::None, good, f32::NAN, 2),
        ("rows other than the RoPE rows", Swap::None, good, EPS, 1),
        ("key codes one byte short", Swap::KShort, good, EPS, 2),
        ("key codes one row long", Swap::KLong, good, EPS, 2),
        ("value codes one byte short", Swap::VShort, good, EPS, 2),
        ("key scales one short", Swap::KScalesShort, good, EPS, 2),
        ("value scales one long", Swap::VScalesLong, good, EPS, 2),
    ];
    for (what, swap, dims, eps, n) in cases {
        refused(&format!("qk_norm_rope_store_fp8, {what}"), || {
            launch(swap, dims, eps, n)
        })?;
    }
    launch(Swap::None, good, EPS, 2)
        .map_err(|e| format!("qk_norm_rope_store_fp8, a valid launch was refused: {e}"))?;
    s.synchronize().map_err(text)
}

/// `attention_fp8` with 2 rows of 2 heads, 1 key/value head and a pool of one block (16 slots):
/// head size 64, heads not a multiple of the key/value heads, no heads, a NaN scale, a short `q`
/// or output, a row set of another launch, codes one byte short or one block long, scales one
/// short or one block long, key or value codes 4 bytes past a 16-byte boundary, a short scratch.
fn decode(gpu: &Gpu, arena: &Arena) -> Result<(), String> {
    let kernels = AttentionDecodeKernels::load(gpu.context()).map_err(text)?;
    let s = gpu.stream();
    let q = upload(gpu, &random_bf16(5, 2 * 2 * HEAD_DIM, 1.0))?;
    let short_q = zeroed(gpu, HEAD_DIM)?;
    let paged = PagedRows::new(s, &[0, 1], &[0, 0], &[0], 1, 1).map_err(text)?;
    let set = RowSet::new(s, &[0, 1], 2).map_err(text)?;
    let other_set = RowSet::new(s, &[0, 1], 3).map_err(text)?;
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
    let mut scratch = decode_scratch(gpu, 16)?;
    let mut short_scratch = DeviceBuffer::<f32>::zeroed(s, 16).map_err(text)?;
    let pool = |k, ks, v, vs| KvFp8 {
        k,
        k_scales: ks,
        v,
        v_scales: vs,
    };
    let good_pool = pool(&k, &ks, &v, &vs);
    type Shape = (usize, usize, usize, f32);
    let good: Shape = (2, 1, HEAD_DIM, 0.5);
    /// What, `q`, the pool, the row set, the shape, a short output, a short scratch.
    type Case<'a> = (
        &'a str,
        &'a DeviceBuffer<Bf16>,
        KvFp8<'a>,
        &'a RowSet,
        Shape,
        bool,
        bool,
    );
    let cases: [Case; 15] = [
        (
            "head size 64",
            &q,
            good_pool,
            &set,
            (2, 1, 64, 0.5),
            false,
            false,
        ),
        (
            "heads not a multiple",
            &q,
            good_pool,
            &set,
            (3, 2, HEAD_DIM, 0.5),
            false,
            false,
        ),
        (
            "no heads",
            &q,
            good_pool,
            &set,
            (0, 1, HEAD_DIM, 0.5),
            false,
            false,
        ),
        (
            "NaN scale",
            &q,
            good_pool,
            &set,
            (2, 1, HEAD_DIM, f32::NAN),
            false,
            false,
        ),
        ("q too short", &short_q, good_pool, &set, good, false, false),
        ("output too short", &q, good_pool, &set, good, true, false),
        (
            "a row set of another launch",
            &q,
            good_pool,
            &other_set,
            good,
            false,
            false,
        ),
        (
            "key codes one byte short",
            &q,
            pool(&short, &ks, &v, &vs),
            &set,
            good,
            false,
            false,
        ),
        (
            "value codes one block long",
            &q,
            pool(&k, &ks, &long, &vs),
            &set,
            good,
            false,
            false,
        ),
        (
            "key scales one short",
            &q,
            pool(&k, &short_s, &v, &vs),
            &set,
            good,
            false,
            false,
        ),
        (
            "value scales one block long",
            &q,
            pool(&k, &ks, &v, &long_s),
            &set,
            good,
            false,
            false,
        ),
        (
            "key codes misaligned",
            &q,
            pool(k_off.buffer(), &ks, &v, &vs),
            &set,
            good,
            false,
            false,
        ),
        (
            "value codes misaligned",
            &q,
            pool(&k, &ks, v_off.buffer(), &vs),
            &set,
            good,
            false,
            false,
        ),
        ("scratch too short", &q, good_pool, &set, good, false, true),
        ("a valid launch", &q, good_pool, &set, good, false, false),
    ];
    let splits = exact_splits(&paged);
    for (what, q, cache, rows, (heads, kv, hd, sc), short_o, short_s) in cases {
        let out = if short_o { &mut short_out } else { &mut out };
        let scratch = if short_s {
            &mut short_scratch
        } else {
            &mut scratch
        };
        let mut call = || {
            kernels.attention_fp8(
                s, q, cache, &paged, rows, heads, kv, hd, sc, scratch, out, splits,
            )
        };
        if what == "a valid launch" {
            call().map_err(|e| format!("attention_decode_fp8, a valid launch was refused: {e}"))?;
        } else {
            refused(&format!("attention_decode_fp8, {what}"), &mut call)?;
        }
    }
    s.synchronize().map_err(text)
}

/// Rows the kernel must ignore write nothing and the rows beside them are right, as in the BF16
/// kernel: a row whose table has an entry outside the pool, a row whose sequence has no table and a
/// row past its table's width, between two good rows. The FP8 output equals the BF16 kernel's
/// over the dequantized pool on the same rows, every bit, the ignored rows keeping a marker.
fn ignored_rows(gpu: &Gpu) -> Result<(), String> {
    let blocks = 64;
    let kernels = KvFp8Kernels::load(gpu.context()).map_err(text)?;
    let fp8 = {
        let bf16 = varied_pool(gpu, 90, blocks)?;
        Fp8Pool::quantized(gpu, &kernels, blocks, (&bf16.k_device, &bf16.v_device))?
    };
    let read = fp8.dequantized(gpu, &kernels)?;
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
    let set = RowSet::new(s, &all, positions.len()).map_err(text)?;
    let decode = AttentionDecodeKernels::load(gpu.context()).map_err(text)?;
    let mut scratch = decode_scratch(gpu, paged.positions_end())?;
    let (mut want, mut got) = (upload(gpu, &marker)?, upload(gpu, &marker)?);
    decode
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
            &mut scratch,
            &mut want,
            exact_splits(&paged),
        )
        .map_err(text)?;
    decode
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
            &mut scratch,
            &mut got,
            exact_splits(&paged),
        )
        .map_err(text)?;
    let (want, got) = (download(gpu, &want)?, download(gpu, &got)?);
    if let Some(i) = (0..want.len()).find(|&i| want[i].to_bits() != got[i].to_bits()) {
        return Err(format!(
            "attention_decode_fp8 with bad tables: value {i} (row {}) is {}, the BF16 kernel's {}",
            i / row,
            got[i],
            want[i]
        ));
    }
    if got[2 * row..] != marker[2 * row..] {
        return Err("attention_decode_fp8 with bad tables: an ignored row was written".to_string());
    }
    Ok(())
}
