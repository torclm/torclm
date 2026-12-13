//! The store into an FP8 pool against the BF16 store, quantized: bound zero.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::kv_fp8::{KvFp8Kernels, KvFp8Mut, ROW};
use torclm_kernels::qk_norm_rope::{QkNormRopeKernels, QkvAt};
use torclm_kernels::rope::RopeRows;
use torclm_reference::ops;

use super::to_host;
use crate::kernels_attention::{HEAD_DIM, HEADS, KV_HEADS, THETA};
use crate::kernels_rows::{EPS, text};
use crate::kit::{random_bf16, splitmix, upload};

/// The pool's slots (more than the 2,048 rows of the largest case).
const SLOTS: usize = 4096;
/// The angle table's positions: the served model's.
const TABLE_POSITIONS: usize = 40_960;

/// The row counts: every decode batch of 1 to 32 rows, the chunks at a 64-row tile's edges, an odd
/// long chunk and a full one (the BF16 store's chain comparison's).
fn row_counts() -> impl Iterator<Item = usize> {
    (1..=32).chain([63, 64, 65, 1207, 2048])
}

/// Positions below the table and distinct slots below [`SLOTS`] for `rows` rows, from `seed`.
fn positions_and_slots(rows: usize, seed: u64) -> (Vec<u32>, Vec<u32>) {
    let mut state = seed;
    let positions = (0..rows)
        .map(|_| (splitmix(&mut state) % TABLE_POSITIONS as u64) as u32)
        .collect();
    let mut slots: Vec<u32> = (0..SLOTS as u32).collect();
    for i in (1..slots.len()).rev() {
        slots.swap(i, (splitmix(&mut state) % (i as u64 + 1)) as usize);
    }
    slots.truncate(rows);
    (positions, slots)
}

/// What one comparison shares: the kernels, the norm weights and the angle table.
struct Setup {
    qk: QkNormRopeKernels,
    kv: KvFp8Kernels,
    q_w: DeviceBuffer<Bf16>,
    k_w: DeviceBuffer<Bf16>,
    table: DeviceBuffer<Bf16>,
}

/// One launch of both stores on the same rows: the BF16 store into BF16 caches of random
/// contents, the FP8 store into an FP8 pool of random bytes; then the queries, and every row of
/// the pool against `kv_fp8_quantize` of the BF16 caches (a written slot) or its first bytes (a
/// slot no row wrote). `heads` are the query and key heads of a row, `in_range` false lets rows
/// outside the table or the pool through to the kernels (which must write nothing for them).
fn compare(
    gpu: &Gpu,
    setup: &Setup,
    what: &str,
    (heads, kv_heads): (usize, usize),
    (positions, slots): (&[u32], &[u32]),
    in_range: bool,
    seed: u64,
) -> Result<(), String> {
    let s = gpu.stream();
    let n = positions.len();
    let at = QkvAt::fused(heads * HEAD_DIM, kv_heads * HEAD_DIM);
    let mut qkv = random_bf16(seed, n * at.stride, 4.0);
    if n >= 17 {
        // A token whose query, key and value heads are all zero (the rows' amax is 0, their scale
        // 1), and one of large values.
        qkv[3 * at.stride..4 * at.stride].fill(0.0);
        let large = random_bf16(seed + 1, at.stride, 3.0e4);
        qkv[5 * at.stride..6 * at.stride].copy_from_slice(&large);
    }
    let qkv = upload(gpu, &qkv)?;
    let rows = if in_range {
        RopeRows::new(s, positions, slots, TABLE_POSITIONS, SLOTS)
    } else {
        RopeRows::new_allowing_out_of_range(s, positions, slots, TABLE_POSITIONS, SLOTS)
    }
    .map_err(text)?;
    let pool_rows = SLOTS * kv_heads;
    let start_q = random_bf16(seed + 2, n * heads * HEAD_DIM, 4.0);
    let bf16_cache = |k| upload(gpu, &random_bf16(seed + k, pool_rows * ROW, 4.0));
    let (mut k_cache, mut v_cache) = (bf16_cache(3)?, bf16_cache(4)?);
    let mut state = seed ^ 0xf8;
    let start_codes: Vec<u8> = (0..pool_rows * ROW)
        .map(|_| splitmix(&mut state) as u8)
        .collect();
    let start_scales: Vec<f32> = (0..pool_rows)
        .map(|_| f32::from_bits(0x3c00_0000 | (splitmix(&mut state) as u32 & 0x007f_ffff)))
        .collect();
    let device = |host: &[u8]| DeviceBuffer::from_host(s, host).map_err(text);
    let device_f32 = |host: &[f32]| DeviceBuffer::from_host(s, host).map_err(text);
    let (mut k, mut v) = (device(&start_codes)?, device(&start_codes)?);
    let (mut k_scales, mut v_scales) = (device_f32(&start_scales)?, device_f32(&start_scales)?);
    let (mut q_bf16, mut q_fp8) = (upload(gpu, &start_q)?, upload(gpu, &start_q)?);
    s.synchronize().map_err(text)?;
    let dims = (heads, kv_heads, HEAD_DIM);
    let weights = (&setup.q_w, &setup.k_w);
    setup
        .qk
        .norm_rope_and_store(
            s,
            (&qkv, at),
            weights,
            &rows,
            &setup.table,
            n,
            dims,
            EPS,
            &mut q_bf16,
            &mut k_cache,
            &mut v_cache,
        )
        .map_err(text)?;
    let pool = KvFp8Mut {
        k: &mut k,
        k_scales: &mut k_scales,
        v: &mut v,
        v_scales: &mut v_scales,
    };
    setup
        .qk
        .norm_rope_and_store_fp8(
            s,
            (&qkv, at),
            weights,
            &rows,
            &setup.table,
            n,
            dims,
            EPS,
            &mut q_fp8,
            pool,
        )
        .map_err(text)?;
    let (q_want, q_got) = (to_host(gpu, &q_bf16)?, to_host(gpu, &q_fp8)?);
    if let Some(i) = (0..q_want.len()).find(|&i| q_want[i].to_bits() != q_got[i].to_bits()) {
        return Err(format!(
            "qk_norm_rope_store_fp8, {what}: query value {i} has bits {:#06x}, the BF16 store's \
             {:#06x}",
            q_got[i].to_bits(),
            q_want[i].to_bits()
        ));
    }
    let written: Vec<bool> = {
        let mut w = vec![false; SLOTS];
        for (&p, &slot) in positions.iter().zip(slots) {
            if (p as usize) < TABLE_POSITIONS && (slot as usize) < SLOTS {
                w[slot as usize] = true;
            }
        }
        w
    };
    for (name, cache, codes, scales) in [
        ("key", &k_cache, &k, &k_scales),
        ("value", &v_cache, &v, &v_scales),
    ] {
        let mut want_codes = DeviceBuffer::<u8>::zeroed(s, pool_rows * ROW).map_err(text)?;
        let mut want_scales = DeviceBuffer::<f32>::zeroed(s, pool_rows).map_err(text)?;
        setup
            .kv
            .quantize(s, cache, pool_rows, &mut want_codes, &mut want_scales)
            .map_err(text)?;
        let (want_codes, want_scales) = (to_host(gpu, &want_codes)?, to_host(gpu, &want_scales)?);
        let (got_codes, got_scales) = (to_host(gpu, codes)?, to_host(gpu, scales)?);
        for row in 0..pool_rows {
            let slot = row / kv_heads;
            let (codes_want, scale_want) = if written[slot] {
                (&want_codes[row * ROW..][..ROW], want_scales[row])
            } else {
                (&start_codes[row * ROW..][..ROW], start_scales[row])
            };
            let kind = if written[slot] {
                "kv_fp8_quantize of the BF16 store's row"
            } else {
                "its first bytes (no row writes this slot)"
            };
            if got_scales[row].to_bits() != scale_want.to_bits() {
                return Err(format!(
                    "qk_norm_rope_store_fp8, {what}: {name} scale of slot {slot}, head {}: bits \
                     {:#010x}, {kind} {:#010x}",
                    row % kv_heads,
                    got_scales[row].to_bits(),
                    scale_want.to_bits()
                ));
            }
            let got = &got_codes[row * ROW..][..ROW];
            if let Some(i) = (0..ROW).find(|&i| got[i] != codes_want[i]) {
                return Err(format!(
                    "qk_norm_rope_store_fp8, {what}: {name} code {i} of slot {slot}, head {}: \
                     {:#04x}, {kind} {:#04x}",
                    row % kv_heads,
                    got[i],
                    codes_want[i]
                ));
            }
        }
    }
    Ok(())
}

/// On paged slots, every row count of the BF16 store's chain comparison, at 32 + 8 heads a row and
/// at 2 + 1 and 5 + 1 (idle warps in the last block): the FP8 store's queries equal the BF16
/// store's, every row it writes equals `kv_fp8_quantize` of the BF16 store's row (codes and scale
/// bits), and every other slot keeps its bytes; a row past the table or the pool writes nothing.
pub(super) fn qk_norm_rope_store_fp8_equals_quantized_bf16(
    gpu: &Gpu,
    _scratch: &Path,
) -> Result<(), String> {
    let positions: Vec<usize> = (0..TABLE_POSITIONS).collect();
    let setup = Setup {
        qk: QkNormRopeKernels::load(gpu.context()).map_err(text)?,
        kv: KvFp8Kernels::load(gpu.context()).map_err(text)?,
        q_w: upload(gpu, &random_bf16(800, HEAD_DIM, 2.0))?,
        k_w: upload(gpu, &random_bf16(801, HEAD_DIM, 2.0))?,
        table: upload(gpu, &ops::rope_table(HEAD_DIM, THETA, &positions))?,
    };
    for heads in [(HEADS, KV_HEADS), (2, 1), (5, 1)] {
        for n in row_counts() {
            let (p, slots) = positions_and_slots(n, 810 + n as u64);
            let what = format!("{} + {} heads, {n} rows", heads.0, heads.1);
            compare(
                gpu,
                &setup,
                &what,
                heads,
                (&p, &slots),
                true,
                820 + n as u64,
            )?;
        }
    }
    let (mut p, mut slots) = positions_and_slots(5, 830);
    p[1] = TABLE_POSITIONS as u32;
    slots[3] = SLOTS as u32;
    compare(
        gpu,
        &setup,
        "rows past the table and the pool",
        (HEADS, KV_HEADS),
        (&p, &slots),
        false,
        840,
    )?;
    println!(
        "INFO qk_norm_rope_store_fp8: queries and every pool row bit-identical to the BF16 store \
         quantized by kv_fp8_quantize (unwritten slots untouched) at 1 to 32, 63, 64, 65, 1207 \
         and 2048 rows, 32 + 8, 2 + 1 and 5 + 1 heads"
    );
    Ok(())
}
