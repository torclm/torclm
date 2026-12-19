//! The order checks of the attention path: the fused per-head norm, RoPE and KV store (BF16 and
//! FP8 pools), and the decode attention's split kernels (BF16 and FP8 pools) and merge, through
//! the launchers the model calls (`attention` and `attention_fp8` launch the split kernel, then
//! the merge, which reads the split's partial results). Three decode rows; 4 query heads over one
//! key/value head keep the carving small, the pool has 4 blocks and every table cycles through
//! them, so a long context reads few bytes. The split check runs one split (contexts under 512);
//! the merge check three rows past 512 positions, so the merge adds two splits.
//!
//! These launches read index structures (`RopeRows`, `PagedRows`, `RowSet`), uploaded by copies
//! before the launch as a step's are: they run eagerly only (no graph form).

use cuda_core::CudaStream;
use torclm_gpu::{Gpu, GpuError};
use torclm_kernels::attention_decode::{max_splits, scratch_len, split_bucket};
use torclm_kernels::kv_fp8::{KvFp8, KvFp8Mut};
use torclm_kernels::paged::{BLOCK_SIZE, PagedRows, RowSet};
use torclm_kernels::qk_norm_rope::QkvAt;
use torclm_kernels::registry::Kernels;
use torclm_kernels::rope::RopeRows;

use super::{Extra, Fixed, Order, Part, Parts, Setup, check, values, weight};
use crate::checks::Check;
use crate::kernels_rows::text;

const ROWS: usize = 3;
const HEAD_DIM: usize = 128;
const EPS: f32 = 1e-6;

/// The store's heads: the served model's 32 query and 8 key/value heads.
const STORE_HEADS: (usize, usize) = (32, 8);
/// Positions of the store's RoPE table, and slots of its pool.
const TABLE_POSITIONS: usize = 64;
const SLOTS: usize = 16;

/// The attention's heads: 4 query heads over one key/value head.
const HEADS: (usize, usize) = (4, 1);
/// Blocks of the attention's pool.
const POOL_BLOCKS: usize = 4;
/// The positions the scratch is sized for: 2 splits a row.
const MAX_POSITIONS: usize = 1024;

pub(super) fn all() -> Vec<Check> {
    vec![
        ("pdl_order_qk_norm_rope_store", check::<QkNormRopeStore>),
        (
            "pdl_order_qk_norm_rope_store_fp8",
            check::<QkNormRopeStoreFp8>,
        ),
        (
            "pdl_order_attention_decode_split",
            check::<AttentionDecodeSplit>,
        ),
        (
            "pdl_order_attention_decode_split_fp8",
            check::<AttentionDecodeSplitFp8>,
        ),
        (
            "pdl_order_attention_decode_merge",
            check::<AttentionDecodeMerge>,
        ),
    ]
}

/// The store's parts: `qkv` (the fused projection's output), then `q_out`.
fn store_parts() -> Vec<Part> {
    let (heads, kv) = STORE_HEADS;
    vec![
        Part::Bf16(values(30, ROWS * (heads + 2 * kv) * HEAD_DIM)),
        Part::Bf16(vec![Default::default(); ROWS * heads * HEAD_DIM]),
    ]
}

/// The head norms and the RoPE table (cos, then sin, a position), and the rows' positions and
/// slots.
fn store_setup(gpu: &Gpu, parts: Vec<Part>) -> Result<Setup, String> {
    let fixed = (
        vec![
            weight(gpu, 31, HEAD_DIM)?,
            weight(gpu, 32, HEAD_DIM)?,
            weight(gpu, 33, TABLE_POSITIONS * HEAD_DIM)?,
        ],
        (Vec::new(), Vec::new()),
    );
    let rope = RopeRows::new(
        gpu.stream(),
        &[5, 17, 63],
        &[2, 9, 15],
        TABLE_POSITIONS,
        SLOTS,
    )
    .map_err(text)?;
    Ok(Setup {
        parts,
        fixed,
        extra: Extra {
            rope: Some(rope),
            ..Extra::default()
        },
    })
}

fn qkv_at() -> QkvAt {
    let (heads, kv) = STORE_HEADS;
    QkvAt::fused(heads * HEAD_DIM, kv * HEAD_DIM)
}

struct QkNormRopeStore;
impl Order for QkNormRopeStore {
    const KERNEL: &'static str = "qk_norm_rope_store";
    const GRAPH: bool = false;
    fn build(gpu: &Gpu) -> Result<Setup, String> {
        let mut parts = store_parts();
        let cache = SLOTS * STORE_HEADS.1 * HEAD_DIM;
        parts.push(Part::Bf16(vec![Default::default(); cache]));
        parts.push(Part::Bf16(vec![Default::default(); cache]));
        store_setup(gpu, parts)
    }
    fn launch(
        k: &Kernels,
        s: &CudaStream,
        p: &mut Parts,
        f: &Fixed,
        e: &Extra,
    ) -> Result<(), GpuError> {
        let [qkv, q_out, k_cache, v_cache] = &mut p.0.0[..] else {
            unreachable!("four parts")
        };
        let rope = e.rope.as_ref().expect("the store's rows");
        let (heads, kv) = STORE_HEADS;
        k.qk_norm_rope.norm_rope_and_store(
            s,
            (qkv, qkv_at()),
            (&f.0[0], &f.0[1]),
            rope,
            &f.0[2],
            ROWS,
            (heads, kv, HEAD_DIM),
            EPS,
            q_out,
            k_cache,
            v_cache,
        )
    }
}

struct QkNormRopeStoreFp8;
impl Order for QkNormRopeStoreFp8 {
    const KERNEL: &'static str = "qk_norm_rope_store_fp8";
    const GRAPH: bool = false;
    fn build(gpu: &Gpu) -> Result<Setup, String> {
        let mut parts = store_parts();
        let rows = SLOTS * STORE_HEADS.1;
        parts.push(Part::U8(vec![0; rows * HEAD_DIM]));
        parts.push(Part::U8(vec![0; rows * HEAD_DIM]));
        parts.push(Part::F32(vec![0.0; rows]));
        parts.push(Part::F32(vec![0.0; rows]));
        store_setup(gpu, parts)
    }
    fn launch(
        k: &Kernels,
        s: &CudaStream,
        p: &mut Parts,
        f: &Fixed,
        e: &Extra,
    ) -> Result<(), GpuError> {
        let ((bf, codes), (scales, _)) = p;
        let [qkv, q_out] = &mut bf[..] else {
            unreachable!("two parts")
        };
        let [k_codes, v_codes] = &mut codes[..] else {
            unreachable!("two code parts")
        };
        let [k_scales, v_scales] = &mut scales[..] else {
            unreachable!("two scale parts")
        };
        let rope = e.rope.as_ref().expect("the store's rows");
        let (heads, kv) = STORE_HEADS;
        let cache = KvFp8Mut {
            k: k_codes,
            k_scales,
            v: v_codes,
            v_scales,
        };
        k.qk_norm_rope.norm_rope_and_store_fp8(
            s,
            (qkv, qkv_at()),
            (&f.0[0], &f.0[1]),
            rope,
            &f.0[2],
            ROWS,
            (heads, kv, HEAD_DIM),
            EPS,
            q_out,
            cache,
        )
    }
}

/// The rows' positions, sequences and tables (sequence `s`'s entry `e` is block `(s + e) % 4`),
/// and the row set.
fn paged(gpu: &Gpu, positions: &[u32]) -> Result<Extra, String> {
    let width = MAX_POSITIONS / BLOCK_SIZE;
    let tables: Vec<u32> = (0..ROWS * width)
        .map(|i| ((i / width + i % width) % POOL_BLOCKS) as u32)
        .collect();
    let seq: Vec<u32> = (0..ROWS as u32).collect();
    let s = gpu.stream();
    let paged = PagedRows::new(s, positions, &seq, &tables, width, POOL_BLOCKS).map_err(text)?;
    let all: Vec<u32> = (0..ROWS as u32).collect();
    Ok(Extra {
        paged: Some(paged),
        rows: Some(RowSet::new(s, &all, ROWS).map_err(text)?),
        rope: None,
    })
}

/// `q`, then the scratch and the output; the pool's parts follow (the caller's).
fn attention_parts() -> Vec<Part> {
    let (heads, _) = HEADS;
    let scratch = scratch_len(heads, HEAD_DIM, MAX_POSITIONS).expect("a small scratch");
    vec![
        Part::Bf16(values(40, ROWS * heads * HEAD_DIM)),
        Part::Bf16(vec![Default::default(); ROWS * heads * HEAD_DIM]),
        Part::F32(vec![0.0; scratch]),
    ]
}

/// A BF16 pool of [`POOL_BLOCKS`] blocks, read as both keys and values.
fn bf16_pool() -> Part {
    Part::Bf16(values(41, POOL_BLOCKS * BLOCK_SIZE * HEADS.1 * HEAD_DIM))
}

/// `attention` over the BF16 pool (part 2) at the bucket of the rows' longest context.
fn attention_bf16(k: &Kernels, s: &CudaStream, p: &mut Parts, e: &Extra) -> Result<(), GpuError> {
    let ((bf, _), (scratch, _)) = p;
    let [q, out, pool] = &mut bf[..] else {
        unreachable!("three parts")
    };
    let (paged, rows) = (
        e.paged.as_ref().expect("rows"),
        e.rows.as_ref().expect("set"),
    );
    let (heads, kv) = HEADS;
    let scratch = &mut scratch[0];
    let splits = split_bucket(
        paged.positions_end().div_ceil(512),
        max_splits(heads, scratch.len()),
    );
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    k.attention_decode.attention(
        s, q, pool, pool, paged, rows, heads, kv, HEAD_DIM, scale, scratch, out, splits,
    )
}

struct AttentionDecodeSplit;
impl Order for AttentionDecodeSplit {
    const KERNEL: &'static str = "attention_decode_split";
    const GRAPH: bool = false;
    fn build(gpu: &Gpu) -> Result<Setup, String> {
        let mut parts = attention_parts();
        parts.insert(2, bf16_pool());
        Ok(Setup {
            parts,
            fixed: (Vec::new(), (Vec::new(), Vec::new())),
            extra: paged(gpu, &[19, 150, 400])?,
        })
    }
    fn launch(
        k: &Kernels,
        s: &CudaStream,
        p: &mut Parts,
        _: &Fixed,
        e: &Extra,
    ) -> Result<(), GpuError> {
        attention_bf16(k, s, p, e)
    }
}

struct AttentionDecodeMerge;
impl Order for AttentionDecodeMerge {
    const KERNEL: &'static str = "attention_decode_merge";
    const GRAPH: bool = false;
    fn build(gpu: &Gpu) -> Result<Setup, String> {
        let mut parts = attention_parts();
        parts.insert(2, bf16_pool());
        Ok(Setup {
            parts,
            fixed: (Vec::new(), (Vec::new(), Vec::new())),
            extra: paged(gpu, &[530, 700, 1000])?,
        })
    }
    fn launch(
        k: &Kernels,
        s: &CudaStream,
        p: &mut Parts,
        _: &Fixed,
        e: &Extra,
    ) -> Result<(), GpuError> {
        attention_bf16(k, s, p, e)
    }
}

struct AttentionDecodeSplitFp8;
impl Order for AttentionDecodeSplitFp8 {
    const KERNEL: &'static str = "attention_decode_split_fp8";
    const GRAPH: bool = false;
    fn build(gpu: &Gpu) -> Result<Setup, String> {
        let mut parts = attention_parts();
        let rows = POOL_BLOCKS * BLOCK_SIZE * HEADS.1;
        let mut state = 42u64;
        let codes: Vec<u8> = (0..rows * HEAD_DIM)
            .map(|_| {
                let c = (crate::kit::splitmix(&mut state) & 0xff) as u8;
                if c & 0x7f == 0x7f { c ^ 1 } else { c }
            })
            .collect();
        parts.push(Part::U8(codes));
        parts.push(Part::F32(
            (0..rows).map(|i| 0.01 + i as f32 / 4096.0).collect(),
        ));
        Ok(Setup {
            parts,
            fixed: (Vec::new(), (Vec::new(), Vec::new())),
            extra: paged(gpu, &[19, 600, 900])?,
        })
    }
    fn launch(
        k: &Kernels,
        s: &CudaStream,
        p: &mut Parts,
        _: &Fixed,
        e: &Extra,
    ) -> Result<(), GpuError> {
        let ((bf, codes), (f32s, _)) = p;
        let [q, out] = &mut bf[..] else {
            unreachable!("two parts")
        };
        let (scratch, scales) = f32s.split_at_mut(1);
        let (paged, rows) = (
            e.paged.as_ref().expect("rows"),
            e.rows.as_ref().expect("set"),
        );
        let (heads, kv) = HEADS;
        let scratch = &mut scratch[0];
        let splits = split_bucket(
            paged.positions_end().div_ceil(512),
            max_splits(heads, scratch.len()),
        );
        let cache = KvFp8 {
            k: &codes[0],
            k_scales: &scales[0],
            v: &codes[0],
            v_scales: &scales[0],
        };
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        k.attention_decode.attention_fp8(
            s, q, cache, paged, rows, heads, kv, HEAD_DIM, scale, scratch, out, splits,
        )
    }
}
