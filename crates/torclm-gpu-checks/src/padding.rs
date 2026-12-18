//! 0.5.0 T3b: padding rows change no real row's bits and write only the padding blocks.
//!
//! A decode step of `r` rows filled to its row bucket (`torclm_model::pad_decode_batch`) runs
//! padding rows beside the real ones: decode rows of a request of their own, on the two padding
//! blocks the KV cache allocates past its planned pool. These checks run one layer's blocks at the
//! served 8B shape's attention (hidden 4,096, 32 query heads and 8 key/value heads of 128) with
//! synthetic BF16 weights: the fused q/k/v projection, the per-head norms, RoPE and the KV store,
//! the decode attention, `o_proj`, then the head's gather of the logit rows and a 2,048-wide
//! head. Each step runs twice on fresh pools with the same history, once as it is and once padded:
//!
//! - `padded_step_equals_unpadded`: 3 rows padded to 4, 5 to 6 (a top bucket at a limit that is
//!   not a power of two) and 17 to 32, each on step inputs sized for `max_running` = the bucket, on both linear
//!   routes (the default, where 3 and 4 rows are on `gemv_rows` and 17 and 32 on the GEMM, and
//!   the reproducible route, all on the GEMM) and on a BF16 and an FP8 pool: every real row's
//!   q/k/v, attention output, `o_proj` output and logits, and every real KV slot, identical bit
//!   for bit.
//! - `padding_rows_write_only_padding_blocks`: the planned pool after the padded step is the
//!   unpadded step's byte for byte (so the padding rows wrote nothing in it, under pressure: the
//!   pool's last block is in a real request's table), the pool before and after the step differs
//!   only at the real rows' slots, and the padding rows did write their own slots in the padding
//!   blocks.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::qk_norm_rope::QkvAt;
use torclm_kernels::registry::{Kernels, LinearRoute};
use torclm_model::blocks::{self, LinearWeight};
use torclm_model::{
    KvCache, KvDtype, KvHost, LayerState, ModelShape, PADDING_BLOCKS, Projection, RequestId, Row,
    RowKind, SeqBlocks, StateSpec, StepBatch, StepGeometry, Workspace, pad_decode_batch,
    row_bucket,
};
use torclm_reference::ops;

use crate::checks::Check;
use crate::kernels_attention::{HEAD_DIM, HEADS, KV_HEADS, THETA};
use crate::kernels_rows::{EPS, text};
use crate::kit::{download, random_bf16, upload};

/// Every check of this module.
pub fn all() -> Vec<Check> {
    vec![
        ("padded_step_equals_unpadded", padded_step_equals_unpadded),
        (
            "padding_rows_write_only_padding_blocks",
            padding_rows_write_only_padding_blocks,
        ),
    ]
}

/// The head's width: a small vocabulary (the head is the same product as the 8B's, narrower).
const VOCAB: usize = 2048;

/// One layer at the served 8B shape's attention.
const SHAPE: ModelShape = ModelShape {
    hidden: HEADS * HEAD_DIM,
    layers: 1,
    heads: HEADS,
    kv_heads: KV_HEADS,
    head_dim: HEAD_DIM,
    intermediate: 128,
    vocab: VOCAB,
    max_positions: 4096,
};

/// The planned pool: 64 blocks; the padding blocks are 64 and 65.
const POOL_BLOCKS: usize = 64;
// The largest case's padding rows (32 - 17) fit the padding blocks.
const _: () = assert!(32 - 17 <= PADDING_BLOCKS * 16);
const CAPACITY: usize = POOL_BLOCKS * 16;

/// The fused q/k/v width: 32 query heads and 8 key and 8 value heads of 128.
const QKV: usize = (HEADS + 2 * KV_HEADS) * HEAD_DIM;

/// The layer's synthetic weights.
struct Layer {
    qkv: DeviceBuffer<Bf16>,
    o: DeviceBuffer<Bf16>,
    head: DeviceBuffer<Bf16>,
    q_norm: DeviceBuffer<Bf16>,
    k_norm: DeviceBuffer<Bf16>,
    rope: DeviceBuffer<Bf16>,
}

impl Layer {
    fn new(gpu: &Gpu, seed: u64) -> Result<Layer, String> {
        let hidden = SHAPE.hidden;
        // Weights of about 1 / sqrt(k), so the activations stay of order one.
        let positions: Vec<usize> = (0..SHAPE.max_positions).collect();
        Ok(Layer {
            qkv: upload(gpu, &random_bf16(seed, QKV * hidden, 1.0 / 64.0))?,
            o: upload(gpu, &random_bf16(seed + 1, hidden * hidden, 1.0 / 64.0))?,
            head: upload(gpu, &random_bf16(seed + 2, VOCAB * hidden, 1.0 / 64.0))?,
            q_norm: upload(gpu, &random_bf16(seed + 3, HEAD_DIM, 2.0))?,
            k_norm: upload(gpu, &random_bf16(seed + 4, HEAD_DIM, 2.0))?,
            rope: upload(gpu, &ops::rope_table(HEAD_DIM, THETA, &positions))?,
        })
    }
}

/// What a step computed, on the host: `[row][width]` each, the logits `[logit row][VOCAB]`.
struct StepOut {
    qkv: Vec<f64>,
    attn: Vec<f64>,
    o: Vec<f64>,
    logits: Vec<f64>,
}

/// Runs `batch` through the layer's blocks on `x` (`rows · hidden` inputs) and returns the
/// outputs. The store writes the rows' keys and values into `cache`.
fn step(
    gpu: &Gpu,
    kernels: &Kernels,
    layer: &Layer,
    (cache, ws): (&mut KvCache, &mut Workspace),
    batch: &StepBatch,
    x: &[f64],
) -> Result<StepOut, String> {
    let (rows, hidden) = (batch.rows().len(), SHAPE.hidden);
    ws.upload_batch(gpu, batch, cache.slots()).map_err(text)?;
    let x = upload(gpu, x)?;
    blocks::linear(
        gpu,
        kernels,
        &x,
        LinearWeight::Bf16(&layer.qkv),
        Projection::Qkv,
        &mut ws.a8,
        rows,
        QKV,
        hidden,
        &mut ws.qkv,
    )
    .map_err(text)?;
    blocks::qk_norm_rope_and_store(
        gpu,
        kernels,
        &SHAPE,
        rows,
        (&ws.qkv, QkvAt::fused(HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM)),
        (&layer.q_norm, &layer.k_norm),
        EPS,
        &ws.batch,
        &layer.rope,
        &mut ws.q,
        cache.layer_mut(0),
    )
    .map_err(text)?;
    blocks::attention(
        gpu,
        kernels,
        &SHAPE,
        rows,
        &ws.q,
        cache.layer(0),
        &ws.batch,
        &mut ws.attn,
    )
    .map_err(text)?;
    blocks::linear(
        gpu,
        kernels,
        &ws.attn,
        LinearWeight::Bf16(&layer.o),
        Projection::O,
        &mut ws.a8,
        rows,
        hidden,
        hidden,
        &mut ws.proj,
    )
    .map_err(text)?;
    let logit_rows = batch.logit_rows();
    blocks::gather_logit_rows(
        gpu,
        kernels,
        &ws.proj,
        rows,
        hidden,
        logit_rows,
        ws.batch.logit_rows(),
        &mut ws.logit_in,
    )
    .map_err(text)?;
    blocks::lm_head(
        gpu,
        kernels,
        &ws.logit_in,
        &layer.head,
        logit_rows.len(),
        hidden,
        VOCAB,
        &mut ws.logits,
    )
    .map_err(text)?;
    let take = |v: Vec<f64>, n: usize| v[..n].to_vec();
    Ok(StepOut {
        qkv: take(download(gpu, &ws.qkv)?, rows * QKV),
        attn: take(download(gpu, &ws.attn)?, rows * hidden),
        o: take(download(gpu, &ws.proj)?, rows * hidden),
        logits: take(download(gpu, &ws.logits)?, logit_rows.len() * VOCAB),
    })
}

/// The pool's bytes, keys then values (codes, then scales, for FP8), each `[slot][...]`, and the
/// bytes a slot takes in each part.
fn pool_bytes(gpu: &Gpu, cache: &KvCache) -> Result<Vec<(Vec<u8>, usize)>, String> {
    let slots = cache.kernel_capacity();
    let parts: Vec<Vec<u8>> = match cache.layer_to_host(gpu, 0).map_err(text)? {
        KvHost::Bf16 { k, v } => [k, v]
            .into_iter()
            .map(|p| p.iter().flat_map(|x| x.to_le_bytes()).collect())
            .collect(),
        KvHost::Fp8 {
            k,
            k_scales,
            v,
            v_scales,
        } => {
            let scales = |s: Vec<f32>| s.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect();
            vec![k, scales(k_scales), v, scales(v_scales)]
        }
    };
    Ok(parts
        .into_iter()
        .map(|p| {
            let per_slot = p.len() / slots;
            (p, per_slot)
        })
        .collect())
}

/// The planned pool's part of a snapshot (its first `CAPACITY` slots, the padding blocks left
/// out).
fn planned(snapshot: &[(Vec<u8>, usize)]) -> Vec<Vec<u8>> {
    snapshot
        .iter()
        .map(|(p, per)| p[..CAPACITY * per].to_vec())
        .collect()
}

/// The slots whose bytes differ between two snapshots of a pool, in order.
fn changed_slots(a: &[(Vec<u8>, usize)], b: &[(Vec<u8>, usize)]) -> Vec<usize> {
    let mut slots: Vec<usize> = a
        .iter()
        .zip(b)
        .flat_map(|((x, per), (y, _))| {
            x.chunks(*per)
                .zip(y.chunks(*per))
                .enumerate()
                .filter(|(_, (p, q))| p != q)
                .map(|(slot, _)| slot)
                .collect::<Vec<_>>()
        })
        .collect();
    slots.sort_unstable();
    slots.dedup();
    slots
}

/// One case: `rows` decode rows padded to `bucket`.
struct Case {
    rows: usize,
    bucket: usize,
    route: LinearRoute,
    kv: KvDtype,
}

/// Request `i`'s prompt length (1 to 7 tokens), its decode row's position.
fn prompt_len(i: usize) -> usize {
    1 + (3 * i) % 7
}

/// Request `i`'s two blocks; the last request's first block (where all its rows live) is the
/// pool's last block.
fn blocks_of(i: usize, rows: usize) -> Vec<u32> {
    if i + 1 == rows {
        vec![(POOL_BLOCKS - 1) as u32, (POOL_BLOCKS - 2) as u32]
    } else {
        vec![2 * i as u32, 2 * i as u32 + 1]
    }
}

/// The history every run shares (each request's prompt, one prompt step) and the decode step.
fn batches(rows: usize) -> Result<(StepBatch, StepBatch), String> {
    let tables: Vec<SeqBlocks> = (0..rows)
        .map(|i| SeqBlocks {
            request: RequestId(i as u64),
            blocks: blocks_of(i, rows),
        })
        .collect();
    let row = |i: usize, position: usize, kind| Row {
        request: RequestId(i as u64),
        position: position as u32,
        token: 0,
        kind,
    };
    let prompt: Vec<Row> = (0..rows)
        .flat_map(|i| (0..prompt_len(i)).map(move |p| (i, p)))
        .map(|(i, p)| row(i, p, RowKind::Prompt))
        .collect();
    let decode: Vec<Row> = (0..rows)
        .map(|i| row(i, prompt_len(i), RowKind::Decode))
        .collect();
    let prompt = StepBatch::with_tables(prompt, vec![], tables.clone()).map_err(text)?;
    let decode = StepBatch::with_tables(decode, (0..rows).collect(), tables).map_err(text)?;
    Ok((prompt, decode))
}

/// What one run of a case gives: the decode step's outputs, and the pool (the padding blocks
/// included) before and after it.
struct Run {
    out: StepOut,
    before: Vec<(Vec<u8>, usize)>,
    after: Vec<(Vec<u8>, usize)>,
}

/// Runs a case's history, then its decode step, padded or not, on a fresh pool and workspace.
fn run(gpu: &Gpu, layer: &Layer, case: &Case, padded: bool) -> Result<Run, String> {
    let mut kernels = Kernels::load(gpu.context()).map_err(text)?;
    kernels.linear_route = case.route;
    let spec = StateSpec {
        layers: vec![LayerState::FullAttentionKv {
            kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            dtype: case.kv,
        }],
    };
    let mut cache = KvCache::new(gpu, &spec, CAPACITY).map_err(text)?;
    let (prompt, decode) = batches(case.rows)?;
    // A session's step inputs for `max_running` = the bucket (the top bucket, as `row_bucket`
    // caps it): the rows of the history step, `bucket` tables.
    let geometry = StepGeometry {
        rows: prompt.rows().len().max(case.bucket),
        sequences: case.bucket,
        max_model_len: SHAPE.max_positions,
    };
    if row_bucket(case.rows, case.bucket) != Some(case.bucket) {
        return Err(format!(
            "{} rows under max_running {} are not in its top bucket",
            case.rows, case.bucket
        ));
    }
    let mut ws = Workspace::with_geometry(gpu, &SHAPE, geometry).map_err(text)?;
    let hidden = SHAPE.hidden;
    let x_prompt = random_bf16(8100, prompt.rows().len() * hidden, 1.0);
    step(
        gpu,
        &kernels,
        layer,
        (&mut cache, &mut ws),
        &prompt,
        &x_prompt,
    )?;
    let before = pool_bytes(gpu, &cache)?;
    // The real rows' inputs, then the padding rows'.
    let mut x = random_bf16(8200, case.rows * hidden, 1.0);
    let batch = if padded {
        x.extend(random_bf16(8300, (case.bucket - case.rows) * hidden, 1.0));
        pad_decode_batch(&decode, case.bucket, cache.padding()).map_err(text)?
    } else {
        decode
    };
    let out = step(gpu, &kernels, layer, (&mut cache, &mut ws), &batch, &x)?;
    let after = pool_bytes(gpu, &cache)?;
    Ok(Run { out, before, after })
}

/// The cases: 3 rows to 4, 5 to 6 and 17 to 32, both routes, both pools.
fn cases() -> Vec<Case> {
    let mut all = Vec::new();
    for (rows, bucket) in [(3, 4), (5, 6), (17, 32)] {
        for route in [LinearRoute::GemvForSmallBatches, LinearRoute::MmaAlways] {
            for kv in [KvDtype::Bf16, KvDtype::Fp8E4m3] {
                all.push(Case {
                    rows,
                    bucket,
                    route,
                    kv,
                });
            }
        }
    }
    all
}

/// The first value whose bits differ in the first `n` values of two outputs, as text.
fn differs(what: &str, a: &[f64], b: &[f64], n: usize) -> Option<String> {
    (0..n)
        .find(|&i| a.get(i).map(|x| x.to_bits()) != b.get(i).map(|x| x.to_bits()))
        .map(|i| format!("{what} value {i}: {:?} then {:?}", a.get(i), b.get(i)))
}

fn padded_step_equals_unpadded(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let layer = Layer::new(gpu, 8000)?;
    let hidden = SHAPE.hidden;
    for case in cases() {
        let what = format!(
            "{} rows padded to {} ({:?}, {} pool)",
            case.rows,
            case.bucket,
            case.route,
            case.kv.as_str()
        );
        let plain = run(gpu, &layer, &case, false)?;
        let padded = run(gpu, &layer, &case, true)?;
        let r = case.rows;
        let (a, b) = (&plain.out, &padded.out);
        let first = differs("q/k/v", &a.qkv, &b.qkv, r * QKV)
            .or_else(|| differs("attention", &a.attn, &b.attn, r * hidden))
            .or_else(|| differs("o_proj", &a.o, &b.o, r * hidden))
            .or_else(|| differs("logits", &a.logits, &b.logits, r * VOCAB));
        if let Some(diff) = first {
            return Err(format!("{what}: {diff}"));
        }
        if b.logits.len() != case.bucket * VOCAB {
            return Err(format!(
                "{what}: {} logit values for a bucket of {}",
                b.logits.len(),
                case.bucket
            ));
        }
        // Every real KV slot: the planned pool after the step, both runs.
        if planned(&plain.after) != planned(&padded.after) {
            return Err(format!("{what}: the real KV slots differ"));
        }
    }
    println!(
        "INFO padded_step_equals_unpadded: 3 rows to 4, 5 to 6 and 17 to 32 (step inputs for \
         max_running = the bucket), default and reproducible \
         routes, BF16 and FP8 pools: q/k/v, attention, o_proj, logits and KV slots identical"
    );
    Ok(())
}

fn padding_rows_write_only_padding_blocks(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let layer = Layer::new(gpu, 8500)?;
    let padding_first = CAPACITY;
    for case in cases() {
        let what = format!(
            "{} rows padded to {} ({:?}, {} pool)",
            case.rows,
            case.bucket,
            case.route,
            case.kv.as_str()
        );
        let plain = run(gpu, &layer, &case, false)?;
        let padded = run(gpu, &layer, &case, true)?;
        // Request `i`'s decode row: position `prompt_len(i)` (below 16), in its first block.
        let mut real_sorted: Vec<usize> = (0..case.rows)
            .map(|i| blocks_of(i, case.rows)[0] as usize * 16 + prompt_len(i))
            .collect();
        real_sorted.sort_unstable();
        // Before and after the padded step: the real rows' slots and the padding slots only.
        let changed = changed_slots(&padded.before, &padded.after);
        let (inside, outside): (Vec<usize>, Vec<usize>) =
            changed.iter().partition(|&&slot| slot < padding_first);
        if inside != real_sorted {
            return Err(format!(
                "{what}: the padded step changed pool slots {inside:?}; the real rows' are \
                 {real_sorted:?}"
            ));
        }
        // Padding row `p` at position `p` of the padding table: slot `p` of the padding blocks.
        let pad_rows = case.bucket - case.rows;
        let want_padding: Vec<usize> = (padding_first..padding_first + pad_rows).collect();
        if outside != want_padding {
            return Err(format!(
                "{what}: the padding rows wrote slots {outside:?}, not {want_padding:?}"
            ));
        }
        // The unpadded step changed the same real slots and nothing else.
        let plain_changed = changed_slots(&plain.before, &plain.after);
        if plain_changed != real_sorted {
            return Err(format!(
                "{what}: the unpadded step changed slots {plain_changed:?}"
            ));
        }
        // The planned pools after both steps, byte for byte.
        if planned(&plain.after) != planned(&padded.after) {
            return Err(format!("{what}: the planned pools differ after the step"));
        }
    }
    println!(
        "INFO padding_rows_write_only_padding_blocks: in 12 cases the padded step changed the \
         real rows' slots and its padding rows' slots in the padding blocks (past the {POOL_BLOCKS} \
         planned blocks, the last one in use), nothing else"
    );
    Ok(())
}
