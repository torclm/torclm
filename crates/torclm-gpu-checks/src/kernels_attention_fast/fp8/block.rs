//! `fp8_chunk_reads_its_own_rounded_rows`: design §3's chunk rule at the block level. A prompt's
//! keys and values are stored (`blocks::qk_norm_rope_and_store`) before its rows are attended
//! (`blocks::attention`), so on an FP8 pool a chunk reads its own rows rounded, exactly as a later
//! chunk or a prefix hit reads them, and the prompt's outputs cannot depend on how it was cut.
//!
//! Synthetic weights at the served 8B shape's heads (32 query heads, 8 key/value heads of 128):
//! random BF16 q/k/v rows and per-head norm weights, a RoPE table of 4,096 positions. Also the
//! block's refusal of an FP8 pool's prompt rows under `attention_p=f32`, used by the refusals
//! check.

use std::ops::Range;

use cuda_core::DeviceBuffer;
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_kernels::kv_fp8::ROW;
use torclm_kernels::launches;
use torclm_kernels::paged::BLOCK_SIZE;
use torclm_kernels::qk_norm_rope::{QkNormRopeKernels, QkvAt};
use torclm_kernels::registry::{AttentionP, Kernels};
use torclm_kernels::rope::RopeRows;
use torclm_model::{
    KvCache, KvDtype, LayerState, ModelError, ModelShape, RequestId, Row, RowKind, SeqBlocks,
    StateSpec, StepBatch, Workspace, blocks,
};
use torclm_reference::fp8_rows::{bf16_to_f32, round_trip_bf16_row};
use torclm_reference::ops;

use crate::kernels_attention::{HEAD_DIM, HEADS, KV_HEADS, SLOT, THETA};
use crate::kernels_attention_fast::{Kind, Launch, Pool, first_difference, random_table, run};
use crate::kernels_kv_fp8::to_host;
use crate::kernels_rows::{EPS, text, zeroed};
use crate::kit::{download, random_bf16, upload};

/// One layer at the served 8B shape's attention heads; the rest small (the blocks here touch only
/// the fused q/k/v output, the queries, the attention output and the pool).
const SHAPE: ModelShape = ModelShape {
    hidden: HEADS * HEAD_DIM,
    layers: 1,
    heads: HEADS,
    kv_heads: KV_HEADS,
    head_dim: HEAD_DIM,
    intermediate: 128,
    vocab: 16,
    max_positions: 4096,
};
/// The pool: 256 blocks (4,096 slots).
const POOL_BLOCKS: usize = 256;
const CAPACITY: usize = POOL_BLOCKS * BLOCK_SIZE;
/// The prompt: not a multiple of 16 or 64, longer than the 1,024-token prefix and a 1,000-row
/// chunk together.
const PROMPT: usize = 2100;
/// The prefix the earlier request writes.
const PREFIX: usize = 1024;

/// The prompt's inputs, on the device and the host.
struct Inputs {
    /// The fused q/k/v output, `PROMPT` rows of `(32 + 2 · 8) · 128` values.
    qkv: Vec<f64>,
    at: QkvAt,
    q_norm: DeviceBuffer<Bf16>,
    k_norm: DeviceBuffer<Bf16>,
    table: DeviceBuffer<Bf16>,
    /// The request's block table.
    blocks: Vec<u32>,
}

impl Inputs {
    fn new(gpu: &Gpu, seed: u64) -> Result<Inputs, String> {
        let at = QkvAt::fused(HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
        let positions: Vec<usize> = (0..SHAPE.max_positions).collect();
        Ok(Inputs {
            qkv: random_bf16(seed, PROMPT * at.stride, 4.0),
            at,
            q_norm: upload(gpu, &random_bf16(seed + 1, HEAD_DIM, 2.0))?,
            k_norm: upload(gpu, &random_bf16(seed + 2, HEAD_DIM, 2.0))?,
            table: upload(gpu, &ops::rope_table(HEAD_DIM, THETA, &positions))?,
            blocks: random_table(seed + 3, PROMPT, POOL_BLOCKS),
        })
    }
}

/// One step of a schedule: a request's prompt rows at `positions`, with its block table.
struct Step {
    request: u64,
    table: Vec<u32>,
    positions: Range<usize>,
}

/// An empty pool of `kv`: one layer.
fn pool(gpu: &Gpu, kv: KvDtype) -> Result<KvCache, String> {
    let spec = StateSpec {
        layers: vec![LayerState::FullAttentionKv {
            kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            dtype: kv,
        }],
    };
    KvCache::new(gpu, &spec, CAPACITY).map_err(text)
}

/// The prompt rows of `step` as a batch with its table.
fn batch_of(step: &Step) -> Result<StepBatch, String> {
    let rows = step
        .positions
        .clone()
        .map(|p| Row {
            request: RequestId(step.request),
            position: p as u32,
            token: 0,
            kind: RowKind::Prompt,
        })
        .collect();
    let tables = vec![SeqBlocks {
        request: RequestId(step.request),
        blocks: step.table.clone(),
    }];
    StepBatch::with_tables(rows, vec![], tables).map_err(text)
}

/// Runs the steps in order on a fresh FP8 pool, each stored then attended by the blocks; returns
/// the output of every position the steps cover, `[position][heads · 128]`.
fn run_schedule(
    gpu: &Gpu,
    kernels: &Kernels,
    inputs: &Inputs,
    steps: &[Step],
) -> Result<Vec<f64>, String> {
    let mut cache = pool(gpu, KvDtype::Fp8E4m3)?;
    let most = steps.iter().map(|s| s.positions.len()).max().unwrap_or(1);
    let mut ws = Workspace::new(gpu, &SHAPE, most).map_err(text)?;
    let width = HEADS * HEAD_DIM;
    let mut out = vec![f64::NAN; PROMPT * width];
    for step in steps {
        let n = step.positions.len();
        ws.upload_batch(
            gpu,
            &batch_of(step)?,
            torclm_model::PoolSlots::with_padding(CAPACITY),
        )
        .map_err(text)?;
        let stride = inputs.at.stride;
        let qkv = upload(
            gpu,
            &inputs.qkv[step.positions.start * stride..step.positions.end * stride],
        )?;
        blocks::qk_norm_rope_and_store(
            gpu,
            kernels,
            &SHAPE,
            n,
            (&qkv, inputs.at),
            (&inputs.q_norm, &inputs.k_norm),
            EPS,
            &ws.batch,
            &inputs.table,
            &mut ws.q,
            cache.layer_mut(0),
        )
        .map_err(text)?;
        blocks::attention(
            gpu,
            kernels,
            &SHAPE,
            n,
            &ws.q,
            cache.layer(0),
            &ws.batch,
            &mut ws.attn,
        )
        .map_err(text)?;
        let got = download(gpu, &ws.attn)?;
        out[step.positions.start * width..step.positions.end * width]
            .copy_from_slice(&got[..n * width]);
    }
    Ok(out)
}

/// The prompt in chunks of `size` rows, one request.
fn chunks(inputs: &Inputs, size: usize) -> Vec<Step> {
    (0..PROMPT)
        .step_by(size)
        .map(|start| Step {
            request: 1,
            table: inputs.blocks.clone(),
            positions: start..(start + size).min(PROMPT),
        })
        .collect()
}

/// The BF16 store (`qk_norm_rope_store`, the bits the FP8 store quantizes) of the fused q/k/v
/// rows `qkv` at `positions` and `slots`, each stored key and value row then replaced by
/// `round_trip_bf16_row` of it on the CPU: the queries (host) and the rounded pool.
fn bf16_store_rounded(
    gpu: &Gpu,
    inputs: &Inputs,
    qkv: &[f64],
    positions: &[u32],
    slots: &[u32],
) -> Result<(Vec<f64>, Pool), String> {
    let s = gpu.stream();
    let rows = positions.len();
    let qk = QkNormRopeKernels::load(gpu.context()).map_err(text)?;
    let rope = RopeRows::new(s, positions, slots, SHAPE.max_positions, CAPACITY).map_err(text)?;
    let qkv = upload(gpu, qkv)?;
    let mut q = zeroed(gpu, rows * HEADS * HEAD_DIM)?;
    let (mut k, mut v) = (zeroed(gpu, CAPACITY * SLOT)?, zeroed(gpu, CAPACITY * SLOT)?);
    qk.norm_rope_and_store(
        s,
        (&qkv, inputs.at),
        (&inputs.q_norm, &inputs.k_norm),
        &rope,
        &inputs.table,
        rows,
        (HEADS, KV_HEADS, HEAD_DIM),
        EPS,
        &mut q,
        &mut k,
        &mut v,
    )
    .map_err(text)?;
    let round = |cache: &DeviceBuffer<Bf16>| -> Result<Vec<f64>, String> {
        let mut bits: Vec<u16> = to_host(gpu, cache)?.iter().map(|b| b.to_bits()).collect();
        for &slot in slots {
            for kv in 0..KV_HEADS {
                let at = (slot as usize * KV_HEADS + kv) * ROW;
                let read = round_trip_bf16_row(&bits[at..at + ROW]);
                bits[at..at + ROW].copy_from_slice(&read);
            }
        }
        Ok(bits.iter().map(|&b| f64::from(bf16_to_f32(b))).collect())
    };
    let rounded = Pool::new(gpu, POOL_BLOCKS, round(&k)?, round(&v)?)?;
    Ok((download(gpu, &q)?, rounded))
}

/// What every schedule must give: the BF16 store's rows, each key and value row replaced by
/// `round_trip_bf16_row` of it on the CPU, attended by `attention_prefill_mma_flash` with the
/// BF16 store's queries.
fn reference(gpu: &Gpu, inputs: &Inputs) -> Result<Vec<f64>, String> {
    let positions: Vec<u32> = (0..PROMPT as u32).collect();
    let slots: Vec<u32> = positions
        .iter()
        .map(|&p| {
            inputs.blocks[p as usize / BLOCK_SIZE] * BLOCK_SIZE as u32 + p % BLOCK_SIZE as u32
        })
        .collect();
    let (q, rounded) = bf16_store_rounded(gpu, inputs, &inputs.qkv, &positions, &slots)?;
    let launch = Launch {
        q,
        positions,
        seq: vec![0; PROMPT],
        tables: vec![inputs.blocks.clone()],
        heads: HEADS,
    };
    run(gpu, Kind::PrefillMma, &rounded, &launch, None, None)
}

/// One prompt of 2,100 rows on an FP8 pool through the blocks: in one chunk, in chunks of 17, 64
/// and 1,000, and as a 1,024-token prefix written by an earlier request (its own step, its own
/// request) followed by the rest as one chunk of a second request whose table shares the
/// prefix's 64 blocks and has blocks of its own after them. Every schedule's outputs are
/// bit-identical, and equal to the BF16 kernel over the stored rows rounded on the CPU.
pub(super) fn fp8_chunk_reads_its_own_rounded_rows(
    gpu: &Gpu,
    _scratch: &std::path::Path,
) -> Result<(), String> {
    let kernels = Kernels::load(gpu.context()).map_err(text)?;
    let inputs = Inputs::new(gpu, 2300)?;
    let want = reference(gpu, &inputs)?;
    let whole = run_schedule(gpu, &kernels, &inputs, &chunks(&inputs, PROMPT))?;
    if let Some(diff) = first_difference(&want, &whole) {
        return Err(format!(
            "fp8_chunk_reads_its_own_rounded_rows: one chunk, against attention over the rows \
             rounded on the CPU: {diff}"
        ));
    }
    let entries = PREFIX / BLOCK_SIZE;
    let held = PROMPT.div_ceil(BLOCK_SIZE);
    let own: Vec<u32> = (0..POOL_BLOCKS as u32)
        .filter(|b| !inputs.blocks.contains(b))
        .take(held - entries)
        .collect();
    let mut second = inputs.blocks[..entries].to_vec();
    second.extend(own);
    let prefixed = [
        Step {
            request: 7,
            table: inputs.blocks[..entries].to_vec(),
            positions: 0..PREFIX,
        },
        Step {
            request: 8,
            table: second,
            positions: PREFIX..PROMPT,
        },
    ];
    let schedules: [(&str, Vec<Step>); 4] = [
        ("chunks of 17", chunks(&inputs, 17)),
        ("chunks of 64", chunks(&inputs, 64)),
        ("chunks of 1,000", chunks(&inputs, 1000)),
        (
            "a 1,024-token prefix written by an earlier request",
            prefixed.into(),
        ),
    ];
    for (what, steps) in &schedules {
        let got = run_schedule(gpu, &kernels, &inputs, steps)?;
        if let Some(diff) = first_difference(&whole, &got) {
            return Err(format!(
                "fp8_chunk_reads_its_own_rounded_rows: {what}, against one chunk: {diff}"
            ));
        }
    }
    println!(
        "INFO fp8_chunk_reads_its_own_rounded_rows: a prompt of {PROMPT} rows on an FP8 pool \
         through the blocks, in one chunk, in chunks of 17, 64 and 1,000 and after a \
         {PREFIX}-token prefix of an earlier request: bit-identical, and equal to attention over \
         every stored row rounded by round_trip_bf16_row"
    );
    Ok(())
}

/// A step that mixes a decode row and prompt rows through the blocks on an FP8 pool (0.4.0 K7:
/// the K3 review's M2, the block's decode dispatch and its pool mapping, and the K4 review's
/// minor 3, the decode output of a mixed step). Request 2's five prompt rows run first; then one
/// step holds request 2's decode row at position 5 and request 1's 20 prompt rows, each request
/// with its own blocks. Every output row of both steps equals, bit for bit, the BF16 kernels over
/// the BF16 store's rows rounded by `round_trip_bf16_row` on the CPU: `attention_decode` for the
/// decode row, `attention_prefill_mma_flash` for the prompt rows.
pub(super) fn fp8_mixed_step_through_the_blocks(
    gpu: &Gpu,
    _scratch: &std::path::Path,
) -> Result<(), String> {
    let kernels = Kernels::load(gpu.context()).map_err(text)?;
    let inputs = Inputs::new(gpu, 2500)?;
    let table_of = |request: u64| -> Vec<u32> { if request == 2 { vec![3] } else { vec![0, 1] } };
    let first: Vec<(u64, u32, RowKind)> = (0..5).map(|p| (2, p, RowKind::Prompt)).collect();
    let mut mixed = vec![(2, 5, RowKind::Decode)];
    mixed.extend((0..20).map(|p| (1, p, RowKind::Prompt)));
    let mut cache = pool(gpu, KvDtype::Fp8E4m3)?;
    let mut ws = Workspace::new(gpu, &SHAPE, mixed.len()).map_err(text)?;
    let (width, stride) = (HEADS * HEAD_DIM, inputs.at.stride);
    let (mut got, mut at) = (Vec::new(), 0);
    for rows in [&first, &mixed] {
        let n = rows.len();
        let batch_rows = rows
            .iter()
            .map(|&(request, position, kind)| Row {
                request: RequestId(request),
                position,
                token: 0,
                kind,
            })
            .collect();
        let mut requests: Vec<u64> = rows.iter().map(|r| r.0).collect();
        requests.dedup();
        let tables = requests
            .iter()
            .map(|&r| SeqBlocks {
                request: RequestId(r),
                blocks: table_of(r),
            })
            .collect();
        let batch = StepBatch::with_tables(batch_rows, vec![], tables).map_err(text)?;
        ws.upload_batch(gpu, &batch, torclm_model::PoolSlots::with_padding(CAPACITY))
            .map_err(text)?;
        let qkv = upload(gpu, &inputs.qkv[at * stride..(at + n) * stride])?;
        blocks::qk_norm_rope_and_store(
            gpu,
            &kernels,
            &SHAPE,
            n,
            (&qkv, inputs.at),
            (&inputs.q_norm, &inputs.k_norm),
            EPS,
            &ws.batch,
            &inputs.table,
            &mut ws.q,
            cache.layer_mut(0),
        )
        .map_err(text)?;
        blocks::attention(
            gpu,
            &kernels,
            &SHAPE,
            n,
            &ws.q,
            cache.layer(0),
            &ws.batch,
            &mut ws.attn,
        )
        .map_err(text)?;
        got.extend_from_slice(&download(gpu, &ws.attn)?[..n * width]);
        at += n;
    }
    let all: Vec<(u64, u32, RowKind)> = first.iter().chain(&mixed).copied().collect();
    let positions: Vec<u32> = all.iter().map(|r| r.1).collect();
    let slots: Vec<u32> = all
        .iter()
        .map(|&(r, p, _)| {
            table_of(r)[p as usize / BLOCK_SIZE] * BLOCK_SIZE as u32 + p % BLOCK_SIZE as u32
        })
        .collect();
    let (q, rounded) =
        bf16_store_rounded(gpu, &inputs, &inputs.qkv[..at * stride], &positions, &slots)?;
    let parts = [
        ("request 2's five prompt rows", Kind::PrefillMma, 0..5, 2),
        ("the mixed step's decode row", Kind::Decode, 5..6, 2),
        (
            "the mixed step's 20 prompt rows",
            Kind::PrefillMma,
            6..26,
            1,
        ),
    ];
    for (what, kind, rows, request) in parts {
        let launch = Launch {
            q: q[rows.start * width..rows.end * width].to_vec(),
            positions: positions[rows.clone()].to_vec(),
            seq: vec![0; rows.len()],
            tables: vec![table_of(request)],
            heads: HEADS,
        };
        let want = run(gpu, kind, &rounded, &launch, None, None)?;
        if let Some(diff) = first_difference(&want, &got[rows.start * width..rows.end * width]) {
            return Err(format!(
                "fp8_mixed_step_through_the_blocks: {what}, against {} over the rows rounded \
                 on the CPU: {diff}",
                kind.name()
            ));
        }
    }
    println!(
        "INFO fp8_mixed_step_through_the_blocks: 5 prompt rows, then a decode row beside 20 prompt \
         rows of another request, through the blocks on an FP8 pool: every output equal to \
         attention_decode or attention_prefill_mma over the stored rows rounded by \
         round_trip_bf16_row"
    );
    Ok(())
}

/// The block's refusal: on an FP8 pool, a step with prompt rows (20 of one request) and a decode
/// row (of another) under `attention_p=f32` is refused before either attention kernel launches;
/// under `attention_p=bf16` the same step runs.
pub(super) fn f32_prompt_rows_refused(gpu: &Gpu) -> Result<(), String> {
    let mut kernels = Kernels::load(gpu.context()).map_err(text)?;
    let mut cache = pool(gpu, KvDtype::Fp8E4m3)?;
    let mut ws = Workspace::new(gpu, &SHAPE, 21).map_err(text)?;
    let row = |request: u64, position: u32, kind: RowKind| Row {
        request: RequestId(request),
        position,
        token: 0,
        kind,
    };
    let mut rows: Vec<Row> = (0..20).map(|p| row(1, p, RowKind::Prompt)).collect();
    rows.push(row(2, 5, RowKind::Decode));
    let tables = vec![
        SeqBlocks {
            request: RequestId(1),
            blocks: vec![0, 1],
        },
        SeqBlocks {
            request: RequestId(2),
            blocks: vec![2],
        },
    ];
    let batch = StepBatch::with_tables(rows, vec![], tables).map_err(text)?;
    ws.upload_batch(gpu, &batch, torclm_model::PoolSlots::with_padding(CAPACITY))
        .map_err(text)?;
    let inputs = Inputs::new(gpu, 2400)?;
    let qkv = upload(gpu, &inputs.qkv[..21 * inputs.at.stride])?;
    blocks::qk_norm_rope_and_store(
        gpu,
        &kernels,
        &SHAPE,
        21,
        (&qkv, inputs.at),
        (&inputs.q_norm, &inputs.k_norm),
        EPS,
        &ws.batch,
        &inputs.table,
        &mut ws.q,
        cache.layer_mut(0),
    )
    .map_err(text)?;
    for (attention_p, refused) in [(AttentionP::F32, true), (AttentionP::Bf16, false)] {
        kernels.attention_p = attention_p;
        let before = launches::count();
        let outcome = blocks::attention(
            gpu,
            &kernels,
            &SHAPE,
            21,
            &ws.q,
            cache.layer(0),
            &ws.batch,
            &mut ws.attn,
        );
        let launched = launches::count() - before;
        match (refused, outcome) {
            (true, Err(ModelError::Shape { .. })) if launched == 0 => {}
            (true, other) => {
                return Err(format!(
                    "blocks::attention, FP8 pool, prompt rows under attention_p=f32: {} with \
                     {launched} launches",
                    other.map_or_else(|e| e.to_string(), |()| "accepted".to_string())
                ));
            }
            (false, Ok(())) if launched > 0 => {}
            (false, other) => {
                return Err(format!(
                    "blocks::attention, FP8 pool, a mixed step under attention_p=bf16: {} with \
                     {launched} launches",
                    other.map_or_else(|e| e.to_string(), |()| "accepted".to_string())
                ));
            }
        }
    }
    gpu.stream().synchronize().map_err(text)
}
