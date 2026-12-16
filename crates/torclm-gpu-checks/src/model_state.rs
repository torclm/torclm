//! The state of the served shape on the device, without the weights:
//!
//! - `kv_and_workspace_allocate`: the KV cache and the workspace at the default context cap
//!   allocate; a batch uploads and reads back equal; a batch that does not fit is refused before
//!   any launch; and a context that does not fit in memory is refused by the plan, before
//!   allocating anything.
//! - `kv_fp8_plans_and_allocates`: the same at the default context cap with an FP8 pool (0.4.0
//!   K7): 76,032 bytes a token (36 layers × 8 KV heads × keys and values × 128 codes and a 4-byte
//!   scale), allocated as planned; a context beyond memory refused by the plan with the FP8
//!   figure, before allocating anything.
//! - `kv_pool_allocates`: the checks' pool of 32,768 token slots allocates what the plan
//!   counts, in BF16 and in FP8 (codes and scales), and a batch of three requests with their
//!   block tables uploads its slots and tables.
//! - `memory_probe`: the CUDA probe the session plans with gives back everything it took.

use std::path::Path;

use torclm_engine::PROBE_CHUNK_BYTES;
use torclm_gpu::{
    DEFAULT_HOST_RESERVE_BYTES, Gpu, mem_available_bytes, plan, probe_allocatable_then,
};
use torclm_model::plan::{run_request, serve_request};
use torclm_model::{
    BatchError, KvCache, KvDtype, LayerState, ModelError, ModelShape, PromptRun, RequestId, Row,
    RowKind, SeqBlocks, StateSpec, StepBatch, Workspace,
};

use crate::checks::Check;

/// The shape of the served model (the numbers of its `config.json`).
const SHAPE: ModelShape = ModelShape {
    hidden: 4096,
    layers: 36,
    heads: 32,
    kv_heads: 8,
    head_dim: 128,
    intermediate: 12288,
    vocab: 151_936,
    max_positions: 40_960,
};

/// The default context cap.
const CONTEXT: usize = 4096;

/// The checks' KV pool: 32,768 token slots (2,048 blocks, 4.83 GB at the served shape).
const KV_TOKENS: usize = 32_768;

/// Every check of this module.
pub fn all() -> Vec<Check> {
    vec![
        ("kv_and_workspace_allocate", kv_and_workspace_allocate),
        ("kv_fp8_plans_and_allocates", kv_fp8_plans_and_allocates),
        ("kv_pool_allocates", kv_pool_allocates),
        ("memory_probe", memory_probe),
    ]
}

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// The state the served shape declares: full attention in every layer.
fn spec() -> StateSpec {
    StateSpec {
        layers: vec![
            LayerState::FullAttentionKv {
                kv_heads: SHAPE.kv_heads,
                head_dim: SHAPE.head_dim,
                dtype: KvDtype::Bf16,
            };
            SHAPE.layers
        ],
    }
}

fn row(position: u32, token: u32) -> Row {
    Row {
        request: RequestId(1),
        position,
        token,
        kind: RowKind::Prompt,
    }
}

fn kv_and_workspace_allocate(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let text = |e: &dyn std::fmt::Display| e.to_string();
    let spec = spec();

    // The plan for the default cap fits (the weights are not allocated here: this
    // check is about the two buffers), and its numbers are the ones the buffers take.
    let request = run_request(0, &spec, &SHAPE, CONTEXT);
    let available = mem_available_bytes().map_err(|e| text(&e))?;
    plan(available, DEFAULT_HOST_RESERVE_BYTES, request).map_err(|e| text(&e))?;

    let kv = KvCache::new(gpu, &spec, CONTEXT).map_err(|e| text(&e))?;
    let mut ws = Workspace::new(gpu, &SHAPE, CONTEXT).map_err(|e| text(&e))?;
    let kv_bytes = kv.allocated_bytes();
    if kv_bytes != request.state {
        return Err(format!(
            "KV cache {kv_bytes} bytes, the plan said {}",
            request.state
        ));
    }
    println!(
        "INFO KV cache {} MiB, workspace {} MiB at {CONTEXT} tokens",
        request.state >> 20,
        request.workspace >> 20
    );

    // A three-row batch reads back equal.
    let batch = StepBatch::new(vec![row(0, 9707), row(1, 11), row(2, 151_935)], vec![2])
        .map_err(|e| text(&e))?;
    ws.upload_batch(gpu, &batch, kv.capacity())
        .map_err(|e| text(&e))?;
    let ids = ws
        .batch
        .ids()
        .to_host_vec(gpu.stream())
        .map_err(|e| text(&e))?;
    let paged = ws.batch.paged_rows().map_err(|e| text(&e))?;
    let positions = paged
        .positions()
        .to_host_vec(gpu.stream())
        .map_err(|e| text(&e))?;
    let rope_rows = ws.batch.rope_rows().map_err(|e| text(&e))?;
    let slots = rope_rows
        .slots()
        .to_host_vec(gpu.stream())
        .map_err(|e| text(&e))?;
    // One request at the identity table: position p is slot p.
    if ids != [9707, 11, 151_935] || positions != [0, 1, 2] || slots != [0, 1, 2] {
        return Err(format!(
            "read back ids {ids:?}, positions {positions:?}, slots {slots:?}"
        ));
    }
    if paged.table_width() != CONTEXT / 16 || paged.pool_blocks() != CONTEXT / 16 {
        return Err(format!(
            "the identity table is {} wide over {} blocks",
            paged.table_width(),
            paged.pool_blocks()
        ));
    }

    // A batch that does not fit the cache or the vocabulary is refused by the upload.
    for (what, bad) in [
        ("a position at the cap", row(CONTEXT as u32, 1)),
        ("an id at the vocabulary size", row(0, SHAPE.vocab as u32)),
    ] {
        let batch = StepBatch::new(vec![bad], vec![0]).map_err(|e| text(&e))?;
        if ws.upload_batch(gpu, &batch, kv.capacity()).is_ok() {
            return Err(format!("{what} was accepted"));
        }
    }
    // The refused uploads left the previous batch whole.
    let after = ws
        .batch
        .ids()
        .to_host_vec(gpu.stream())
        .map_err(|e| text(&e))?;
    if after != [9707, 11, 151_935] || ws.batch.rows() != 3 {
        return Err(format!("a refused upload changed the batch: ids {after:?}"));
    }
    if Workspace::new(gpu, &SHAPE, 0).is_ok() {
        return Err("a workspace of zero rows was allocated".to_string());
    }
    drop((kv, ws));

    // A context far beyond memory is refused by the plan with its numbers, allocating nothing.
    let huge = usize::try_from(available / spec.bytes_per_token() + 1).map_err(|e| text(&e))?;
    match plan(
        available,
        DEFAULT_HOST_RESERVE_BYTES,
        run_request(0, &spec, &SHAPE, huge),
    ) {
        Ok(_) => Err(format!("a context of {huge} tokens was planned")),
        Err(e) => {
            println!("INFO refused as planned: context {huge} tokens ({e})");
            Ok(())
        }
    }
}

/// Bytes a token in an FP8 pool at the served shape: `36 × 8 × 2 × (128 + 4)` (design §3).
const FP8_BYTES_PER_TOKEN: u64 = 76_032;

fn kv_fp8_plans_and_allocates(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let bf16_per_token = spec().bytes_per_token();
    let spec = spec().with_kv(KvDtype::Fp8E4m3);
    let per_token = spec.bytes_per_token();
    if per_token != FP8_BYTES_PER_TOKEN {
        return Err(format!(
            "an FP8 pool takes {per_token} bytes a token, not {FP8_BYTES_PER_TOKEN}"
        ));
    }
    let request = run_request(0, &spec, &SHAPE, CONTEXT);
    let available = mem_available_bytes().map_err(text)?;
    plan(available, DEFAULT_HOST_RESERVE_BYTES, request).map_err(text)?;
    let kv = KvCache::new(gpu, &spec, CONTEXT).map_err(text)?;
    let want = per_token * CONTEXT as u64;
    if kv.dtype() != KvDtype::Fp8E4m3
        || kv.allocated_bytes() != request.state
        || kv.allocated_bytes() != want
    {
        return Err(format!(
            "an FP8 pool of {CONTEXT} tokens allocated {} bytes ({}); the plan counts {}, the \
             figure is {want}",
            kv.allocated_bytes(),
            kv.dtype().as_str(),
            request.state
        ));
    }
    println!(
        "INFO FP8 KV cache: {per_token} bytes a token, {} MiB at {CONTEXT} tokens (BF16: {} MiB)",
        request.state >> 20,
        (bf16_per_token * CONTEXT as u64) >> 20
    );
    drop(kv);
    let huge = usize::try_from(available / per_token + 1).map_err(text)?;
    match plan(
        available,
        DEFAULT_HOST_RESERVE_BYTES,
        run_request(0, &spec, &SHAPE, huge),
    ) {
        Ok(_) => Err(format!("an FP8 context of {huge} tokens was planned")),
        Err(e) => {
            println!("INFO refused as planned: FP8 context {huge} tokens ({e})");
            Ok(())
        }
    }
}

/// The rows of a request: `positions` of `kind`, token 1.
fn rows(request: u64, positions: std::ops::Range<u32>, kind: RowKind) -> Vec<Row> {
    positions
        .map(|position| Row {
            request: RequestId(request),
            position,
            token: 1,
            kind,
        })
        .collect()
}

fn kv_pool_allocates(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let spec = spec();
    let request = serve_request(0, &spec, &SHAPE, KV_TOKENS, 64, 0);
    let kv = KvCache::new(gpu, &spec, KV_TOKENS).map_err(text)?;
    if kv.allocated_bytes() != request.state || kv.blocks() != 2048 || kv.capacity() != KV_TOKENS {
        return Err(format!(
            "a pool of {} blocks, {} slots, {} bytes; the plan counts {} bytes",
            kv.blocks(),
            kv.capacity(),
            kv.allocated_bytes(),
            request.state
        ));
    }
    println!(
        "INFO KV pool {KV_TOKENS} tokens: {} blocks, {:.2} GB",
        kv.blocks(),
        kv.allocated_bytes() as f64 / 1e9
    );
    // The FP8 pool of the same slots: codes and a scale per slot and KV head, as planned.
    let fp8_spec = spec.clone().with_kv(KvDtype::Fp8E4m3);
    let fp8_request = serve_request(0, &fp8_spec, &SHAPE, KV_TOKENS, 64, 0);
    let fp8 = KvCache::new(gpu, &fp8_spec, KV_TOKENS).map_err(text)?;
    if fp8.allocated_bytes() != fp8_request.state || fp8.dtype() != KvDtype::Fp8E4m3 {
        return Err(format!(
            "an FP8 pool of {} bytes ({}); the plan counts {} bytes",
            fp8.allocated_bytes(),
            fp8.dtype().as_str(),
            fp8_request.state
        ));
    }
    drop(fp8);
    let mut ws = Workspace::new(gpu, &SHAPE, 64).map_err(text)?;

    // Three requests: a prompt chunk crossing a block boundary, a decode row in its third block,
    // and the start of a prompt in the pool's last block.
    let tables = vec![
        SeqBlocks {
            request: RequestId(1),
            blocks: vec![100, 5],
        },
        SeqBlocks {
            request: RequestId(2),
            blocks: vec![9, 2047, 33],
        },
        SeqBlocks {
            request: RequestId(3),
            blocks: vec![1500],
        },
    ];
    let mut batch_rows = rows(1, 14..18, RowKind::Prompt);
    batch_rows.extend(rows(2, 40..41, RowKind::Decode));
    batch_rows.extend(rows(3, 0..3, RowKind::Prompt));
    let batch = StepBatch::with_tables(batch_rows, vec![3, 4, 7], tables.clone()).map_err(text)?;
    ws.upload_batch(gpu, &batch, kv.capacity()).map_err(text)?;

    let read =
        |buffer: &cuda_core::DeviceBuffer<u32>| buffer.to_host_vec(gpu.stream()).map_err(text);
    let rope_rows = ws.batch.rope_rows().map_err(text)?;
    let paged = ws.batch.paged_rows().map_err(text)?;
    let slots = read(rope_rows.slots())?;
    let want_slots = [1614, 1615, 80, 81, 536, 24_000, 24_001, 24_002];
    let (seq, matrix) = (read(paged.seq())?, read(paged.tables())?);
    let none = u32::MAX;
    let want_matrix = [100, 5, none, 9, 2047, 33, 1500, none, none];
    let decode = read(ws.batch.decode_rows().map_err(text)?.rows())?;
    let prompt = read(ws.batch.prompt_rows().map_err(text)?.set().rows())?;
    let runs = [
        PromptRun {
            first_row: 0,
            rows: 4,
            seq: 0,
        },
        PromptRun {
            first_row: 5,
            rows: 3,
            seq: 2,
        },
    ];
    if slots != want_slots
        || seq != [0, 0, 0, 0, 1, 2, 2, 2]
        || matrix != want_matrix
        || paged.table_width() != 3
        || paged.pool_blocks() != 2048
        || decode != [4]
        || prompt != [0, 1, 2, 3, 5, 6, 7]
        || ws.batch.prompt_runs() != runs
    {
        return Err(format!(
            "read back slots {slots:?}, sequences {seq:?}, tables {matrix:?}, decode rows \
             {decode:?}, prompt rows {prompt:?}, runs {:?}",
            ws.batch.prompt_runs()
        ));
    }
    println!("INFO KV pool: 3 requests, 8 rows uploaded at slots {slots:?}");

    // A block past the pool is refused at upload, and a block in two tables when the batch is
    // made: before anything reaches the device.
    let past = vec![SeqBlocks {
        request: RequestId(1),
        blocks: vec![2048],
    }];
    let batch =
        StepBatch::with_tables(rows(1, 0..1, RowKind::Prompt), vec![0], past).map_err(text)?;
    match ws.upload_batch(gpu, &batch, kv.capacity()) {
        Err(ModelError::Batch(BatchError::BlockOutOfRange { block: 2048, .. })) => {}
        other => return Err(format!("a block past the pool: {other:?}")),
    }
    let mut shared = tables;
    shared[2].blocks = vec![5];
    let mut batch_rows = rows(1, 14..18, RowKind::Prompt);
    batch_rows.extend(rows(3, 0..1, RowKind::Prompt));
    shared.remove(1);
    match StepBatch::with_tables(batch_rows, vec![], shared) {
        Err(BatchError::SharedBlock { block: 5 }) => Ok(()),
        other => Err(format!("a block in two tables: {other:?}")),
    }
}

/// The CUDA probe the session plans with, at `min(36 GB, MemAvailable - 12 GiB)`: it reports the
/// bytes it obtained and gives every one back before it returns (`MemAvailable` after no more
/// than 1 GiB below before).
fn memory_probe(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    const GIB: u64 = 1 << 30;
    let gib = |b: u64| b as f64 / GIB as f64;
    // Let the memory earlier checks dropped come back first: cuda-core frees a buffer on a
    // worker thread after its stream's work is done, so wait for the device, then give that
    // thread a moment. Then "before" is settled, and a loss across the probe is the probe's.
    gpu.context().synchronize().map_err(text)?;
    std::thread::sleep(std::time::Duration::from_millis(500));
    let before = mem_available_bytes().map_err(text)?;
    let wanted = 36_000_000_000u64.min(before.saturating_sub(12 * GIB));
    let mut during = None;
    let obtained = probe_allocatable_then(gpu, wanted, PROBE_CHUNK_BYTES, |_| {
        during = Some(mem_available_bytes());
    })
    .map_err(text)?;
    let during = during
        .ok_or("the probe never held its memory")?
        .map_err(text)?;
    let after = mem_available_bytes().map_err(text)?;
    println!(
        "INFO memory probe: asked {:.2} GB, obtained {:.2} GB; MemAvailable before {:.2} GiB, \
         during {:.2} GiB, after {:.2} GiB",
        wanted as f64 / 1e9,
        obtained as f64 / 1e9,
        gib(before),
        gib(during),
        gib(after)
    );
    // Other processes move MemAvailable too, so only a loss of more than 1 GiB counts.
    if after.saturating_add(GIB) < before {
        return Err(format!(
            "MemAvailable fell from {:.2} GiB to {:.2} GiB across the probe",
            gib(before),
            gib(after)
        ));
    }
    Ok(())
}
