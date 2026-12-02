//! `kv_and_workspace_allocate`: the KV cache and the workspace of the served shape, at the
//! default context cap, allocate; a batch uploads and reads back equal; a batch that does not
//! fit is refused before any launch; and a context that does not fit in memory is refused by
//! the plan, before allocating anything.

use std::path::Path;

use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, Gpu, mem_available_bytes, plan};
use torclm_model::plan::run_request;
use torclm_model::{
    Dtype, KvCache, LayerState, ModelShape, RequestId, Row, RowKind, StateSpec, StepBatch,
    Workspace,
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

/// Every check of this module.
pub fn all() -> Vec<Check> {
    vec![("kv_and_workspace_allocate", kv_and_workspace_allocate)]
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
    let spec = StateSpec {
        layers: vec![
            LayerState::FullAttentionKv {
                kv_heads: SHAPE.kv_heads,
                head_dim: SHAPE.head_dim,
                dtype: Dtype::BF16,
            };
            SHAPE.layers
        ],
    };

    // The plan for the default cap fits (the weights are not allocated here: this
    // check is about the two buffers), and its numbers are the ones the buffers take.
    let request = run_request(0, &spec, &SHAPE, CONTEXT);
    let available = mem_available_bytes().map_err(|e| text(&e))?;
    plan(available, DEFAULT_HOST_RESERVE_BYTES, request).map_err(|e| text(&e))?;

    let kv = KvCache::new(gpu, &spec, CONTEXT).map_err(|e| text(&e))?;
    let mut ws = Workspace::new(gpu, &SHAPE, CONTEXT).map_err(|e| text(&e))?;
    let kv_bytes: u64 = (0..kv.layer_count())
        .map(|i| {
            let (k, v) = kv.layer(i).buffers();
            ((k.len() + v.len()) * 2) as u64
        })
        .sum();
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
    let ids = ws.ids().to_host_vec(gpu.stream()).map_err(|e| text(&e))?;
    let positions = ws
        .positions()
        .to_host_vec(gpu.stream())
        .map_err(|e| text(&e))?;
    if ids != [9707, 11, 151_935] || positions != [0, 1, 2] {
        return Err(format!("read back ids {ids:?}, positions {positions:?}"));
    }
    if ws.rope_positions().map_err(|e| text(&e))?.len() != 3 {
        return Err("the RoPE positions do not hold 3 rows".to_string());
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
    let after = ws.ids().to_host_vec(gpu.stream()).map_err(|e| text(&e))?;
    if after != [9707, 11, 151_935] || ws.batch_rows() != 3 {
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
