//! `engine_batch_rows_equal_alone` (0.7.0 V4), the run's mode: a decode row's logits are the
//! bits it gets alone, whatever the rows beside it in a decode step. That is what the decode
//! kernels promise (the tensor-core decode kernel in the default mode for NVFP4 weights, and under
//! `--gemm-a fp4` from 0.8.0 W3, the GEMV kernels otherwise): every row's products and sums are its own, at every batch size; decode
//! attention and the row-wise blocks are per row by construction.
//!
//! For 1, 4 and 8 requests (the first prompts in file order), on the session directly, two runs:
//! each prompt prefilled in a step of its own, then [`DECODE_STEPS`] decode steps of **all** the
//! requests together (one row each, fed the greedy id of its last logits); and each prompt alone,
//! its prefill in the same step of its own, then its decode steps of one row. Every decode
//! step's logits must be equal bit for bit. The prefills are the same steps in both runs, so the
//! K and V the decode rows read are the same bits; a difference is the decode step's.

use torclm_cache::{BLOCK_SIZE, blocks_for};
use torclm_engine::Step;
use torclm_model::{RequestId, Row, RowKind, SeqBlocks, StepBatch};

use super::{Bench, KV_TOKENS, text};

/// The request counts checked.
const BATCHES: [usize; 3] = [1, 4, 8];

/// Decode steps after the prefills.
const DECODE_STEPS: usize = 32;

/// The check.
pub(super) fn equal_alone(b: &mut Bench<'_, '_>) -> Result<(), String> {
    let prompts: Vec<(String, Vec<u32>)> = b
        .references
        .iter()
        .map(|r| (r.id.clone(), r.input_ids.clone()))
        .collect();
    let mut lines = Vec::new();
    for n in BATCHES {
        if prompts.len() < n {
            return Err(format!("{n} requests asked, {} prompts", prompts.len()));
        }
        let set = &prompts[..n];
        let tables = tables(set)?;
        let batched = decode(b, set, &tables, None)?;
        let mut rows = 0;
        for (i, (id, _)) in set.iter().enumerate() {
            let alone = decode(b, set, &tables, Some(i))?;
            for (step, (x, y)) in batched[i].iter().zip(&alone[0]).enumerate() {
                if let Some(j) = (0..x.len().max(y.len()))
                    .find(|&j| x.get(j).map(|v| v.to_bits()) != y.get(j).map(|v| v.to_bits()))
                {
                    return Err(format!(
                        "{n} requests, {id}, decode step {step}, logit {j}: {:?} batched against \
                         {:?} alone",
                        x.get(j),
                        y.get(j)
                    ));
                }
                rows += 1;
            }
        }
        lines.push(format!("{n} requests: {rows} decode rows equal"));
    }
    println!(
        "INFO engine_batch_rows_equal_alone: {} ({} decode steps a run; route {}): {}",
        b.session.precision().line(),
        DECODE_STEPS,
        b.session.linear_route().as_str(),
        lines.join("; ")
    );
    Ok(())
}

/// Each request's blocks, consecutive in the pool, with room for its decode steps.
fn tables(set: &[(String, Vec<u32>)]) -> Result<Vec<SeqBlocks>, String> {
    let mut tables = Vec::new();
    let mut next = 0u32;
    for (i, (_, ids)) in set.iter().enumerate() {
        let blocks = blocks_for(ids.len() + DECODE_STEPS) as u32;
        tables.push(SeqBlocks {
            request: RequestId(i as u64 + 1),
            blocks: (next..next + blocks).collect(),
        });
        next += blocks;
    }
    if next as usize * BLOCK_SIZE > KV_TOKENS {
        return Err(format!(
            "{next} blocks needed, the pool has {}",
            KV_TOKENS / BLOCK_SIZE
        ));
    }
    Ok(tables)
}

/// The decode logits of the requests of `set` (all, or only `only`): each prefilled in a step of
/// its own, then [`DECODE_STEPS`] decode steps of every request kept, together. Per request kept,
/// in order, its decode steps' logits (the prefill's last row first).
fn decode(
    b: &mut Bench<'_, '_>,
    set: &[(String, Vec<u32>)],
    tables: &[SeqBlocks],
    only: Option<usize>,
) -> Result<Vec<Vec<Vec<f32>>>, String> {
    let kept: Vec<usize> = (0..set.len())
        .filter(|&i| only.is_none_or(|o| o == i))
        .collect();
    let step = |b: &mut Bench<'_, '_>, rows: Vec<Row>, logit_rows: Vec<usize>| {
        // A step carries the tables of its own requests only.
        let own: Vec<SeqBlocks> = tables
            .iter()
            .filter(|t| rows.iter().any(|r: &Row| r.request == t.request))
            .cloned()
            .collect();
        let batch = StepBatch::with_tables(rows, logit_rows, own).map_err(text)?;
        b.session.step(&batch).map_err(text)
    };
    let mut out: Vec<Vec<Vec<f32>>> = vec![Vec::new(); kept.len()];
    for (k, &i) in kept.iter().enumerate() {
        let ids = &set[i].1;
        let rows: Vec<Row> = ids
            .iter()
            .zip(0u32..)
            .map(|(&token, position)| Row {
                request: RequestId(i as u64 + 1),
                position,
                token,
                kind: RowKind::Prompt,
            })
            .collect();
        let last = rows.len() - 1;
        let mut logits = step(b, rows, vec![last])?;
        out[k].push(logits.remove(0));
    }
    for d in 0..DECODE_STEPS {
        let rows: Vec<Row> = kept
            .iter()
            .enumerate()
            .map(|(k, &i)| Row {
                request: RequestId(i as u64 + 1),
                position: (set[i].1.len() + d) as u32,
                token: greedy(out[k].last().map_or(&[][..], Vec::as_slice)),
                kind: RowKind::Decode,
            })
            .collect();
        let logit_rows = (0..rows.len()).collect();
        let logits = step(b, rows, logit_rows)?;
        for (k, row) in logits.into_iter().enumerate() {
            out[k].push(row);
        }
    }
    // The prefill's row is the same step in both runs; only the decode rows are compared.
    for o in &mut out {
        o.remove(0);
    }
    Ok(out)
}

/// The id of the largest logit, the lowest id among equal maxima.
fn greedy(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}
