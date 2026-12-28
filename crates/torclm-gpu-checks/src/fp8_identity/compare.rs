//! `fp8_model_equals_dequantized_copy` and `nvfp4_model_equals_dequantized_copy`: the quantized
//! model and its dequantized BF16 copy, two sessions in one process, run in lockstep on the
//! references' prompts and compared logit by logit, bit for bit: the prompts prefilled in one
//! step, then a number of decode steps ([`FP8_DECODE_STEPS`], [`NVFP4_DECODE_STEPS`]; each
//! request fed its greedy id), as one batch of every prompt and with each prompt alone, in the default
//! route (decode rows on the tensor-core decode kernel in the default mode, on the GEMV kernels
//! under `--exact`; prompt rows on the tensor-core GEMM; the copy routed as the quantized
//! checkpoint) and the reproducible one (every row on the GEMM), under the run's precision.
//!
//! Planted first: the copy bound with two tensors of one shape swapped (the first such pair in
//! name order that are not part of a fused weight: the embedding and the head on an untied
//! checkpoint) must give other logits for the first prompt, so the comparison is seen to read
//! the copy's own weights.

use std::path::Path;

use torclm_cache::{BLOCK_SIZE, blocks_for};
use torclm_engine::{Session, SessionOptions, Step};
use torclm_gpu::{Arena, DEFAULT_HOST_RESERVE_BYTES, Gpu};
use torclm_model::plan::serve_request;
use torclm_model::{Family, RequestId, Row, RowKind, SeqBlocks, StepBatch, WeightMap};
use torclm_oracle::read_dir;

use super::text;

/// Decode steps after each prefill, for an FP8 checkpoint (0.3.0's).
pub(crate) const FP8_DECODE_STEPS: usize = 16;

/// Decode steps after each prefill, for an NVFP4 checkpoint (0.6.0's: 64).
pub(crate) const NVFP4_DECODE_STEPS: usize = 64;

/// The longest request (`02-long-text` is 1,143 prompt tokens).
const CONTEXT: usize = 4096;

/// Token slots of each session's pool: room for the eight prompts with their decode steps.
const KV_TOKENS: usize = 4096;

/// Rows of a step: the eight prompts prefill in one (1,820 rows).
const STEP_ROWS: usize = 2048;

/// A prompt: its id and its token ids.
type Prompt<'a> = (&'a str, &'a [u32]);

/// What the check runs on: the quantized model's family, arena and map, the copy's, and the
/// decode steps after each prefill.
pub(crate) struct Parts {
    pub family: Box<dyn Family>,
    pub arena: Arena,
    pub weights: WeightMap,
    pub copy: Arena,
    pub copy_weights: WeightMap,
    pub decode_steps: usize,
}

/// The pools and workspaces of the two sessions (the memory plan's share besides the weights).
pub(crate) fn sessions_bytes(family: &dyn Family) -> u64 {
    let request = serve_request(
        0,
        &family.state_spec().with_kv(crate::precision().kv),
        family.shape(),
        KV_TOKENS,
        options().step_geometry(),
        0,
    );
    request.total().saturating_mul(2)
}

fn options() -> SessionOptions {
    SessionOptions {
        context: CONTEXT,
        kv_tokens: KV_TOKENS,
        step_rows: STEP_ROWS,
        // The comparison's steps hold up to this many requests.
        max_running: torclm_model::MAX_LOGIT_ROWS,
        reserve: DEFAULT_HOST_RESERVE_BYTES,
        reproducible: false,
        precision: crate::precision(),
        launch: crate::launch_options(),
    }
}

pub(crate) fn model_equals_copy(
    gpu: &Gpu,
    oracle_dir: &Path,
    parts: Parts,
) -> Result<torclm_families::CheckOutcome, String> {
    let (_, references) = read_dir(oracle_dir).map_err(text)?;
    let prompts: Vec<Prompt<'_>> = references
        .iter()
        .map(|r| (r.id.as_str(), r.input_ids.as_slice()))
        .collect();
    let Parts {
        family,
        arena,
        weights,
        copy,
        copy_weights,
        decode_steps,
    } = parts;
    let options = options();
    let as_bf16 = || family.dequantized().map_err(text);
    let (bf16, bf16_planted) = (as_bf16()?, as_bf16()?);
    let mut fp8 = Session::from_weights(gpu, family, arena, &weights, &options).map_err(text)?;
    // The copy is routed as the quantized checkpoint (`Session::route_as`), so in the
    // checkpoint's default configuration both take the tensor-core decode kernel, `lm_head`
    // included (0.7.0 V12: the BF16 kernel shares the quantized kernels' order). In an opt-in
    // configuration whose route sends NVFP4 decode rows to the tc kernel but BF16 ones to the
    // GEMV, the two compare on the reproducible route only; `--exact` keeps the GEMV route for
    // both, and both routes compare.
    let quantized = fp8.weight_format();
    let default_route = fp8.route_for(false);
    let same_kernels = fp8.decode_rows_on_tc()
        == torclm_model::blocks::decode_rows_on_tc(
            default_route,
            torclm_model::blocks::LinearFormat::Bf16,
        );
    let routes: &[bool] = if same_kernels {
        &[false, true]
    } else {
        &[true]
    };
    fp8.set_reproducible(routes[0]);

    // Planted: two tensors of one shape swapped in the copy's map.
    let (swapped, planted_weights) = swap_first_pair(&copy_weights)?;
    let mut planted =
        Session::from_weights(gpu, bf16_planted, copy, &planted_weights, &options).map_err(text)?;
    planted.route_as(quantized);
    planted.set_reproducible(routes[0]);
    let caught = lockstep(&mut fp8, &mut planted, &prompts[..1], decode_steps);
    let planted_line = match caught {
        Err(Difference::Logits(at)) => format!("planted ({swapped}) differs at {at}"),
        Err(Difference::Run(e)) => return Err(format!("the planted run: {e}")),
        Ok(_) => {
            return Err(format!(
                "the planted fault ({swapped}) gave the same logits"
            ));
        }
    };
    let copy = planted.into_arena();
    let mut copy = Session::from_weights(gpu, bf16, copy, &copy_weights, &options).map_err(text)?;
    copy.route_as(quantized);

    let (mut runs, mut steps, mut rows) = (0, 0, 0);
    for &reproducible in routes {
        fp8.set_reproducible(reproducible);
        copy.set_reproducible(reproducible);
        let route = if reproducible {
            "reproducible"
        } else {
            "default"
        };
        let mut schedules: Vec<(String, Vec<Prompt<'_>>)> =
            vec![("the 8 prompts batched".to_string(), prompts.clone())];
        schedules.extend(prompts.iter().map(|p| (format!("{} alone", p.0), vec![*p])));
        for (label, batch) in schedules {
            let (s, r) =
                lockstep(&mut fp8, &mut copy, &batch, decode_steps).map_err(|d| match d {
                    Difference::Logits(at) => {
                        format!("{route} route, {label}: logits differ at {at}")
                    }
                    Difference::Run(e) => format!("{route} route, {label}: {e}"),
                })?;
            runs += 1;
            steps += s;
            rows += r;
        }
    }
    let vocab = fp8.vocab();
    let which = if routes.len() == 2 {
        format!(
            "default route ({}) and reproducible route",
            default_route.as_str()
        )
    } else {
        format!(
            "reproducible route only: the default route ({}) sends this configuration's quantized \
             decode rows to the tensor-core decode kernel and BF16 ones to the GEMV",
            default_route.as_str()
        )
    };
    Ok(torclm_families::CheckOutcome::PassWith(format!(
        "{} ({which}, the prompts batched and each alone): {runs} runs, {steps} steps \
         ({decode_steps} decode steps a run), {rows} logit rows of {vocab}, every bit equal; \
         {planted_line}",
        crate::precision().line()
    )))
}

/// Why two runs part.
enum Difference {
    /// A step's logits differ: where.
    Logits(String),
    /// A step failed.
    Run(String),
}

/// Runs `prompts` (ids) on both sessions in lockstep: one prefill step of every prompt, then
/// `decode_steps` decode steps of one row each, each request fed the greedy id of its last
/// logits (the lowest id among equal maxima). Compares every step's logits by their bits. The
/// requests' blocks are consecutive in the pool. Returns the steps and the logit rows compared.
fn lockstep(
    a: &mut Session<'_>,
    b: &mut Session<'_>,
    prompts: &[Prompt<'_>],
    decode_steps: usize,
) -> Result<(usize, usize), Difference> {
    let run = |e: String| Difference::Run(e);
    let mut tables = Vec::new();
    let mut next = 0u32;
    for (i, (_, ids)) in prompts.iter().enumerate() {
        let blocks = blocks_for(ids.len() + decode_steps) as u32;
        tables.push(SeqBlocks {
            request: RequestId(i as u64 + 1),
            blocks: (next..next + blocks).collect(),
        });
        next += blocks;
    }
    if next as usize * BLOCK_SIZE > KV_TOKENS {
        return Err(run(format!(
            "{next} blocks needed, the pool has {}",
            KV_TOKENS / BLOCK_SIZE
        )));
    }
    let mut rows = Vec::new();
    let mut logit_rows = Vec::new();
    for (i, (_, ids)) in prompts.iter().enumerate() {
        rows.extend(ids.iter().zip(0u32..).map(|(&token, position)| Row {
            request: RequestId(i as u64 + 1),
            position,
            token,
            kind: RowKind::Prompt,
        }));
        logit_rows.push(rows.len() - 1);
    }
    let (mut steps, mut compared) = (0, 0);
    let mut batch =
        StepBatch::with_tables(rows, logit_rows, tables.clone()).map_err(|e| run(text(e)))?;
    for step in 0..=decode_steps {
        let x = a.step(&batch).map_err(|e| run(text(e)))?;
        let y = b.step(&batch).map_err(|e| run(text(e)))?;
        if x.len() != y.len() {
            return Err(run(format!(
                "step {step}: {} logit rows against {}",
                x.len(),
                y.len()
            )));
        }
        for (r, (x, y)) in x.iter().zip(&y).enumerate() {
            if x.len() != y.len() {
                let p = prompts[r].0;
                return Err(run(format!(
                    "step {step}, {p}: {} logits against {}",
                    x.len(),
                    y.len()
                )));
            }
            if let Some(j) = (0..x.len()).find(|&j| x[j].to_bits() != y[j].to_bits()) {
                return Err(Difference::Logits(format!(
                    "step {step}, {}, logit {j}: {} against {}",
                    prompts[r].0, x[j], y[j]
                )));
            }
        }
        steps += 1;
        compared += x.len();
        if step == decode_steps {
            break;
        }
        let rows: Vec<Row> = prompts
            .iter()
            .zip(&x)
            .enumerate()
            .map(|(i, ((_, ids), logits))| Row {
                request: RequestId(i as u64 + 1),
                position: (ids.len() + step) as u32,
                token: greedy(logits),
                kind: RowKind::Decode,
            })
            .collect();
        let logit_rows = (0..rows.len()).collect();
        batch =
            StepBatch::with_tables(rows, logit_rows, tables.clone()).map_err(|e| run(text(e)))?;
    }
    Ok((steps, compared))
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

/// `weights` with the regions of the first two tensors of one shape swapped (in name order,
/// outside every fused weight), and what was swapped.
fn swap_first_pair(weights: &WeightMap) -> Result<(String, WeightMap), String> {
    let fused: Vec<_> = weights.fused.values().collect();
    let outside = |r: &torclm_gpu::Region| {
        fused
            .iter()
            .all(|f| r.offset + r.bytes <= f.offset || r.offset >= f.offset + f.bytes)
    };
    let lone: Vec<(&String, &torclm_gpu::Region, &Vec<u64>)> = weights
        .entries
        .iter()
        .filter(|(_, (r, i))| outside(r) && i.shape.len() == 2)
        .map(|(n, (r, i))| (n, r, &i.shape))
        .collect();
    let (a, b) = lone
        .iter()
        .enumerate()
        .find_map(|(i, x)| lone[i + 1..].iter().find(|y| y.2 == x.2).map(|y| (x, y)))
        .ok_or("no two tensors of one shape to swap")?;
    let mut planted = weights.clone();
    if let Some(entry) = planted.entries.get_mut(a.0) {
        entry.0 = *b.1;
    }
    if let Some(entry) = planted.entries.get_mut(b.0) {
        entry.0 = *a.1;
    }
    Ok((format!("`{}` and `{}` swapped", a.0, b.0), planted))
}
