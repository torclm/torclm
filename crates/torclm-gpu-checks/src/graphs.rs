//! CUDA graphs of decode steps against the eager loop, on a real checkpoint (0.5.0 T5).
//!
//! Every check here runs steps twice on one session, once replaying its graphs and once with
//! graphs off (every step eager, unpadded), and demands the same bits: every logit, and every
//! KV slot the steps wrote, in every layer ([`cases`]). A step expected to replay must replay
//! (the session counts its replays), so no check passes by running eager twice.
//!
//! The sessions use the production `max_running` of 8 (and 32 where a bucket above 16 is the
//! point), on purpose: the graph set is the one `serve` captures. Their pools begin with a
//! history prefilled from a real prompt, so a decode row at 40,000 positions reads 40,000 real
//! keys.
//!
//! - `graphs_equal_eager_every_bucket`: each of the 40 keys (row buckets 1, 2, 4, 8 and the
//!   verify bucket 16 x split buckets 1 to 80), 20 steps each (5 verify steps of 9 to 16 rows
//!   of one request for the bucket of 16), the rows changing within the bucket and every step
//!   new tokens at new positions.
//! - `graphs_equal_eager_at_the_longest_context`: rows reaching position 40,959, and with YaRN
//!   131,071 (the widest table and the top split bucket, 80 and 256).
//! - `graphs_equal_eager_at_bucket_edges`: contexts of 511, 512 and 513 positions and
//!   conversations crossing a split bucket (512, 1,024, 32,768); the rows changing bucket
//!   mid-conversation (3 rows padded to 4 among them); with `max_running` 32, 17 rows padded to
//!   32 and 33 rows (a request recomputing two) eager.
//! - `padding_entries_are_restaged_after_a_prompt_step`: a prompt step of 300 rows, then a
//!   3-row decode step replaying the bucket of 4.
//! - `graph_pool_outside_padding_unchanged`: the whole planned pool, every layer, before and
//!   after a padded replay: only the real rows' slots changed.
//! - `reproducible_toggle_recaptures`, `capture_failure_runs_eager`,
//!   `graph_replay_keeps_pdl_order`: [`modes`].
//! - `verify_step_logits_equal_one_row_steps`, `verify_graphs_within_their_reserve`: the
//!   verify step of speculative decoding (0.7.0), [`verify`].

mod cases;
mod edges;
mod modes;
mod tiny;
mod verify;

use std::path::Path;

use torclm_engine::{Session, SessionOptions};
use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, Gpu};
use torclm_model::HfOverrides;
use torclm_model::graphs::DecodeGraphs;

use crate::checks::Check;
use crate::kernels_rows::text;
use crate::oracle_match::open_session;
use cases::{Blocks, Case, Conversation, fill_history, graphs_equal_eager, step};

/// The checks that open the model, in the order they run.
pub const NAMES: [&str; 10] = [
    "graphs_equal_eager_every_bucket",
    "graphs_equal_eager_at_the_longest_context",
    "graphs_equal_eager_at_bucket_edges",
    "padding_entries_are_restaged_after_a_prompt_step",
    "graph_pool_outside_padding_unchanged",
    "reproducible_toggle_recaptures",
    "graph_replay_keeps_pdl_order",
    "verify_step_logits_equal_one_row_steps",
    "verify_graphs_within_their_reserve",
    "capture_failure_runs_eager",
];

/// The checks on the tiny model, which need no model folder (and run under the sanitizer).
pub fn tiny_checks() -> Vec<Check> {
    tiny::all()
}

/// The served 8B's context.
const CONTEXT: usize = 40_960;
/// The history: every block but the last of a 40,960-position context.
const HISTORY: u32 = (CONTEXT / 16) as u32 - 1;
/// The planned pool: the history and 1,024 blocks of conversations.
const POOL: u32 = HISTORY + 1 + 1024;
/// Steps of a conversation.
const STEPS: usize = 20;
/// Rows of a prefill chunk (and the workspace's rows).
const STEP_ROWS: usize = 2048;

/// A session of `context` positions, `max_running` requests and a pool of `pool` blocks, its
/// history prefilled.
fn open<'g>(
    gpu: &'g Gpu,
    model_dir: &Path,
    overrides: &HfOverrides,
    (context, max_running, pool, history): (usize, usize, u32, u32),
) -> Result<Session<'g>, String> {
    let options = SessionOptions {
        context,
        kv_tokens: pool as usize * 16,
        step_rows: STEP_ROWS,
        max_running,
        reserve: DEFAULT_HOST_RESERVE_BYTES,
        reproducible: false,
        precision: crate::precision(),
        launch: crate::launch_options(),
    };
    let family = || torclm_families::open_with(model_dir, overrides).map_err(text);
    let mut session = open_session(gpu, model_dir, &family, &options)?;
    println!(
        "INFO graphs: a session of {context} positions, max_running {max_running}, a pool of \
         {pool} blocks; {}",
        session.launch_line()
    );
    fill_history(&mut session, history, STEP_ROWS)?;
    Ok(session)
}

/// Runs every check `selected` keeps on the checkpoint in `model_dir`, handing each result to
/// `report`.
pub fn run(
    gpu: &Gpu,
    model_dir: &Path,
    selected: &dyn Fn(&str) -> bool,
    report: &mut dyn FnMut(&str, Result<(), String>),
) {
    let wanted: Vec<&str> = NAMES.iter().copied().filter(|n| selected(n)).collect();
    if wanted.is_empty() {
        return;
    }
    if !crate::launch_options().graphs {
        for name in wanted {
            println!("INFO {name} skipped: --enforce-eager");
        }
        return;
    }
    let none = HfOverrides::default();
    let last = NAMES[NAMES.len() - 1];
    let main: Vec<&str> = wanted.iter().copied().filter(|n| *n != last).collect();
    if !main.is_empty() {
        match open(gpu, model_dir, &none, (CONTEXT, 8, POOL, HISTORY)) {
            Ok(mut session) => {
                let mut blocks = Blocks::new(HISTORY, POOL, CONTEXT);
                for name in &main {
                    let result = match *name {
                        "graphs_equal_eager_every_bucket" => {
                            every_bucket(&mut session, &mut blocks)
                        }
                        "graphs_equal_eager_at_the_longest_context" => {
                            longest(&mut session, &mut blocks, CONTEXT)
                                .and_then(|()| longest_with_yarn(gpu, model_dir))
                        }
                        "graphs_equal_eager_at_bucket_edges" => {
                            edges::run(gpu, model_dir, &mut session, &mut blocks)
                        }
                        "padding_entries_are_restaged_after_a_prompt_step" => {
                            modes::restaged(&mut session, &mut blocks)
                        }
                        "graph_pool_outside_padding_unchanged" => {
                            modes::pool_unchanged(&mut session, &mut blocks)
                        }
                        "reproducible_toggle_recaptures" => {
                            modes::toggles(&mut session, &mut blocks)
                        }
                        "verify_step_logits_equal_one_row_steps" => {
                            verify::equal_one_row_steps(&mut session, &mut blocks)
                        }
                        "verify_graphs_within_their_reserve" => {
                            verify::within_reserve(&mut session)
                        }
                        _ => modes::pdl_edges(&mut session, &mut blocks),
                    };
                    report(name, result);
                }
            }
            Err(e) => {
                for name in &main {
                    report(name, Err(format!("opening the session: {e}")));
                }
            }
        }
    }
    if wanted.contains(&last) {
        report(last, modes::capture_failure(gpu, model_dir));
    }
}

/// Each key's conversations: `bucket` requests (fewer at some steps, never under the bucket
/// below), starting so that every step's longest context is in the split bucket `splits`.
fn bucket_case(
    blocks: &mut Blocks,
    (bucket, splits, below): (usize, usize, usize),
    seed: u64,
) -> Result<Case, String> {
    let end = splits as u32 * 512;
    if bucket > 8 {
        return verify_bucket_case(blocks, (bucket, splits, below), seed);
    }
    let mut conversations: Vec<Conversation> = (0..bucket)
        .map(|r| blocks.conversation(end - STEPS as u32 - 2 * r as u32 - 1))
        .collect::<Result<_, _>>()?;
    let lowest = if bucket == 1 { 1 } else { bucket / 2 + 1 };
    let mut case = Case {
        label: format!("rows {bucket} x splits {splits}"),
        ..Case::default()
    };
    for s in 0..STEPS {
        // The rows cycle through the bucket's counts; the first request is always there.
        let rows = lowest + s % (bucket - lowest + 1);
        let who: Vec<(usize, u32)> = (0..rows).map(|c| (c, 1)).collect();
        let (batch, slots) = step(&mut conversations, &who, seed + s as u64)?;
        let longest = batch.rows().iter().map(|r| r.position as usize + 1).max();
        if longest.is_none_or(|l| l <= below * 512 || l > splits * 512) {
            return Err(format!("{}: a step out of its split bucket", case.label));
        }
        case.steps.push(batch);
        case.slots.extend(slots);
    }
    case.replayed = STEPS as u64;
    Ok(case)
}

/// Steps of the verify bucket above `max_running` (0.7.0: 16 rows): [`VERIFY_STEPS`] steps,
/// each a new conversation's verify rows (9 to 16 rows of one request, all logit rows) ending in
/// the split bucket `splits`.
fn verify_bucket_case(
    blocks: &mut Blocks,
    (bucket, splits, below): (usize, usize, usize),
    seed: u64,
) -> Result<Case, String> {
    let end = splits as u32 * 512;
    let mut case = Case {
        label: format!("verify rows {bucket} x splits {splits}"),
        ..Case::default()
    };
    for s in 0..VERIFY_STEPS {
        let rows = bucket / 2 + 1 + s % (bucket / 2);
        let mut conversation = [blocks.conversation(end - bucket as u32 - 1)?];
        let (batch, slots) = step(&mut conversation, &[(0, rows as u32)], seed + s as u64)?;
        let longest = batch.rows().iter().map(|r| r.position as usize + 1).max();
        if longest.is_none_or(|l| l <= below * 512 || l > splits * 512) {
            return Err(format!("{}: a step out of its split bucket", case.label));
        }
        case.steps.push(batch);
        case.slots.extend(slots);
    }
    case.replayed = VERIFY_STEPS as u64;
    Ok(case)
}

/// Steps of each verify bucket's case: each takes a conversation of its own (three blocks).
const VERIFY_STEPS: usize = 5;

/// `graphs_equal_eager_every_bucket`.
fn every_bucket(session: &mut Session<'_>, blocks: &mut Blocks) -> Result<(), String> {
    let graphs = session
        .decode_graphs()
        .ok_or_else(|| format!("no graphs: {}", session.launch_line()))?;
    let keys: Vec<_> = graphs.captured().collect();
    let all = DecodeGraphs::split_buckets(80);
    // Row buckets 1, 2, 4, 8 and the verify bucket 16 (0.7.0), 8 split buckets each.
    if keys.len() != 40 {
        return Err(format!("{} graphs captured, 40 expected", keys.len()));
    }
    let mut cases = Vec::new();
    for (i, key) in keys.iter().enumerate() {
        let at = all.iter().position(|&s| s == key.splits).unwrap_or(0);
        let below = if at == 0 { 0 } else { all[at - 1] };
        cases.push(bucket_case(
            blocks,
            (key.rows, key.splits, below),
            1000 * i as u64,
        )?);
    }
    let (steps, slots) = graphs_equal_eager(session, &cases)?;
    println!(
        "INFO graphs_equal_eager_every_bucket: {} keys, {steps} steps replayed and eager, \
         {slots} KV slots in every layer: identical",
        cases.len()
    );
    Ok(())
}

/// One row, then 8, reaching position `context - 1` at their last step.
fn longest(session: &mut Session<'_>, blocks: &mut Blocks, context: usize) -> Result<(), String> {
    let mut cases = Vec::new();
    for rows in [1usize, 8] {
        let last = context as u32 - 1;
        let mut conversations: Vec<Conversation> = (0..rows)
            .map(|r| blocks.conversation(last - (STEPS as u32 - 1) - r as u32))
            .collect::<Result<_, _>>()?;
        let mut case = Case {
            label: format!("{rows} rows to position {last}"),
            replayed: STEPS as u64,
            ..Case::default()
        };
        for s in 0..STEPS {
            let who: Vec<(usize, u32)> = (0..rows).map(|c| (c, 1)).collect();
            let (batch, slots) = step(&mut conversations, &who, 77 + s as u64)?;
            case.steps.push(batch);
            case.slots.extend(slots);
        }
        cases.push(case);
    }
    let (steps, slots) = graphs_equal_eager(session, &cases)?;
    println!(
        "INFO graphs_equal_eager_at_the_longest_context: {context} positions, 1 and 8 rows: \
         {steps} steps, {slots} KV slots identical"
    );
    Ok(())
}

/// [`longest`] on a session with YaRN to 131,072 positions.
fn longest_with_yarn(gpu: &Gpu, model_dir: &Path) -> Result<(), String> {
    const YARN: usize = 131_072;
    let overrides = HfOverrides::parse(
        r#"{"rope_parameters": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}, "max_position_embeddings": 131072}"#,
    )?;
    let history = (YARN / 16) as u32 - 1;
    let pool = history + 1 + 64;
    let mut session = open(gpu, model_dir, &overrides, (YARN, 8, pool, history))?;
    let keys = session.decode_graphs().map_or(0, |g| g.len());
    // Row buckets 1, 2, 4, 8 and the verify bucket 16 (0.7.0), 9 split buckets each.
    if keys != 45 {
        return Err(format!("YaRN: {keys} graphs captured, 45 expected"));
    }
    longest(&mut session, &mut Blocks::new(history, pool, YARN), YARN)
}
