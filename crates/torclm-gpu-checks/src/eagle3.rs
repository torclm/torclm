//! The EAGLE-3 checks (0.7.0 V11), with the drafter of `--drafter-dir` beside `--model-dir`:
//!
//! - `aux_capture_equals_hidden_to_host`: the aux rows a step captures are the residual stream
//!   entering layers 2, 18 and 33 (`Session::forward_layers` then `hidden_to_host` over the same
//!   batch), bit for bit, for a prompt step and a decode step (replayed from its graph unless
//!   `--enforce-eager`).
//! - `aux_capture_changes_no_bit`: a session that captures them gives the logits of one that does
//!   not, bit for bit, over a prompt step and greedy decode steps.
//! - `eagle3_draft_matches_cpu_reference`: one catch-up pass over a short prompt against a
//!   float64 forward of the head on the host from the same aux rows and embeddings: the pre-norm
//!   output within a stated relative bound, the draft logits from the device's output within the
//!   tensor-core product's bound (`dot_mma_output`) plus the BF16 rounding of the normed input,
//!   and the same draft where the reference's two best logits are further apart than that bound.
//! - `eagle3_fp8_codes_equal_host` (0.8.0 W6, `--draft-weights fp8`): every projection's codes
//!   and scale grid on the device, read back, equal the host quantizer's for the same file.
//! - `spec_greedy_identical_eagle3`: every standard reference prompt alone and greedy, without
//!   speculation and with EAGLE-3 at k 1, 3 and 8, then 4 and 8 together at each k: the same ids
//!   (bound zero). Acceptance per k is printed, and again with the drafter's own embedding table
//!   at k 3 (the V10 ruling: the shared table is kept unless acceptance drops beyond noise).
//! - The graphed chain's checks (0.8.0 W5): [`crate::eagle3_chain`].

use std::path::Path;
use std::time::{Duration, Instant};

use torclm_engine::bench::Borrowed;
use torclm_engine::bench::lab::reply;
use torclm_engine::{
    EngineConfig, EngineCore, EngineError, RequestOptions, Session, SessionOptions, SpecConfig,
    SpecStats, Step,
};
use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, Gpu};
use torclm_model::eagle3::{DraftWeights, Eagle3Checkpoint, Pin};
use torclm_model::{Checkpoint, RequestId, Row, RowKind, StepBatch};
use torclm_oracle::{OracleFile, read_dir};

use crate::oracle_match::{Geometry, overrides_of};
use crate::spec_batch::{Arrival, Shape, differ, together};

/// The aux check's name.
pub const AUX_EQUALS: &str = "aux_capture_equals_hidden_to_host";
/// The no-bit check's name.
pub const AUX_NO_BIT: &str = "aux_capture_changes_no_bit";
/// The CPU reference's name.
pub const CPU_REF: &str = "eagle3_draft_matches_cpu_reference";
/// The FP8 drafter's device codes and grids against the host quantizer (0.8.0 W6).
pub const FP8_CODES: &str = "eagle3_fp8_codes_equal_host";
/// The greedy speculation check's name.
pub const GREEDY: &str = "spec_greedy_identical_eagle3";
/// Every check here, the graphed chain's (0.8.0 W5) included.
pub const NAMES: [&str; 9] = [
    AUX_EQUALS,
    AUX_NO_BIT,
    CPU_REF,
    FP8_CODES,
    GREEDY,
    crate::eagle3_chain::CHAIN_EQ,
    crate::eagle3_chain::MIXED,
    crate::eagle3_chain::OFF,
    crate::eagle3_chain::TIMING,
];

/// `max_running`: `serve`'s default.
const MAX_RUNNING: usize = 8;
/// The drafts a step checks.
const KS: [usize; 3] = [1, 3, 8];
/// The concurrent requests of the batched runs.
const BATCHES: [usize; 2] = [4, 8];
/// Decode steps of the no-bit check.
const DECODE_STEPS: usize = 8;
/// How long a session open waits for memory a previous one is still giving back.
const MEMORY_WAIT: Duration = Duration::from_secs(120);

pub(crate) fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// The session options of every check here: the standard geometry, `serve`'s 8 running.
fn options() -> SessionOptions {
    let Geometry {
        context,
        kv_tokens,
        step_rows,
    } = Geometry::STANDARD;
    SessionOptions {
        context,
        kv_tokens,
        step_rows,
        max_running: MAX_RUNNING,
        reserve: DEFAULT_HOST_RESERVE_BYTES,
        reproducible: false,
        precision: crate::precision(),
        launch: crate::launch_options(),
    }
}

/// The drafter in `drafter_dir` checked against the model, its embedding the target's when
/// `shared` (and the target's is BF16 of its shape), its own otherwise.
pub(crate) fn drafter(
    model_dir: &Path,
    drafter_dir: &Path,
    shared: bool,
) -> Result<Eagle3Checkpoint, String> {
    let family = torclm_families::open(model_dir).map_err(text)?;
    let ckpt = Checkpoint::open(model_dir).map_err(text)?;
    let embed = if shared {
        family.embedding_tensor().and_then(|n| ckpt.tensors.get(n))
    } else {
        None
    };
    Ok(
        Eagle3Checkpoint::open(drafter_dir, family.shape(), embed, Pin::Logged)
            .map_err(text)?
            .with_weights(crate::args::draft_weights()),
    )
}

/// A session over the model, with `drafter` beside it when given; waits for memory a dropped
/// session is still giving back.
fn open<'g>(
    gpu: &'g Gpu,
    model_dir: &Path,
    drafter: Option<&Eagle3Checkpoint>,
) -> Result<Session<'g>, String> {
    gpu.stream().synchronize().map_err(text)?;
    let started = Instant::now();
    loop {
        let family = torclm_families::open(model_dir).map_err(text)?;
        match Session::open_with_drafter(gpu, model_dir, family, &options(), drafter, &mut |_| {}) {
            Ok(s) => return Ok(s),
            Err(EngineError::Plan(e)) if started.elapsed() < MEMORY_WAIT => {
                println!("INFO eagle3: waiting for freed memory ({e})");
                std::thread::sleep(Duration::from_secs(5));
            }
            Err(e) => return Err(text(e)),
        }
    }
}

/// `tokens` as rows from `first`, of `kind`, the last a logit row.
pub(crate) fn batch(tokens: &[u32], first: usize, kind: RowKind) -> Result<StepBatch, String> {
    let rows = tokens
        .iter()
        .enumerate()
        .map(|(i, &token)| Row {
            request: RequestId(1),
            position: (first + i) as u32,
            token,
            kind,
        })
        .collect();
    StepBatch::new(rows, vec![tokens.len() - 1]).map_err(text)
}

/// The greedy id of a logit row (ties to the lowest id).
pub(crate) fn argmax(row: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in row.iter().enumerate() {
        if x > row[best] {
            best = i;
        }
    }
    best as u32
}

/// A prompt step, then `steps` greedy decode steps: every logit row's bits.
fn logits_run(
    session: &mut Session<'_>,
    prompt: &[u32],
    steps: usize,
) -> Result<Vec<Vec<u32>>, String> {
    let mut rows = Vec::new();
    let mut logits = session
        .step(&batch(prompt, 0, RowKind::Prompt)?)
        .map_err(text)?;
    for i in 0..=steps {
        let row = logits.pop().ok_or("a step gave no logits")?;
        let next = argmax(&row);
        rows.push(row.iter().map(|x| x.to_bits()).collect());
        if i == steps {
            break;
        }
        let b = batch(&[next], prompt.len() + i, RowKind::Decode)?;
        logits = session.step(&b).map_err(text)?;
    }
    Ok(rows)
}

/// `aux_capture_equals_hidden_to_host` on `session` (a drafter open): a prompt step, then one
/// decode step on the device's choice.
fn aux_equals(session: &mut Session<'_>, prompt: &[u32]) -> Result<(), String> {
    let layers = session
        .draft_head_ref()
        .ok_or("no drafter is open")?
        .layout()
        .aux_layers;
    let p = batch(prompt, 0, RowKind::Prompt)?;
    let next = argmax(&session.step(&p).map_err(text)?[0]);
    let d = batch(&[next], prompt.len(), RowKind::Decode)?;
    let replays = session.replays();
    session.step_choices(&d).map_err(text)?;
    let replayed = session.replays() > replays;
    let mut failures = Vec::new();
    for (label, b, rows) in [("decode", &d, 1), ("prompt", &p, prompt.len())] {
        if label == "prompt" {
            session.step(&p).map_err(text)?;
        }
        let aux = session
            .aux_to_host(rows)
            .map_err(text)?
            .ok_or("no aux rows")?;
        let plane = rows * session.shape().hidden;
        for (j, &layer) in layers.iter().enumerate() {
            session.forward_layers(b, 0..layer).map_err(text)?;
            let want = session.hidden_to_host(rows).map_err(text)?;
            let got = &aux[j * plane..(j + 1) * plane];
            let differ = got
                .iter()
                .zip(&want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            if differ > 0 {
                failures.push(format!(
                    "{label} layer {layer}: {differ} of {plane} values differ"
                ));
            }
        }
    }
    println!(
        "INFO {AUX_EQUALS}: layers {layers:?}, a prompt of {} rows and a decode row ({})",
        prompt.len(),
        if replayed {
            "replayed from its graph"
        } else {
            "eager"
        }
    );
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

/// The greedy check over `references` on `session`: its failures, and the counts per k.
fn greedy(
    session: &mut Session<'_>,
    model: &str,
    references: &[OracleFile],
    request: &RequestOptions,
) -> Result<(Vec<String>, Vec<SpecStats>), String> {
    let mut failures = Vec::new();
    let mut totals = vec![SpecStats::default(); KS.len()];
    let mut plains = Vec::new();
    for r in references {
        let plain = alone(session, None, &r.input_ids, request)?.0;
        for (i, &k) in KS.iter().enumerate() {
            let (ids, stats) = alone(session, Some(eagle(model, k)), &r.input_ids, request)?;
            if let Some(d) = differ(&ids, &plain) {
                failures.push(format!("{} k {k}: {d}", r.id));
            }
            let s = stats.unwrap_or_default();
            totals[i].drafted += s.drafted;
            totals[i].accepted += s.accepted;
            totals[i].steps += s.steps;
        }
        plains.push(plain);
    }
    let long: Vec<usize> = (0..references.len())
        .filter(|&i| references[i].input_ids.len() > torclm_model::MAX_REQUEST_LOGIT_ROWS)
        .collect();
    for n in BATCHES {
        if long.len() < n {
            failures.push(format!(
                "{} prompts of more than 16 tokens, {n} needed",
                long.len()
            ));
            continue;
        }
        for k in KS {
            let arrivals: Vec<Arrival<'_>> = long[..n]
                .iter()
                .map(|&i| Arrival {
                    prompt: &references[i].input_ids,
                    at_step: 0,
                })
                .collect();
            let shape = Shape {
                prefill_cap: None,
                block_limit: None,
            };
            let run = together(session, Some(eagle(model, k)), &arrivals, request, shape)?;
            let mut accepted = 0;
            for (&i, (ids, stats)) in long[..n].iter().zip(&run.replies) {
                if let Some(d) = differ(ids, &plains[i]) {
                    failures.push(format!("{n} requests k {k} {}: {d}", references[i].id));
                }
                accepted += stats.as_ref().map_or(0, |s| s.accepted);
            }
            println!("INFO {GREEDY}: {n} requests together, k {k}: {accepted} drafts kept");
            if accepted == 0 {
                failures.push(format!("{n} requests k {k}: no draft kept"));
            }
        }
    }
    for (k, t) in KS.iter().zip(&totals) {
        if t.accepted == 0 {
            failures.push(format!("k {k}: no draft kept over the set"));
        }
    }
    Ok((failures, totals))
}

/// Every projection's codes and grid on the device, read back, against the host quantizer's
/// output for the same file (`Eagle3Checkpoint::quantize_projection`): bit for bit.
fn fp8_codes(gpu: &Gpu, session: &Session<'_>, d: &Eagle3Checkpoint) -> Result<(), String> {
    let head = session.draft_head_ref().ok_or("no drafter")?;
    let mut failures = Vec::new();
    for (name, n, k) in d.fp8_shapes() {
        let (codes, grid) = head
            .fp8_to_host(gpu, name)
            .map_err(text)?
            .ok_or_else(|| format!("`{name}` is not FP8 on the device"))?;
        let (want_codes, want_grid) = d.quantize_projection(name, n, k).map_err(text)?;
        let bad_codes = codes
            .iter()
            .zip(&want_codes)
            .filter(|(a, b)| a != b)
            .count();
        let bad_grid = grid
            .iter()
            .zip(&want_grid)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        if codes.len() != want_codes.len()
            || grid.len() != want_grid.len()
            || bad_codes + bad_grid > 0
        {
            failures.push(format!(
                "`{name}`: {bad_codes} of {} codes, {bad_grid} of {} scales differ",
                want_codes.len(),
                want_grid.len()
            ));
        }
    }
    println!(
        "INFO {FP8_CODES}: {} projections compared",
        d.fp8_shapes().len()
    );
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

fn eagle(model: &str, k: usize) -> SpecConfig {
    SpecConfig::Eagle3 {
        model: model.to_string(),
        k,
        draft_weights: crate::args::draft_weights(),
    }
}

/// One prompt alone on a new core over `session`, greedy, with `spec`.
fn alone(
    session: &mut Session<'_>,
    spec: Option<SpecConfig>,
    prompt: &[u32],
    options: &RequestOptions,
) -> Result<(Vec<u32>, Option<SpecStats>), String> {
    let config = EngineConfig {
        max_running: MAX_RUNNING,
        step_rows: session.max_rows(),
        prompt_rows_alone: session.max_rows(),
        prefill_cap: session.max_rows(),
        spec,
        ..EngineConfig::default()
    };
    let mut core = EngineCore::new(Borrowed::new(session), config).map_err(text)?;
    let run = reply(&mut core, options.clone(), prompt)?;
    Ok((run.ids, run.spec))
}

fn counts(totals: &[SpecStats]) -> String {
    KS.iter()
        .zip(totals)
        .map(|(k, t)| {
            format!(
                "k {k}: {} of {} drafts kept ({:.1} %), {:.2} tokens a step",
                t.accepted,
                t.drafted,
                100.0 * t.acceptance(),
                t.tokens_per_step()
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// Runs the checks `selected` picks; true when one failed.
pub fn run(
    gpu: &Gpu,
    model_dir: Option<&str>,
    oracle_dir: Option<&str>,
    selected: &dyn Fn(&str) -> bool,
) -> bool {
    let wanted: Vec<&str> = NAMES.iter().copied().filter(|n| selected(n)).collect();
    if wanted.is_empty() {
        return false;
    }
    let drafter_dir = crate::args::arg_value("--drafter-dir");
    let (Some(model), Some(oracles), Some(drafter_dir)) = (model_dir, oracle_dir, drafter_dir)
    else {
        for n in wanted {
            println!("INFO {n} skipped: needs --model-dir, --oracle-dir and --drafter-dir");
        }
        return false;
    };
    let mut failed = false;
    let mut report = |name: &str, result: Result<(), String>| match result {
        Ok(()) => println!("PASS {name}"),
        Err(e) => {
            failed = true;
            println!("FAIL {name}: {e}");
        }
    };
    let result = checks(
        gpu,
        Path::new(model),
        Path::new(oracles),
        Path::new(&drafter_dir),
        selected,
        &mut report,
    );
    if let Err(e) = result {
        report("eagle3 checks", Err(e));
    }
    failed
}

fn checks(
    gpu: &Gpu,
    model: &Path,
    oracles: &Path,
    drafter_dir: &Path,
    selected: &dyn Fn(&str) -> bool,
    report: &mut dyn FnMut(&str, Result<(), String>),
) -> Result<(), String> {
    let (manifest, references) = read_dir(oracles).map_err(text)?;
    overrides_of(&manifest)?;
    let prompt = references
        .iter()
        .map(|r| r.input_ids.as_slice())
        .find(|p| p.len() > torclm_model::MAX_REQUEST_LOGIT_ROWS)
        .ok_or("no prompt of more than 16 tokens")?;
    let mut plain_logits = None;
    if selected(AUX_NO_BIT) {
        let mut plain = open(gpu, model, None)?;
        plain_logits = Some(logits_run(&mut plain, prompt, DECODE_STEPS)?);
    }
    let shared = drafter(model, drafter_dir, true)?;
    println!(
        "INFO eagle3: drafter sha256 {}, embedding {:?}, aux layers {:?}, weights {}",
        shared.sha256,
        shared.embedding,
        shared.layout.aux_layers,
        shared.weights.name()
    );
    let mut session = open(gpu, model, Some(&shared))?;
    if let Some(want) = plain_logits {
        let got = logits_run(&mut session, prompt, DECODE_STEPS)?;
        let rows = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        report(
            AUX_NO_BIT,
            if rows == 0 && got.len() == want.len() {
                Ok(())
            } else {
                Err(format!("{rows} of {} logit rows differ", want.len()))
            },
        );
    }
    if selected(AUX_EQUALS) {
        report(AUX_EQUALS, aux_equals(&mut session, prompt));
    }
    if selected(CPU_REF) {
        report(
            CPU_REF,
            crate::eagle3_reference::check(gpu, &mut session, prompt),
        );
    }
    if selected(FP8_CODES) {
        if shared.weights == DraftWeights::Fp8 {
            report(FP8_CODES, fp8_codes(gpu, &session, &shared));
        } else {
            println!("INFO {FP8_CODES} skipped: the drafter is BF16 (--draft-weights fp8)");
        }
    }
    let request = RequestOptions {
        max_tokens: Some(manifest.new_tokens),
        stop_ids: manifest.eos_token_ids.clone(),
        ..RequestOptions::default()
    };
    let name = drafter_dir.to_string_lossy();
    {
        use crate::eagle3_chain::{CHAIN_EQ, MIXED, OFF, TIMING};
        if selected(TIMING) {
            report(
                TIMING,
                crate::eagle3_chain::timing(gpu, &mut session, prompt),
            );
        }
        if selected(CHAIN_EQ) {
            report(
                CHAIN_EQ,
                crate::eagle3_chain::identity(&mut session, &name, &references, &request),
            );
        }
        if selected(MIXED) {
            report(
                MIXED,
                crate::eagle3_chain::mixed(&mut session, &name, &references, &request),
            );
        }
        if selected(OFF) {
            report(
                OFF,
                crate::eagle3_chain::off(&mut session, &references, &request),
            );
        }
    }
    if selected(GREEDY) {
        let (failures, totals) = greedy(&mut session, &name, &references, &request)?;
        println!(
            "INFO {GREEDY}: {} prompts alone, shared embedding: {}",
            references.len(),
            counts(&totals)
        );
        report(
            GREEDY,
            if failures.is_empty() {
                Ok(())
            } else {
                Err(failures.join("; "))
            },
        );
        drop(session);
        // The V10 ruling: acceptance with the drafter's own embedding table, k 3, alone.
        let own = drafter(model, drafter_dir, false)?;
        let mut session = open(gpu, model, Some(&own))?;
        let mut t = SpecStats::default();
        let before = session.draft_time();
        for r in &references {
            let (_, s) = alone(&mut session, Some(eagle(&name, 3)), &r.input_ids, &request)?;
            let s = s.unwrap_or_default();
            t.drafted += s.drafted;
            t.accepted += s.accepted;
            t.steps += s.steps;
        }
        let after = session.draft_time();
        let (passes, secs) = (after.0 - before.0, after.1 - before.1);
        println!(
            "INFO {GREEDY}: draft time, k 3, one request: {:.2} ms a decode step ({} passes, \
             {:.2} ms a pass, {} steps)",
            secs * 1e3 / t.steps.max(1) as f64,
            passes,
            secs * 1e3 / passes.max(1) as f64,
            t.steps
        );
        println!(
            "INFO {GREEDY}: own embedding, k 3: {} of {} drafts kept ({:.1} %), {:.2} tokens a step",
            t.accepted,
            t.drafted,
            100.0 * t.acceptance(),
            t.tokens_per_step()
        );
    }
    Ok(())
}
