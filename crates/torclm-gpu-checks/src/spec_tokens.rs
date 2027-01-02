//! `spec_greedy_identical` (0.7.0 V6): n-gram speculative decoding never changes a greedy reply.
//! Every reference prompt, the standard set and the YaRN set (each on its own session, the YaRN
//! one with the references' `--hf-overrides`), runs alone and greedy through the engine core,
//! once without speculation and once with `{"method": "ngram", "num_speculative_tokens": k}`
//! for k in 1, 3 and 8: the ids and their count must be the same (bound zero). The session is
//! `serve`'s shape (8 running, so the verify steps replay their graph bucket unless
//! `--enforce-eager`). Then the set's prompts of more than 16 tokens run as 4 and as 8
//! concurrent requests for each k (0.7.0 V7), each reply against its plain reply alone. A set
//! where no draft was kept fails: the check cannot pass by comparing
//! plain decoding with itself.

use std::path::Path;

use torclm_engine::bench::Borrowed;
use torclm_engine::bench::lab::reply;
use torclm_engine::{
    EngineConfig, EngineCore, RequestOptions, Session, SessionOptions, SpecConfig, SpecStats, Step,
};
use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, Gpu};
use torclm_oracle::{OracleFile, read_dir};

use crate::spec_batch::{Arrival, Shape, differ, together};

use crate::oracle_match::{Geometry, SETS, open_session, overrides_of};

/// The check's name.
pub const NAME: &str = "spec_greedy_identical";

/// The drafts a step checked.
const KS: [usize; 3] = [1, 3, 8];

/// The concurrent requests of the batched runs (0.7.0 V7).
const BATCHES: [usize; 2] = [4, 8];

/// `max_running` of the session and the engine: `serve`'s default.
const MAX_RUNNING: usize = 8;

/// One prompt alone on a new core over `session`, greedy, with `spec`: its ids and counts.
fn one(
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
    let mut core = EngineCore::new(Borrowed::new(session), config).map_err(|e| e.to_string())?;
    let run = reply(&mut core, options.clone(), prompt)?;
    Ok((run.ids, run.spec))
}

/// The prompts of more than 16 tokens (see [`crate::spec_batch`]) as 4 and 8 concurrent
/// requests, for each k: every reply must be its plain reply alone (`plains`, by reference).
fn batches(
    session: &mut Session<'_>,
    label: &str,
    references: &[OracleFile],
    plains: &[Vec<u32>],
    request: &RequestOptions,
) -> Result<Vec<String>, String> {
    let long: Vec<usize> = (0..references.len())
        .filter(|&i| references[i].input_ids.len() > torclm_model::MAX_REQUEST_LOGIT_ROWS)
        .collect();
    let mut failures = Vec::new();
    for n in BATCHES {
        if long.len() < n {
            failures.push(format!(
                "{label}: {} prompts of more than 16 tokens, {n} needed",
                long.len()
            ));
            continue;
        }
        let mut lines = Vec::new();
        for k in KS {
            let arrivals: Vec<Arrival<'_>> = long[..n]
                .iter()
                .map(|&i| Arrival {
                    prompt: &references[i].input_ids,
                    at_step: 0,
                })
                .collect();
            let spec = Some(SpecConfig::Ngram { k, min: 2, max: 4 });
            let shape = Shape {
                prefill_cap: None,
                block_limit: None,
            };
            let run = together(session, spec, &arrivals, request, shape)?;
            let mut accepted = 0;
            for (&i, (ids, stats)) in long[..n].iter().zip(&run.replies) {
                if let Some(d) = differ(ids, &plains[i]) {
                    failures.push(format!(
                        "{label} {n} requests k {k} {}: {d}",
                        references[i].id
                    ));
                }
                accepted += stats.as_ref().map_or(0, |s| s.accepted);
            }
            if accepted == 0 {
                failures.push(format!("{label} {n} requests k {k}: no draft kept"));
            }
            lines.push(format!("k {k}: {accepted} drafts kept"));
        }
        println!(
            "INFO {NAME} {label}: {n} requests together: {}",
            lines.join("; ")
        );
    }
    Ok(failures)
}

/// The set in `folder`: its failures, its prompts, and per k the counts summed over its prompts.
fn set(
    gpu: &Gpu,
    label: &str,
    model_dir: &Path,
    folder: &Path,
) -> Result<(Vec<String>, usize, Vec<SpecStats>), String> {
    let (manifest, references) = read_dir(folder).map_err(|e| format!("{label}: {e}"))?;
    if references.is_empty() {
        return Err(format!("{label}: {} holds no prompt", folder.display()));
    }
    let overrides = overrides_of(&manifest)?;
    let Geometry {
        context,
        kv_tokens,
        step_rows,
    } = Geometry::STANDARD;
    let options = SessionOptions {
        context,
        kv_tokens,
        step_rows,
        max_running: MAX_RUNNING,
        reserve: DEFAULT_HOST_RESERVE_BYTES,
        reproducible: false,
        precision: crate::precision(),
        launch: crate::launch_options(),
    };
    let family = || torclm_families::open_with(model_dir, &overrides).map_err(|e| e.to_string());
    let mut session = open_session(gpu, model_dir, &family, &options)?;
    println!("INFO {NAME} {label}: {}", session.launch_line());
    let request = RequestOptions {
        max_tokens: Some(manifest.new_tokens),
        stop_ids: manifest.eos_token_ids.clone(),
        ..RequestOptions::default()
    };
    let mut failures = Vec::new();
    let mut totals = vec![SpecStats::default(); KS.len()];
    let mut plains = Vec::new();
    for reference in &references {
        let prompt = &reference.input_ids;
        let (plain, none) = one(&mut session, None, prompt, &request)?;
        plains.push(plain.clone());
        if none.is_some() {
            failures.push(format!(
                "{label} {}: counts with speculation off",
                reference.id
            ));
        }
        for (i, &k) in KS.iter().enumerate() {
            let spec = Some(SpecConfig::Ngram { k, min: 2, max: 4 });
            let (ids, stats) = one(&mut session, spec, prompt, &request)?;
            if ids != plain {
                let at = ids
                    .iter()
                    .zip(&plain)
                    .position(|(a, b)| a != b)
                    .unwrap_or(ids.len().min(plain.len()));
                failures.push(format!(
                    "{label} {} k {k}: ids differ at {at} ({} ids, {} plain)",
                    reference.id,
                    ids.len(),
                    plain.len()
                ));
            }
            let Some(s) = stats else {
                failures.push(format!("{label} {} k {k}: no counts", reference.id));
                continue;
            };
            totals[i].drafted += s.drafted;
            totals[i].accepted += s.accepted;
            totals[i].steps += s.steps;
        }
    }
    failures.extend(batches(
        &mut session,
        label,
        &references,
        &plains,
        &request,
    )?);
    for (k, t) in KS.iter().zip(&totals) {
        if t.accepted == 0 {
            failures.push(format!("{label} k {k}: no draft kept over the set"));
        }
    }
    Ok((failures, references.len(), totals))
}

/// The check over the standard references in `oracle_dir` and the YaRN set beside them.
pub fn check(
    gpu: &Gpu,
    model_dir: &Path,
    oracle_dir: &Path,
    tolerances: &Path,
) -> Result<(), String> {
    let (yarn, _) = SETS[0].paths(
        &oracle_dir.to_string_lossy(),
        &tolerances.to_string_lossy(),
        crate::precision().is_exact(),
        &|p: &Path| p.exists(),
    );
    let mut failures = Vec::new();
    for (label, folder) in [("standard", oracle_dir.to_path_buf()), ("yarn", yarn)] {
        let (f, prompts, totals) = set(gpu, label, model_dir, &folder)?;
        let counts: Vec<String> = KS
            .iter()
            .zip(&totals)
            .map(|(k, t)| {
                format!(
                    "k {k}: {} of {} drafts kept, {:.2} tokens a step",
                    t.accepted,
                    t.drafted,
                    t.tokens_per_step()
                )
            })
            .collect();
        println!(
            "INFO {NAME} {label} ({}): {prompts} prompts alone, plain then n-gram k {KS:?}: {} of \
             {} runs identical; {}",
            folder.display(),
            prompts * KS.len() - f.len().min(prompts * KS.len()),
            prompts * KS.len(),
            counts.join("; ")
        );
        failures.extend(f);
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

/// The check when `selected` picks it; true when it failed.
pub fn run(
    gpu: &Gpu,
    model_dir: Option<&str>,
    oracle_dir: Option<&str>,
    tolerances: Option<&str>,
    selected: &dyn Fn(&str) -> bool,
) -> bool {
    if !selected(NAME) {
        return false;
    }
    let (Some(model), Some(oracles), Some(tol)) = (model_dir, oracle_dir, tolerances) else {
        println!("INFO {NAME} skipped: needs --model-dir, --oracle-dir and --tolerances");
        return false;
    };
    match check(gpu, Path::new(model), Path::new(oracles), Path::new(tol)) {
        Ok(()) => {
            println!("PASS {NAME}");
            false
        }
        Err(e) => {
            println!("FAIL {NAME}: {e}");
            true
        }
    }
}
