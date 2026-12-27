//! `spec_greedy_identical` (0.7.0 V6): n-gram speculative decoding never changes a greedy reply.
//! Every reference prompt, the standard set and the YaRN set (each on its own session, the YaRN
//! one with the references' `--hf-overrides`), runs alone and greedy through the engine core,
//! once without speculation and once with `{"method": "ngram", "num_speculative_tokens": k}`
//! for k in 1, 3 and 8: the ids and their count must be the same (bound zero). The session is
//! `serve`'s shape (8 running, so the verify steps replay their graph bucket unless
//! `--enforce-eager`). A set where no draft was kept fails: the check cannot pass by comparing
//! plain decoding with itself.

use std::path::Path;

use torclm_engine::bench::Borrowed;
use torclm_engine::bench::lab::reply;
use torclm_engine::{
    EngineConfig, EngineCore, RequestOptions, Session, SessionOptions, SpecConfig, SpecStats, Step,
};
use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, Gpu};
use torclm_oracle::read_dir;

use crate::oracle_match::{Geometry, SETS, open_session, overrides_of};

/// The check's name.
pub const NAME: &str = "spec_greedy_identical";

/// The drafts a step checked.
const KS: [usize; 3] = [1, 3, 8];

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
        prefill_cap: session.max_rows(),
        spec,
        ..EngineConfig::default()
    };
    let mut core = EngineCore::new(Borrowed::new(session), config).map_err(|e| e.to_string())?;
    let run = reply(&mut core, options.clone(), prompt)?;
    Ok((run.ids, run.spec))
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
    for reference in &references {
        let prompt = &reference.input_ids;
        let (plain, none) = one(&mut session, None, prompt, &request)?;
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
