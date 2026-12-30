//! The checks of distribution drafts for sampled EAGLE-3 requests (0.8.0 W4), with the drafter
//! of `--drafter-dir` beside `--model-dir`:
//!
//! - `spec_sampled_frequencies_eagle3`: V8's frequency test (`spec_sampled_frequencies`) with
//!   EAGLE-3 drafts at k 3 instead of the n-gram's: the same four prompts, sampling settings
//!   (temperature 0.6, top-k 20, top-p 0.95), 16 ids, 2,000 plain seeds against 2,000 other
//!   speculating seeds (four requests together), the two-sample chi-square at each position and
//!   the threshold fixed before the first run (z 4.17, upper tail 1.5e-5 a test, about 1e-3 over
//!   the 64). It also fails when no draft was kept.
//! - `spec_sampled_same_seed_eagle3`: the first prompt with seeds 0..1,000 twice (four
//!   together, the same waves): every reply the same id for id (1,000/1,000).
//! - `spec_mixed_greedy_sampled_greedy_identical`: for each standard reference, it and the next
//!   greedy with the two after them sampled, four requests together with EAGLE-3 at k 3: each
//!   greedy reply is its plain reply alone (bound zero).

use std::path::Path;

use torclm_engine::bench::Borrowed;
use torclm_engine::bench::lab::{end, submit};
use torclm_engine::{
    EngineConfig, EngineCore, Event, RequestOptions, Session, SpecConfig, SpecStats, Step,
};
use torclm_gpu::Gpu;
use torclm_oracle::read_dir;

use crate::eagle3::{alone, drafter, eagle, open, text};
use crate::oracle_match::overrides_of;
use crate::spec_batch::differ;
use crate::spec_sampled::{compare, options, sample};

/// The frequency check's name.
pub const FREQUENCIES: &str = "spec_sampled_frequencies_eagle3";
/// The same-seed check's name.
pub const SAME_SEED: &str = "spec_sampled_same_seed_eagle3";
/// The mixed batch check's name.
pub const MIXED: &str = "spec_mixed_greedy_sampled_greedy_identical";
/// Every check here.
pub const NAMES: [&str; 3] = [FREQUENCIES, SAME_SEED, MIXED];

/// Seeds a prompt, each way (V8's).
const SEEDS: u64 = 2_000;
/// The first seed of the speculating sample (V8's).
const SPEC_SEEDS: u64 = 1_000_000;
/// Seeds of the same-seed check.
const SAME: u64 = 1_000;
/// Prompts of the frequency test (V8's).
const PROMPTS: usize = 4;
/// Requests together: plain, speculating (V8's).
const PLAIN_WAVE: usize = 8;
const SPEC_WAVE: usize = 4;
/// The drafts of every EAGLE-3 line.
const K: usize = 3;
/// `max_running`: `serve`'s default.
const MAX_RUNNING: usize = 8;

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
        report("spec dist checks", Err(e));
    }
    failed
}

fn verdict(failures: Vec<String>) -> Result<(), String> {
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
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
    let shared = drafter(model, drafter_dir, true)?;
    let mut session = open(gpu, model, Some(&shared))?;
    println!("INFO spec dist: {}", session.launch_line());
    let name = drafter_dir.to_string_lossy().to_string();
    let spec = Some(eagle(&name, K));
    let eos = manifest.eos_token_ids.clone();
    let mut prompts: Vec<(&str, &[u32])> = references
        .iter()
        .map(|r| (r.id.as_str(), r.input_ids.as_slice()))
        .filter(|(_, p)| p.len() > torclm_model::MAX_REQUEST_LOGIT_ROWS)
        .collect();
    prompts.sort_by_key(|(_, p)| p.len());
    if prompts.len() < PROMPTS {
        return Err(format!(
            "{} prompts of more than 16 tokens; the checks need {PROMPTS}",
            prompts.len()
        ));
    }
    if selected(FREQUENCIES) {
        let plain_seeds: Vec<u64> = (0..SEEDS).collect();
        let spec_seeds: Vec<u64> = (SPEC_SEEDS..SPEC_SEEDS + SEEDS).collect();
        let mut failures = Vec::new();
        let mut kept = 0;
        for &(id, prompt) in prompts.iter().take(PROMPTS) {
            let started = std::time::Instant::now();
            let (plain, _) = sample(&mut session, None, prompt, &plain_seeds, PLAIN_WAVE, &eos)?;
            let (on, stats) = sample(
                &mut session,
                spec.clone(),
                prompt,
                &spec_seeds,
                SPEC_WAVE,
                &eos,
            )?;
            let (fails, worst) = compare(id, &plain, &on);
            println!(
                "INFO {FREQUENCIES} {id}: {} prompt ids; spec {} of {} drafts kept ({:.1}%), \
                 {:.2} ids a step; largest statistic {:.2} of its threshold; {:.0} s",
                prompt.len(),
                stats.accepted,
                stats.drafted,
                stats.acceptance() * 100.0,
                stats.tokens_per_step(),
                worst,
                started.elapsed().as_secs_f64()
            );
            kept += stats.accepted;
            failures.extend(fails);
        }
        if kept == 0 {
            failures.push("no draft kept over the prompts".to_string());
        }
        report(FREQUENCIES, verdict(failures));
    }
    if selected(SAME_SEED) {
        let (id, prompt) = prompts[0];
        let seeds: Vec<u64> = (0..SAME).collect();
        let (a, _) = sample(&mut session, spec.clone(), prompt, &seeds, SPEC_WAVE, &eos)?;
        let (b, stats) = sample(&mut session, spec.clone(), prompt, &seeds, SPEC_WAVE, &eos)?;
        let same = a.iter().zip(&b).filter(|(x, y)| x == y).count();
        println!(
            "INFO {SAME_SEED} {id}: same seed same reply {same}/{SAME}; {} of {} drafts kept",
            stats.accepted, stats.drafted
        );
        let mut failures = Vec::new();
        if same as u64 != SAME {
            let first = a.iter().zip(&b).position(|(x, y)| x != y).unwrap_or(0);
            failures.push(format!(
                "{same}/{SAME} replies equal; seed {first} first differs"
            ));
        }
        if stats.accepted == 0 {
            failures.push("no draft kept".to_string());
        }
        report(SAME_SEED, verdict(failures));
    }
    if selected(MIXED) {
        let greedy = RequestOptions {
            max_tokens: Some(manifest.new_tokens),
            stop_ids: eos.clone(),
            ..RequestOptions::default()
        };
        let mut plains = Vec::with_capacity(references.len());
        for r in &references {
            plains.push(alone(&mut session, None, &r.input_ids, &greedy)?.0);
        }
        let n = references.len();
        let mut failures = Vec::new();
        let mut totals = SpecStats::default();
        for i in 0..n {
            let at = |j: usize| (i + j) % n;
            let sampled = |j: usize| RequestOptions {
                max_tokens: Some(manifest.new_tokens),
                ..options(7_000 + (i * 4 + j) as u64, &eos)
            };
            let items: Vec<(&[u32], RequestOptions)> = vec![
                (&references[at(0)].input_ids, greedy.clone()),
                (&references[at(1)].input_ids, greedy.clone()),
                (&references[at(2)].input_ids, sampled(2)),
                (&references[at(3)].input_ids, sampled(3)),
            ];
            let (replies, stats) = together(&mut session, spec.clone(), &items)?;
            for (j, got) in replies.iter().take(2).enumerate() {
                if let Some(d) = differ(got, &plains[at(j)]) {
                    failures.push(format!("batch {i} greedy {}: {d}", references[at(j)].id));
                }
            }
            totals.drafted += stats.drafted;
            totals.accepted += stats.accepted;
            totals.steps += stats.steps;
        }
        println!(
            "INFO {MIXED}: {n} batches of 2 greedy + 2 sampled, k {K}: {} of {} drafts kept",
            totals.accepted, totals.drafted
        );
        if totals.accepted == 0 {
            failures.push("no draft kept".to_string());
        }
        report(MIXED, verdict(failures));
    }
    Ok(())
}

/// `items` (prompt, options) as requests together on one core: the replies in their order, and
/// the speculation counts summed.
fn together(
    session: &mut Session<'_>,
    spec: Option<SpecConfig>,
    items: &[(&[u32], RequestOptions)],
) -> Result<(Vec<Vec<u32>>, SpecStats), String> {
    let config = EngineConfig {
        max_running: MAX_RUNNING,
        step_rows: session.max_rows(),
        prefill_cap: session.max_rows(),
        spec,
        ..EngineConfig::default()
    };
    let mut core = EngineCore::new(Borrowed::new(session), config).map_err(text)?;
    let mut live = Vec::new();
    for (i, (prompt, o)) in items.iter().enumerate() {
        live.push(submit(&mut core, i as u64, prompt, o.clone())?);
    }
    let mut ids: Vec<Vec<u32>> = vec![Vec::new(); live.len()];
    let mut done = vec![false; live.len()];
    let mut totals = SpecStats::default();
    let mut steps = 0;
    while !core.is_idle() {
        if steps == 10_000 {
            return Err("still busy after 10,000 steps".to_string());
        }
        core.step().map_err(|e| format!("a step failed: {e}"))?;
        steps += 1;
        for (i, l) in live.iter_mut().enumerate() {
            while let Some(event) = l.try_event() {
                match event {
                    Event::Token { id, .. } => ids[i].push(id),
                    Event::Finished { spec, .. } => {
                        done[i] = true;
                        if let Some(s) = spec {
                            totals.drafted += s.drafted;
                            totals.accepted += s.accepted;
                            totals.steps += s.steps;
                        }
                    }
                    Event::Error(e) => return Err(format!("request {i}: {e}")),
                }
            }
        }
    }
    end(&mut core, &live)?;
    if let Some(i) = done.iter().position(|d| !d) {
        return Err(format!("request {i} never finished"));
    }
    Ok((ids, totals))
}
