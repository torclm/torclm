//! `oracle_match`: the engine against the transformers references, under the rule and the
//! tolerances fixed before the engine's first forward pass (`torclm-oracle`, `docs/checks.md`).
//!
//! For each oracle file: the free run (the engine decodes on its own from the prompt's ids, as
//! many ids as the references did, stopping at the manifest's EOS ids) judged by
//! [`free_run`]; the teacher-forced run (the prompt prefilled, then the reference's greedy ids
//! fed one at a time, the references' own shape) judged by [`teacher_forced`]; then clause (f)
//! over the whole corpus by [`corpus_nll`]. It passes only if every prompt passes both and the
//! corpus passes. Generic: the family comes from the registry, nothing here names a model.

use std::path::Path;

use torclm_engine::{GenerateOptions, Generated, Session, SessionOptions, generate, score};
use torclm_gpu::{DEFAULT_HOST_RESERVE_BYTES, Gpu};
use torclm_oracle::{
    FreeRun, OracleFile, PositionScores, corpus_nll, free_run, read_dir, read_tolerances_for,
    teacher_forced,
};

/// The context cap of a request (the engine's M2 default).
const CONTEXT: usize = 4096;

/// The KV pool the checks load the model with: 32,768 token slots (2,048 blocks, 4.83 GB).
const KV_TOKENS: usize = 32_768;

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Runs the comparison; `Err` lists every prompt and clause that failed.
pub fn check(
    gpu: &Gpu,
    model_dir: &Path,
    oracle_dir: &Path,
    tolerances: &Path,
) -> Result<(), String> {
    let (manifest, references) = read_dir(oracle_dir).map_err(text)?;
    let tol = read_tolerances_for(tolerances, oracle_dir, &manifest, &references).map_err(text)?;
    println!(
        "INFO oracle_match: {} prompts, tolerances δ {}, ε {}, ε̄_mean {}, ε̄_nll {}, ε_nll_corpus {}",
        references.len(),
        tol.delta,
        tol.epsilon,
        tol.epsilon_mean,
        tol.epsilon_nll,
        tol.epsilon_nll_corpus
    );
    let family = torclm_families::open(model_dir).map_err(text)?;
    // One step holds a whole prompt (step rows = the context cap), as in M2, so the steps have
    // the references' shape; the pool is the checks' 32,768 slots, each request at the identity
    // table.
    let options = SessionOptions {
        context: CONTEXT,
        kv_tokens: KV_TOKENS,
        step_rows: CONTEXT,
        reserve: DEFAULT_HOST_RESERVE_BYTES,
        reproducible: false,
    };
    let mut session = Session::open(gpu, model_dir, family, &options).map_err(text)?;
    let weight_bytes = session.load_stats().bytes;
    let (kv_tokens, step_rows) = session.geometry();
    println!(
        "INFO oracle_match: loaded {:.2} GB in {:.1} s; context {CONTEXT}, KV pool {kv_tokens} \
         tokens, step rows {step_rows}; planned {:.2} GB; the host gives {:.2} GB usable \
         (MemAvailable {:.2} GB less {:.2} GB kept); the device probe gave {} (it asks for the \
         plan's request only, so it is at most that)",
        weight_bytes as f64 / 1e9,
        session.load_stats().seconds,
        session.plan().request.total() as f64 / 1e9,
        session
            .plan()
            .available
            .saturating_sub(session.plan().reserve) as f64
            / 1e9,
        session.plan().available as f64 / 1e9,
        session.plan().reserve as f64 / 1e9,
        session
            .plan()
            .device
            .map_or("no figure".to_string(), |d| format!(
                "{:.2} GB",
                d as f64 / 1e9
            )),
    );

    let mut failures = Vec::new();
    let mut all_scores: Vec<Vec<PositionScores>> = Vec::new();
    for reference in &references {
        let free = generate(
            &mut session,
            &reference.input_ids,
            &GenerateOptions {
                max_tokens: Some(manifest.new_tokens),
                eos: manifest.eos_token_ids.clone(),
                top_logprobs: 0,
            },
            &mut |_| {},
        )
        .map_err(|e| format!("{}: free run: {e}", reference.id))?;
        let free_verdict = free_run(reference, &free.ids, tol.delta);
        let free_line = describe_free_run(reference, &free, &free_verdict);
        if !matches!(free_verdict, FreeRun::Pass { .. }) {
            failures.push(format!("{}: free run: {free_line}", reference.id));
        }

        let reference_top: Vec<Vec<u32>> = reference
            .top_logprobs
            .iter()
            .map(|top| top.iter().map(|&(id, _)| id).collect())
            .collect();
        let scores = score(
            &mut session,
            &reference.input_ids,
            &reference.greedy_ids,
            &reference_top,
        )
        .map_err(|e| format!("{}: teacher-forced run: {e}", reference.id))?;
        let forced_line = match teacher_forced(reference, &scores, &tol) {
            Ok(r) => format!(
                "max |Δtop1| {:.4} (ε {:.4}), mean {:.4} (ε̄_mean {:.4}), NLL diff {:.5} \
                 (ε̄_nll {:.5}), near ties at {:?}",
                r.max_top1,
                tol.epsilon,
                r.mean_abs,
                tol.epsilon_mean,
                r.nll_diff,
                tol.epsilon_nll,
                r.near_ties
            ),
            Err(e) => {
                failures.push(format!("{}: teacher-forced: {e}", reference.id));
                format!("FAILED {e}; {}", measured(reference, &scores))
            }
        };
        all_scores.push(scores);

        let decode_steps = free.ids.len().saturating_sub(1);
        let speed = if decode_steps > 0 && free.decode_seconds > 0.0 {
            let per_token = free.decode_seconds / decode_steps as f64;
            format!(
                "decode {:.2} tokens/s ({:.1} ms/token, {:.1} GB/s if every weight byte is read once per token)",
                1.0 / per_token,
                per_token * 1e3,
                weight_bytes as f64 / per_token / 1e9
            )
        } else {
            "no decode step".to_string()
        };
        println!(
            "INFO oracle {} ({} prompt tokens): free run {free_line}; teacher-forced {forced_line}; \
             prefill {:.2} s, {speed}",
            reference.id,
            reference.input_ids.len(),
            free.prefill_seconds,
        );
    }
    let slices: Vec<&[PositionScores]> = all_scores.iter().map(Vec::as_slice).collect();
    match corpus_nll(&references, &slices, &tol) {
        Ok(value) => println!(
            "INFO oracle corpus: NLL diff {value:.6} (ε_nll_corpus {:.6}) over {} positions",
            tol.epsilon_nll_corpus,
            slices.iter().map(|s| s.len()).sum::<usize>()
        ),
        Err(e) => {
            println!("INFO oracle corpus: FAILED {e}");
            failures.push(format!("corpus: {e}"));
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

/// The free run in words: what was compared and where it stopped.
fn describe_free_run(reference: &OracleFile, free: &Generated, verdict: &FreeRun) -> String {
    let n = reference.greedy_ids.len();
    match *verdict {
        FreeRun::Pass {
            compared,
            near_tie_at: None,
        } => format!("{compared} of {n} ids equal ({:?})", free.stop),
        FreeRun::Pass {
            compared,
            near_tie_at: Some(i),
        } => format!(
            "{compared} of {n} ids equal, then a near tie at {i}: engine {}, reference {} \
             (gap {:.4}), comparison stopped",
            free.ids[i],
            reference.greedy_ids[i],
            torclm_oracle::gap(reference, i)
        ),
        FreeRun::Fail {
            position,
            expected,
            got,
        } => format!(
            "FAILED at {position} of {n}: engine {got}, reference {expected} (reference gap {:.4})",
            torclm_oracle::gap(reference, position)
        ),
        FreeRun::LengthMismatch { expected, got } => format!(
            "FAILED: {got} ids ({:?}), the reference has {expected}, all compared ids equal",
            free.stop
        ),
    }
}

/// The teacher-forced measurements when a clause failed, for localising it: the largest top-1
/// difference and where, computed the way clause (c) does.
fn measured(reference: &OracleFile, scores: &[PositionScores]) -> String {
    let worst = reference
        .top_logprobs
        .iter()
        .zip(scores)
        .enumerate()
        .filter_map(|(i, (top, s))| {
            s.of_reference_top.first().map(|lp| {
                (
                    i,
                    (top[0].1 - lp).abs(),
                    top[0].0,
                    s.top.first().map(|t| t.0),
                )
            })
        })
        .max_by(|a, b| a.1.total_cmp(&b.1));
    match worst {
        Some((i, diff, ref_id, own)) => format!(
            "largest |Δtop1| {diff:.4} at position {i} (reference top-1 {ref_id}, engine top-1 {own:?})"
        ),
        None => "no position scored".to_string(),
    }
}

/// Why the check is skipped: the flags it needs that were not given (`None`: it runs).
pub fn missing_inputs(
    model_dir: Option<&str>,
    oracle_dir: Option<&str>,
    tolerances: Option<&str>,
) -> Option<String> {
    let missing: Vec<&str> = [
        ("--model-dir", model_dir),
        ("--oracle-dir", oracle_dir),
        ("--tolerances", tolerances),
    ]
    .iter()
    .filter(|(_, v)| v.is_none())
    .map(|(flag, _)| *flag)
    .collect();
    (!missing.is_empty()).then(|| format!("needs {}", missing.join(", ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skipped_unless_every_input_is_given() {
        assert_eq!(missing_inputs(Some("m"), Some("o"), Some("t")), None);
        assert_eq!(
            missing_inputs(Some("m"), None, None).as_deref(),
            Some("needs --oracle-dir, --tolerances")
        );
    }
}
