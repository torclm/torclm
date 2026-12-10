//! `cargo xtask oracle-tolerances --reference <dir> --second <dir> [--third <dir>] --out <file> [--delta-from <file>]`
//!
//! Derives the oracle tolerances from two references and writes them down: twice the largest
//! difference between the second reference's teacher-forced scores and the first reference's
//! (see `torclm_oracle::tolerances`). Before writing it checks that the rule holds the two
//! references together: the second reference's own free run must pass `free_run` against the
//! first, and its teacher-forced scores must pass `teacher_forced`, under the tolerances just
//! derived, plus the corpus-level NLL clause (a near-tie width above 0.125 is recorded with what it
//! does to each free run). If any fails, or a spread is zero, nothing is written. An existing
//! `--out` is never overwritten.
//!
//! One exception to "a spread is zero": δ, the near-tie width, is measured only at uncertain
//! positions (a reference gap below `UNCERTAIN_GAP`, 1 nat). A pair whose first reference has
//! no such position (the long prompts, whose answers are confident) has nothing to measure δ
//! from. For such a pair only, `--delta-from <tolerances file>` takes δ from another file of the
//! same model and revision. The flag is refused when the first reference has any uncertain
//! position (a zero `gap_shift` measured there stays a refused zero spread), and the lending file
//! must have been derived with the same `uncertain_gap` and `plausible_logprob`, for references
//! of the same model and revision (its reference folder's manifest, next to it, says so), with a
//! δ it measured itself (no `delta_from` of its own). The output records the lending file's name,
//! SHA-256 and reference as `delta_from`; every other tolerance is still twice this pair's own
//! spread. δ acts only where a reference gap is below δ; with no uncertain position that is a gap
//! in [1, δ), such as a gap of exactly 1.0 under a δ of 1.0000002, where the lending set's rule
//! already treats it as a near-tie.
//!
//! ε_nll_corpus is twice the standard error of the corpus NLL difference between the two
//! references (`torclm_oracle::corpus_nll_standard_error`), not twice the difference itself,
//! which shrank when the prompts' differences cancelled (the owner's decision of 6 December
//! 2026). A file derived after TorcLM was compared with its references names the file it
//! replaces and why: `--supersedes <old tolerances file> --reason <text>`, both or neither. The
//! old file must be one derived for the same reference; it stays as it is, and the new file
//! records its name, SHA-256 and ε_nll_corpus.
//!
//! `--third <dir>`: a third reference, teacher-forced from the first like the second (for
//! `--exact`, the projections computed as the engine's tensor-core GEMM route does,
//! `oracle/gemm_route.py`; the owner's decision of 8 December 2026). It must pass the rule
//! against the first as the second does. ε_nll_corpus is then twice the widest of the three
//! pairwise standard errors (first and second, first and third, second and third); every other
//! tolerance is twice the first pair's spread, as without it.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use torclm_oracle::{
    FreeRun, PLAUSIBLE_LOGPROB, PositionScores, UNCERTAIN_GAP, corpus_nll,
    corpus_nll_standard_error_between, free_run, read_dir, spread, teacher_forced, tolerances,
};

const USAGE: &str = "usage: cargo xtask oracle-tolerances --reference <dir> --second <dir> [--third <dir>] --out <file> [--delta-from <tolerances file>] [--supersedes <tolerances file> --reason <text>]";

/// A near-tie width above this makes position 0 of the three-turn oracle (gap 0.125) a near-tie,
/// which ends its free run before it starts. The owner lifted the stop at this value (decision
/// of 2 December 2026): a larger delta is recorded with its consequences instead.
pub const DELTA_NOTE: f64 = 0.125;

/// The command line, parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Options {
    /// The first reference's folder.
    pub reference: PathBuf,
    /// The second reference's folder.
    pub second: PathBuf,
    /// A third reference's folder, teacher-forced from the first: ε_nll_corpus from the widest
    /// pairwise standard error of the three.
    pub third: Option<PathBuf>,
    /// The file to write; it must not exist.
    pub out: PathBuf,
    /// A tolerances file to take δ from, only when this pair has no uncertain position.
    pub delta_from: Option<PathBuf>,
    /// The tolerances file this one replaces, for a file derived after TorcLM was compared with
    /// these references, with the reason (`--reason`, required with it).
    pub supersedes: Option<(PathBuf, String)>,
}

/// Parses the arguments after `oracle-tolerances`.
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let (mut reference, mut second, mut out, mut delta_from) = (None, None, None, None);
    let (mut supersedes, mut reason, mut third) = (None, None, None);
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let value = it
            .next()
            .ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
        match flag.as_str() {
            "--reference" => reference = Some(PathBuf::from(value)),
            "--second" => second = Some(PathBuf::from(value)),
            "--third" => third = Some(PathBuf::from(value)),
            "--out" => out = Some(PathBuf::from(value)),
            "--delta-from" => delta_from = Some(PathBuf::from(value)),
            "--supersedes" => supersedes = Some(PathBuf::from(value)),
            "--reason" => reason = Some(value.clone()),
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        }
    }
    let supersedes = match (supersedes, reason) {
        (Some(file), Some(reason)) if !reason.trim().is_empty() => Some((file, reason)),
        (None, None) => None,
        _ => {
            return Err(format!(
                "--supersedes and a non-empty --reason go together\n{USAGE}"
            ));
        }
    };
    match (reference, second, out) {
        (Some(reference), Some(second), Some(out)) => Ok(Options {
            reference,
            second,
            third,
            out,
            delta_from,
            supersedes,
        }),
        _ => Err(USAGE.to_string()),
    }
}

/// Runs the task; the arguments are those after `oracle-tolerances`.
pub fn run(args: &[String]) -> ExitCode {
    let options = match parse_args(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    match derive(&options, &civil_date(now)) {
        Ok(lines) => {
            println!("{lines}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("oracle-tolerances: {e}");
            ExitCode::FAILURE
        }
    }
}

fn folder_name(dir: &Path) -> String {
    dir.canonicalize()
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_default()
}

/// Derives, checks and writes the tolerances file; returns what to print.
pub fn derive(options: &Options, date: &str) -> Result<String, String> {
    if options.out.exists() {
        return Err(format!(
            "{} exists: tolerances are never overwritten",
            options.out.display()
        ));
    }
    let (manifest, first) = read_dir(&options.reference).map_err(|e| e.to_string())?;
    let (second_manifest, second) = read_dir(&options.second).map_err(|e| e.to_string())?;
    if manifest.nudge.is_some() {
        return Err(format!(
            "{} is a sensitivity run (nudged), not a reference",
            options.reference.display()
        ));
    }
    same_checkpoint(&manifest, &second_manifest, &options.second)?;
    let measured = spread(&first, &second).map_err(|e| e.to_string())?;
    let (mut tol, delta_from) = match &options.delta_from {
        None => (tolerances(&measured).map_err(|e| e.to_string())?, None),
        Some(file) => {
            let uncertain = uncertain_positions(&first);
            if uncertain != 0 {
                return Err(format!(
                    "--delta-from is only for a pair with no uncertain position; the first reference has {uncertain} (gap < {UNCERTAIN_GAP})"
                ));
            }
            let lender = lender(file, &manifest.model, &manifest.revision)?;
            // Twice the other spreads; δ from the file (half of it stands in for gap_shift,
            // which is zero here as no position is uncertain).
            let mut tol = tolerances(&torclm_oracle::Spread {
                gap_shift: lender.delta / 2.0,
                ..measured
            })
            .map_err(|e| e.to_string())?;
            tol.delta = lender.delta;
            (tol, Some(lender))
        }
    };
    // The third reference, if any: the corpus limit from the widest pairwise standard error.
    let third = match &options.third {
        None => None,
        Some(dir) => {
            let (third_manifest, files) = read_dir(dir).map_err(|e| e.to_string())?;
            same_checkpoint(&manifest, &third_manifest, dir)?;
            let against_first = spread(&first, &files).map_err(|e| e.to_string())?;
            let scores = |set: &[torclm_oracle::OracleFile]| -> Vec<Vec<PositionScores>> {
                set.iter()
                    .map(|s| {
                        s.teacher_forced
                            .as_ref()
                            .map(|t| t.scores.clone())
                            .unwrap_or_default()
                    })
                    .collect()
            };
            let (second_scores, third_scores) = (scores(&second), scores(&files));
            let second_slices: Vec<&[PositionScores]> =
                second_scores.iter().map(Vec::as_slice).collect();
            let third_slices: Vec<&[PositionScores]> =
                third_scores.iter().map(Vec::as_slice).collect();
            let between = corpus_nll_standard_error_between(&first, &second_slices, &third_slices);
            let pairs = [
                ("first", "second", measured.nll_corpus_standard_error),
                ("first", "third", against_first.nll_corpus_standard_error),
                ("second", "third", between),
            ];
            let widest = pairs.iter().map(|p| p.2).fold(0.0_f64, f64::max);
            tol.epsilon_nll_corpus = 2.0 * widest;
            Some((folder_name(dir), files, against_first, pairs))
        }
    };
    let replaced = match &options.supersedes {
        Some((file, reason)) => Some(replaced(file, reason, &folder_name(&options.reference))?),
        None => None,
    };
    let mut lines = vec![
        format!(
            "spread: gap_shift {} top1 {} mean_abs {} nll {} nll_corpus {} nll_corpus_standard_error {}",
            measured.gap_shift,
            measured.top1,
            measured.mean_abs,
            measured.nll,
            measured.nll_corpus,
            measured.nll_corpus_standard_error
        ),
        format!(
            "tolerances: delta {} epsilon {} epsilon_mean {} epsilon_nll {} epsilon_nll_corpus {}{}",
            tol.delta,
            tol.epsilon,
            tol.epsilon_mean,
            tol.epsilon_nll,
            tol.epsilon_nll_corpus,
            if third.is_some() {
                " (the widest pairwise standard error of three references, twice)"
            } else {
                ""
            }
        ),
    ];

    // Self-consistency: the rule must hold two correct references together.
    let mut broken = Vec::new();
    let mut consequences = Vec::new();
    for (r, s) in first.iter().zip(&second) {
        let free = free_run(r, &s.greedy_ids, tol.delta);
        lines.push(format!("{}: free run {free:?}", r.id));
        if let FreeRun::Pass {
            compared,
            near_tie_at,
        } = &free
        {
            consequences.push(json!({
                "prompt": r.id, "positions": r.greedy_ids.len(),
                "compared_exactly": compared, "stopped_at_near_tie": near_tie_at,
            }));
        }
        if !matches!(free, FreeRun::Pass { .. }) {
            broken.push(format!("{}: free run {free:?}", r.id));
        }
        let scores = &s
            .teacher_forced
            .as_ref()
            .ok_or("second reference lost its teacher_forced")?
            .scores;
        match teacher_forced(r, scores, &tol) {
            Ok(report) => lines.push(format!(
                "{}: teacher-forced max_top1 {} mean_abs {} nll_diff {} near_ties {:?}",
                r.id, report.max_top1, report.mean_abs, report.nll_diff, report.near_ties
            )),
            Err(e) => broken.push(format!("{}: teacher-forced {e}", r.id)),
        }
    }
    let scores: Vec<&[PositionScores]> = second
        .iter()
        .filter_map(|s| s.teacher_forced.as_ref().map(|t| t.scores.as_slice()))
        .collect();
    match corpus_nll(&first, &scores, &tol) {
        Ok(diff) => lines.push(format!("corpus: nll_diff {diff}")),
        Err(e) => broken.push(format!("corpus: {e}")),
    }
    if !broken.is_empty() {
        return Err(format!(
            "the second reference does not pass the rule against the first, nothing written:\n  {}",
            broken.join("\n  ")
        ));
    }
    if let Some((name, files, against_first, pairs)) = &third {
        lines.push(format!(
            "third reference {name}: spread top1 {} mean_abs {} nll {} nll_corpus {}",
            against_first.top1, against_first.mean_abs, against_first.nll, against_first.nll_corpus
        ));
        for (a, b, se) in pairs {
            lines.push(format!("corpus standard error, {a} and {b}: {se}"));
        }
        for (r, s) in first.iter().zip(files) {
            let free = free_run(r, &s.greedy_ids, tol.delta);
            if !matches!(free, FreeRun::Pass { .. }) {
                broken.push(format!("{}: free run {free:?}", r.id));
            }
            let scores = &s
                .teacher_forced
                .as_ref()
                .ok_or("third reference lost its teacher_forced")?
                .scores;
            if let Err(e) = teacher_forced(r, scores, &tol) {
                broken.push(format!("{}: teacher-forced {e}", r.id));
            }
        }
        let scores: Vec<&[PositionScores]> = files
            .iter()
            .filter_map(|s| s.teacher_forced.as_ref().map(|t| t.scores.as_slice()))
            .collect();
        match corpus_nll(&first, &scores, &tol) {
            Ok(diff) => lines.push(format!("third reference corpus: nll_diff {diff}")),
            Err(e) => broken.push(format!("corpus: {e}")),
        }
        if !broken.is_empty() {
            return Err(format!(
                "the third reference does not pass the rule against the first, nothing written:\n  {}",
                broken.join("\n  ")
            ));
        }
    }
    if let Some(lender) = &delta_from {
        lines.push(format!(
            "delta {} from {} (sha256 {}): no uncertain position in this pair",
            tol.delta, lender.file, lender.sha256
        ));
    }
    if tol.delta > DELTA_NOTE && delta_from.is_none() {
        lines.push(format!(
            "NOTE: delta {} > {DELTA_NOTE}: the three-turn oracle's position 0 (gap 0.125) is a near-tie; see free_run_consequences",
            tol.delta
        ));
    }

    let mut doc = json!({
        "reference": folder_name(&options.reference),
        "second_reference": folder_name(&options.second),
        "multiplier": 2,
        "spread": {
            "gap_shift": measured.gap_shift, "top1": measured.top1,
            "mean_abs": measured.mean_abs, "nll": measured.nll, "nll_corpus": measured.nll_corpus,
            "nll_corpus_standard_error": measured.nll_corpus_standard_error,
        },
        "corpus_limit": "epsilon_nll_corpus is twice the standard error of the corpus NLL difference between the two references: sqrt(sum over prompts of S_i^2) / N, S_i the prompt's summed NLL difference, N the positions of all prompts (the token-weighted mean clause (f) compares); the engine's numbers play no part",
        "delta": tol.delta,
        "epsilon": tol.epsilon,
        "epsilon_mean": tol.epsilon_mean,
        "epsilon_nll": tol.epsilon_nll,
        "epsilon_nll_corpus": tol.epsilon_nll_corpus,
        "uncertain_gap": UNCERTAIN_GAP,
        "plausible_logprob": PLAUSIBLE_LOGPROB,
        "thresholds_reason": "fixed by the owner before any measurement: gap_shift counts only uncertain positions (reference gap < uncertain_gap) and the mean difference only plausible tokens (reference log-probability > plausible_logprob), because BF16 logits are coarse at large magnitude and move confident gaps and the tail of the top-20 by whole steps without meaning anything",
        "free_run_consequences": consequences,
        "date": date,
        "rule": "derived before TorcLM's first comparison; never loosened; a change is a new file saying why",
    });
    if let Some((name, _, against_first, pairs)) = &third {
        doc["third_reference"] = json!(name);
        doc["spread_third"] = json!({
            "gap_shift": against_first.gap_shift, "top1": against_first.top1,
            "mean_abs": against_first.mean_abs, "nll": against_first.nll,
            "nll_corpus": against_first.nll_corpus,
            "nll_corpus_standard_error": against_first.nll_corpus_standard_error,
        });
        doc["corpus_standard_errors"] = json!(
            pairs
                .iter()
                .map(|(a, b, se)| json!({"pair": [a, b], "nll_corpus_standard_error": se}))
                .collect::<Vec<_>>()
        );
        doc["corpus_limit"] = json!(
            "epsilon_nll_corpus is twice the widest of the three pairwise standard errors of the corpus NLL difference among the three references (first and second, first and third, second and third): for each pair sqrt(sum over prompts of S_i^2) / N, S_i the prompt's summed NLL difference on the first reference's greedy ids, N the positions of all prompts; the other tolerances are twice the first pair's spread; the engine's numbers play no part"
        );
    }
    if let Some(old) = replaced {
        lines.push(format!(
            "supersedes {} (sha256 {}): epsilon_nll_corpus {} -> {}",
            old.file, old.sha256, old.epsilon_nll_corpus, tol.epsilon_nll_corpus
        ));
        doc["rule"] = json!(
            "derived after TorcLM had been compared with these references, for the reason given; never loosened without a stated reason; a change is a new file saying why"
        );
        doc["supersedes"] = json!({
            "file": old.file,
            "sha256": old.sha256,
            "epsilon_nll_corpus": old.epsilon_nll_corpus,
        });
        doc["reason"] = json!(old.reason);
    }
    if let Some(lender) = delta_from {
        doc["delta_from"] = json!({
            "file": lender.file,
            "sha256": lender.sha256,
            "reference": lender.reference,
            "reason": "the first reference has no uncertain position (every gap is at least uncertain_gap), so delta cannot be measured from this pair; it comes from that file, derived for the same model and revision with the same thresholds and a measured delta; every other tolerance is twice this pair's spread",
        });
    }
    let text = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())? + "\n";
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&options.out)
        .map_err(|e| format!("{}: {e}", options.out.display()))?;
    file.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
    lines.push(format!("wrote {}", options.out.display()));
    Ok(lines.join("\n"))
}

/// Refuses a reference of another checkpoint than the first's (model, revision or weights), or a
/// sensitivity run (a nudged one), naming both: the spread of two checkpoints is no tolerance.
fn same_checkpoint(
    first: &torclm_oracle::Manifest,
    other: &torclm_oracle::Manifest,
    dir: &Path,
) -> Result<(), String> {
    if other.nudge.is_some() {
        return Err(format!(
            "{} is a sensitivity run (nudged), not a reference",
            dir.display()
        ));
    }
    // A run teacher-forced from another checkpoint's reference (an FP8 checkpoint's quality
    // run) records that model and revision: not a second reference of this one.
    let path = dir.join("manifest.json");
    let raw: Value = std::fs::read(&path)
        .map_err(|e| e.to_string())
        .and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if let Some(from) = raw
        .pointer("/teacher_forced_from/revision")
        .and_then(Value::as_str)
        .filter(|r| *r != first.revision)
    {
        return Err(format!(
            "{} was teacher-forced from a reference of revision {from}, not from the first \
             reference's {}",
            dir.display(),
            first.revision
        ));
    }
    if (&first.model, &first.revision, first.weights())
        != (&other.model, &other.revision, other.weights())
    {
        return Err(format!(
            "{} holds references of {} at {} ({} weights), the first reference is {} at {} ({} \
             weights): references of two checkpoints set no tolerance",
            dir.display(),
            other.model,
            other.revision,
            other.weights(),
            first.model,
            first.revision,
            first.weights()
        ));
    }
    Ok(())
}

/// The tolerances file a new one replaces, checked.
struct Replaced {
    file: String,
    sha256: String,
    epsilon_nll_corpus: f64,
    reason: String,
}

/// Reads the `--supersedes` file: one derived for the reference folder `reference`, or for the
/// folder it regenerates (`reference` is that folder's name and `-fp32r`).
fn replaced(file: &Path, reason: &str, reference: &str) -> Result<Replaced, String> {
    let at = |m: String| format!("--supersedes {}: {m}", file.display());
    let bytes = std::fs::read(file).map_err(|e| at(e.to_string()))?;
    let doc: Value = serde_json::from_slice(&bytes).map_err(|e| at(e.to_string()))?;
    // The same reference folder, or the folder that replaced it when the references were
    // regenerated with FP32 reductions only (`<folder>-fp32r` for `<folder>`, the owner's decision
    // of 9 December 2026).
    let old = doc.get("reference").and_then(Value::as_str).unwrap_or("");
    let regenerated = !old.is_empty() && reference == format!("{old}-fp32r");
    if old != reference && !regenerated {
        return Err(at(format!("not derived for the reference {reference}")));
    }
    let epsilon_nll_corpus = doc
        .get("epsilon_nll_corpus")
        .and_then(Value::as_f64)
        .ok_or_else(|| at("no epsilon_nll_corpus".into()))?;
    Ok(Replaced {
        file: file
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        sha256: format!("{:x}", Sha256::digest(&bytes)),
        epsilon_nll_corpus,
        reason: reason.to_string(),
    })
}

/// The positions of the first reference whose top-1/top-2 gap is below [`UNCERTAIN_GAP`].
fn uncertain_positions(first: &[torclm_oracle::OracleFile]) -> usize {
    first
        .iter()
        .flat_map(|f| &f.top_logprobs)
        .filter(|top| top[0].1 - top[1].1 < UNCERTAIN_GAP)
        .count()
}

/// A tolerances file that lends its δ, checked.
struct Lender {
    delta: f64,
    file: String,
    sha256: String,
    reference: String,
}

/// Reads and checks the `--delta-from` file: a positive δ it measured itself (no `delta_from`),
/// the code's `uncertain_gap` and `plausible_logprob`, and a reference folder next to it whose
/// manifest names `model` and `revision`.
fn lender(file: &Path, model: &str, revision: &str) -> Result<Lender, String> {
    let at = |m: String| format!("--delta-from {}: {m}", file.display());
    let bytes = std::fs::read(file).map_err(|e| at(e.to_string()))?;
    let doc: Value = serde_json::from_slice(&bytes).map_err(|e| at(e.to_string()))?;
    let delta = match doc.get("delta").and_then(Value::as_f64) {
        Some(d) if d > 0.0 && d.is_finite() => d,
        _ => return Err(at("no positive delta".into())),
    };
    if doc.get("delta_from").is_some() {
        return Err(at(
            "its delta was itself lent; lend only a measured delta".into()
        ));
    }
    let threshold = |key: &str| doc.get(key).and_then(Value::as_f64);
    if threshold("uncertain_gap") != Some(UNCERTAIN_GAP)
        || threshold("plausible_logprob") != Some(PLAUSIBLE_LOGPROB)
    {
        return Err(at(format!(
            "derived with other thresholds than the code's (uncertain_gap {UNCERTAIN_GAP}, plausible_logprob {PLAUSIBLE_LOGPROB})"
        )));
    }
    let reference = doc
        .get("reference")
        .and_then(Value::as_str)
        .filter(|r| !r.is_empty() && !r.contains(['/', '\\']) && *r != "..")
        .ok_or_else(|| at("no reference folder name".into()))?;
    let manifest_path = file
        .parent()
        .unwrap_or(Path::new("."))
        .join(reference)
        .join("manifest.json");
    let manifest: Value = std::fs::read(&manifest_path)
        .map_err(|e| e.to_string())
        .and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()))
        .map_err(|e| at(format!("its reference {}: {e}", manifest_path.display())))?;
    let (lent_model, lent_revision) = (
        manifest.get("model").and_then(Value::as_str),
        manifest.get("revision").and_then(Value::as_str),
    );
    if lent_model != Some(model) || lent_revision != Some(revision) {
        return Err(at(format!(
            "derived for {} at {}, not {model} at {revision}",
            lent_model.unwrap_or("?"),
            lent_revision.unwrap_or("?")
        )));
    }
    Ok(Lender {
        delta,
        file: file
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        sha256: format!("{:x}", Sha256::digest(&bytes)),
        reference: reference.to_string(),
    })
}

/// The UTC date `YYYY-MM-DD` of a Unix time (days since 1970 to a civil date, after Howard
/// Hinnant's `civil_from_days`).
pub fn civil_date(unix_secs: u64) -> String {
    let z = (unix_secs / 86_400) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}
