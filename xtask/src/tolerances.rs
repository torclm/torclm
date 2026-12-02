//! `cargo xtask oracle-tolerances --reference <dir> --second <dir> --out <file>`
//!
//! Derives the oracle tolerances from two references and writes them down: twice the largest
//! difference between the second reference's teacher-forced scores and the first reference's
//! (see `torclm_oracle::tolerances`). Before writing it checks that the rule holds the two
//! references together: the second reference's own free run must pass `free_run` against the
//! first, and its teacher-forced scores must pass `teacher_forced`, under the tolerances just
//! derived, plus the corpus-level NLL clause (a near-tie width above 0.125 is recorded with what it
//! does to each free run). If any fails, or a spread is zero, nothing is written. An existing
//! `--out` is never overwritten.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::json;
use torclm_oracle::{
    FreeRun, PLAUSIBLE_LOGPROB, PositionScores, UNCERTAIN_GAP, corpus_nll, free_run, read_dir,
    spread, teacher_forced, tolerances,
};

const USAGE: &str =
    "usage: cargo xtask oracle-tolerances --reference <dir> --second <dir> --out <file>";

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
    /// The file to write; it must not exist.
    pub out: PathBuf,
}

/// Parses the arguments after `oracle-tolerances`.
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let (mut reference, mut second, mut out) = (None, None, None);
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let value = it
            .next()
            .ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
        match flag.as_str() {
            "--reference" => reference = Some(PathBuf::from(value)),
            "--second" => second = Some(PathBuf::from(value)),
            "--out" => out = Some(PathBuf::from(value)),
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        }
    }
    match (reference, second, out) {
        (Some(reference), Some(second), Some(out)) => Ok(Options {
            reference,
            second,
            out,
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
    let (_, first) = read_dir(&options.reference).map_err(|e| e.to_string())?;
    let (_, second) = read_dir(&options.second).map_err(|e| e.to_string())?;
    let measured = spread(&first, &second).map_err(|e| e.to_string())?;
    let tol = tolerances(&measured).map_err(|e| e.to_string())?;
    let mut lines = vec![
        format!(
            "spread: gap_shift {} top1 {} mean_abs {} nll {} nll_corpus {}",
            measured.gap_shift, measured.top1, measured.mean_abs, measured.nll, measured.nll_corpus
        ),
        format!(
            "tolerances: delta {} epsilon {} epsilon_mean {} epsilon_nll {} epsilon_nll_corpus {}",
            tol.delta, tol.epsilon, tol.epsilon_mean, tol.epsilon_nll, tol.epsilon_nll_corpus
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
    if tol.delta > DELTA_NOTE {
        lines.push(format!(
            "NOTE: delta {} > {DELTA_NOTE}: the three-turn oracle's position 0 (gap 0.125) is a near-tie; see free_run_consequences",
            tol.delta
        ));
    }

    let doc = json!({
        "reference": folder_name(&options.reference),
        "second_reference": folder_name(&options.second),
        "multiplier": 2,
        "spread": {
            "gap_shift": measured.gap_shift, "top1": measured.top1,
            "mean_abs": measured.mean_abs, "nll": measured.nll, "nll_corpus": measured.nll_corpus,
        },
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
