//! `cargo xtask oracle-sensitivity --reference <dir> --nudged <dir> --tolerances <file> --out <file>`
//!
//! Classes each prompt of a set of references as sensitive or not (`torclm_oracle::sensitivity`,
//! the owner's rule of 7 December 2026 for lossy modes): the nudged run (`oracle/generate.py
//! --nudge-rope-freq`, teacher-forced from the reference, the same attention) is measured against
//! the reference prompt by prompt, and a prompt whose measure moves by more than half its limit
//! is sensitive. The tolerances are read with the reference's own check (they must have been
//! derived for that folder). `--out` must be `<tolerances stem>.sensitivity.json` beside the
//! tolerances, where the verdicts look for it, and is never overwritten.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};
use torclm_oracle::sensitivity::{NUDGE, measure, path_for};
use torclm_oracle::{read_dir, read_tolerances_for};

use crate::tolerances::civil_date;

const USAGE: &str = "usage: cargo xtask oracle-sensitivity --reference <dir> --nudged <dir> --tolerances <file> --out <tolerances stem>.sensitivity.json";

/// The command line, parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Options {
    /// The reference folder.
    pub reference: PathBuf,
    /// The nudged run's folder, teacher-forced from the reference.
    pub nudged: PathBuf,
    /// The tolerances derived for the reference.
    pub tolerances: PathBuf,
    /// The file to write: `<tolerances stem>.sensitivity.json`; it must not exist.
    pub out: PathBuf,
}

/// Parses the arguments after `oracle-sensitivity`.
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let (mut reference, mut nudged, mut tolerances, mut out) = (None, None, None, None);
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let value = it
            .next()
            .ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
        let slot = match flag.as_str() {
            "--reference" => &mut reference,
            "--nudged" => &mut nudged,
            "--tolerances" => &mut tolerances,
            "--out" => &mut out,
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        };
        *slot = Some(PathBuf::from(value));
    }
    match (reference, nudged, tolerances, out) {
        (Some(reference), Some(nudged), Some(tolerances), Some(out)) => Ok(Options {
            reference,
            nudged,
            tolerances,
            out,
        }),
        _ => Err(USAGE.to_string()),
    }
}

/// Runs the task; the arguments are those after `oracle-sensitivity`.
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
            eprintln!("oracle-sensitivity: {e}");
            ExitCode::FAILURE
        }
    }
}

fn name(path: &Path) -> String {
    path.canonicalize()
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_default()
}

/// The canonical folder holding `path` (`.` for a bare name).
fn parent(path: &Path) -> Option<PathBuf> {
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty());
    dir.unwrap_or(Path::new(".")).canonicalize().ok()
}

/// Refuses a nudge that did not happen: the manifest's `nudge_inv_freq0` must name two
/// different values, and the nudged run's scores must differ from the reference's somewhere (a
/// nudge that never reached the forward pass would class every prompt as not sensitive).
fn nudge_took(
    dir: &Path,
    reference: &[torclm_oracle::OracleFile],
    nudged: &[torclm_oracle::OracleFile],
) -> Result<(), String> {
    let path = dir.join("manifest.json");
    let raw: serde_json::Value = std::fs::read(&path)
        .map_err(|e| e.to_string())
        .and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let value = |key: &str| {
        raw.pointer(&format!("/nudge_inv_freq0/{key}"))
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
    };
    match (value("from"), value("to")) {
        (Some(from), Some(to)) if from != to => {}
        (from, to) => {
            return Err(format!(
                "{}: nudge_inv_freq0 is {from:?} to {to:?}: the nudge changed no value",
                path.display()
            ));
        }
    }
    let unchanged = reference.iter().zip(nudged).all(|(r, n)| {
        n.teacher_forced.as_ref().is_some_and(|tf| {
            tf.scores.iter().zip(&r.top_logprobs).all(|(s, top)| {
                s.top == *top
                    && s.of_reference_top
                        .iter()
                        .zip(top)
                        .all(|(a, b)| a.to_bits() == b.1.to_bits())
            })
        })
    });
    if unchanged {
        return Err(format!(
            "{}: every score is bit for bit the reference's: the nudge changed nothing in the \
             forward pass",
            dir.display()
        ));
    }
    Ok(())
}

/// Measures, checks and writes the sensitivity file; returns what to print.
pub fn derive(options: &Options, date: &str) -> Result<String, String> {
    if options.out.exists() {
        return Err(format!(
            "{} exists: sensitivity files are never overwritten",
            options.out.display()
        ));
    }
    let beside = path_for(&options.tolerances);
    let same_place = options.out.file_name() == beside.file_name()
        && parent(&options.out).is_some()
        && parent(&options.out) == parent(&options.tolerances);
    if !same_place {
        return Err(format!(
            "--out must be {} (beside its tolerances, where the verdicts read it)",
            beside.display()
        ));
    }
    let (manifest, reference) = read_dir(&options.reference).map_err(|e| e.to_string())?;
    let (nudged_manifest, nudged) = read_dir(&options.nudged).map_err(|e| e.to_string())?;
    if manifest.nudge.is_some() {
        return Err(format!(
            "{} is a nudged run, not a reference",
            options.reference.display()
        ));
    }
    if nudged_manifest.nudge.as_deref() != Some(NUDGE) {
        return Err(format!(
            "{}: its manifest's nudge is {:?}, not `{NUDGE}` (made with generate.py --nudge-rope-freq)",
            options.nudged.display(),
            nudged_manifest.nudge
        ));
    }
    let same_run = manifest.model == nudged_manifest.model
        && manifest.revision == nudged_manifest.revision
        && manifest.attention == nudged_manifest.attention
        && manifest.weights() == nudged_manifest.weights()
        && manifest.hf_overrides == nudged_manifest.hf_overrides;
    if !same_run {
        return Err(format!(
            "the nudged run differs from the reference by more than the nudge: {} at {} ({}, \
             {} weights, overrides {:?}) against {} at {} ({}, {} weights, overrides {:?})",
            nudged_manifest.model,
            nudged_manifest.revision,
            nudged_manifest.attention,
            nudged_manifest.weights(),
            nudged_manifest.hf_overrides,
            manifest.model,
            manifest.revision,
            manifest.attention,
            manifest.weights(),
            manifest.hf_overrides
        ));
    }
    nudge_took(&options.nudged, &reference, &nudged)?;
    let tol = read_tolerances_for(
        &options.tolerances,
        &options.reference,
        &manifest,
        &reference,
    )
    .map_err(|e| e.to_string())?;
    let mut sensitivity = measure(&reference, &nudged, &tol).map_err(|e| e.to_string())?;
    let bytes = std::fs::read(&options.tolerances).map_err(|e| e.to_string())?;
    sensitivity.reference = name(&options.reference);
    sensitivity.nudged = name(&options.nudged);
    sensitivity.tolerances = name(&options.tolerances);
    sensitivity.tolerances_sha256 = format!("{:x}", Sha256::digest(&bytes));
    sensitivity.nudge = NUDGE.to_string();
    sensitivity.date = date.to_string();
    let mut lines: Vec<String> = sensitivity
        .prompts
        .iter()
        .map(|p| {
            format!(
                "{}: {} (gap_shift {} of δ {}, top1 {} of ε {}, mean_abs {} of ε̄_mean {}, nll {} of ε̄_nll {}{})",
                p.prompt,
                if p.sensitive { "sensitive" } else { "not sensitive" },
                p.gap_shift,
                tol.delta,
                p.top1,
                tol.epsilon,
                p.mean_abs,
                tol.epsilon_mean,
                p.nll,
                tol.epsilon_nll,
                if p.over_half.is_empty() {
                    String::new()
                } else {
                    format!("; over half: {}", p.over_half.join(", "))
                }
            )
        })
        .collect();
    sensitivity.write(&options.out).map_err(|e| e.to_string())?;
    lines.push(format!("wrote {}", options.out.display()));
    Ok(lines.join("\n"))
}
