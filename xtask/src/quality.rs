//! `cargo xtask oracle-quality --reference <bf16 dir> --candidate <fp8 teacher-forced dir> --out <file>`
//!
//! Measures an FP8 checkpoint's own quality against the original BF16 model
//! (`torclm_oracle::quality`): per prompt and over the corpus, the top-1 agreement and
//! KL(BF16 ‖ FP8) over the BF16 reference's top-20 ids plus the rest of the mass. The candidate
//! is the FP8 checkpoint's dequantized copy (`generate.py --dequantize-fp8`) teacher-forced from
//! the BF16 reference folder (its manifest says so). Informative: it measures the makers'
//! quantization, not the engine, and gates nothing. `--out` is never overwritten.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use torclm_oracle::quality::{REST_FLOOR, measure};
use torclm_oracle::{WEIGHTS_FP8_DEQUANTIZED, read_dir};

use crate::tolerances::civil_date;

const USAGE: &str = "usage: cargo xtask oracle-quality --reference <bf16 dir> --candidate <fp8 teacher-forced dir> --out <file>";

/// The command line, parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Options {
    /// The BF16 model's reference folder.
    pub reference: PathBuf,
    /// The FP8 checkpoint's run teacher-forced from it.
    pub candidate: PathBuf,
    /// The file to write; it must not exist.
    pub out: PathBuf,
}

/// Parses the arguments after `oracle-quality`.
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let (mut reference, mut candidate, mut out) = (None, None, None);
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let value = it
            .next()
            .ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
        let slot = match flag.as_str() {
            "--reference" => &mut reference,
            "--candidate" => &mut candidate,
            "--out" => &mut out,
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        };
        *slot = Some(PathBuf::from(value));
    }
    match (reference, candidate, out) {
        (Some(reference), Some(candidate), Some(out)) => Ok(Options {
            reference,
            candidate,
            out,
        }),
        _ => Err(USAGE.to_string()),
    }
}

/// Runs the task; the arguments are those after `oracle-quality`.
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
            eprintln!("oracle-quality: {e}");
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

/// The candidate manifest's `teacher_forced_from.folder`.
fn forced_from(dir: &Path) -> Result<Option<String>, String> {
    let path = dir.join("manifest.json");
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let doc: Value =
        serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(doc
        .pointer("/teacher_forced_from/folder")
        .and_then(Value::as_str)
        .map(str::to_string))
}

/// Measures and writes the quality file; returns what to print.
pub fn derive(options: &Options, date: &str) -> Result<String, String> {
    if options.out.exists() {
        return Err(format!(
            "{} exists: quality files are never overwritten",
            options.out.display()
        ));
    }
    let (ref_manifest, reference) = read_dir(&options.reference).map_err(|e| e.to_string())?;
    let (cand_manifest, candidate) = read_dir(&options.candidate).map_err(|e| e.to_string())?;
    if ref_manifest.weights() != "bf16" || ref_manifest.nudge.is_some() {
        return Err(format!(
            "{}: the reference must be a BF16 model's reference (weights {}, nudge {:?})",
            options.reference.display(),
            ref_manifest.weights(),
            ref_manifest.nudge
        ));
    }
    if cand_manifest.weights() != WEIGHTS_FP8_DEQUANTIZED || cand_manifest.nudge.is_some() {
        return Err(format!(
            "{}: the candidate's weights are `{}`, not `{WEIGHTS_FP8_DEQUANTIZED}`",
            options.candidate.display(),
            cand_manifest.weights()
        ));
    }
    let reference_name = name(&options.reference);
    let from = forced_from(&options.candidate)?;
    if from.as_deref() != Some(reference_name.as_str()) {
        return Err(format!(
            "{}: teacher-forced from {from:?}, not from {reference_name}",
            options.candidate.display()
        ));
    }
    let quality = measure(&reference, &candidate).map_err(|e| e.to_string())?;
    let mut lines: Vec<String> = quality
        .prompts
        .iter()
        .map(|p| {
            format!(
                "{}: top-1 agreement {:.4}, KL {:.6} over {} positions",
                p.prompt, p.figures.top1_agreement, p.figures.kl, p.figures.positions
            )
        })
        .collect();
    lines.push(format!(
        "corpus: top-1 agreement {:.4}, KL {:.6} over {} positions",
        quality.corpus.top1_agreement, quality.corpus.kl, quality.corpus.positions
    ));
    let doc = json!({
        "reference": {"folder": reference_name, "model": ref_manifest.model,
                      "revision": ref_manifest.revision, "weights": ref_manifest.weights()},
        "candidate": {"folder": name(&options.candidate), "model": cand_manifest.model,
                      "revision": cand_manifest.revision, "weights": cand_manifest.weights()},
        "method": "the candidate teacher-forced from the reference; top1_agreement: the share of positions where the candidate's top-1 id is the reference's; kl: the mean over positions of KL(reference || candidate) over the reference's top-20 ids plus one bucket for the rest of the mass (1 - sum of the twenty probabilities, each side floored at rest_floor)",
        "rest_floor": REST_FLOOR,
        "corpus": quality.corpus,
        "prompts": quality.prompts,
        "date": date,
        "rule": "informative: the checkpoint's quantization against the original BF16 model, never a gate",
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
