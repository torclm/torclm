//! `cargo xtask oracle-quality --reference <bf16 dir> --candidate <fp8 teacher-forced dir> --out <file>`
//!
//! Measures an FP8 checkpoint's own quality against the original BF16 model
//! (`torclm_oracle::quality`): per prompt and over the corpus, the top-1 agreement and
//! KL(BF16 ‖ FP8) over the BF16 reference's top-20 ids plus the rest of the mass. The candidate
//! is the FP8 checkpoint's dequantized copy (`generate.py --dequantize-fp8`), or a run of one of
//! 0.4.0's lossy configurations (`--kv-cache-dtype fp8`, `--gemm-a fp8`) of either checkpoint,
//! teacher-forced from the BF16 reference folder (its manifest says so); the file then names the
//! candidate's `kv_cache_dtype` and `gemm_a`. Informative: it measures the makers'
//! quantization and the configurations' rounding, not the engine, and gates nothing. `--out` is
//! never overwritten.
//!
//! `--baseline <dir>` measures the noise floor instead: the candidate against the baseline, both
//! quantized runs teacher-forced from the reference (`torclm_oracle::quality::measure_between`),
//! KL(baseline ‖ candidate) over the reference's top-20 ids plus the rest: for 0.4.0, two
//! publishers' FP8 copies of one model, from their existing quality runs (`oracle/README.md`).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use torclm_oracle::quality::{REST_FLOOR, measure, measure_between};
use torclm_oracle::{WEIGHTS_FP8_DEQUANTIZED, WEIGHTS_NVFP4_DEQUANTIZED, read_dir};

use crate::tolerances::civil_date;

const USAGE: &str = "usage: cargo xtask oracle-quality --reference <bf16 dir> --candidate <fp8 teacher-forced dir> [--baseline <fp8 teacher-forced dir>] --out <file>";

/// The command line, parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Options {
    /// The BF16 model's reference folder.
    pub reference: PathBuf,
    /// The FP8 checkpoint's run teacher-forced from it.
    pub candidate: PathBuf,
    /// For the noise floor: another quantized run teacher-forced from the reference, measured
    /// against the candidate instead of the reference.
    pub baseline: Option<PathBuf>,
    /// The file to write; it must not exist.
    pub out: PathBuf,
}

/// Parses the arguments after `oracle-quality`.
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let (mut reference, mut candidate, mut baseline, mut out) = (None, None, None, None);
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let value = it
            .next()
            .ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
        let slot = match flag.as_str() {
            "--reference" => &mut reference,
            "--candidate" => &mut candidate,
            "--baseline" => &mut baseline,
            "--out" => &mut out,
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        };
        *slot = Some(PathBuf::from(value));
    }
    match (reference, candidate, out) {
        (Some(reference), Some(candidate), Some(out)) => Ok(Options {
            reference,
            candidate,
            baseline,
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

/// Refuses a run that is not quantized (FP8 or NVFP4 weights, or a lossy configuration), is
/// nudged, or is
/// not teacher-forced from the reference folder `reference_name`.
fn check_quantized(
    dir: &Path,
    manifest: &torclm_oracle::Manifest,
    reference_name: &str,
    what: &str,
) -> Result<(), String> {
    let quantized = [WEIGHTS_FP8_DEQUANTIZED, WEIGHTS_NVFP4_DEQUANTIZED]
        .contains(&manifest.weights())
        || lossy(manifest);
    if !quantized || manifest.nudge.is_some() {
        return Err(format!(
            "{}: the {what}'s weights are `{}`, not `{WEIGHTS_FP8_DEQUANTIZED}` or \
             `{WEIGHTS_NVFP4_DEQUANTIZED}`, and it has \
             no lossy configuration (kv_cache_dtype {}, gemm_a {}), or it is a nudged run",
            dir.display(),
            manifest.weights(),
            manifest.kv_cache_dtype(),
            manifest.gemm_a()
        ));
    }
    let from = forced_from(dir)?;
    if from.as_deref() != Some(reference_name) {
        return Err(format!(
            "{}: teacher-forced from {from:?}, not from {reference_name}",
            dir.display()
        ));
    }
    Ok(())
}

/// Whether a manifest has a lossy configuration (an FP8 KV cache or FP8 activations).
fn lossy(m: &torclm_oracle::Manifest) -> bool {
    (m.kv_cache_dtype(), m.gemm_a()) != ("bf16", "bf16")
}

/// A run's folder, model, revision and weights, and its configuration when lossy.
fn run_doc(dir: &Path, manifest: &torclm_oracle::Manifest) -> Value {
    let mut doc = json!({"folder": name(dir), "model": manifest.model,
                         "revision": manifest.revision, "weights": manifest.weights()});
    if lossy(manifest) {
        doc["kv_cache_dtype"] = json!(manifest.kv_cache_dtype());
        doc["gemm_a"] = json!(manifest.gemm_a());
    }
    doc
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
    if ref_manifest.weights() != "bf16" || ref_manifest.nudge.is_some() || lossy(&ref_manifest) {
        return Err(format!(
            "{}: the reference must be a BF16 model's reference (weights {}, nudge {:?}, \
             kv_cache_dtype {}, gemm_a {})",
            options.reference.display(),
            ref_manifest.weights(),
            ref_manifest.nudge,
            ref_manifest.kv_cache_dtype(),
            ref_manifest.gemm_a()
        ));
    }
    let reference_name = name(&options.reference);
    check_quantized(
        &options.candidate,
        &cand_manifest,
        &reference_name,
        "candidate",
    )?;
    let baseline = match &options.baseline {
        Some(dir) => {
            let (manifest, files) = read_dir(dir).map_err(|e| e.to_string())?;
            check_quantized(dir, &manifest, &reference_name, "baseline")?;
            Some((dir, manifest, files))
        }
        None => None,
    };
    let quality = match &baseline {
        Some((_, _, files)) => measure_between(&reference, files, &candidate),
        None => measure(&reference, &candidate),
    }
    .map_err(|e| e.to_string())?;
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
    let (method, rule) = match &baseline {
        None => (
            "the candidate teacher-forced from the reference; top1_agreement: the share of positions where the candidate's top-1 id is the reference's; kl: the mean over positions of KL(reference || candidate) over the reference's top-20 ids plus one bucket for the rest of the mass (1 - sum of the twenty probabilities, each side floored at rest_floor)",
            "informative: the checkpoint's quantization against the original BF16 model, never a gate",
        ),
        Some(_) => (
            "the baseline and the candidate both teacher-forced from the reference; top1_agreement: the share of positions where the candidate's own top-1 id is the baseline's own top-1 id; kl: the mean over positions of KL(baseline || candidate) over the reference's top-20 ids (each run's log-probabilities of those ids) plus one bucket for the rest of the mass (1 - sum of the twenty probabilities, each side floored at rest_floor)",
            "informative: the noise floor, the difference between two quantized copies of the same model, never a gate",
        ),
    };
    let mut doc = serde_json::Map::new();
    doc.insert(
        "reference".into(),
        json!({"folder": reference_name, "model": ref_manifest.model,
               "revision": ref_manifest.revision, "weights": ref_manifest.weights()}),
    );
    doc.insert(
        "candidate".into(),
        run_doc(&options.candidate, &cand_manifest),
    );
    if let Some((dir, manifest, _)) = &baseline {
        doc.insert("baseline".into(), run_doc(dir, manifest));
    }
    doc.insert("method".into(), json!(method));
    doc.insert("rest_floor".into(), json!(REST_FLOOR));
    doc.insert("corpus".into(), json!(quality.corpus));
    doc.insert("prompts".into(), json!(quality.prompts));
    doc.insert("date".into(), json!(date));
    doc.insert("rule".into(), json!(rule));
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
