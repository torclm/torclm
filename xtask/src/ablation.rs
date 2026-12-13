//! `cargo xtask oracle-ablation --all-fp8 <quality file> --kept <quality file> ... --out <file>`
//!
//! Names the W8A8 fallback projection of one FP8 checkpoint before any engine run (the owner's
//! decision of 12 December 2026: the default may keep one named projection on BF16 activations
//! should all-FP8 fail its references). The inputs are `oracle-quality` files: the checkpoint's
//! all-FP8 run (`gemm_a` `fp8`) and one run per projection kept on BF16 activations (`gemm_a`
//! `fp8-except-<p>`, `p` each of qkv, o, gate_up and down exactly once), all against the same
//! BF16 reference. The file names the projection whose BF16 activations lower the corpus KL
//! against BF16 the most, and records each run's corpus figures, the KL each one lowers and each
//! input's SHA-256. Informative figures, but the name is binding on later tasks; `--out` is never
//! overwritten.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::tolerances::civil_date;

const USAGE: &str = "usage: cargo xtask oracle-ablation --all-fp8 <quality file> --kept <quality file> (once per projection: qkv, o, gate_up, down) --out <file>";

/// The projections a W8A8 run may keep on BF16 activations, in the engine's spelling.
pub const PROJECTIONS: [&str; 4] = ["qkv", "o", "gate_up", "down"];

/// The command line, parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Options {
    /// The all-FP8 run's quality file.
    pub all_fp8: PathBuf,
    /// The quality files of the runs that keep one projection on BF16 activations.
    pub kept: Vec<PathBuf>,
    /// The file to write; it must not exist.
    pub out: PathBuf,
}

/// Parses the arguments after `oracle-ablation`.
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let (mut all_fp8, mut kept, mut out) = (None, Vec::new(), None);
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let value = it
            .next()
            .ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
        match flag.as_str() {
            "--all-fp8" => all_fp8 = Some(PathBuf::from(value)),
            "--kept" => kept.push(PathBuf::from(value)),
            "--out" => out = Some(PathBuf::from(value)),
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        }
    }
    match (all_fp8, out) {
        (Some(all_fp8), Some(out)) if !kept.is_empty() => Ok(Options { all_fp8, kept, out }),
        _ => Err(USAGE.to_string()),
    }
}

/// Runs the task; the arguments are those after `oracle-ablation`.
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
            eprintln!("oracle-ablation: {e}");
            ExitCode::FAILURE
        }
    }
}

/// One quality file, read.
struct Input {
    file: String,
    sha256: String,
    doc: Value,
}

fn read(path: &Path) -> Result<Input, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let doc: Value =
        serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    let file = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    Ok(Input {
        file,
        sha256: format!("{:x}", Sha256::digest(&bytes)),
        doc,
    })
}

fn text<'a>(input: &'a Input, pointer: &str) -> Result<&'a str, String> {
    input
        .doc
        .pointer(pointer)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{}: no {pointer}", input.file))
}

fn corpus_kl(input: &Input) -> Result<f64, String> {
    input
        .doc
        .pointer("/corpus/kl")
        .and_then(Value::as_f64)
        .filter(|k| k.is_finite())
        .ok_or_else(|| format!("{}: no finite /corpus/kl", input.file))
}

/// Checks the inputs, names the projection and writes the file; returns what to print.
pub fn derive(options: &Options, date: &str) -> Result<String, String> {
    if options.out.exists() {
        return Err(format!(
            "{} exists: ablation files are never overwritten",
            options.out.display()
        ));
    }
    let all = read(&options.all_fp8)?;
    if text(&all, "/candidate/gemm_a")? != "fp8" {
        return Err(format!(
            "{}: the all-FP8 run's gemm_a is {}, not fp8",
            all.file,
            text(&all, "/candidate/gemm_a")?
        ));
    }
    let all_kl = corpus_kl(&all)?;
    let mut kept = Vec::new();
    for path in &options.kept {
        let input = read(path)?;
        for pointer in [
            "/reference",
            "/candidate/model",
            "/candidate/revision",
            "/candidate/weights",
            "/candidate/kv_cache_dtype",
        ] {
            if input.doc.pointer(pointer) != all.doc.pointer(pointer) {
                return Err(format!(
                    "{}: {pointer} differs from the all-FP8 run's ({})",
                    input.file, all.file
                ));
            }
        }
        if input.doc.get("baseline").is_some() || all.doc.get("baseline").is_some() {
            return Err("a noise-floor file is not a quality run against BF16".to_string());
        }
        let gemm_a = text(&input, "/candidate/gemm_a")?;
        let Some(p) = gemm_a
            .strip_prefix("fp8-except-")
            .filter(|p| PROJECTIONS.contains(p))
        else {
            return Err(format!(
                "{}: gemm_a {gemm_a} keeps no projection on BF16 activations",
                input.file
            ));
        };
        let p = p.to_string();
        if kept.iter().any(|(q, _, _)| *q == p) {
            return Err(format!("projection {p} given twice"));
        }
        let kl = corpus_kl(&input)?;
        kept.push((p, kl, input));
    }
    if let Some(missing) = PROJECTIONS
        .iter()
        .find(|p| !kept.iter().any(|(q, _, _)| q == *p))
    {
        return Err(format!(
            "no run keeps {missing}: every projection is measured"
        ));
    }
    kept.sort_by_key(|(p, _, _)| PROJECTIONS.iter().position(|q| q == p));
    let best = kept
        .iter()
        .map(|(_, kl, _)| *kl)
        .fold(f64::INFINITY, f64::min);
    let lowest: Vec<&str> = kept
        .iter()
        .filter(|(_, kl, _)| *kl == best)
        .map(|(p, _, _)| p.as_str())
        .collect();
    let [named] = lowest[..] else {
        return Err(format!(
            "{} share the lowest corpus KL {best}: no projection named",
            lowest.join(", ")
        ));
    };
    let figures = |input: &Input| {
        json!({"file": input.file, "sha256": input.sha256,
               "folder": input.doc.pointer("/candidate/folder"),
               "gemm_a": input.doc.pointer("/candidate/gemm_a"),
               "corpus": input.doc.get("corpus")})
    };
    let mut lines = vec![format!("all FP8: corpus KL {all_kl:.6}")];
    let runs: Vec<Value> = kept
        .iter()
        .map(|(p, kl, input)| {
            lines.push(format!(
                "keep {p}: corpus KL {kl:.6}, lowered by {:.6}",
                all_kl - kl
            ));
            let mut doc = figures(input);
            doc["projection"] = json!(p);
            doc["kl_lowered_by"] = json!(all_kl - kl);
            doc
        })
        .collect();
    let doc = json!({
        "reference": all.doc.get("reference"),
        "model": all.doc.pointer("/candidate/model"),
        "revision": all.doc.pointer("/candidate/revision"),
        "all_fp8": figures(&all),
        "kept": runs,
        "named": named,
        "named_lowers_the_kl": best < all_kl,
        "method": "each run teacher-forced from the BF16 reference (oracle-quality); kl_lowered_by: the all-FP8 run's corpus KL minus the run's; named: the projection whose run has the lowest corpus KL against BF16, that is whose BF16 activations lower it the most",
        "date": date,
        "rule": "the only projection the W8A8 default may keep on BF16 activations (the owner's decision of 12 December 2026), named from reference-side data before any engine run",
    });
    let text = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())? + "\n";
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&options.out)
        .map_err(|e| format!("{}: {e}", options.out.display()))?;
    file.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
    lines.push(format!("named: {named}"));
    lines.push(format!("wrote {}", options.out.display()));
    Ok(lines.join("\n"))
}
