//! The inputs `oracle-tolerances` checks before it derives anything: that every reference is
//! of the first's checkpoint, the file a new one supersedes, and the file that lends δ.

use std::path::Path;

use serde_json::Value;
use sha2::{Digest, Sha256};
use torclm_oracle::{PLAUSIBLE_LOGPROB, UNCERTAIN_GAP};

/// Refuses a reference of another checkpoint than the first's (model, revision or weights), or a
/// sensitivity run (a nudged one), naming both: the spread of two checkpoints is no tolerance.
pub(super) fn same_checkpoint(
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
    // 0.4.0's configurations: a set's references share the KV cache's type and the GEMM
    // route's activations (`oracle/generate.py --kv-cache-dtype`, `--gemm-a`).
    if (first.kv_cache_dtype(), first.gemm_a()) != (other.kv_cache_dtype(), other.gemm_a()) {
        return Err(format!(
            "{} holds references made with kv_cache_dtype {} and gemm_a {}, the first reference \
             with {} and {}: references of two configurations set no tolerance",
            dir.display(),
            other.kv_cache_dtype(),
            other.gemm_a(),
            first.kv_cache_dtype(),
            first.gemm_a()
        ));
    }
    Ok(())
}

/// The tolerances file a new one replaces, checked.
pub(super) struct Replaced {
    pub(super) file: String,
    pub(super) sha256: String,
    pub(super) epsilon_nll_corpus: f64,
    pub(super) reason: String,
}

/// Reads the `--supersedes` file: one derived for the reference folder `reference`, or for the
/// folder it regenerates (`reference` is that folder's name and `-fp32r`).
pub(super) fn replaced(file: &Path, reason: &str, reference: &str) -> Result<Replaced, String> {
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
pub(super) fn uncertain_positions(first: &[torclm_oracle::OracleFile]) -> usize {
    first
        .iter()
        .flat_map(|f| &f.top_logprobs)
        .filter(|top| top[0].1 - top[1].1 < UNCERTAIN_GAP)
        .count()
}

/// A tolerances file that lends its δ, checked.
pub(super) struct Lender {
    pub(super) delta: f64,
    pub(super) file: String,
    pub(super) sha256: String,
    pub(super) reference: String,
}

/// Reads and checks the `--delta-from` file: a positive δ it measured itself (no `delta_from`),
/// the code's `uncertain_gap` and `plausible_logprob`, and a reference folder next to it whose
/// manifest names `model` and `revision`.
pub(super) fn lender(file: &Path, model: &str, revision: &str) -> Result<Lender, String> {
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
