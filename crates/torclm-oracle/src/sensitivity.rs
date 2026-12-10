//! Each prompt's sensitivity, measured when the references are made (the owner's rule of 7
//! December 2026 for lossy modes).
//!
//! A sensitivity run is the first reference again with one input nudged by one FP32 step (RoPE's
//! `inv_freq[0]` raised to the next FP32 value, `oracle/generate.py --nudge-rope-freq`),
//! teacher-forced from the reference. A prompt is **sensitive** when that nudge alone moves any of
//! its per-prompt measures (the gap shift, the top-1 difference, the mean difference, the NLL
//! difference, as [`crate::tolerances::prompt_spread`] measures them) by more than half its limit
//! (δ, ε, ε̄_mean, ε̄_nll). The corpus clause (f) is never classed per prompt: it always blocks.
//!
//! The file sits beside its tolerances, `<tolerances stem>.sensitivity.json`
//! ([`path_for`]), and names the reference folder, the nudged folder and the tolerances file
//! (with its SHA-256) it was measured for, so a verdict cannot read it for other references.
//! The engine's verdict in the default mode reads it: a sensitive prompt over its limit is
//! reported and does not fail; over twice its limit it fails. Under `--exact` it is not read.

use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::files::{OracleError, OracleFile};
use crate::tolerances::{Tolerances, prompt_spread};

/// The share of a limit a nudge may move a measure by before the prompt is sensitive.
pub const SENSITIVE_SHARE: f64 = 0.5;

/// The nudge the sensitivity runs make (the manifest's `nudge`).
pub const NUDGE: &str = "rope inv_freq[0] + 1 FP32 ulp";

/// One prompt's measures under the nudge, and its class.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptSensitivity {
    /// The prompt id.
    pub prompt: String,
    /// |gap shift| over the uncertain positions, against δ.
    pub gap_shift: f64,
    /// The largest top-1 difference, against ε.
    pub top1: f64,
    /// The mean difference over plausible ids, against ε̄_mean.
    pub mean_abs: f64,
    /// The NLL difference, against ε̄_nll.
    pub nll: f64,
    /// The measures that moved by more than half their limit (`gap_shift`, `top1`, `mean_abs`,
    /// `nll`), in that order.
    pub over_half: Vec<String>,
    /// True when `over_half` is not empty.
    pub sensitive: bool,
}

/// The sensitivity of a set of references.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sensitivity {
    /// The reference folder's name (empty from [`measure`]; `cargo xtask oracle-sensitivity` fills
    /// it in).
    pub reference: String,
    /// The nudged run's folder name (likewise).
    pub nudged: String,
    /// The tolerances file's name (likewise).
    pub tolerances: String,
    /// The tolerances file's SHA-256 (likewise).
    pub tolerances_sha256: String,
    /// The nudge (likewise).
    pub nudge: String,
    /// The day it was measured, `YYYY-MM-DD` (likewise).
    pub date: String,
    /// The share of each limit that makes a prompt sensitive ([`SENSITIVE_SHARE`]).
    pub share: f64,
    /// Per prompt, in the reference's order.
    pub prompts: Vec<PromptSensitivity>,
}

/// `<tolerances stem>.sensitivity.json`, beside the tolerances file.
pub fn path_for(tolerances: &Path) -> PathBuf {
    let name = tolerances
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    let stem = name.strip_suffix(".json").unwrap_or(name);
    tolerances.with_file_name(format!("{stem}.sensitivity.json"))
}

/// Classes each prompt of `reference` by the nudged run (teacher-forced from it) under `tol`.
/// The slices must hold the same prompts in the same order. A NaN measure is refused (it can be
/// neither sensitive nor not). The provenance fields are left empty.
pub fn measure(
    reference: &[OracleFile],
    nudged: &[OracleFile],
    tol: &Tolerances,
) -> Result<Sensitivity, OracleError> {
    if reference.len() != nudged.len() {
        return Err(OracleError::Inconsistent(format!(
            "{} reference files, {} nudged files",
            reference.len(),
            nudged.len()
        )));
    }
    let mut prompts = Vec::with_capacity(reference.len());
    for (r, n) in reference.iter().zip(nudged) {
        let p = prompt_spread(r, n, "the nudged run")?;
        let measures = [
            ("gap_shift", p.gap_shift, tol.delta),
            ("top1", p.top1, tol.epsilon),
            ("mean_abs", p.mean_abs, tol.epsilon_mean),
            ("nll", p.nll, tol.epsilon_nll),
        ];
        if let Some((name, ..)) = measures.iter().find(|m| m.1.is_nan()) {
            return Err(OracleError::Inconsistent(format!(
                "{}: the nudged run's {name} is NaN",
                r.id
            )));
        }
        let over_half: Vec<String> = measures
            .iter()
            .filter(|(_, value, limit)| *value > SENSITIVE_SHARE * limit)
            .map(|(name, ..)| (*name).to_string())
            .collect();
        prompts.push(PromptSensitivity {
            prompt: r.id.clone(),
            gap_shift: p.gap_shift,
            top1: p.top1,
            mean_abs: p.mean_abs,
            nll: p.nll,
            sensitive: !over_half.is_empty(),
            over_half,
        });
    }
    Ok(Sensitivity {
        reference: String::new(),
        nudged: String::new(),
        tolerances: String::new(),
        tolerances_sha256: String::new(),
        nudge: String::new(),
        date: String::new(),
        share: SENSITIVE_SHARE,
        prompts,
    })
}

impl Sensitivity {
    /// Reads a sensitivity file.
    pub fn read(path: &Path) -> Result<Sensitivity, OracleError> {
        let bytes = std::fs::read(path).map_err(|source| OracleError::Io {
            path: path.into(),
            source,
        })?;
        serde_json::from_slice(&bytes).map_err(|source| OracleError::Parse {
            path: path.into(),
            source,
        })
    }

    /// Writes the file; an existing file is never overwritten.
    pub fn write(&self, path: &Path) -> Result<(), OracleError> {
        let io = |source| OracleError::Io {
            path: path.into(),
            source,
        };
        let text = serde_json::to_string_pretty(self).map_err(|source| OracleError::Parse {
            path: path.into(),
            source,
        })? + "\n";
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(io)?;
        file.write_all(text.as_bytes()).map_err(io)
    }

    /// Refuses a file measured for other references: its `reference` must be `oracle_dir`'s
    /// name, its `tolerances` and `tolerances_sha256` those of `tolerances`, its share
    /// [`SENSITIVE_SHARE`], and its prompts the ids of `files`, in order.
    pub fn check_for(
        &self,
        oracle_dir: &Path,
        tolerances: &Path,
        files: &[OracleFile],
    ) -> Result<(), OracleError> {
        let bad = |m: String| Err(OracleError::Inconsistent(m));
        let name = |p: &Path| {
            p.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_string()
        };
        if self.reference != name(oracle_dir) {
            return bad(format!(
                "the sensitivity file was measured for the reference `{}`, not `{}`",
                self.reference,
                name(oracle_dir)
            ));
        }
        let bytes = std::fs::read(tolerances).map_err(|source| OracleError::Io {
            path: tolerances.into(),
            source,
        })?;
        let sha = format!("{:x}", Sha256::digest(&bytes));
        if self.tolerances != name(tolerances) || self.tolerances_sha256 != sha {
            return bad(format!(
                "the sensitivity file was measured under `{}` (sha256 {}), not `{}` (sha256 {sha})",
                self.tolerances,
                self.tolerances_sha256,
                name(tolerances)
            ));
        }
        if self.share != SENSITIVE_SHARE {
            return bad(format!(
                "the sensitivity file classes at {} of each limit, the rule at {SENSITIVE_SHARE}",
                self.share
            ));
        }
        let measured: Vec<&str> = self.prompts.iter().map(|p| p.prompt.as_str()).collect();
        let present: Vec<&str> = files.iter().map(|f| f.id.as_str()).collect();
        if measured != present {
            return bad(format!(
                "the sensitivity file covers the prompts {measured:?}, the references hold {present:?}"
            ));
        }
        Ok(())
    }

    /// True when `prompt` is classed sensitive.
    pub fn is_sensitive(&self, prompt: &str) -> bool {
        self.prompts
            .iter()
            .any(|p| p.prompt == prompt && p.sensitive)
    }
}
