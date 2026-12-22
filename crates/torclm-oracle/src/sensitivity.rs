//! Each prompt's sensitivity, measured when the references are made (the owner's rule of 7
//! December 2026 for lossy modes).
//!
//! A sensitivity run is a reference again with one thing nudged, teacher-forced from the set's
//! first reference. Two nudges:
//!
//! - [`NUDGE`]: the first reference with RoPE's `inv_freq[0]` raised to the next FP32 value
//!   (`oracle/generate.py --nudge-rope-freq`), measured against the first reference
//!   ([`crate::tolerances::prompt_spread`]);
//! - [`NUDGE_ROUTE`] (the owner's decision of 11 December 2026, for the sets made from 0.4.0 on):
//!   the third reference, the one that computes as the GPU does, with its calls of 16 rows or
//!   fewer on the engine's GEMV order instead of the GEMM's (`--nudge-route`), measured against
//!   that third reference on the first's positions and ids
//!   ([`crate::tolerances::prompt_spread_between`]), so the measure is the route's alone.
//!
//! A prompt is **sensitive** when any nudge alone moves any of its per-prompt measures (the gap
//! shift, the top-1 difference, the mean difference, the NLL difference) by more than half its
//! limit (δ, ε, ε̄_mean, ε̄_nll). The corpus clause (f) is never classed per prompt: it always
//! blocks.
//!
//! The file sits beside its tolerances, `<tolerances stem>.sensitivity.json`
//! ([`path_for`]), and names the reference folder, the nudged folders and the tolerances file
//! (with its SHA-256) it was measured for, so a verdict cannot read it for other references. A
//! file of one nudge keeps the shape the first files had (`nudged`, `nudge`); a file of several
//! lists them (`nudges`), and each prompt says which nudge made it sensitive (`by`) and what
//! each moved (`per_nudge`).
//! **The references' own criterion** (0.6.0, the owner's answer of 22 December 2026 to the
//! design's question 6): given the set's other references (`--second`, `--third`), a prompt is
//! also sensitive when at any position a reference ranks another top-1 id than the first
//! ([`CRITERION_TOP1`]), or when a reference's top-1/top-2 margin is below the references' widest
//! gap ([`CRITERION_MARGIN`]): the largest top-1 log-probability difference any two of them show
//! over the set ([`apply_reference_criterion`]). It needs no nudge: the near ties two correct
//! references already split are the ones 0.4.0's nudges missed. The file records the gap and the
//! folders (`reference_criterion`), and each prompt the positions (`references`). References of
//! an NVFP4 checkpoint must carry it ([`Sensitivity::check_nudges_for`]).
//!
//! The engine's verdict in the default mode reads it: a sensitive prompt over its limit is
//! reported and does not fail; over twice its limit it fails. Under `--exact` it is not read.

use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::files::{Manifest, OracleError, OracleFile, WEIGHTS_NVFP4_DEQUANTIZED};
use crate::tolerances::{Tolerances, prompt_spread, prompt_spread_between};

/// The share of a limit a nudge may move a measure by before the prompt is sensitive.
pub const SENSITIVE_SHARE: f64 = 0.5;

/// The RoPE nudge (the manifest's `nudge`).
pub const NUDGE: &str = "rope inv_freq[0] + 1 FP32 ulp";

/// The route nudge (the manifest's `nudge`): a third reference's calls of 16 rows or fewer on
/// the engine's GEMV order.
pub const NUDGE_ROUTE: &str = "route: decode rows on the GEMV order";

/// The criterion name of a prompt where a reference ranks another top-1 id than the first.
pub const CRITERION_TOP1: &str = "references: another top-1";

/// The criterion name of a prompt where a top-1/top-2 margin is below the references' widest gap.
pub const CRITERION_MARGIN: &str = "references: margin below the widest gap";

/// What the references' own criterion found in one prompt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceMeasures {
    /// Positions where another reference ranks another top-1 id than the first.
    pub top1_differs_at: Vec<usize>,
    /// The smallest top-1/top-2 margin any reference shows over the prompt's positions.
    pub min_margin: f64,
    /// Positions where some reference's margin is below the widest gap.
    pub margin_below_at: Vec<usize>,
}

/// The references' criterion as a file applied it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceCriterion {
    /// The other references' folder names (filled in by `cargo xtask oracle-sensitivity`).
    pub others: Vec<String>,
    /// The widest gap: the largest top-1 log-probability difference between two references.
    pub widest_gap: f64,
}

/// One nudge's measures of one prompt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NudgeMeasures {
    /// The nudge ([`NUDGE`] or [`NUDGE_ROUTE`]).
    pub nudge: String,
    /// |gap shift| over the uncertain positions, against δ.
    pub gap_shift: f64,
    /// The largest top-1 difference, against ε.
    pub top1: f64,
    /// The mean difference over plausible ids, against ε̄_mean.
    pub mean_abs: f64,
    /// The NLL difference, against ε̄_nll.
    pub nll: f64,
    /// The measures this nudge moved by more than half their limit.
    pub over_half: Vec<String>,
}

/// A nudged run of a file of several nudges.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NudgeRun {
    /// The nudge.
    pub nudge: String,
    /// The nudged run's folder name.
    pub nudged: String,
    /// The folder it was measured against: the reference's (RoPE), or the third reference's
    /// (route).
    pub against: String,
}

/// One prompt's measures under the nudges, and its class. With several nudges each measure is
/// the largest any nudge gave, `over_half` the measures any nudge moved past half its limit.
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
    /// In a file of several nudges, the nudges that made the prompt sensitive.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub by: Vec<String>,
    /// In a file of several nudges, each nudge's measures, in the file's order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_nudge: Vec<NudgeMeasures>,
    /// What the references' own criterion found, in a file that applied it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub references: Option<ReferenceMeasures>,
}

/// The sensitivity of a set of references.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sensitivity {
    /// The reference folder's name (empty from [`measure`]; `cargo xtask oracle-sensitivity` fills
    /// it in).
    pub reference: String,
    /// The nudged run's folder name (likewise), in a file of one nudge; empty in a file of
    /// several, which lists them in `nudges`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub nudged: String,
    /// The tolerances file's name (likewise).
    pub tolerances: String,
    /// The tolerances file's SHA-256 (likewise).
    pub tolerances_sha256: String,
    /// The nudge (likewise), in a file of one nudge.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub nudge: String,
    /// The day it was measured, `YYYY-MM-DD` (likewise).
    pub date: String,
    /// The share of each limit that makes a prompt sensitive ([`SENSITIVE_SHARE`]).
    pub share: f64,
    /// Per prompt, in the reference's order.
    pub prompts: Vec<PromptSensitivity>,
    /// The nudged runs of a file of several nudges (empty from [`measure_nudges`]; `cargo xtask
    /// oracle-sensitivity` fills it in).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nudges: Vec<NudgeRun>,
    /// The references' own criterion, in a file that applied it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_criterion: Option<ReferenceCriterion>,
}

/// One nudge to measure: its name, its runs, and what it is measured against (`None`: the
/// reference itself; `Some`: the third reference, both teacher-forced from the reference).
#[derive(Debug, Clone, Copy)]
pub struct Nudged<'a> {
    /// The nudge ([`NUDGE`] or [`NUDGE_ROUTE`]).
    pub nudge: &'a str,
    /// The nudged runs, one per prompt.
    pub runs: &'a [OracleFile],
    /// The third reference the route nudge is measured against.
    pub against: Option<&'a [OracleFile]>,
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
    measure_nudges(
        reference,
        &[Nudged {
            nudge: "",
            runs: nudged,
            against: None,
        }],
        tol,
    )
}

/// Classes each prompt of `reference` by every nudge under `tol`: sensitive when any nudge moves
/// any measure past half its limit. With more than one nudge each prompt records which did
/// (`by`) and every nudge's measures (`per_nudge`); with one, the file keeps the first files'
/// shape. The slices must hold the same prompts in the same order. A NaN measure is refused.
/// The provenance fields are left empty.
pub fn measure_nudges(
    reference: &[OracleFile],
    nudges: &[Nudged<'_>],
    tol: &Tolerances,
) -> Result<Sensitivity, OracleError> {
    if nudges.is_empty() {
        return Err(OracleError::Inconsistent("no nudged run to measure".into()));
    }
    for n in nudges {
        let against = n.against.map_or(reference.len(), <[OracleFile]>::len);
        if reference.len() != n.runs.len() || reference.len() != against {
            return Err(OracleError::Inconsistent(format!(
                "{} reference files, {} nudged files, {against} files to measure against",
                reference.len(),
                n.runs.len()
            )));
        }
    }
    let mut prompts = Vec::with_capacity(reference.len());
    for (i, r) in reference.iter().enumerate() {
        let mut per_nudge = Vec::with_capacity(nudges.len());
        for n in nudges {
            let p = match n.against {
                None => prompt_spread(r, &n.runs[i], "the nudged run")?,
                Some(third) => prompt_spread_between(
                    r,
                    (&third[i], "the third reference"),
                    (&n.runs[i], "the nudged run"),
                )?,
            };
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
            let over_half = measures
                .iter()
                .filter(|(_, value, limit)| *value > SENSITIVE_SHARE * limit)
                .map(|(name, ..)| (*name).to_string())
                .collect();
            per_nudge.push(NudgeMeasures {
                nudge: n.nudge.to_string(),
                gap_shift: p.gap_shift,
                top1: p.top1,
                mean_abs: p.mean_abs,
                nll: p.nll,
                over_half,
            });
        }
        let largest = |f: fn(&NudgeMeasures) -> f64| per_nudge.iter().map(f).fold(0.0, f64::max);
        let over_half: Vec<String> = ["gap_shift", "top1", "mean_abs", "nll"]
            .iter()
            .filter(|m| {
                per_nudge
                    .iter()
                    .any(|n| n.over_half.iter().any(|o| o == *m))
            })
            .map(|m| (*m).to_string())
            .collect();
        let by: Vec<String> = per_nudge
            .iter()
            .filter(|n| !n.over_half.is_empty())
            .map(|n| n.nudge.clone())
            .collect();
        let several = nudges.len() > 1;
        prompts.push(PromptSensitivity {
            prompt: r.id.clone(),
            gap_shift: largest(|n| n.gap_shift),
            top1: largest(|n| n.top1),
            mean_abs: largest(|n| n.mean_abs),
            nll: largest(|n| n.nll),
            sensitive: !over_half.is_empty(),
            over_half,
            by: if several { by } else { Vec::new() },
            per_nudge: if several { per_nudge } else { Vec::new() },
            references: None,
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
        nudges: Vec::new(),
        reference_criterion: None,
    })
}

/// The top-1/top-2 margin of a top-20 list, best first (infinite with fewer than two ids).
fn margin(top: &[(u32, f64)]) -> f64 {
    match top {
        [first, second, ..] => first.1 - second.1,
        _ => f64::INFINITY,
    }
}

/// Applies the references' own criterion to `sensitivity` (measured on `reference`): `others` are
/// the set's other references, each teacher-forced from it, in the same prompt order. The widest
/// gap is the largest top-1 measure ([`prompt_spread`]'s clause (c)) between any two of the
/// references over the set; a prompt is made sensitive where a reference ranks another top-1 id
/// than the first, or where a reference's top-1/top-2 margin is below the widest gap, and `by`
/// names which. Returns the widest gap. A NaN is refused.
pub fn apply_reference_criterion(
    sensitivity: &mut Sensitivity,
    reference: &[OracleFile],
    others: &[&[OracleFile]],
) -> Result<f64, OracleError> {
    if others.is_empty() {
        return Err(OracleError::Inconsistent(
            "the references' criterion needs the set's other references".into(),
        ));
    }
    if others.iter().any(|o| o.len() != reference.len())
        || sensitivity.prompts.len() != reference.len()
    {
        return Err(OracleError::Inconsistent(
            "the references and the sensitivity hold different prompts".into(),
        ));
    }
    let mut widest: f64 = 0.0;
    for (i, r) in reference.iter().enumerate() {
        for (j, a) in others.iter().enumerate() {
            widest = widest.max(prompt_spread(r, &a[i], "another reference")?.top1);
            for b in &others[j + 1..] {
                let p = prompt_spread_between(
                    r,
                    (&a[i], "another reference"),
                    (&b[i], "another reference"),
                )?;
                widest = widest.max(p.top1);
            }
        }
    }
    if widest.is_nan() {
        return Err(OracleError::Inconsistent(
            "the references' widest gap is NaN".into(),
        ));
    }
    for (i, r) in reference.iter().enumerate() {
        let mut found = ReferenceMeasures {
            top1_differs_at: Vec::new(),
            min_margin: f64::INFINITY,
            margin_below_at: Vec::new(),
        };
        for (pos, own) in r.top_logprobs.iter().enumerate() {
            let mut margins = vec![margin(own)];
            let mut differs = false;
            for o in others {
                let tf = o[i].teacher_forced.as_ref().ok_or_else(|| {
                    OracleError::Inconsistent(format!(
                        "{}: a reference is not teacher-forced",
                        r.id
                    ))
                })?;
                let s = tf.scores.get(pos).ok_or_else(|| {
                    OracleError::Inconsistent(format!(
                        "{}: a reference has fewer teacher-forced positions",
                        r.id
                    ))
                })?;
                differs |= s.top.first().map(|t| t.0) != own.first().map(|t| t.0);
                margins.push(margin(&s.top));
            }
            let least = margins.iter().copied().fold(f64::INFINITY, f64::min);
            if least.is_nan() {
                return Err(OracleError::Inconsistent(format!("{}: a NaN margin", r.id)));
            }
            found.min_margin = found.min_margin.min(least);
            if differs {
                found.top1_differs_at.push(pos);
            }
            if least < widest {
                found.margin_below_at.push(pos);
            }
        }
        let p = &mut sensitivity.prompts[i];
        if p.prompt != r.id {
            return Err(OracleError::Inconsistent(format!(
                "the sensitivity's prompt {} is the references' {}",
                p.prompt, r.id
            )));
        }
        for (hit, name) in [
            (!found.top1_differs_at.is_empty(), CRITERION_TOP1),
            (!found.margin_below_at.is_empty(), CRITERION_MARGIN),
        ] {
            if hit {
                p.sensitive = true;
                p.by.push(name.to_string());
            }
        }
        p.references = Some(found);
    }
    sensitivity.reference_criterion = Some(ReferenceCriterion {
        others: Vec::new(),
        widest_gap: widest,
    });
    Ok(widest)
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

    /// Refuses a file that lacks a nudge the references need: references of one of 0.4.0's
    /// configurations (a manifest with a `kv_cache_dtype` or `gemm_a` other than `bf16`) are
    /// sets made since the route nudge joined the method (the owner's decision of 11 December
    /// 2026), so their file must list both [`NUDGE`] and [`NUDGE_ROUTE`]; references of an NVFP4
    /// checkpoint must also carry the references' own criterion. Other references (the files
    /// made before) are accepted as they are.
    pub fn check_nudges_for(&self, manifest: &Manifest) -> Result<(), OracleError> {
        if manifest.weights() == WEIGHTS_NVFP4_DEQUANTIZED && self.reference_criterion.is_none() {
            return Err(OracleError::Inconsistent(
                "references of an NVFP4 checkpoint are classed with the references' own \
                 criterion too (0.6.0): give the set's other references"
                    .into(),
            ));
        }
        if (manifest.kv_cache_dtype(), manifest.gemm_a()) == ("bf16", "bf16") {
            return Ok(());
        }
        let has = |n: &str| self.nudge == n || self.nudges.iter().any(|r| r.nudge == n);
        let missing: Vec<&str> = [NUDGE, NUDGE_ROUTE]
            .into_iter()
            .filter(|n| !has(n))
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        Err(OracleError::Inconsistent(format!(
            "references of kv_cache_dtype {} and gemm_a {} are measured with both nudges; the \
             sensitivity file lacks {missing:?}",
            manifest.kv_cache_dtype(),
            manifest.gemm_a()
        )))
    }

    /// True when `prompt` is classed sensitive.
    pub fn is_sensitive(&self, prompt: &str) -> bool {
        self.prompts
            .iter()
            .any(|p| p.prompt == prompt && p.sensitive)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The committed files read as they always did and write back byte for byte: those of one
    /// nudge (made before the route nudge) keep the one-nudge shape; those of both nudges (0.4.0's
    /// configurations) round-trip too.
    #[test]
    fn committed_one_nudge_files_keep_their_shape() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../oracles");
        let (mut seen, mut both) = (0, 0);
        for model in std::fs::read_dir(&root).unwrap() {
            for entry in std::fs::read_dir(model.unwrap().path()).unwrap() {
                let path = entry.unwrap().path();
                let is_file = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(".sensitivity.json"));
                if !is_file {
                    continue;
                }
                let s = Sensitivity::read(&path).unwrap();
                if s.nudges.is_empty() {
                    assert_eq!(s.nudge, NUDGE, "{}", path.display());
                    assert!(s.prompts.iter().all(|p| p.by.is_empty()));
                    seen += 1;
                } else {
                    both += 1;
                }
                let text = serde_json::to_string_pretty(&s).unwrap() + "\n";
                assert_eq!(
                    text,
                    std::fs::read_to_string(&path).unwrap(),
                    "{}",
                    path.display()
                );
            }
        }
        assert!(seen >= 6, "{seen} committed one-nudge sensitivity files");
        assert!(both >= 14, "{both} committed two-nudge sensitivity files");
    }
}
