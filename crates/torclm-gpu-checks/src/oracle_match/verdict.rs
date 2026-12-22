//! What a verdict reads besides the rule: which checkpoint the references were made for, each
//! prompt's sensitivity (the owner's rule of 7 December 2026 for lossy modes), and the
//! informative cross-checkpoint run; and how a prompt's runs are put in words. Pure functions,
//! tested on the CPU.

use std::path::Path;

use torclm_engine::Generated;
use torclm_oracle::sensitivity::path_for;
use torclm_oracle::{
    FreeRun, Manifest, OracleFile, PositionScores, Sensitivity, Tolerances, free_run,
    teacher_forced,
};

/// The flag that runs the verdicts against references of another checkpoint, for information.
pub const CROSS_CHECKPOINT_INFO: &str = "--cross-checkpoint-info";

/// The hub id and revision of a Hugging Face cache snapshot folder,
/// `…/models--<owner>--<name>/snapshots/<revision>` (`models--<name>` gives `<name>`), as
/// `oracle/generate.py` names the references' `model`; `None` for another folder.
pub fn snapshot_of(model_dir: &Path) -> Option<(String, String)> {
    let parts: Vec<&str> = model_dir
        .components()
        .filter_map(|c| c.as_os_str().to_str())
        .collect();
    let [.., repo, snapshots, revision] = parts.as_slice() else {
        return None;
    };
    let name: Vec<&str> = repo.strip_prefix("models--")?.split("--").collect();
    let valid = *snapshots == "snapshots"
        && name.len() <= 2
        && name.iter().all(|n| !n.is_empty())
        && !revision.is_empty();
    valid.then(|| (name.join("/"), (*revision).to_string()))
}

/// Refuses references made for another checkpoint than the model folder's: the manifest's
/// `model` and `revision` must be the snapshot's (`models--<owner>--<name>/snapshots/<revision>`),
/// or the comparison would pass or fail for the wrong reason (an FP8 checkpoint against the BF16
/// model's references, one maker's FP8 checkpoint against another's). The refusal names both.
/// A sensitivity run (a manifest with `nudge`) is refused as references.
/// With `cross` (`--cross-checkpoint-info`) it is lifted: `Ok(Some(line))` says what is compared
/// with what, and the caller reports the verdicts that compare against these references as
/// information ([`Judged`]). `Ok(None)`: the same checkpoint. The flag with the checkpoint's own
/// references is refused: it would turn blocking verdicts into information for nothing.
pub fn references_match_checkpoint(
    manifest: &Manifest,
    oracle_dir: &Path,
    model_dir: &Path,
    cross: bool,
) -> Result<Option<String>, String> {
    if let Some(nudge) = &manifest.nudge {
        return Err(format!(
            "{} holds a sensitivity run ({nudge}), not references",
            oracle_dir.display()
        ));
    }
    let (model, revision) = snapshot_of(model_dir).ok_or_else(|| {
        format!(
            "{} is not a Hugging Face cache snapshot (…/models--<owner>--<name>/snapshots/\
             <revision>), so the references in {} (made for {} at {}) cannot be matched to it",
            model_dir.display(),
            oracle_dir.display(),
            manifest.model,
            manifest.revision
        )
    })?;
    if manifest.model == model && manifest.revision == revision {
        if cross {
            return Err(format!(
                "{CROSS_CHECKPOINT_INFO} given, but the references in {} are {model} at revision \
                 {revision}'s own: their verdicts block; drop the flag",
                oracle_dir.display()
            ));
        }
        return Ok(None);
    }
    let what = format!(
        "the references in {} were made for {} at revision {}, the model folder is {} at \
         revision {}",
        oracle_dir.display(),
        manifest.model,
        manifest.revision,
        model,
        revision
    );
    if cross {
        Ok(Some(format!(
            "{what}: a cross-checkpoint run ({CROSS_CHECKPOINT_INFO}), every verdict is information"
        )))
    } else {
        Err(format!(
            "{what}: give that checkpoint's references, or {CROSS_CHECKPOINT_INFO} for an \
             informative comparison"
        ))
    }
}

/// The sensitivity file beside `tolerances` (`<stem>.sensitivity.json`), checked against the
/// references, when it exists and the run is in the default mode; `None` under `--exact`
/// (`exact`), whose checks always block, or when there is no such file. The references of a
/// 0.4.0 configuration (their `manifest`) need a file of both nudges.
pub fn sensitivity_for(
    oracle_dir: &Path,
    manifest: &Manifest,
    tolerances: &Path,
    files: &[OracleFile],
    exact: bool,
) -> Result<Option<Sensitivity>, String> {
    let path = path_for(tolerances);
    if exact || !path.is_file() {
        return Ok(None);
    }
    let s = Sensitivity::read(&path).map_err(|e| e.to_string())?;
    s.check_for(oracle_dir, tolerances, files)
        .and_then(|()| s.check_nudges_for(manifest))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Some(s))
}

/// One prompt's verdict.
#[derive(Debug, Clone, PartialEq)]
pub enum PromptVerdict {
    /// Within every limit.
    Pass,
    /// A sensitive prompt over its limit but within twice it: reported, not a failure.
    SensitiveOverLimit(String),
    /// A failure: a prompt that is not sensitive over its limit, or a sensitive one over twice.
    Fail(String),
}

/// Every tolerance multiplied by `factor`.
fn scaled(tol: &Tolerances, factor: f64) -> Tolerances {
    Tolerances {
        delta: tol.delta * factor,
        epsilon: tol.epsilon * factor,
        epsilon_mean: tol.epsilon_mean * factor,
        epsilon_nll: tol.epsilon_nll * factor,
        epsilon_nll_corpus: tol.epsilon_nll_corpus * factor,
    }
}

/// The per-prompt clauses `tol` breaks: the free run, then the teacher-forced run.
fn broken(
    reference: &OracleFile,
    free_ids: &[u32],
    scores: &[PositionScores],
    tol: &Tolerances,
) -> Vec<String> {
    let mut out = Vec::new();
    let free = free_run(reference, free_ids, tol.delta);
    if !matches!(free, FreeRun::Pass { .. }) {
        out.push(format!("free run {free:?}"));
    }
    if let Err(e) = teacher_forced(reference, scores, tol) {
        out.push(format!("teacher-forced: {e}"));
    }
    out
}

/// Judges one prompt (its free-run ids and teacher-forced scores) under `tol`. A `sensitive`
/// prompt (from the sensitivity file, default mode only) that breaks a clause is judged again
/// under twice every limit: within it, [`PromptVerdict::SensitiveOverLimit`]; beyond it, a
/// failure. The corpus clause is not per prompt and is judged apart, always blocking.
pub fn judge_prompt(
    reference: &OracleFile,
    free_ids: &[u32],
    scores: &[PositionScores],
    tol: &Tolerances,
    sensitive: bool,
) -> PromptVerdict {
    let over = broken(reference, free_ids, scores, tol);
    if over.is_empty() {
        return PromptVerdict::Pass;
    }
    if !sensitive {
        return PromptVerdict::Fail(over.join("; "));
    }
    let over_twice = broken(reference, free_ids, scores, &scaled(tol, 2.0));
    if over_twice.is_empty() {
        PromptVerdict::SensitiveOverLimit(over.join("; "))
    } else {
        PromptVerdict::Fail(format!(
            "a sensitive prompt over twice its limit: {}",
            over_twice.join("; ")
        ))
    }
}

/// A verdict against references: `result` (the failed clauses, or `Ok`) and, for an informative
/// comparison, its label. A check that could not judge (a precision, tolerances or I/O refusal,
/// an engine error) is not a `Judged` but an `Err` beside it, and always fails.
#[derive(Debug, Clone, PartialEq)]
pub struct Judged {
    /// `Some` when the references are another checkpoint's (`--cross-checkpoint-info`) or another
    /// configuration's (`--cross-precision-info`): the label of the verdict line
    /// (`cross-checkpoint`, `cross-precision`, or both; `super::informative`).
    pub cross: Option<String>,
    /// The verdict.
    pub result: Result<(), String>,
}

impl Judged {
    /// The line to print and whether it fails the run: an informative verdict is information
    /// ([`informative_line`]); any other goes to `normal` (`PASS`/`FAIL`, or a set's own rule).
    pub fn line(
        &self,
        name: &str,
        normal: impl FnOnce(&Result<(), String>) -> (String, bool),
    ) -> (String, bool) {
        match &self.cross {
            Some(label) => informative_line(name, label, &self.result),
            None => normal(&self.result),
        }
    }
}

/// The line of a check that judged (`Ok`) or could not (`Err`, a refusal: always `normal`'s
/// verdict on it, so a refusal never becomes information).
pub fn judged_line(
    name: &str,
    outcome: Result<Judged, String>,
    normal: impl FnOnce(&Result<(), String>) -> (String, bool),
) -> (String, bool) {
    match outcome {
        Ok(judged) => judged.line(name, normal),
        Err(refused) => normal(&Err(refused)),
    }
}

/// The E checks whose verdict compares the engine with the references (E1): in a
/// cross-checkpoint run only these become information; the others (judged against the engine's
/// own runs, bit for bit, or the pool's accounting) block as always.
pub const AGAINST_REFERENCES: [&str; 1] = ["e1_oracle_under_batching"];

/// The line an informative verdict prints, and whether it fails the run (never):
/// `INFO <name> (<label>, informative): PASS` or `OVER LIMIT: …` (`<label>`:
/// `cross-checkpoint`, `cross-precision`, or both).
pub fn informative_line(name: &str, label: &str, result: &Result<(), String>) -> (String, bool) {
    let verdict = match result {
        Ok(()) => "PASS".to_string(),
        Err(detail) => format!("OVER LIMIT: {detail}"),
    };
    (
        format!("INFO {name} ({label}, informative): {verdict}"),
        false,
    )
}

/// The free run in words: what was compared and where it stopped.
pub(super) fn describe_free_run(
    reference: &OracleFile,
    free: &Generated,
    verdict: &FreeRun,
) -> String {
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
pub(super) fn measured(reference: &OracleFile, scores: &[PositionScores]) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;
    use torclm_oracle::TeacherForced;

    fn manifest(model: &str, revision: &str) -> Manifest {
        Manifest {
            model: model.into(),
            revision: revision.into(),
            eos_token_ids: vec![2],
            new_tokens: 1,
            attention: "eager".into(),
            hf_overrides: None,
            weights: None,
            nudge: None,
            kv_cache_dtype: None,
            gemm_a: None,
        }
    }

    const BF16_REV: &str = "b968826d9c46dd6066d109eabc6255188de91218";
    const BLOCK_REV: &str = "220b46e3b2180893580a4454f21f22d3ebb187d3";
    const TENSOR_REV: &str = "2cebc4c89e25abc17668c81b01dceaf3d8b914d5";

    fn snapshot(repo: &str, revision: &str) -> std::path::PathBuf {
        Path::new("/hf")
            .join(format!("models--{repo}"))
            .join("snapshots")
            .join(revision)
    }

    #[test]
    fn references_for_another_checkpoint_are_refused() {
        let oracles = Path::new("oracles/m/x");
        // The BF16 model's references against an FP8 checkpoint's snapshot.
        let bf16 = manifest("o/m", BF16_REV);
        let fp8 = snapshot("o--m-fp8", BLOCK_REV);
        let err = references_match_checkpoint(&bf16, oracles, &fp8, false).unwrap_err();
        for said in [
            "o/m at revision",
            BF16_REV,
            "o/m-fp8 at revision",
            BLOCK_REV,
        ] {
            assert!(err.contains(said), "{said} missing: {err}");
        }
        // One maker's FP8 references against another's FP8 checkpoint.
        let block = manifest("o/m-fp8", BLOCK_REV);
        let per_tensor = snapshot("nv--m-fp8", TENSOR_REV);
        let err = references_match_checkpoint(&block, oracles, &per_tensor, false).unwrap_err();
        for said in [BLOCK_REV, TENSOR_REV, "nv/m-fp8"] {
            assert!(err.contains(said), "{said} missing: {err}");
        }
        // The same name at another revision, and the same revision under another name.
        let other_rev = snapshot("o--m-fp8", TENSOR_REV);
        assert!(references_match_checkpoint(&block, oracles, &other_rev, false).is_err());
        let other_name = snapshot("o--m", BLOCK_REV);
        assert!(references_match_checkpoint(&block, oracles, &other_name, false).is_err());
        // A sensitivity run given as the references: refused.
        let mut nudged = manifest("o/m-fp8", BLOCK_REV);
        nudged.nudge = Some(torclm_oracle::sensitivity::NUDGE.into());
        let err = references_match_checkpoint(&nudged, oracles, &fp8, false).unwrap_err();
        assert!(err.contains("sensitivity run"), "{err}");
        // Its own checkpoint: accepted, nothing to say.
        assert_eq!(
            references_match_checkpoint(&block, oracles, &fp8, false),
            Ok(None)
        );
        // A folder that is not a cache snapshot cannot be matched: refused.
        let plain = Path::new("/models/m-fp8").join(BLOCK_REV);
        let err = references_match_checkpoint(&block, oracles, &plain, false).unwrap_err();
        assert!(err.contains("not a Hugging Face cache snapshot"), "{err}");
        assert_eq!(
            snapshot_of(&snapshot("gpt2", BF16_REV)),
            Some(("gpt2".to_string(), BF16_REV.to_string()))
        );
        assert_eq!(snapshot_of(&snapshot("a--b--c", BF16_REV)), None);
    }

    #[test]
    fn cross_checkpoint_info_never_fails() {
        let oracles = Path::new("oracles/m/x");
        let bf16 = manifest("o/m", BF16_REV);
        let fp8 = snapshot("o--m-fp8", BLOCK_REV);
        let said = references_match_checkpoint(&bf16, oracles, &fp8, true)
            .unwrap()
            .unwrap();
        assert!(
            said.contains(BF16_REV) && said.contains(BLOCK_REV),
            "{said}"
        );
        // The flag with the checkpoint's own references: refused, nothing is demoted.
        let own = manifest("o/m-fp8", BLOCK_REV);
        let err = references_match_checkpoint(&own, oracles, &fp8, true).unwrap_err();
        assert!(err.contains("drop the flag"), "{err}");
        // Only a cross-checkpoint verdict is information; a refusal, or a verdict on the
        // checkpoint's own references, fails as always.
        let plain = |r: &Result<(), String>| match r {
            Ok(()) => ("PASS x".to_string(), false),
            Err(e) => (format!("FAIL x: {e}"), true),
        };
        let failed: Result<(), String> = Err("clause (e)".to_string());
        let cross = Judged {
            cross: Some("cross-checkpoint".into()),
            result: failed.clone(),
        };
        assert!(!judged_line("x", Ok(cross), plain).1);
        let own_verdict = Judged {
            cross: None,
            result: failed.clone(),
        };
        assert!(judged_line("x", Ok(own_verdict), plain).1);
        let refused = judged_line(
            "x",
            Err("tolerances derived for another folder".into()),
            plain,
        );
        assert!(refused.1 && refused.0.starts_with("FAIL"), "{refused:?}");
        // Of the E checks, only E1 compares with the references.
        assert_eq!(AGAINST_REFERENCES, ["e1_oracle_under_batching"]);
        let over = Err("01-one-line: teacher-forced: clause (e)".to_string());
        let (line, fails) = informative_line("oracle_match", "cross-checkpoint", &over);
        assert!(!fails);
        assert_eq!(
            line,
            "INFO oracle_match (cross-checkpoint, informative): OVER LIMIT: 01-one-line: \
             teacher-forced: clause (e)"
        );
        assert_eq!(
            informative_line("long_oracle_30k", "cross-checkpoint", &Ok(())),
            (
                "INFO long_oracle_30k (cross-checkpoint, informative): PASS".to_string(),
                false
            )
        );
    }

    fn top20(head: &[(u32, f64)]) -> Vec<(u32, f64)> {
        let mut top = head.to_vec();
        let mut id = 1000;
        while top.len() < 20 {
            top.push((id, -20.0 - f64::from(id)));
            id += 1;
        }
        top
    }

    /// A one-position reference with a confident answer (gap 4), and a candidate whose
    /// log-probabilities of the reference's ids are all moved by `shift` (the NLL by `shift`).
    fn prompt(shift: f64) -> (OracleFile, Vec<PositionScores>) {
        let top = top20(&[(10, -0.5), (11, -4.5)]);
        let reference = OracleFile {
            id: "p".into(),
            input_ids: vec![1],
            greedy_ids: vec![10],
            top_logprobs: vec![top.clone()],
            teacher_forced: None::<TeacherForced>,
        };
        let scores = vec![PositionScores {
            top: top.clone(),
            of_reference_top: top.iter().map(|e| e.1 - shift).collect(),
        }];
        (reference, scores)
    }

    /// Wide limits except ε̄_nll (0.01), so the NLL decides.
    const TOL: Tolerances = Tolerances {
        delta: 1.0,
        epsilon: 10.0,
        epsilon_mean: 10.0,
        epsilon_nll: 0.01,
        epsilon_nll_corpus: 0.01,
    };

    #[test]
    fn sensitive_prompt_over_limit_is_info_and_over_twice_fails() {
        let (r, within) = prompt(0.005);
        assert_eq!(
            judge_prompt(&r, &[10], &within, &TOL, true),
            PromptVerdict::Pass
        );
        // Over its limit, within twice it: information for a sensitive prompt, a failure
        // otherwise.
        let (r, over) = prompt(0.015);
        match judge_prompt(&r, &[10], &over, &TOL, true) {
            PromptVerdict::SensitiveOverLimit(detail) => {
                assert!(detail.contains("clause e"), "{detail}")
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(
            judge_prompt(&r, &[10], &over, &TOL, false),
            PromptVerdict::Fail(_)
        ));
        // Over twice its limit: a failure, sensitive or not.
        let (r, far) = prompt(0.025);
        match judge_prompt(&r, &[10], &far, &TOL, true) {
            PromptVerdict::Fail(detail) => {
                assert!(detail.contains("over twice its limit"), "{detail}")
            }
            other => panic!("{other:?}"),
        }
        // A free run outside the tied set is judged the same way: a sensitive prompt whose
        // engine picked another id at a confident position fails even at twice δ.
        let (r, same) = prompt(0.0);
        assert!(matches!(
            judge_prompt(&r, &[11], &same, &TOL, true),
            PromptVerdict::Fail(_)
        ));
    }

    #[test]
    fn exact_mode_ignores_sensitivity() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("r-bf16p");
        let tolerances = tmp.path().join("tolerances-r-bf16p.json");
        std::fs::write(&tolerances, "{}").unwrap();
        let (r, _) = prompt(0.0);
        let sha = {
            use sha2::Digest;
            format!("{:x}", sha2::Sha256::digest(b"{}"))
        };
        let s = Sensitivity {
            reference: "r-bf16p".into(),
            nudged: "r-bf16p-nudge".into(),
            tolerances: "tolerances-r-bf16p.json".into(),
            tolerances_sha256: sha,
            nudge: torclm_oracle::sensitivity::NUDGE.into(),
            date: "2026-12-10".into(),
            share: torclm_oracle::sensitivity::SENSITIVE_SHARE,
            prompts: vec![torclm_oracle::PromptSensitivity {
                prompt: "p".into(),
                gap_shift: 0.0,
                top1: 0.0,
                mean_abs: 0.0,
                nll: 0.008,
                over_half: vec!["nll".into()],
                sensitive: true,
                by: Vec::new(),
                per_nudge: Vec::new(),
                references: None,
            }],
            nudges: Vec::new(),
            reference_criterion: None,
        };
        s.write(&path_for(&tolerances)).unwrap();
        let files = [r];
        // The default mode reads it; --exact never does, so its checks always block.
        let m = manifest("o/m", "r");
        let read = sensitivity_for(&dir, &m, &tolerances, &files, false).unwrap();
        assert!(read.is_some_and(|s| s.is_sensitive("p")));
        assert_eq!(
            sensitivity_for(&dir, &m, &tolerances, &files, true),
            Ok(None)
        );
        // References of a 0.4.0 configuration need both nudges: a RoPE-only file is refused.
        let kv8 = Manifest {
            kv_cache_dtype: Some("fp8".into()),
            ..m.clone()
        };
        let err = sensitivity_for(&dir, &kv8, &tolerances, &files, false).unwrap_err();
        assert!(err.contains("lacks") && err.contains("route"), "{err}");
        // No file: nothing sensitive.
        let other = tmp.path().join("tolerances-other.json");
        assert_eq!(sensitivity_for(&dir, &m, &other, &files, false), Ok(None));
        // A file measured for another reference folder is refused, not ignored.
        let elsewhere = tmp.path().join("r-other");
        assert!(sensitivity_for(&elsewhere, &m, &tolerances, &files, false).is_err());
    }
}
