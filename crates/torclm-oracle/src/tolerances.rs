//! The tolerances: twice the spread between two correct references.
//!
//! The first reference is `transformers` with `eager` attention, decoded token by token (a
//! prompt pass, then one-token steps). The second is the same weights with `sdpa` attention, in
//! the same shape: the prompt prefilled, then the first reference's greedy ids fed one at a time
//! with the KV cache (teacher-forced). Each metric
//! below is the largest difference between them; a candidate that differs from the first
//! reference by more than twice that is not within what two correct implementations of this
//! model do to each other.

use std::path::Path;

use serde::Deserialize;

use crate::files::{OracleError, OracleFile, PositionScores, TeacherForced};
use crate::rule::{
    PLAUSIBLE_LOGPROB, UNCERTAIN_GAP, corpus_nll_diff, corpus_nll_standard_error,
    corpus_nll_standard_error_between,
};

/// The measured spread between two references (the unit is natural-log probability).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spread {
    /// Largest |gap_ref − gap_second| over the uncertain positions (reference gap below
    /// [`UNCERTAIN_GAP`]), on the reference's top-1 and top-2 ids.
    pub gap_shift: f64,
    /// Largest clause (c) difference over all positions.
    pub top1: f64,
    /// Largest clause (d) value over prompts (plausible reference ids only).
    pub mean_abs: f64,
    /// Largest clause (e) value over prompts.
    pub nll: f64,
    /// The clause (f) value: the NLL difference over all positions of all prompts together
    /// (recorded; ε_nll_corpus comes from the next).
    pub nll_corpus: f64,
    /// The standard error of the clause (f) value ([`corpus_nll_standard_error`]): ε_nll_corpus
    /// is twice it.
    pub nll_corpus_standard_error: f64,
}

/// The tolerances of the rule (see [`crate::rule`]).
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct Tolerances {
    /// δ: the near-tie width.
    pub delta: f64,
    /// ε: the top-1 log-probability tolerance.
    pub epsilon: f64,
    /// ε̄_mean: the per-prompt mean difference over the reference's top-20.
    pub epsilon_mean: f64,
    /// ε̄_nll: the per-prompt NLL difference.
    pub epsilon_nll: f64,
    /// ε_nll_corpus: the NLL difference over all positions of all prompts together.
    pub epsilon_nll_corpus: f64,
}

/// One prompt's spread: the per-prompt measures of a run teacher-forced from the reference, each
/// the value [`spread`] takes the largest of over the prompts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PromptSpread {
    /// Largest |gap_ref − gap_run| over the prompt's uncertain positions (0 when it has none).
    pub gap_shift: f64,
    /// Largest clause (c) difference over the prompt's positions.
    pub top1: f64,
    /// Clause (d)'s value (plausible reference ids only; 0 when there is none).
    pub mean_abs: f64,
    /// Clause (e)'s value.
    pub nll: f64,
}

/// `run`'s teacher-forced field, checked against `reference`: the same prompt, fed the
/// reference's greedy ids, scoring the reference's top-k ids at every position. `what` names the
/// run in the messages (`the second reference`, `the nudged run`).
pub(crate) fn forced_from<'a>(
    reference: &OracleFile,
    run: &'a OracleFile,
    what: &str,
) -> Result<&'a TeacherForced, OracleError> {
    let bad = |m: String| Err(OracleError::Inconsistent(m));
    if reference.id != run.id || reference.input_ids != run.input_ids {
        return bad(format!(
            "{}: {what} and the reference differ in prompt",
            reference.id
        ));
    }
    let Some(tf) = &run.teacher_forced else {
        return bad(format!("{}: {what} has no teacher_forced field", run.id));
    };
    if tf.ids != reference.greedy_ids {
        return bad(format!(
            "{}: {what} was not fed the reference's greedy ids",
            run.id
        ));
    }
    let same_ids = tf.reference_top_ids.len() == reference.top_logprobs.len()
        && tf
            .reference_top_ids
            .iter()
            .zip(&reference.top_logprobs)
            .all(|(ids, top)| {
                ids.len() == top.len() && ids.iter().zip(top).all(|(a, b)| *a == b.0)
            })
        && tf.scores.len() == reference.top_logprobs.len()
        && tf
            .scores
            .iter()
            .zip(&reference.top_logprobs)
            .all(|(s, top)| s.of_reference_top.len() == top.len());
    if !same_ids {
        return bad(format!(
            "{}: {what} scored other ids than the reference's top-20",
            run.id
        ));
    }
    Ok(tf)
}

/// Measures one prompt of `run` (its teacher-forced fields) against `reference`; `what` names the
/// run in the messages.
pub fn prompt_spread(
    reference: &OracleFile,
    run: &OracleFile,
    what: &str,
) -> Result<PromptSpread, OracleError> {
    let tf = forced_from(reference, run, what)?;
    let own: Vec<Vec<f64>> = reference
        .top_logprobs
        .iter()
        .map(|top| top.iter().map(|&(_, lp)| lp).collect())
        .collect();
    Ok(pair_spread(reference, &own, &tf.scores))
}

/// One prompt's measures between two runs both teacher-forced from `reference` (`a` and `b`,
/// named in the messages): [`prompt_spread`]'s measures with `a`'s log-probabilities of the
/// reference's top-20 ids in place of the reference's own. The reference still decides which
/// positions are uncertain (its gap below [`UNCERTAIN_GAP`]), which ids are plausible and which id
/// is the greedy one, so the three pairs of three references are measured on the same ground.
pub fn prompt_spread_between(
    reference: &OracleFile,
    a: (&OracleFile, &str),
    b: (&OracleFile, &str),
) -> Result<PromptSpread, OracleError> {
    let ta = forced_from(reference, a.0, a.1)?;
    let tb = forced_from(reference, b.0, b.1)?;
    let values: Vec<Vec<f64>> = ta
        .scores
        .iter()
        .map(|s| s.of_reference_top.clone())
        .collect();
    Ok(pair_spread(reference, &values, &tb.scores))
}

/// The per-prompt measures between `a` (one row of log-probabilities of the reference's top-20 ids
/// per position) and `b`'s scores, on the reference's positions and ids.
fn pair_spread(reference: &OracleFile, a: &[Vec<f64>], b: &[PositionScores]) -> PromptSpread {
    let mut out = PromptSpread {
        gap_shift: 0.0,
        top1: 0.0,
        mean_abs: 0.0,
        nll: 0.0,
    };
    let (mut sum, mut count, mut nll_a, mut nll_b) = (0.0, 0_usize, 0.0, 0.0);
    for (i, ((top, va), sc)) in reference.top_logprobs.iter().zip(a).zip(b).enumerate() {
        let own = &sc.of_reference_top;
        if top[0].1 - top[1].1 < UNCERTAIN_GAP {
            out.gap_shift = out
                .gap_shift
                .max(((va[0] - va[1]) - (own[0] - own[1])).abs());
        }
        out.top1 = out.top1.max((va[0] - own[0]).abs());
        for ((&(_, r), &x), &y) in top.iter().zip(va).zip(own) {
            if r > PLAUSIBLE_LOGPROB {
                sum += (x - y).abs();
                count += 1;
            }
        }
        let at = top
            .iter()
            .position(|&(id, _)| id == reference.greedy_ids[i])
            .unwrap_or(0);
        nll_a -= va[at];
        nll_b -= own[at];
    }
    let n = reference.greedy_ids.len() as f64;
    if count > 0 {
        out.mean_abs = sum / count as f64;
    }
    out.nll = ((nll_a - nll_b) / n).abs();
    out
}

/// The teacher-forced scores of each file of a set.
fn forced_scores(set: &[OracleFile]) -> Vec<&[PositionScores]> {
    set.iter()
        .filter_map(|s| s.teacher_forced.as_ref().map(|t| t.scores.as_slice()))
        .collect()
}

/// The spread between two runs both teacher-forced from `reference` (the second and third
/// references), prompt by prompt ([`prompt_spread_between`]) and over the corpus: the NLL
/// difference between them and its standard error ([`corpus_nll_standard_error_between`]).
pub fn spread_between(
    reference: &[OracleFile],
    second: &[OracleFile],
    third: &[OracleFile],
) -> Result<Spread, OracleError> {
    if reference.len() != second.len() || reference.len() != third.len() {
        return Err(OracleError::Inconsistent(format!(
            "{} reference files, {} second files, {} third files",
            reference.len(),
            second.len(),
            third.len()
        )));
    }
    let mut out = Spread {
        gap_shift: 0.0,
        top1: 0.0,
        mean_abs: 0.0,
        nll: 0.0,
        nll_corpus: 0.0,
        nll_corpus_standard_error: 0.0,
    };
    let (mut nll_sum, mut n) = (0.0_f64, 0_usize);
    for ((r, s), t) in reference.iter().zip(second).zip(third) {
        let p = prompt_spread_between(r, (s, "the second reference"), (t, "the third reference"))?;
        out.gap_shift = out.gap_shift.max(p.gap_shift);
        out.top1 = out.top1.max(p.top1);
        out.mean_abs = out.mean_abs.max(p.mean_abs);
        out.nll = out.nll.max(p.nll);
        let (ss, ts) = (
            &forced_from(r, s, "")?.scores,
            &forced_from(r, t, "")?.scores,
        );
        for (i, ((top, a), b)) in r.top_logprobs.iter().zip(ss).zip(ts).enumerate() {
            let at = top
                .iter()
                .position(|&(id, _)| id == r.greedy_ids[i])
                .unwrap_or(0);
            nll_sum += a.of_reference_top[at] - b.of_reference_top[at];
            n += 1;
        }
    }
    out.nll_corpus = if n == 0 {
        0.0
    } else {
        (nll_sum / n as f64).abs()
    };
    out.nll_corpus_standard_error =
        corpus_nll_standard_error_between(reference, &forced_scores(second), &forced_scores(third));
    Ok(out)
}

/// Measures the second reference (its teacher-forced fields) against the first, prompt by prompt
/// ([`prompt_spread`]), and over the corpus. The two slices must hold the same prompts in the
/// same order.
pub fn spread(reference: &[OracleFile], second: &[OracleFile]) -> Result<Spread, OracleError> {
    if reference.len() != second.len() {
        return Err(OracleError::Inconsistent(format!(
            "{} reference files, {} second files",
            reference.len(),
            second.len()
        )));
    }
    let mut out = Spread {
        gap_shift: 0.0,
        top1: 0.0,
        mean_abs: 0.0,
        nll: 0.0,
        nll_corpus: 0.0,
        nll_corpus_standard_error: 0.0,
    };
    for (r, s) in reference.iter().zip(second) {
        let p = prompt_spread(r, s, "the second reference")?;
        out.gap_shift = out.gap_shift.max(p.gap_shift);
        out.top1 = out.top1.max(p.top1);
        out.mean_abs = out.mean_abs.max(p.mean_abs);
        out.nll = out.nll.max(p.nll);
    }
    let scores: Vec<&[PositionScores]> = second
        .iter()
        .filter_map(|s| s.teacher_forced.as_ref().map(|t| t.scores.as_slice()))
        .collect();
    out.nll_corpus = corpus_nll_diff(reference, &scores);
    out.nll_corpus_standard_error = corpus_nll_standard_error(reference, &scores);
    Ok(out)
}

/// Twice each spread, and for ε_nll_corpus twice the standard error of the corpus difference
/// (the owner's decision of 6 December 2026: twice the signed corpus difference shrank when the
/// prompts' differences cancelled). A spread of exactly zero is refused: it would make the tolerance a demand
/// for bit-identical results, which is not what the two references showed.
pub fn tolerances(spread: &Spread) -> Result<Tolerances, OracleError> {
    let twice = |value: f64, metric: &'static str| {
        if value == 0.0 {
            Err(OracleError::ZeroSpread { metric })
        } else {
            Ok(2.0 * value)
        }
    };
    Ok(Tolerances {
        delta: twice(spread.gap_shift, "gap_shift")?,
        epsilon: twice(spread.top1, "top1")?,
        epsilon_mean: twice(spread.mean_abs, "mean_abs")?,
        epsilon_nll: twice(spread.nll, "nll")?,
        epsilon_nll_corpus: twice(
            spread.nll_corpus_standard_error,
            "nll_corpus_standard_error",
        )?,
    })
}

/// Reads the five tolerances from a file written by `cargo xtask oracle-tolerances`, with no
/// check of what they were derived for. Not public: [`read_tolerances_for`] is the one reader,
/// so a comparison cannot run with tolerances measured for another reference. Kept for the
/// test that the two readers agree.
#[cfg(test)]
fn read_tolerances(path: &Path) -> Result<Tolerances, OracleError> {
    let bytes = std::fs::read(path).map_err(|source| OracleError::Io {
        path: path.into(),
        source,
    })?;
    serde_json::from_slice(&bytes).map_err(|source| OracleError::Parse {
        path: path.into(),
        source,
    })
}

/// The parts of a tolerances file that say what it was derived for.
#[derive(Deserialize)]
struct ToleranceFile {
    reference: String,
    free_run_consequences: Vec<Consequence>,
    uncertain_gap: f64,
    plausible_logprob: f64,
    #[serde(flatten)]
    tolerances: Tolerances,
}

#[derive(Deserialize)]
struct Consequence {
    prompt: String,
}

/// Reads the tolerances in `path` for the oracle folder `oracle_dir` (read as `manifest` and
/// `files`), refusing a file derived for another reference: its `reference` must be the folder's
/// name and the manifest's revision (or the revision, `-` and a set's name: `<revision>-yarn4`), its `uncertain_gap` and `plausible_logprob` the code's
/// [`UNCERTAIN_GAP`] and [`PLAUSIBLE_LOGPROB`], and its prompts (`free_run_consequences`, in
/// order) the folder's prompt ids. A comparison cannot then run against a subset of the prompts,
/// or with tolerances measured on other outputs.
pub fn read_tolerances_for(
    path: &Path,
    oracle_dir: &Path,
    manifest: &crate::Manifest,
    files: &[OracleFile],
) -> Result<Tolerances, OracleError> {
    let bytes = std::fs::read(path).map_err(|source| OracleError::Io {
        path: path.into(),
        source,
    })?;
    let file: ToleranceFile =
        serde_json::from_slice(&bytes).map_err(|source| OracleError::Parse {
            path: path.into(),
            source,
        })?;
    if file.uncertain_gap != UNCERTAIN_GAP || file.plausible_logprob != PLAUSIBLE_LOGPROB {
        return Err(OracleError::Inconsistent(format!(
            "{}: derived with uncertain_gap {} and plausible_logprob {}, but the code's are \
             {UNCERTAIN_GAP} and {PLAUSIBLE_LOGPROB}",
            path.display(),
            file.uncertain_gap,
            file.plausible_logprob
        )));
    }
    check_derived_for(
        &file.reference,
        &file.free_run_consequences,
        oracle_dir,
        manifest,
        files,
    )
    .map_err(|m| OracleError::Inconsistent(format!("{}: {m}", path.display())))?;
    Ok(file.tolerances)
}

fn check_derived_for(
    reference: &str,
    consequences: &[Consequence],
    oracle_dir: &Path,
    manifest: &crate::Manifest,
    files: &[OracleFile],
) -> Result<(), String> {
    let folder = oracle_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    if folder != reference {
        return Err(format!(
            "derived for the reference `{reference}`, not for the oracle folder `{folder}`"
        ));
    }
    // The standard set's folder is the revision; another set of the same revision (YaRN, the
    // long prompts) is the revision, a `-` and the set's name.
    let of_revision = reference == manifest.revision
        || reference
            .strip_prefix(manifest.revision.as_str())
            .is_some_and(|set| set.len() > 1 && set.starts_with('-'));
    if !of_revision {
        return Err(format!(
            "derived for the reference `{reference}`, but the oracle manifest's revision is `{}`",
            manifest.revision
        ));
    }
    let derived: Vec<&str> = consequences.iter().map(|c| c.prompt.as_str()).collect();
    let present: Vec<&str> = files.iter().map(|f| f.id.as_str()).collect();
    if derived != present {
        return Err(format!(
            "derived over the prompts {derived:?}, the oracle folder holds {present:?}"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `name` (a revision folder or a tolerances file) under the committed model folder that
    /// holds it, `oracles/<model>/`. The model's own name is not spelled here (the rules keep
    /// model names out of the shared crates), so the folder is found by listing.
    fn committed(name: &str) -> std::path::PathBuf {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../oracles");
        std::fs::read_dir(&root)
            .unwrap()
            .map(|e| e.unwrap().path().join(name))
            .find(|p| p.exists())
            .unwrap_or_else(|| panic!("no committed model folder holds {name}"))
    }

    #[test]
    fn the_checked_reader_gives_the_five_tolerances_of_the_file() {
        let dir = committed("b968826d9c46dd6066d109eabc6255188de91218");
        let file = committed("tolerances-b968826d.json");
        let (manifest, files) = crate::read_dir(&dir).unwrap();
        let checked = read_tolerances_for(&file, &dir, &manifest, &files).unwrap();
        assert_eq!(checked, read_tolerances(&file).unwrap());
    }

    #[test]
    fn the_other_sets_of_a_revision_are_read_too() {
        let rev = "b968826d9c46dd6066d109eabc6255188de91218";
        for (set, tolerances) in [
            ("", "-v2"),
            ("", "-v3"),
            ("-yarn4", "-yarn4"),
            ("-yarn4", "-v2-yarn4"),
            ("-yarn4-long-flash", "-yarn4-long"),
            ("-yarn4-long-flash", "-v2-yarn4-long"),
            ("-long30k-flash", "-long30k"),
            ("-long30k-flash", "-v2-long30k"),
        ] {
            let dir = committed(&format!("{rev}{set}"));
            let file = committed(&format!("tolerances-b968826d{tolerances}.json"));
            let (manifest, files) = crate::read_dir(&dir).unwrap();
            let checked = read_tolerances_for(&file, &dir, &manifest, &files).unwrap();
            assert_eq!(checked, read_tolerances(&file).unwrap(), "{set}");
        }
    }

    #[test]
    fn a_set_of_another_revision_is_refused() {
        let manifest = crate::Manifest {
            model: "m".into(),
            revision: "abc".into(),
            eos_token_ids: vec![],
            new_tokens: 1,
            attention: "eager".into(),
            hf_overrides: None,
            weights: None,
            nudge: None,
            kv_cache_dtype: None,
            gemm_a: None,
        };
        let dir = Path::new("x/abd-yarn4");
        assert!(check_derived_for("abd-yarn4", &[], dir, &manifest, &[]).is_err());
        let dir = Path::new("x/abc-");
        assert!(check_derived_for("abc-", &[], dir, &manifest, &[]).is_err());
        let dir = Path::new("x/abcd");
        assert!(check_derived_for("abcd", &[], dir, &manifest, &[]).is_err());
        let dir = Path::new("x/abc-yarn4");
        assert!(check_derived_for("abc-yarn4", &[], dir, &manifest, &[]).is_ok());
    }
}
