//! `cargo xtask oracle-sensitivity --reference <dir> --nudged <dir> [--nudged <dir>]
//! [--second <dir>] [--third <dir>] --tolerances <file> --out <file>`
//!
//! Classes each prompt of a set of references as sensitive or not (`torclm_oracle::sensitivity`,
//! the owner's rule of 7 December 2026 for lossy modes). `--nudged` is repeatable, one folder per
//! nudge, each teacher-forced from the reference:
//!
//! - the RoPE nudge (`oracle/generate.py --nudge-rope-freq`, the reference's own attention) is
//!   measured against the reference;
//! - the route nudge (`--nudge-route`, the third reference's attention with its calls of 16 rows
//!   or fewer on the GEMV order; the owner's decision of 11 December 2026) is measured against
//!   the third reference, `--third`, which it nudges.
//!
//! A prompt whose measure any nudge moves by more than half its limit is sensitive, and the file
//! records which nudge did. With `--second` (0.6.0) the references' own criterion applies too
//! (`torclm_oracle::sensitivity::apply_reference_criterion`): the second and, when given, the
//! third reference against the first; a prompt where one ranks another top-1, or where a
//! top-1/top-2 margin is below the references' widest gap, is sensitive. References of an NVFP4
//! checkpoint need it. Each nudged run must differ from what it is measured against by its
//! nudge only (the same model, revision, weights, overrides and configuration) and must have
//! changed something. The tolerances are read with the reference's own check (they must have
//! been derived for that folder). `--out` must be `<tolerances stem>.sensitivity.json` beside the
//! tolerances, where the verdicts look for it, and is never overwritten.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};
use torclm_oracle::sensitivity::{
    NUDGE, NUDGE_ROUTE, NudgeRun, Nudged, apply_reference_criterion, measure_nudges, path_for,
};
use torclm_oracle::{Manifest, OracleFile, read_dir, read_tolerances_for};

use crate::tolerances::civil_date;

const USAGE: &str = "usage: cargo xtask oracle-sensitivity --reference <dir> --nudged <dir> [--nudged <dir>] [--second <dir>] [--third <dir>] --tolerances <file> --out <tolerances stem>.sensitivity.json";

/// The command line, parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Options {
    /// The reference folder.
    pub reference: PathBuf,
    /// The nudged runs' folders, each teacher-forced from the reference, at most one per nudge.
    pub nudged: Vec<PathBuf>,
    /// The second reference, for the references' own criterion.
    pub second: Option<PathBuf>,
    /// The third reference, which the route nudge is measured against, and which the references'
    /// criterion reads beside the second.
    pub third: Option<PathBuf>,
    /// The tolerances derived for the reference.
    pub tolerances: PathBuf,
    /// The file to write: `<tolerances stem>.sensitivity.json`; it must not exist.
    pub out: PathBuf,
}

/// Parses the arguments after `oracle-sensitivity`.
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let (mut reference, mut second, mut third, mut tolerances, mut out) =
        (None, None, None, None, None);
    let mut nudged = Vec::new();
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let value = it
            .next()
            .ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
        let slot = match flag.as_str() {
            "--reference" => &mut reference,
            "--nudged" => {
                nudged.push(PathBuf::from(value));
                continue;
            }
            "--second" => &mut second,
            "--third" => &mut third,
            "--tolerances" => &mut tolerances,
            "--out" => &mut out,
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        };
        *slot = Some(PathBuf::from(value));
    }
    match (reference, tolerances, out) {
        (Some(reference), Some(tolerances), Some(out)) if !nudged.is_empty() => Ok(Options {
            reference,
            nudged,
            second,
            third,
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

fn raw_manifest(dir: &Path) -> Result<serde_json::Value, String> {
    let path = dir.join("manifest.json");
    std::fs::read(&path)
        .map_err(|e| e.to_string())
        .and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()))
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Refuses a run teacher-forced from another folder than the reference.
fn forced_from_reference(dir: &Path, reference: &Path) -> Result<(), String> {
    let raw = raw_manifest(dir)?;
    let from = raw
        .pointer("/teacher_forced_from/folder")
        .and_then(serde_json::Value::as_str);
    if from != Some(name(reference).as_str()) {
        return Err(format!(
            "{} was teacher-forced from {from:?}, not from the reference {}",
            dir.display(),
            name(reference)
        ));
    }
    Ok(())
}

/// The fields a nudged run shares with what it is measured against, in words.
fn run_of(m: &Manifest) -> String {
    format!(
        "{} at {} ({}, {} weights, kv {}, gemm_a {}, overrides {:?})",
        m.model,
        m.revision,
        m.attention,
        m.weights(),
        m.kv_cache_dtype(),
        m.gemm_a(),
        m.hf_overrides
    )
}

/// Refuses a run that differs from `base` by more than its nudge.
fn same_run(nudged: &Manifest, base: &Manifest, what: &str) -> Result<(), String> {
    if run_of(nudged) != run_of(base) {
        return Err(format!(
            "the nudged run differs from {what} by more than the nudge: {} against {}",
            run_of(nudged),
            run_of(base)
        ));
    }
    Ok(())
}

/// Refuses a route-nudged run that computed otherwise than the third reference it nudges: the
/// same `mma_accumulation` (the W8A8 third reference's accumulation model) and the same SHA-256
/// of every file both record (`*_py_sha256`), the route's own `gemv_route_py_sha256` apart. A
/// field one has and the other not is a difference too. The refusal names the field.
fn same_computation(route_dir: &Path, third_dir: &Path) -> Result<(), String> {
    let (route, third) = (raw_manifest(route_dir)?, raw_manifest(third_dir)?);
    let fields = |v: &serde_json::Value| -> Vec<String> {
        v.as_object()
            .map(|o| {
                o.keys()
                    .filter(|k| *k == "mma_accumulation" || k.ends_with("_py_sha256"))
                    .filter(|k| *k != "gemv_route_py_sha256")
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    };
    let mut keys = fields(&route);
    keys.extend(fields(&third));
    keys.sort();
    keys.dedup();
    for key in keys {
        if route.get(&key) != third.get(&key) {
            return Err(format!(
                "{} computed otherwise than the third reference {}: `{key}` is {} against {}",
                route_dir.display(),
                third_dir.display(),
                route
                    .get(&key)
                    .map_or("absent".to_string(), ToString::to_string),
                third
                    .get(&key)
                    .map_or("absent".to_string(), ToString::to_string)
            ));
        }
    }
    Ok(())
}

/// Refuses a nudged run whose teacher-forced scores do not cover, prompt by prompt, as many
/// positions as what it is measured against (the reference's ids, or the third reference's
/// teacher-forced scores): the comparison below would read a prefix.
fn same_lengths(
    dir: &Path,
    reference: &[OracleFile],
    against: Option<&[OracleFile]>,
    nudged: &[OracleFile],
) -> Result<(), String> {
    for (i, r) in reference.iter().enumerate() {
        let own = nudged[i].teacher_forced.as_ref().map(|t| t.scores.len());
        let base = match against {
            Some(third) => third[i].teacher_forced.as_ref().map(|t| t.scores.len()),
            None => Some(r.top_logprobs.len()),
        };
        if own.is_none() || own != base {
            return Err(format!(
                "{}: {}: {own:?} teacher-forced positions against {base:?}",
                dir.display(),
                r.id
            ));
        }
    }
    Ok(())
}

/// True when every teacher-forced score of `nudged` is bit for bit what it is measured against:
/// the reference's own scores (`against` `None`), or the third reference's teacher-forced ones.
fn unchanged(
    reference: &[OracleFile],
    against: Option<&[OracleFile]>,
    nudged: &[OracleFile],
) -> bool {
    let same = |a: &[f64], b: &[f64]| {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    };
    reference.iter().enumerate().all(|(i, r)| {
        let Some(tf) = nudged[i].teacher_forced.as_ref() else {
            return false;
        };
        match against {
            Some(third) => third[i].teacher_forced.as_ref().is_some_and(|base| {
                tf.scores
                    .iter()
                    .zip(&base.scores)
                    .all(|(s, b)| s.top == b.top && same(&s.of_reference_top, &b.of_reference_top))
            }),
            None => tf.scores.iter().zip(&r.top_logprobs).all(|(s, top)| {
                let own: Vec<f64> = top.iter().map(|e| e.1).collect();
                s.top == *top && same(&s.of_reference_top, &own)
            }),
        }
    })
}

/// Refuses a RoPE nudge that changed no value: the manifest's `nudge_inv_freq0` must name two
/// different values.
fn rope_nudge_took(dir: &Path) -> Result<(), String> {
    let raw = raw_manifest(dir)?;
    let value = |key: &str| {
        raw.pointer(&format!("/nudge_inv_freq0/{key}"))
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
    };
    match (value("from"), value("to")) {
        (Some(from), Some(to)) if from != to => Ok(()),
        (from, to) => Err(format!(
            "{}: nudge_inv_freq0 is {from:?} to {to:?}: the nudge changed no value",
            dir.join("manifest.json").display()
        )),
    }
}

/// The third reference, checked: a reference (no nudge) of the reference's run apart from its
/// attention, a `torclm_gemm*` one, teacher-forced from the reference.
fn read_third(
    dir: &Path,
    reference_dir: &Path,
    manifest: &Manifest,
) -> Result<(Manifest, Vec<OracleFile>), String> {
    let (third, files) = read_dir(dir).map_err(|e| e.to_string())?;
    if third.nudge.is_some() || !third.attention.starts_with("torclm_gemm") {
        return Err(format!(
            "--third {}: a third reference (torclm_gemm*, no nudge) is expected, not {} (nudge \
             {:?})",
            dir.display(),
            third.attention,
            third.nudge
        ));
    }
    let as_reference = Manifest {
        attention: third.attention.clone(),
        ..manifest.clone()
    };
    same_run(&third, &as_reference, "the reference")
        .map_err(|e| format!("--third {}: {e}", dir.display()))?;
    forced_from_reference(dir, reference_dir)?;
    Ok((third, files))
}

/// The second reference, checked: a reference (no nudge, not a third reference) of the
/// reference's run apart from its attention, teacher-forced from the reference.
fn read_second(
    dir: &Path,
    reference_dir: &Path,
    manifest: &Manifest,
    prompts: usize,
) -> Result<Vec<OracleFile>, String> {
    let (second, files) = read_dir(dir).map_err(|e| e.to_string())?;
    if second.nudge.is_some() || second.attention.starts_with("torclm_gemm") {
        return Err(format!(
            "--second {}: a second reference (no nudge, not torclm_gemm*) is expected, not {} \
             (nudge {:?})",
            dir.display(),
            second.attention,
            second.nudge
        ));
    }
    let as_reference = Manifest {
        attention: second.attention.clone(),
        ..manifest.clone()
    };
    same_run(&second, &as_reference, "the reference")
        .map_err(|e| format!("--second {}: {e}", dir.display()))?;
    forced_from_reference(dir, reference_dir)?;
    if files.len() != prompts {
        return Err(format!(
            "--second {}: another number of prompts",
            dir.display()
        ));
    }
    Ok(files)
}

/// A nudged run: its nudge, folder, manifest and files.
type Run = (String, PathBuf, Manifest, Vec<OracleFile>);

/// Reads and checks the nudged runs: each a known nudge, at most one of each, teacher-forced
/// from the reference; a RoPE nudge the reference's run with a value changed.
fn read_runs(options: &Options, manifest: &Manifest) -> Result<Vec<Run>, String> {
    let mut runs: Vec<Run> = Vec::new();
    for dir in &options.nudged {
        let (m, files) = read_dir(dir).map_err(|e| e.to_string())?;
        let nudge = match m.nudge.as_deref() {
            Some(n) if n == NUDGE || n == NUDGE_ROUTE => n.to_string(),
            other => {
                return Err(format!(
                    "{}: its manifest's nudge is {other:?}, not `{NUDGE}` (generate.py \
                     --nudge-rope-freq) or `{NUDGE_ROUTE}` (--nudge-route)",
                    dir.display()
                ));
            }
        };
        if runs.iter().any(|r| r.0 == nudge) {
            return Err(format!("two runs of the nudge `{nudge}`: give one of each"));
        }
        if nudge == NUDGE {
            same_run(&m, manifest, "the reference")?;
            rope_nudge_took(dir)?;
        }
        forced_from_reference(dir, &options.reference)?;
        runs.push((nudge, dir.clone(), m, files));
    }
    Ok(runs)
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
    if manifest.nudge.is_some() {
        return Err(format!(
            "{} is a nudged run, not a reference",
            options.reference.display()
        ));
    }
    let runs = read_runs(options, &manifest)?;
    let route = runs.iter().any(|r| r.0 == NUDGE_ROUTE);
    let third = match (&options.third, route) {
        (Some(dir), true) => Some(read_third(dir, &options.reference, &manifest)?),
        (None, false) => None,
        (None, true) => {
            return Err(format!(
                "the route nudge (`{NUDGE_ROUTE}`) is measured against the third reference it \
                 nudges: give --third"
            ));
        }
        (Some(dir), false) if options.second.is_some() => {
            Some(read_third(dir, &options.reference, &manifest)?)
        }
        (Some(_), false) => {
            return Err(
                "--third is for the route nudge or, with --second, the references' criterion"
                    .to_string(),
            );
        }
    };
    let against = |nudge: &str| match (nudge, &third) {
        (NUDGE_ROUTE, Some((_, files))) => Some(files.as_slice()),
        _ => None,
    };
    for (nudge, dir, m, files) in &runs {
        if let (NUDGE_ROUTE, Some((third_manifest, _)), Some(third_dir)) =
            (nudge.as_str(), &third, &options.third)
        {
            same_run(m, third_manifest, "the third reference")?;
            same_computation(dir, third_dir)?;
        }
        if files.len() != reference.len() {
            return Err(format!(
                "{}: {} files, the reference {}",
                dir.display(),
                files.len(),
                reference.len()
            ));
        }
        same_lengths(dir, &reference, against(nudge), files)?;
        if unchanged(&reference, against(nudge), files) {
            return Err(format!(
                "{}: every score is bit for bit {}'s: the nudge changed nothing in the forward \
                 pass",
                dir.display(),
                if against(nudge).is_some() {
                    "the third reference"
                } else {
                    "the reference"
                }
            ));
        }
    }
    let tol = read_tolerances_for(
        &options.tolerances,
        &options.reference,
        &manifest,
        &reference,
    )
    .map_err(|e| e.to_string())?;
    let nudges: Vec<Nudged<'_>> = runs
        .iter()
        .map(|(nudge, _, _, files)| Nudged {
            nudge,
            runs: files,
            against: against(nudge),
        })
        .collect();
    let mut sensitivity = measure_nudges(&reference, &nudges, &tol).map_err(|e| e.to_string())?;
    if let Some(dir) = &options.second {
        let second = read_second(dir, &options.reference, &manifest, reference.len())?;
        let mut others: Vec<&[OracleFile]> = vec![&second];
        let mut names = vec![name(dir)];
        if let (Some((_, files)), Some(t)) = (&third, &options.third) {
            others.push(files);
            names.push(name(t));
        }
        apply_reference_criterion(&mut sensitivity, &reference, &others)
            .map_err(|e| e.to_string())?;
        if let Some(c) = sensitivity.reference_criterion.as_mut() {
            c.others = names;
        }
    }
    let bytes = std::fs::read(&options.tolerances).map_err(|e| e.to_string())?;
    sensitivity.reference = name(&options.reference);
    sensitivity.tolerances = name(&options.tolerances);
    sensitivity.tolerances_sha256 = format!("{:x}", Sha256::digest(&bytes));
    sensitivity.date = date.to_string();
    // The first files' shape for the RoPE nudge alone; a list (which records what each run was
    // measured against) as soon as the route nudge is there.
    if let [(nudge, dir, ..)] = runs.as_slice()
        && nudge == NUDGE
    {
        sensitivity.nudged = name(dir);
        sensitivity.nudge = nudge.clone();
    } else {
        sensitivity.nudges = runs
            .iter()
            .map(|(nudge, dir, ..)| NudgeRun {
                nudge: nudge.clone(),
                nudged: name(dir),
                against: match (nudge.as_str(), &options.third) {
                    (NUDGE_ROUTE, Some(t)) => name(t),
                    _ => name(&options.reference),
                },
            })
            .collect();
    }
    let mut lines: Vec<String> = sensitivity
        .prompts
        .iter()
        .map(|p| {
            format!(
                "{}: {} (gap_shift {} of δ {}, top1 {} of ε {}, mean_abs {} of ε̄_mean {}, nll {} of ε̄_nll {}{}{})",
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
                },
                if p.by.is_empty() {
                    String::new()
                } else {
                    format!("; by: {}", p.by.join(", "))
                }
            )
        })
        .collect();
    sensitivity
        .check_nudges_for(&manifest)
        .map_err(|e| e.to_string())?;
    sensitivity.write(&options.out).map_err(|e| e.to_string())?;
    lines.push(format!("wrote {}", options.out.display()));
    Ok(lines.join("\n"))
}
