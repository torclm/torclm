//! `cargo xtask oracle-sensitivity`: the half-limit line, and the file written beside its
//! tolerances from small synthetic oracle folders.

use std::path::Path;

use serde_json::{Value, json};
use torclm_oracle::sensitivity::{NUDGE, Sensitivity, measure, path_for};
use torclm_oracle::{OracleFile, PositionScores, TeacherForced, Tolerances};
use xtask::sensitivity::{Options, derive, parse_args};

fn top20(head: &[(u32, f64)]) -> Vec<(u32, f64)> {
    let mut top = head.to_vec();
    let mut id = 1000;
    while top.len() < 20 {
        top.push((id, -20.0 - f64::from(id)));
        id += 1;
    }
    top
}

/// A one-position reference (top-1 10 at -0.5, top-2 11 at -1.0).
fn reference() -> OracleFile {
    OracleFile {
        id: "p".into(),
        input_ids: vec![1],
        greedy_ids: vec![10],
        top_logprobs: vec![top20(&[(10, -0.5), (11, -1.0)])],
        teacher_forced: None,
    }
}

/// The reference teacher-forced again with its top-1 log-probability moved by `shift`.
fn nudged(shift: f64) -> OracleFile {
    let r = reference();
    let top = r.top_logprobs[0].clone();
    let mut of_ref: Vec<f64> = top.iter().map(|e| e.1).collect();
    of_ref[0] += shift;
    OracleFile {
        teacher_forced: Some(TeacherForced {
            ids: r.greedy_ids.clone(),
            reference_top_ids: vec![top.iter().map(|e| e.0).collect()],
            scores: vec![PositionScores {
                top: top.clone(),
                of_reference_top: of_ref,
            }],
        }),
        ..r
    }
}

/// Wide limits for everything but ε̄_nll, so the NLL decides.
const TOL: Tolerances = Tolerances {
    delta: 10.0,
    epsilon: 10.0,
    epsilon_mean: 10.0,
    epsilon_nll: 0.01,
    epsilon_nll_corpus: 0.01,
};

#[test]
fn half_the_limit_is_the_line() {
    let below = measure(&[reference()], &[nudged(0.49 * TOL.epsilon_nll)], &TOL).unwrap();
    let p = &below.prompts[0];
    assert!(!p.sensitive, "{p:?}");
    assert!(p.over_half.is_empty());
    assert!((p.nll - 0.0049).abs() < 1e-12, "{}", p.nll);
    let above = measure(&[reference()], &[nudged(0.51 * TOL.epsilon_nll)], &TOL).unwrap();
    let p = &above.prompts[0];
    assert!(p.sensitive, "{p:?}");
    assert_eq!(p.over_half, ["nll"]);
    assert!(above.is_sensitive("p") && !below.is_sensitive("p"));
    // Each measure against its own limit: a top-1 shift over half of ε is sensitive too.
    let tight_top1 = Tolerances {
        epsilon: 0.001,
        ..TOL
    };
    let p = &measure(&[reference()], &[nudged(0.0006)], &tight_top1)
        .unwrap()
        .prompts[0];
    assert_eq!(p.over_half, ["top1"]);
    // A run not teacher-forced from the reference is refused.
    assert!(measure(&[reference()], &[reference()], &TOL).is_err());
}

fn write_folder(dir: &Path, file: &OracleFile, nudge: Option<&str>) {
    std::fs::create_dir_all(dir).unwrap();
    let mut manifest = json!({"model": "m", "revision": "r", "eos_token_ids": [2], "new_tokens": 1,
        "attention_implementation": "torclm_bf16p"});
    if let Some(n) = nudge {
        manifest["nudge"] = json!(n);
        manifest["nudge_inv_freq0"] =
            json!({"from": "0x1.0000000000000p+0", "to": "0x1.0000020000000p+0"});
    }
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    let mut doc = json!({"id": file.id, "input_ids": file.input_ids, "greedy_ids": file.greedy_ids,
        "top_logprobs": file.top_logprobs});
    if let Some(tf) = &file.teacher_forced {
        let s = &tf.scores[0];
        let of_ref: Vec<(u32, f64)> = tf.reference_top_ids[0]
            .iter()
            .copied()
            .zip(s.of_reference_top.iter().copied())
            .collect();
        doc["teacher_forced"] =
            json!({"ids": tf.ids, "top_logprobs": [s.top], "reference_top_logprobs": [of_ref]});
    }
    std::fs::write(dir.join(format!("{}.json", file.id)), doc.to_string()).unwrap();
}

/// A reference folder `r-bf16p`, its nudged run, and a tolerances file derived for it.
fn setup(dir: &Path, nudge: Option<&str>) -> Options {
    let (a, b) = (dir.join("r-bf16p"), dir.join("r-bf16p-nudge"));
    write_folder(&a, &reference(), None);
    write_folder(&b, &nudged(0.008), nudge);
    let tolerances = dir.join("tolerances-r-bf16p.json");
    let doc = json!({"reference": "r-bf16p", "free_run_consequences": [{"prompt": "p"}],
        "uncertain_gap": 1.0, "plausible_logprob": -10.0, "delta": 10.0, "epsilon": 10.0,
        "epsilon_mean": 10.0, "epsilon_nll": 0.01, "epsilon_nll_corpus": 0.01});
    std::fs::write(&tolerances, doc.to_string()).unwrap();
    Options {
        reference: a,
        nudged: b,
        out: path_for(&tolerances),
        tolerances,
    }
}

#[test]
fn the_file_sits_beside_its_tolerances_and_is_never_overwritten() {
    let tmp = tempfile::tempdir().unwrap();
    let options = setup(tmp.path(), Some(NUDGE));
    assert_eq!(
        options.out.file_name().unwrap(),
        "tolerances-r-bf16p.sensitivity.json"
    );
    let printed = derive(&options, "2026-12-10").unwrap();
    assert!(printed.contains("p: sensitive"), "{printed}");
    let s = Sensitivity::read(&options.out).unwrap();
    assert_eq!(
        (s.reference.as_str(), s.nudged.as_str()),
        ("r-bf16p", "r-bf16p-nudge")
    );
    assert_eq!(s.tolerances, "tolerances-r-bf16p.json");
    assert_eq!(s.nudge, NUDGE);
    assert!(s.is_sensitive("p"));
    let (_, files) = torclm_oracle::read_dir(&options.reference).unwrap();
    s.check_for(&options.reference, &options.tolerances, &files)
        .unwrap();
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&options.out).unwrap()).unwrap();
    assert_eq!(v["date"], "2026-12-10");
    assert!(
        derive(&options, "2026-12-11")
            .unwrap_err()
            .contains("never overwritten")
    );
    // Elsewhere than beside the tolerances: refused.
    let elsewhere = Options {
        out: tmp.path().join("other.sensitivity.json"),
        ..options.clone()
    };
    assert!(derive(&elsewhere, "2026-12-10").is_err());
    // A tolerances file edited after the measure: the file no longer applies.
    std::fs::write(&options.tolerances, "{}").unwrap();
    assert!(
        s.check_for(&options.reference, &options.tolerances, &files)
            .is_err()
    );
}

#[test]
fn a_run_without_the_nudge_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let options = setup(tmp.path(), None);
    let err = derive(&options, "2026-12-10").unwrap_err();
    assert!(err.contains("nudge"), "{err}");
    assert!(!options.out.exists());
}

#[test]
fn arguments() {
    let a = |l: &[&str]| l.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let o = parse_args(&a(&[
        "--reference",
        "r",
        "--nudged",
        "n",
        "--tolerances",
        "t.json",
        "--out",
        "t.sensitivity.json",
    ]))
    .unwrap();
    assert_eq!(o.nudged, Path::new("n"));
    assert!(parse_args(&a(&["--reference", "r"])).is_err());
    assert!(parse_args(&a(&["--bogus", "x"])).is_err());
}

#[test]
fn a_nudge_that_changed_nothing_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let options = setup(tmp.path(), Some(NUDGE));
    // The nudged run's scores bit for bit the reference's.
    write_folder(&options.nudged, &nudged(0.0), Some(NUDGE));
    let err = derive(&options, "2026-12-10").unwrap_err();
    assert!(err.contains("changed nothing"), "{err}");
    // A manifest whose two values are equal.
    write_folder(&options.nudged, &nudged(0.008), Some(NUDGE));
    let path = options.nudged.join("manifest.json");
    let mut m: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    m["nudge_inv_freq0"]["to"] = m["nudge_inv_freq0"]["from"].clone();
    std::fs::write(&path, m.to_string()).unwrap();
    let err = derive(&options, "2026-12-10").unwrap_err();
    assert!(err.contains("changed no value"), "{err}");
    assert!(!options.out.exists());
}
