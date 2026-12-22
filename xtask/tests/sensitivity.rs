//! `cargo xtask oracle-sensitivity`: the half-limit line, the file written beside its
//! tolerances from small synthetic oracle folders, and the two nudges (RoPE against the reference,
//! the route against the third reference).

use std::path::Path;

use serde_json::{Value, json};
use torclm_oracle::sensitivity::{
    NUDGE, NUDGE_ROUTE, Nudged, Sensitivity, measure, measure_nudges, path_for,
};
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
    write_run(dir, file, nudge, "torclm_bf16p");
}

/// An oracle folder of one prompt: a reference, a nudged run or a third reference (`attention`),
/// the runs teacher-forced from `r-bf16p`.
fn write_run(dir: &Path, file: &OracleFile, nudge: Option<&str>, attention: &str) {
    std::fs::create_dir_all(dir).unwrap();
    let mut manifest = json!({"model": "m", "revision": "r", "eos_token_ids": [2], "new_tokens": 1,
        "attention_implementation": attention});
    if file.teacher_forced.is_some() {
        manifest["teacher_forced_from"] = json!({"folder": "r-bf16p"});
    }
    if let Some(n) = nudge {
        manifest["nudge"] = json!(n);
        if n == NUDGE {
            manifest["nudge_inv_freq0"] =
                json!({"from": "0x1.0000000000000p+0", "to": "0x1.0000020000000p+0"});
        }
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
        nudged: vec![b],
        second: None,
        third: None,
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
    assert_eq!(o.nudged, [Path::new("n")]);
    assert_eq!(o.third, None);
    let two = parse_args(&a(&[
        "--reference",
        "r",
        "--nudged",
        "n",
        "--nudged",
        "route",
        "--third",
        "g",
        "--tolerances",
        "t.json",
        "--out",
        "t.sensitivity.json",
    ]))
    .unwrap();
    assert_eq!(two.nudged, [Path::new("n"), Path::new("route")]);
    assert_eq!(two.third.as_deref(), Some(Path::new("g")));
    assert!(parse_args(&a(&["--reference", "r"])).is_err());
    // No nudged run at all.
    assert!(
        parse_args(&a(&[
            "--reference",
            "r",
            "--tolerances",
            "t.json",
            "--out",
            "o"
        ]))
        .is_err()
    );
    assert!(parse_args(&a(&["--bogus", "x"])).is_err());
}

#[test]
fn a_nudge_that_changed_nothing_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let options = setup(tmp.path(), Some(NUDGE));
    // The nudged run's scores bit for bit the reference's.
    write_folder(&options.nudged[0], &nudged(0.0), Some(NUDGE));
    let err = derive(&options, "2026-12-10").unwrap_err();
    assert!(err.contains("changed nothing"), "{err}");
    // A manifest whose two values are equal.
    write_folder(&options.nudged[0], &nudged(0.008), Some(NUDGE));
    let path = options.nudged[0].join("manifest.json");
    let mut m: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    m["nudge_inv_freq0"]["to"] = m["nudge_inv_freq0"]["from"].clone();
    std::fs::write(&path, m.to_string()).unwrap();
    let err = derive(&options, "2026-12-10").unwrap_err();
    assert!(err.contains("changed no value"), "{err}");
    assert!(!options.out.exists());
}

/// The set of a reference, its RoPE nudge (top-1 moved by `rope`), its third reference (moved by
/// `third`) and the route nudge of that third reference (moved by `third + route`), with
/// tolerances whose ε̄_nll is 0.01.
fn setup_both(dir: &Path, rope: f64, third: f64, route: f64) -> Options {
    let mut options = setup(dir, Some(NUDGE));
    write_folder(&options.nudged[0], &nudged(rope), Some(NUDGE));
    let (g, r) = (dir.join("r-bf16p-gemm"), dir.join("r-bf16p-route"));
    write_run(&g, &nudged(third), None, "torclm_gemm_bf16p");
    write_run(
        &r,
        &nudged(third + route),
        Some(NUDGE_ROUTE),
        "torclm_gemm_bf16p",
    );
    options.nudged.push(r);
    options.third = Some(g);
    options
}

#[test]
fn either_nudge_makes_a_prompt_sensitive() {
    // In memory: each nudge alone, against what it nudges.
    let r = [reference()];
    let measured = |rope: f64, third: f64, route: f64| {
        let (n, t, g) = ([nudged(rope)], [nudged(third)], [nudged(third + route)]);
        let nudges = [
            Nudged {
                nudge: NUDGE,
                runs: &n,
                against: None,
            },
            Nudged {
                nudge: NUDGE_ROUTE,
                runs: &g,
                against: Some(&t),
            },
        ];
        measure_nudges(&r, &nudges, &TOL).unwrap().prompts[0].clone()
    };
    let by_rope = measured(0.008, 0.004, 0.001);
    assert!(by_rope.sensitive && by_rope.by == [NUDGE], "{by_rope:?}");
    let by_route = measured(0.001, 0.004, 0.008);
    assert!(
        by_route.sensitive && by_route.by == [NUDGE_ROUTE],
        "{by_route:?}"
    );
    assert_eq!(by_route.per_nudge.len(), 2);
    assert!((by_route.per_nudge[1].nll - 0.008).abs() < 1e-12);
    assert!(
        (by_route.nll - 0.008).abs() < 1e-12,
        "the largest of the two"
    );
    let by_both = measured(0.008, 0.0, 0.009);
    assert_eq!(by_both.by, [NUDGE, NUDGE_ROUTE]);
    // The route is measured against the third reference: 0.002 from it is not sensitive, though
    // the route run is 0.006 from the reference.
    let neither = measured(0.001, 0.004, 0.002);
    assert!(!neither.sensitive && neither.by.is_empty(), "{neither:?}");
    assert!((neither.per_nudge[1].nll - 0.002).abs() < 1e-12);

    // Through the task: the file lists both runs and says which nudge did it.
    let tmp = tempfile::tempdir().unwrap();
    let options = setup_both(tmp.path(), 0.001, 0.004, 0.008);
    let printed = derive(&options, "2026-12-12").unwrap();
    assert!(
        printed.contains("p: sensitive") && printed.contains(&format!("by: {NUDGE_ROUTE}")),
        "{printed}"
    );
    let s = Sensitivity::read(&options.out).unwrap();
    assert!(s.is_sensitive("p"));
    assert_eq!((s.nudged.as_str(), s.nudge.as_str()), ("", ""));
    let runs: Vec<(&str, &str, &str)> = s
        .nudges
        .iter()
        .map(|n| (n.nudge.as_str(), n.nudged.as_str(), n.against.as_str()))
        .collect();
    assert_eq!(
        runs,
        [
            (NUDGE, "r-bf16p-nudge", "r-bf16p"),
            (NUDGE_ROUTE, "r-bf16p-route", "r-bf16p-gemm")
        ]
    );
    assert_eq!(s.prompts[0].by, [NUDGE_ROUTE]);
    let (_, files) = torclm_oracle::read_dir(&options.reference).unwrap();
    s.check_for(&options.reference, &options.tolerances, &files)
        .unwrap();
    // The verdicts' reader takes the two-nudge file as it took the one-nudge files.
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&options.out).unwrap()).unwrap();
    assert!(v.get("nudged").is_none() && v["nudges"].as_array().unwrap().len() == 2);
}

#[test]
fn the_route_nudge_is_checked() {
    let tmp = tempfile::tempdir().unwrap();
    let options = setup_both(tmp.path(), 0.001, 0.004, 0.008);
    // Without the third reference it nudges.
    let no_third = Options {
        second: None,
        third: None,
        ..options.clone()
    };
    assert!(derive(&no_third, "d").unwrap_err().contains("give --third"));
    // A third reference without a route nudge.
    let no_route = Options {
        nudged: vec![options.nudged[0].clone()],
        ..options.clone()
    };
    assert!(
        derive(&no_route, "d")
            .unwrap_err()
            .contains("for the route nudge or")
    );
    // Two runs of one nudge.
    let twice = Options {
        nudged: vec![options.nudged[0].clone(), options.nudged[0].clone()],
        ..options.clone()
    };
    assert!(derive(&twice, "d").unwrap_err().contains("two runs"));
    // A route run identical to the third reference changed nothing.
    write_run(
        &options.nudged[1],
        &nudged(0.004),
        Some(NUDGE_ROUTE),
        "torclm_gemm_bf16p",
    );
    let err = derive(&options, "d").unwrap_err();
    assert!(
        err.contains("changed nothing") && err.contains("third"),
        "{err}"
    );
    // A route run of another configuration than the third reference.
    write_run(
        &options.nudged[1],
        &nudged(0.012),
        Some(NUDGE_ROUTE),
        "torclm_gemm_bf16p",
    );
    let path = options.nudged[1].join("manifest.json");
    let mut m: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    m["kv_cache_dtype"] = json!("fp8");
    std::fs::write(&path, m.to_string()).unwrap();
    let err = derive(&options, "d").unwrap_err();
    assert!(err.contains("kv fp8") && err.contains("kv bf16"), "{err}");
    // A third reference teacher-forced from another folder.
    write_run(
        &options.nudged[1],
        &nudged(0.012),
        Some(NUDGE_ROUTE),
        "torclm_gemm_bf16p",
    );
    let g = options.third.clone().unwrap();
    let path = g.join("manifest.json");
    let mut m: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    m["teacher_forced_from"]["folder"] = json!("r-bf16p-sdpa");
    std::fs::write(&path, m.to_string()).unwrap();
    assert!(
        derive(&options, "d")
            .unwrap_err()
            .contains("teacher-forced from")
    );
    // A third reference that is not one.
    write_run(&g, &nudged(0.004), None, "sdpa");
    assert!(
        derive(&options, "d")
            .unwrap_err()
            .contains("third reference")
    );
    assert!(!options.out.exists());
}

#[test]
fn a_rope_nudge_of_another_configuration_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let options = setup(tmp.path(), Some(NUDGE));
    let path = options.nudged[0].join("manifest.json");
    let mut m: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    m["gemm_a"] = json!("fp8");
    std::fs::write(&path, m.to_string()).unwrap();
    let err = derive(&options, "d").unwrap_err();
    assert!(
        err.contains("gemm_a fp8") && err.contains("gemm_a bf16"),
        "{err}"
    );
}

/// Sets `key` to `value` in the manifest of `dir`.
fn patch(dir: &Path, key: &str, value: Value) {
    let path = dir.join("manifest.json");
    let mut m: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    m[key] = value;
    std::fs::write(&path, m.to_string()).unwrap();
}

#[test]
fn a_route_nudge_computed_otherwise_than_its_third_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let options = setup_both(tmp.path(), 0.001, 0.004, 0.008);
    let (route, third) = (options.nudged[1].clone(), options.third.clone().unwrap());
    // Both with the same model and files: accepted (the route's own GEMV file apart).
    for dir in [&route, &third] {
        patch(dir, "mma_accumulation", json!("wider"));
        patch(dir, "w8a8_py_sha256", json!("aa"));
    }
    patch(&route, "gemv_route_py_sha256", json!("cc"));
    derive(&options, "d").unwrap();
    std::fs::remove_file(&options.out).unwrap();
    // Another accumulation model.
    patch(&route, "mma_accumulation", json!("narrower:13"));
    let err = derive(&options, "d").unwrap_err();
    assert!(
        err.contains("`mma_accumulation`") && err.contains("narrower:13"),
        "{err}"
    );
    // Another file, or a file one of them lacks.
    patch(&route, "mma_accumulation", json!("wider"));
    patch(&route, "w8a8_py_sha256", json!("bb"));
    assert!(
        derive(&options, "d")
            .unwrap_err()
            .contains("`w8a8_py_sha256`")
    );
    patch(&route, "w8a8_py_sha256", json!("aa"));
    patch(&third, "gemm_route_py_sha256", json!("dd"));
    let err = derive(&options, "d").unwrap_err();
    assert!(
        err.contains("`gemm_route_py_sha256`") && err.contains("absent"),
        "{err}"
    );
    assert!(!options.out.exists());
}

#[test]
fn a_route_only_file_says_what_it_was_measured_against() {
    let tmp = tempfile::tempdir().unwrap();
    let both = setup_both(tmp.path(), 0.001, 0.004, 0.008);
    let options = Options {
        nudged: vec![both.nudged[1].clone()],
        ..both
    };
    derive(&options, "d").unwrap();
    let s = Sensitivity::read(&options.out).unwrap();
    assert_eq!((s.nudged.as_str(), s.nudge.as_str()), ("", ""));
    assert_eq!(s.nudges.len(), 1);
    assert_eq!(
        (s.nudges[0].nudge.as_str(), s.nudges[0].against.as_str()),
        (NUDGE_ROUTE, "r-bf16p-gemm")
    );
}

#[test]
fn a_configuration_set_needs_both_nudges() {
    let tmp = tempfile::tempdir().unwrap();
    let both = setup_both(tmp.path(), 0.001, 0.004, 0.008);
    for dir in [&both.reference, &both.nudged[0], &both.nudged[1]] {
        patch(dir, "kv_cache_dtype", json!("fp8"));
    }
    patch(both.third.as_ref().unwrap(), "kv_cache_dtype", json!("fp8"));
    // The RoPE nudge alone, or the route alone: refused, nothing written.
    let rope_only = Options {
        nudged: vec![both.nudged[0].clone()],
        second: None,
        third: None,
        ..both.clone()
    };
    let err = derive(&rope_only, "d").unwrap_err();
    assert!(err.contains("lacks") && err.contains(NUDGE_ROUTE), "{err}");
    let route_only = Options {
        nudged: vec![both.nudged[1].clone()],
        ..both.clone()
    };
    let err = derive(&route_only, "d").unwrap_err();
    assert!(err.contains("lacks") && err.contains(NUDGE), "{err}");
    assert!(!both.out.exists());
    // Both: accepted.
    derive(&both, "d").unwrap();
    let s = Sensitivity::read(&both.out).unwrap();
    let (manifest, _) = torclm_oracle::read_dir(&both.reference).unwrap();
    s.check_nudges_for(&manifest).unwrap();
}

#[test]
fn a_run_of_other_lengths_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let options = setup_both(tmp.path(), 0.001, 0.004, 0.008);
    // A route run with no position scored: not compared on a prefix.
    let path = options.nudged[1].join("p.json");
    let mut doc: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    doc["teacher_forced"] = json!({"ids": [], "top_logprobs": [], "reference_top_logprobs": []});
    std::fs::write(&path, doc.to_string()).unwrap();
    let err = derive(&options, "d").unwrap_err();
    assert!(err.contains("teacher-forced positions"), "{err}");
}

/// `--second` applies the references' own criterion: the file records the widest gap and the
/// folders, and a prompt whose margin (0.5 here) is below it is sensitive, by that criterion.
#[test]
fn second_reference_applies_the_references_criterion() {
    for (shift, sensitive) in [(0.3, false), (0.6, true)] {
        let tmp = tempfile::tempdir().unwrap();
        let mut options = setup_both(tmp.path(), 0.0001, 0.0001, 0.0001);
        let second = tmp.path().join("r-bf16p-sdpa");
        write_run(&second, &nudged(shift), None, "sdpa");
        options.second = Some(second);
        derive(&options, "2026-12-22").unwrap();
        let file = torclm_oracle::Sensitivity::read(&options.out).unwrap();
        let c = file.reference_criterion.as_ref().unwrap();
        assert_eq!(c.others, ["r-bf16p-sdpa", "r-bf16p-gemm"]);
        assert!((c.widest_gap - shift).abs() < 1e-9, "{c:?}");
        let p = &file.prompts[0];
        assert_eq!(p.sensitive, sensitive, "{p:?}");
        assert_eq!(
            p.by.contains(&torclm_oracle::sensitivity::CRITERION_MARGIN.to_string()),
            sensitive
        );
    }
    // A nudged run or a third reference given as the second is refused.
    let tmp = tempfile::tempdir().unwrap();
    let mut options = setup_both(tmp.path(), 0.0001, 0.0001, 0.0001);
    options.second = options.third.clone();
    assert!(derive(&options, "d").unwrap_err().contains("--second"));
}
