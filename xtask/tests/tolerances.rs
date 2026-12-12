//! `cargo xtask oracle-tolerances`: arguments, the date, and an end-to-end derivation on small
//! synthetic oracle folders.

use std::path::Path;

use serde_json::{Value, json};
use xtask::tolerances::{Options, civil_date, derive, parse_args};

fn args(a: &[&str]) -> Vec<String> {
    a.iter().map(|s| s.to_string()).collect()
}

#[test]
fn parses_delta_from() {
    let o = parse_args(&args(&[
        "--reference",
        "a",
        "--second",
        "b",
        "--out",
        "c",
        "--delta-from",
        "t.json",
    ]))
    .unwrap();
    assert_eq!(
        o.delta_from.as_deref().and_then(Path::to_str),
        Some("t.json")
    );
    let o = parse_args(&args(&["--reference", "a", "--second", "b", "--out", "c"])).unwrap();
    assert_eq!(o.delta_from, None);
}

/// A pair whose only position is confident (gap 2): gap_shift is zero, the other spreads not.
fn confident_pair(dir: &Path) -> (std::path::PathBuf, std::path::PathBuf) {
    let (a, b) = (dir.join("long"), dir.join("long-second"));
    for (d, teacher) in [(&a, None), (&b, Some(0.0625))] {
        std::fs::create_dir_all(d).unwrap();
        let manifest = json!({"model": "m", "revision": "r", "eos_token_ids": [2], "new_tokens": 1, "attention_implementation": "sdpa"});
        std::fs::write(d.join("manifest.json"), manifest.to_string()).unwrap();
        let top = top20(&[(10, -0.1), (11, -2.1)]);
        let mut file =
            json!({"id": "p", "input_ids": [1], "greedy_ids": [10], "top_logprobs": [top]});
        if let Some(shift) = teacher {
            // Both top ids move together: the gap stays, top-1 moves by `shift`.
            let moved: Vec<(u32, f64)> = top
                .iter()
                .enumerate()
                .map(|(i, &(id, lp))| (id, if i < 2 { lp + shift } else { lp }))
                .collect();
            file["teacher_forced"] =
                json!({"ids": [10], "top_logprobs": [top], "reference_top_logprobs": [moved]});
        }
        std::fs::write(d.join("p.json"), file.to_string()).unwrap();
    }
    (a, b)
}

/// A lender: a tolerances file in `dir` with its reference folder beside it, whose manifest names
/// `model`/`revision`. `edit` changes the file's JSON before it is written.
fn lender(
    dir: &Path,
    name: &str,
    model: &str,
    revision: &str,
    edit: impl Fn(&mut Value),
) -> std::path::PathBuf {
    let reference = format!("{name}-ref");
    std::fs::create_dir_all(dir.join(&reference)).unwrap();
    let manifest = json!({"model": model, "revision": revision, "eos_token_ids": [2], "new_tokens": 1, "attention_implementation": "eager"});
    std::fs::write(
        dir.join(&reference).join("manifest.json"),
        manifest.to_string(),
    )
    .unwrap();
    let mut doc = json!({"reference": reference, "delta": 1.0, "uncertain_gap": 1.0, "plausible_logprob": -10.0});
    edit(&mut doc);
    let path = dir.join(format!("{name}.json"));
    std::fs::write(&path, doc.to_string()).unwrap();
    path
}

fn lend(a: &Path, b: &Path, out: &Path, from: &Path) -> Result<String, String> {
    derive(
        &Options {
            reference: a.to_path_buf(),
            second: b.to_path_buf(),
            third: None,
            widest_pair: false,
            corpus_gap_floor: false,
            out: out.to_path_buf(),
            delta_from: Some(from.to_path_buf()),
            supersedes: None,
        },
        "2026-12-06",
    )
}

#[test]
fn delta_from_lends_a_checked_delta_and_records_it() {
    let tmp = tempfile::tempdir().unwrap();
    let (a, b) = confident_pair(tmp.path());
    let out = tmp.path().join("tol-long.json");
    // Without the flag the zero gap_shift is refused, as before.
    let err = derive(
        &Options {
            reference: a.clone(),
            second: b.clone(),
            third: None,
            widest_pair: false,
            corpus_gap_floor: false,
            out: out.clone(),
            delta_from: None,
            supersedes: None,
        },
        "2026-12-06",
    )
    .unwrap_err();
    assert!(err.contains("gap_shift"), "{err}");
    let donor = lender(tmp.path(), "standard", "m", "r", |_| {});
    lend(&a, &b, &out, &donor).unwrap();
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(v["delta"], 1.0);
    assert_eq!(v["spread"]["gap_shift"], 0.0);
    assert_eq!(v["epsilon"], 0.125);
    assert_eq!(v["delta_from"]["file"], "standard.json");
    assert_eq!(v["delta_from"]["reference"], "standard-ref");
    let sha = v["delta_from"]["sha256"].as_str().unwrap();
    assert_eq!(sha.len(), 64);
    assert!(sha.chars().all(|c| c.is_ascii_hexdigit()));
}

#[test]
fn delta_from_refused_when_a_position_is_uncertain() {
    let tmp = tempfile::tempdir().unwrap();
    let donor = lender(tmp.path(), "standard", "m", "r", |_| {});
    // An uncertain position (gap 0.5) whose gap moves: gap_shift measured, flag refused.
    let (c, d) = (tmp.path().join("ref"), tmp.path().join("ref-sdpa"));
    write(&c, "eager", None);
    write(&d, "sdpa", Some((0.0625, 0.0)));
    let err = lend(&c, &d, &tmp.path().join("t1.json"), &donor).unwrap_err();
    assert!(err.contains("no uncertain position"), "{err}");
    // An uncertain position whose gap does not move (gap_shift 0): still refused, the zero
    // spread is not hidden by a lent delta.
    let (e, f) = (tmp.path().join("ref2"), tmp.path().join("ref2-sdpa"));
    write(&e, "eager", None);
    write(&f, "sdpa", Some((0.0625, 0.0625)));
    let err = lend(&e, &f, &tmp.path().join("t2.json"), &donor).unwrap_err();
    assert!(err.contains("the first reference has 1"), "{err}");
    assert!(!tmp.path().join("t2.json").exists());
}

#[test]
fn delta_from_refuses_a_bad_lender() {
    let tmp = tempfile::tempdir().unwrap();
    let (a, b) = confident_pair(tmp.path());
    let cases: Vec<(std::path::PathBuf, &str)> = vec![
        (
            lender(tmp.path(), "no-delta", "m", "r", |d| {
                d.as_object_mut().unwrap().remove("delta");
            }),
            "no positive delta",
        ),
        (
            lender(tmp.path(), "neg-delta", "m", "r", |d| {
                d["delta"] = json!(-1.0)
            }),
            "no positive delta",
        ),
        (
            lender(tmp.path(), "lent", "m", "r", |d| {
                d["delta_from"] = json!({"file": "x.json"})
            }),
            "itself lent",
        ),
        (
            lender(tmp.path(), "gap", "m", "r", |d| {
                d["uncertain_gap"] = json!(0.5)
            }),
            "other thresholds",
        ),
        (
            lender(tmp.path(), "plausible", "m", "r", |d| {
                d["plausible_logprob"] = json!(-5.0)
            }),
            "other thresholds",
        ),
        (
            lender(tmp.path(), "other-rev", "m", "s", |_| {}),
            "not m at r",
        ),
        (
            lender(tmp.path(), "other-model", "n", "r", |_| {}),
            "not m at r",
        ),
        (
            lender(tmp.path(), "no-ref", "m", "r", |d| {
                d["reference"] = json!("missing")
            }),
            "its reference",
        ),
        (
            lender(tmp.path(), "escape", "m", "r", |d| {
                d["reference"] = json!("../x")
            }),
            "no reference folder name",
        ),
    ];
    for (i, (file, says)) in cases.iter().enumerate() {
        let out = tmp.path().join(format!("out-{i}.json"));
        let err = lend(&a, &b, &out, file).unwrap_err();
        assert!(err.contains(says), "{}: {err}", file.display());
        assert!(!out.exists());
    }
    let err = lend(
        &a,
        &b,
        &tmp.path().join("out-x.json"),
        &tmp.path().join("absent.json"),
    )
    .unwrap_err();
    assert!(err.contains("absent.json"), "{err}");
}

#[test]
fn parses_the_three_flags() {
    let o = parse_args(&args(&["--reference", "a", "--second", "b", "--out", "c"])).unwrap();
    assert_eq!(
        (o.reference.to_str(), o.second.to_str(), o.out.to_str()),
        (Some("a"), Some("b"), Some("c"))
    );
    assert!(parse_args(&args(&["--reference", "a"])).is_err());
    assert!(parse_args(&args(&["--bogus", "a"])).is_err());
}

#[test]
fn civil_dates() {
    assert_eq!(civil_date(0), "1970-01-01");
    assert_eq!(civil_date(1_796_169_600), "2026-12-02");
    assert_eq!(civil_date(951_782_400), "2000-02-29");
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

/// A one-position oracle folder. `shift` moves the second reference's scores of the top-2.
fn write(dir: &Path, attention: &str, teacher: Option<(f64, f64)>) {
    std::fs::create_dir_all(dir).unwrap();
    let manifest = json!({"model": "m", "revision": "r", "eos_token_ids": [2], "new_tokens": 1, "attention_implementation": attention});
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    let top = top20(&[(10, -0.5), (11, -1.0)]);
    let mut file = json!({"id": "p", "input_ids": [1], "greedy_ids": [10], "top_logprobs": [top]});
    if let Some((d0, d1)) = teacher {
        let moved: Vec<(u32, f64)> = top
            .iter()
            .enumerate()
            .map(|(i, &(id, lp))| {
                (
                    id,
                    lp + if i == 0 {
                        d0
                    } else if i == 1 {
                        d1
                    } else {
                        0.0
                    },
                )
            })
            .collect();
        file["teacher_forced"] =
            json!({"ids": [10], "top_logprobs": [top], "reference_top_logprobs": [moved]});
    }
    std::fs::write(dir.join("p.json"), file.to_string()).unwrap();
}

#[test]
fn derives_and_refuses_to_overwrite() {
    let tmp = tempfile::tempdir().unwrap();
    let (a, b, out) = (
        tmp.path().join("ref"),
        tmp.path().join("ref-sdpa"),
        tmp.path().join("tol.json"),
    );
    write(&a, "eager", None);
    write(&b, "sdpa", Some((0.0625, 0.0)));
    let options = Options {
        reference: a.clone(),
        second: b.clone(),
        third: None,
        widest_pair: false,
        corpus_gap_floor: false,
        out: out.clone(),
        delta_from: None,
        supersedes: None,
    };
    derive(&options, "2026-12-02").unwrap();
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(v["reference"], "ref");
    assert_eq!(v["second_reference"], "ref-sdpa");
    assert_eq!(v["delta"], 0.125);
    assert_eq!(v["epsilon"], 0.125);
    assert_eq!(v["multiplier"], 2);
    assert_eq!(v["uncertain_gap"], 1.0);
    assert_eq!(v["free_run_consequences"][0]["prompt"], "p");
    assert_eq!(v["date"], "2026-12-02");
    // A second call refuses to overwrite.
    assert!(
        derive(&options, "2026-12-03")
            .unwrap_err()
            .contains("never overwritten")
    );
}

#[test]
fn a_superseding_file_names_the_old_one_and_why() {
    let tmp = tempfile::tempdir().unwrap();
    let (a, b) = (tmp.path().join("ref"), tmp.path().join("ref-sdpa"));
    write(&a, "eager", None);
    write(&b, "sdpa", Some((0.0625, 0.0)));
    let old = tmp.path().join("tol.json");
    let first = Options {
        reference: a.clone(),
        second: b.clone(),
        third: None,
        widest_pair: false,
        corpus_gap_floor: false,
        out: old.clone(),
        delta_from: None,
        supersedes: None,
    };
    derive(&first, "2026-12-02").unwrap();
    let new = tmp.path().join("tol-v2.json");
    derive(
        &Options {
            out: new.clone(),
            supersedes: Some((old.clone(), "the decision of 6 December".to_string())),
            ..first.clone()
        },
        "2026-12-06",
    )
    .unwrap();
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&new).unwrap()).unwrap();
    assert_eq!(v["supersedes"]["file"], "tol.json");
    assert_eq!(v["reason"], "the decision of 6 December");
    assert!(v["rule"].as_str().unwrap().contains("after TorcLM"));
    assert!(v["spread"]["nll_corpus_standard_error"].as_f64().unwrap() > 0.0);
    // One flag without the other is refused, and so is an old file of another reference.
    let refused = |extra: &[&str]| {
        let mut all = vec!["--reference", "a", "--second", "b", "--out", "c"];
        all.extend_from_slice(extra);
        parse_args(&args(&all)).is_err()
    };
    assert!(refused(&["--supersedes", "t.json"]));
    assert!(refused(&["--reason", "why"]));
    assert!(refused(&["--supersedes", "t.json", "--reason", " "]));
    let other = tmp.path().join("other.json");
    std::fs::write(
        &other,
        r#"{"reference": "elsewhere", "epsilon_nll_corpus": 1.0}"#,
    )
    .unwrap();
    assert!(
        derive(
            &Options {
                out: tmp.path().join("tol-v3.json"),
                supersedes: Some((other, "why".to_string())),
                ..first
            },
            "2026-12-06",
        )
        .unwrap_err()
        .contains("not derived for the reference")
    );
}

#[test]
fn a_regenerated_reference_may_supersede_the_file_of_the_one_it_replaces() {
    let tmp = tempfile::tempdir().unwrap();
    let (a, b) = (tmp.path().join("ref"), tmp.path().join("ref-sdpa"));
    write(&a, "eager", None);
    write(&b, "sdpa", Some((0.0625, 0.0)));
    let old = tmp.path().join("tol.json");
    let first = Options {
        reference: a,
        second: b,
        third: None,
        widest_pair: false,
        corpus_gap_floor: false,
        out: old.clone(),
        delta_from: None,
        supersedes: None,
    };
    derive(&first, "2026-12-08").unwrap();
    let (a2, b2) = (
        tmp.path().join("ref-fp32r"),
        tmp.path().join("ref-fp32r-sdpa"),
    );
    write(&a2, "eager", None);
    write(&b2, "sdpa", Some((0.0625, 0.0)));
    let new = tmp.path().join("tol-v4.json");
    derive(
        &Options {
            reference: a2,
            second: b2,
            out: new.clone(),
            supersedes: Some((old, "regenerated with FP32 reductions".to_string())),
            ..first
        },
        "2026-12-09",
    )
    .unwrap();
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&new).unwrap()).unwrap();
    assert_eq!(v["reference"], "ref-fp32r");
    assert_eq!(v["supersedes"]["file"], "tol.json");
}

#[test]
fn a_zero_spread_writes_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let (a, b, out) = (
        tmp.path().join("ref"),
        tmp.path().join("ref-sdpa"),
        tmp.path().join("tol.json"),
    );
    write(&a, "eager", None);
    write(&b, "sdpa", Some((0.0, 0.0)));
    let err = derive(
        &Options {
            reference: a,
            second: b,
            third: None,
            widest_pair: false,
            corpus_gap_floor: false,
            out: out.clone(),
            delta_from: None,
            supersedes: None,
        },
        "2026-12-02",
    )
    .unwrap_err();
    assert!(err.contains("zero"), "{err}");
    assert!(!out.exists());
}

#[test]
fn a_third_reference_sets_the_corpus_limit_from_the_widest_pair() {
    let tmp = tempfile::tempdir().unwrap();
    let (a, b, c, out) = (
        tmp.path().join("ref"),
        tmp.path().join("ref-sdpa"),
        tmp.path().join("ref-gemm"),
        tmp.path().join("tol.json"),
    );
    write(&a, "eager", None);
    // The second is 0.0625 above the first on the greedy id, the third 0.03125 below it: the
    // widest pair is the second and the third, 0.09375 apart (one position, one prompt).
    write(&b, "sdpa", Some((0.0625, 0.0)));
    write(&c, "torclm_gemm", Some((-0.03125, 0.0)));
    assert_eq!(
        parse_args(&args(&[
            "--reference",
            "x",
            "--second",
            "y",
            "--third",
            "z",
            "--out",
            "o"
        ]))
        .unwrap()
        .third
        .as_deref()
        .and_then(Path::to_str),
        Some("z")
    );
    let options = Options {
        reference: a,
        second: b,
        third: Some(c),
        widest_pair: false,
        corpus_gap_floor: false,
        out: out.clone(),
        delta_from: None,
        supersedes: None,
    };
    let printed = derive(&options, "2026-12-08").unwrap();
    assert!(printed.contains("second and third"), "{printed}");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(v["third_reference"], "ref-gemm");
    assert_eq!(v["epsilon_nll_corpus"], 2.0 * 0.09375);
    // The other tolerances stay the first pair's.
    assert_eq!(v["epsilon"], 0.125);
    let pairs = v["corpus_standard_errors"].as_array().unwrap();
    assert_eq!(pairs.len(), 3);
    assert_eq!(pairs[2]["nll_corpus_standard_error"], 0.09375);
}

#[test]
fn a_third_reference_outside_the_rule_writes_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let (a, b, c, out) = (
        tmp.path().join("ref"),
        tmp.path().join("ref-sdpa"),
        tmp.path().join("ref-gemm"),
        tmp.path().join("tol.json"),
    );
    write(&a, "eager", None);
    write(&b, "sdpa", Some((0.0625, 0.0)));
    // Its top-1 moves by 0.5, four times the first pair's ε (0.125).
    write(&c, "torclm_gemm", Some((0.5, 0.0)));
    let err = derive(
        &Options {
            reference: a,
            second: b,
            third: Some(c),
            widest_pair: false,
            corpus_gap_floor: false,
            out: out.clone(),
            delta_from: None,
            supersedes: None,
        },
        "2026-12-08",
    )
    .unwrap_err();
    assert!(err.contains("third reference does not pass"), "{err}");
    assert!(!out.exists());
}

#[test]
fn a_second_reference_of_another_checkpoint_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let (a, b, out) = (
        tmp.path().join("ref"),
        tmp.path().join("ref-sdpa"),
        tmp.path().join("tol.json"),
    );
    write(&a, "eager", None);
    write(&b, "sdpa", Some((0.0625, 0.0)));
    let manifest = json!({"model": "m-fp8", "revision": "r2", "eos_token_ids": [2], "new_tokens": 1,
        "attention_implementation": "sdpa", "weights": "fp8 e4m3 dequantized to bf16"});
    std::fs::write(b.join("manifest.json"), manifest.to_string()).unwrap();
    let options = Options {
        reference: a,
        second: b,
        third: None,
        widest_pair: false,
        corpus_gap_floor: false,
        out: out.clone(),
        delta_from: None,
        supersedes: None,
    };
    let err = derive(&options, "2026-12-10").unwrap_err();
    assert!(
        err.contains("m-fp8 at r2") && err.contains("m at r"),
        "{err}"
    );
    assert!(!out.exists());
}

#[test]
fn a_second_reference_of_another_configuration_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let (a, b, out) = (
        tmp.path().join("ref"),
        tmp.path().join("ref-sdpa"),
        tmp.path().join("tol.json"),
    );
    write(&a, "eager", None);
    write(&b, "sdpa", Some((0.0625, 0.0)));
    let manifest = json!({"model": "m", "revision": "r", "eos_token_ids": [2], "new_tokens": 1,
        "attention_implementation": "sdpa", "kv_cache_dtype": "fp8"});
    std::fs::write(b.join("manifest.json"), manifest.to_string()).unwrap();
    let options = Options {
        reference: a,
        second: b,
        third: None,
        widest_pair: false,
        corpus_gap_floor: false,
        out: out.clone(),
        delta_from: None,
        supersedes: None,
    };
    let err = derive(&options, "2026-12-12").unwrap_err();
    assert!(
        err.contains("kv_cache_dtype fp8 and gemm_a bf16")
            && err.contains("first reference with bf16 and bf16"),
        "{err}"
    );
    assert!(!out.exists());
}

#[test]
fn a_nudged_first_or_a_run_forced_from_another_revision_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let (a, b, out) = (
        tmp.path().join("ref"),
        tmp.path().join("ref-sdpa"),
        tmp.path().join("tol.json"),
    );
    write(&a, "eager", None);
    write(&b, "sdpa", Some((0.0625, 0.0)));
    let options = Options {
        reference: a.clone(),
        second: b.clone(),
        third: None,
        widest_pair: false,
        corpus_gap_floor: false,
        out: out.clone(),
        delta_from: None,
        supersedes: None,
    };
    // A second reference teacher-forced from another revision's reference (a quality run).
    let forced = json!({"model": "m", "revision": "r", "eos_token_ids": [2], "new_tokens": 1,
        "attention_implementation": "sdpa",
        "teacher_forced_from": {"folder": "x", "model": "m-bf16", "revision": "r0"}});
    std::fs::write(b.join("manifest.json"), forced.to_string()).unwrap();
    let err = derive(&options, "2026-12-10").unwrap_err();
    assert!(err.contains("revision r0"), "{err}");
    // A nudged first reference.
    write(&b, "sdpa", Some((0.0625, 0.0)));
    let nudged = json!({"model": "m", "revision": "r", "eos_token_ids": [2], "new_tokens": 1,
        "attention_implementation": "eager", "nudge": "rope inv_freq[0] + 1 FP32 ulp"});
    std::fs::write(a.join("manifest.json"), nudged.to_string()).unwrap();
    let err = derive(&options, "2026-12-10").unwrap_err();
    assert!(err.contains("sensitivity run"), "{err}");
    assert!(!out.exists());
}

/// A one-position folder whose top-20 starts with three plausible ids; `shifts` moves a teacher-
/// forced run's scores of those three.
fn write3(dir: &Path, attention: &str, shifts: Option<[f64; 3]>) {
    std::fs::create_dir_all(dir).unwrap();
    let manifest = json!({"model": "m", "revision": "r", "eos_token_ids": [2], "new_tokens": 1, "attention_implementation": attention});
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    let top = top20(&[(10, -0.5), (11, -1.0), (12, -3.0)]);
    let mut file = json!({"id": "p", "input_ids": [1], "greedy_ids": [10], "top_logprobs": [top]});
    if let Some(d) = shifts {
        let moved: Vec<(u32, f64)> = top
            .iter()
            .enumerate()
            .map(|(i, &(id, lp))| (id, lp + if i < 3 { d[i] } else { 0.0 }))
            .collect();
        file["teacher_forced"] =
            json!({"ids": [10], "top_logprobs": [top], "reference_top_logprobs": [moved]});
    }
    std::fs::write(dir.join("p.json"), file.to_string()).unwrap();
}

#[test]
fn widest_pair_takes_each_limit_from_its_own_widest_pair() {
    let tmp = tempfile::tempdir().unwrap();
    let (a, b, c, out) = (
        tmp.path().join("ref"),
        tmp.path().join("ref-sdpa"),
        tmp.path().join("ref-gemm"),
        tmp.path().join("tol.json"),
    );
    write3(&a, "torclm_bf16p", None);
    write3(&b, "sdpa", Some([0.0625, 0.0, 0.75]));
    write3(&c, "torclm_gemm_bf16p", Some([-0.03125, -0.25, 0.5]));
    let options = parse_args(&args(&[
        "--reference",
        a.to_str().unwrap(),
        "--second",
        b.to_str().unwrap(),
        "--third",
        c.to_str().unwrap(),
        "--widest-pair",
        "--out",
        out.to_str().unwrap(),
    ]))
    .unwrap();
    assert!(options.widest_pair);
    let printed = derive(&options, "2026-12-10").unwrap();
    assert!(printed.contains("widest top1"), "{printed}");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(v["limits_method"], "widest_pair");
    assert!(
        v["method"]
            .as_str()
            .unwrap()
            .contains("widest of the three pairs")
    );
    let close = |x: &Value, y: f64| (x.as_f64().unwrap() - y).abs() < 1e-12;
    // Gap shift: first and third (|0.5 - 0.71875|), over second and third (0.15625).
    assert!(close(&v["delta"], 2.0 * 0.21875));
    assert_eq!(v["spread_widest"]["gap_shift"]["pair"], "first and third");
    // Top-1: second and third (0.09375).
    assert!(close(&v["epsilon"], 2.0 * 0.09375));
    assert_eq!(v["spread_widest"]["top1"]["pair"], "second and third");
    // Mean over the three plausible ids: first and second (0.8125 / 3).
    assert!(close(&v["epsilon_mean"], 2.0 * (0.0625 + 0.75) / 3.0));
    assert_eq!(v["spread_widest"]["mean_abs"]["pair"], "first and second");
    // NLL and the corpus standard error: second and third (0.09375).
    assert!(close(&v["epsilon_nll"], 2.0 * 0.09375));
    assert_eq!(v["spread_widest"]["nll"]["pair"], "second and third");
    assert!(close(&v["epsilon_nll_corpus"], 2.0 * 0.09375));
    assert!(close(&v["spread_second_third"]["gap_shift"], 0.15625));
    // The first pair's spread is still recorded as measured.
    assert!(close(&v["spread"]["top1"], 0.0625));
}

#[test]
fn widest_pair_needs_a_third_reference() {
    let base = [
        "--reference",
        "a",
        "--second",
        "b",
        "--out",
        "c",
        "--widest-pair",
    ];
    let err = parse_args(&args(&base)).unwrap_err();
    assert!(err.contains("needs --third"), "{err}");
    let mut lent = base.to_vec();
    lent.extend(["--third", "t", "--delta-from", "d.json"]);
    assert!(parse_args(&args(&lent)).is_err());
    let mut ok = base.to_vec();
    ok.extend(["--third", "t"]);
    assert!(parse_args(&args(&ok)).unwrap().widest_pair);
    assert!(!parse_args(&args(&base[..6])).unwrap().widest_pair);
}

/// A folder of one prompt with one position per entry of `tops` (each a head of three ids, the
/// first the greedy id); `shifts`, one per position, moves a teacher-forced run's scores of them.
fn write_positions(dir: &Path, tops: &[[(u32, f64); 3]], shifts: Option<&[[f64; 3]]>) {
    std::fs::create_dir_all(dir).unwrap();
    let manifest = json!({"model": "m", "revision": "r", "eos_token_ids": [2], "new_tokens": tops.len(), "attention_implementation": "torclm_bf16p"});
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    let tops: Vec<Vec<(u32, f64)>> = tops.iter().map(|h| top20(h)).collect();
    let greedy: Vec<u32> = tops.iter().map(|t| t[0].0).collect();
    let mut file = json!({"id": "p", "input_ids": [1], "greedy_ids": greedy, "top_logprobs": tops});
    if let Some(shifts) = shifts {
        let moved: Vec<Vec<(u32, f64)>> = tops
            .iter()
            .zip(shifts)
            .map(|(top, d)| {
                top.iter()
                    .enumerate()
                    .map(|(i, &(id, lp))| (id, lp + if i < 3 { d[i] } else { 0.0 }))
                    .collect()
            })
            .collect();
        file["teacher_forced"] =
            json!({"ids": greedy, "top_logprobs": tops, "reference_top_logprobs": moved});
    }
    std::fs::write(dir.join("p.json"), file.to_string()).unwrap();
}

fn widest(a: &Path, b: &Path, c: &Path, out: &Path) -> Result<String, String> {
    let s = |p: &Path| p.to_str().unwrap().to_string();
    let o = parse_args(&[
        "--reference".into(),
        s(a),
        "--second".into(),
        s(b),
        "--third".into(),
        s(c),
        "--widest-pair".into(),
        "--out".into(),
        s(out),
    ])
    .unwrap();
    derive(&o, "2026-12-10")
}

#[test]
fn widest_pair_still_refuses_a_zero_first_pair_spread() {
    let tmp = tempfile::tempdir().unwrap();
    let (a, b, c, out) = (
        tmp.path().join("ref"),
        tmp.path().join("ref-copy"),
        tmp.path().join("ref-gemm"),
        tmp.path().join("tol.json"),
    );
    let head = [[(10, -0.5), (11, -1.0), (12, -3.0)]];
    write_positions(&a, &head, None);
    // The second is the first again: no spread on any measure.
    write_positions(&b, &head, Some(&[[0.0, 0.0, 0.0]]));
    write_positions(&c, &head, Some(&[[-0.03125, -0.25, 0.5]]));
    let err = widest(&a, &b, &c, &out).unwrap_err();
    assert!(
        err.contains("the second reference") && err.contains("gap_shift"),
        "{err}"
    );
    assert!(!out.exists());
    // The same with the third identical to the first.
    let (d, e) = (
        tmp.path().join("ref-sdpa"),
        tmp.path().join("ref-gemm-copy"),
    );
    write_positions(&d, &head, Some(&[[0.0625, 0.0, 0.75]]));
    write_positions(&e, &head, Some(&[[0.0, 0.0, 0.0]]));
    let err = widest(&a, &d, &e, &out).unwrap_err();
    assert!(err.contains("the third reference"), "{err}");
    assert!(!out.exists());
}

#[test]
fn the_second_third_pair_is_measured_on_the_first_references_positions() {
    let tmp = tempfile::tempdir().unwrap();
    let (a, b, c, out) = (
        tmp.path().join("ref"),
        tmp.path().join("ref-sdpa"),
        tmp.path().join("ref-gemm"),
        tmp.path().join("tol.json"),
    );
    // Position 0: the first reference is uncertain (gap 0.5). Position 1: it is confident (gap
    // 2), while the second (gap 0.2) and the third (gap 0.6) are both uncertain there.
    let heads = [
        [(10, -0.5), (11, -1.0), (12, -3.0)],
        [(20, -0.1), (21, -2.1), (22, -5.0)],
    ];
    write_positions(&a, &heads, None);
    write_positions(&b, &heads, Some(&[[0.0625, 0.0, 0.75], [0.0, 1.8, 0.0]]));
    write_positions(&c, &heads, Some(&[[-0.03125, -0.25, 0.5], [0.0, 1.4, 0.0]]));
    widest(&a, &b, &c, &out).unwrap();
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    // Only position 0 counts: |0.5625 - 0.71875|, not position 1's |0.2 - 0.6|.
    let gap = v["spread_second_third"]["gap_shift"].as_f64().unwrap();
    assert!((gap - 0.15625).abs() < 1e-12, "{gap}");
    // Same for the pairs with the first: position 1 is not uncertain for them either.
    assert!((v["spread_widest"]["gap_shift"]["value"].as_f64().unwrap() - 0.21875).abs() < 1e-12);
}

/// A folder of `shifts.len()` one-position prompts (gap 0.5 at each); for a teacher-forced run,
/// `shifts[i]` moves prompt i's score of the greedy id.
fn write_prompts(dir: &Path, k: usize, shifts: Option<&[f64]>) {
    std::fs::create_dir_all(dir).unwrap();
    let manifest = json!({"model": "m", "revision": "r", "eos_token_ids": [2], "new_tokens": 1, "attention_implementation": "eager"});
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    let top = top20(&[(10, -0.5), (11, -1.0)]);
    for i in 0..k {
        let mut file = json!({"id": format!("p{i}"), "input_ids": [1, i], "greedy_ids": [10], "top_logprobs": [top]});
        if let Some(d) = shifts {
            let moved: Vec<(u32, f64)> = top
                .iter()
                .enumerate()
                .map(|(j, &(id, lp))| (id, if j == 0 { lp + d[i] } else { lp }))
                .collect();
            file["teacher_forced"] =
                json!({"ids": [10], "top_logprobs": [top], "reference_top_logprobs": [moved]});
        }
        std::fs::write(dir.join(format!("p{i}.json")), file.to_string()).unwrap();
    }
}

fn floor_args(a: &Path, b: &Path, third: Option<&Path>, out: &Path, floor: bool) -> Options {
    let mut v = vec![
        "--reference".to_string(),
        a.display().to_string(),
        "--second".into(),
        b.display().to_string(),
        "--out".into(),
        out.display().to_string(),
    ];
    if let Some(c) = third {
        v.extend(["--third".to_string(), c.display().to_string()]);
    }
    if floor {
        v.push("--corpus-gap-floor".into());
    }
    parse_args(&v).unwrap()
}

#[test]
fn corpus_gap_floor_with_two_references_the_gap_wins() {
    let tmp = tempfile::tempdir().unwrap();
    let (a, b) = (tmp.path().join("ref"), tmp.path().join("ref-sdpa"));
    // Nine prompts, all biased the same way by 0.0625: the corpus difference is 0.0625 and its
    // standard error a third of it, so twice the standard error (0.041667) is below the gap, and
    // the limit is twice the gap (0.125).
    write_prompts(&a, 9, None);
    write_prompts(&b, 9, Some(&[0.0625; 9]));
    let out = tmp.path().join("tol.json");
    // Without the flag the gap is outside the limit: nothing written, as before.
    let err = derive(&floor_args(&a, &b, None, &out, false), "2026-12-11").unwrap_err();
    assert!(err.contains("corpus"), "{err}");
    assert!(!out.exists());
    let printed = derive(&floor_args(&a, &b, None, &out, true), "2026-12-11").unwrap();
    assert!(
        printed.contains("set by the corpus difference"),
        "{printed}"
    );
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    let close = |x: &Value, y: f64| (x.as_f64().unwrap() - y).abs() < 1e-12;
    assert!(close(&v["epsilon_nll_corpus"], 0.125));
    let terms = &v["epsilon_nll_corpus_terms"];
    assert_eq!(terms["set_by"], "twice_corpus_difference");
    assert_eq!(terms["twice_corpus_difference"]["pair"], "first and second");
    assert!(close(&terms["twice_corpus_difference"]["value"], 0.125));
    assert!(close(
        &terms["twice_standard_error"]["value"],
        2.0 * 0.0625 / 3.0
    ));
    assert!(
        v["corpus_limit"]
            .as_str()
            .unwrap()
            .contains("10 and 11 December 2026")
    );
    // The other limits keep their method: twice the first pair's spread.
    assert!(close(&v["epsilon"], 0.125));
}

#[test]
fn corpus_gap_floor_with_three_references_twice_the_standard_error_wins() {
    let tmp = tempfile::tempdir().unwrap();
    let (a, b, c) = (
        tmp.path().join("ref"),
        tmp.path().join("ref-sdpa"),
        tmp.path().join("ref-gemm"),
    );
    let d = 0.0625;
    let second: Vec<f64> = (0..9).map(|i| if i < 5 { d } else { -d }).collect();
    write_prompts(&a, 9, None);
    write_prompts(&b, 9, Some(&second));
    write_prompts(&c, 9, Some(&[d / 8.0; 9]));
    let out = tmp.path().join("tol.json");
    derive(&floor_args(&a, &b, Some(&c), &out, true), "2026-12-11").unwrap();
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    // The second against the first: a gap of d/9 and a standard error of d/3; the third: a gap
    // of d/8 (its bias) and a standard error of d/24; the second and third: 7d/8 on five
    // prompts and -9d/8 on four, a gap of d/72 and a standard error of 0.3313 d.
    let se_12 = d / 3.0;
    let close = |x: &Value, y: f64| (x.as_f64().unwrap() - y).abs() < 1e-12;
    let terms = &v["epsilon_nll_corpus_terms"];
    assert_eq!(terms["set_by"], "twice_standard_error");
    assert_eq!(terms["twice_standard_error"]["pair"], "first and second");
    assert!(close(&terms["twice_standard_error"]["value"], 2.0 * se_12));
    // The widest gap is the third's bias against the first, d/8: twice it is below 2d/3.
    assert_eq!(terms["twice_corpus_difference"]["pair"], "first and third");
    assert!(close(&terms["twice_corpus_difference"]["value"], d / 4.0));
    assert!(close(&v["epsilon_nll_corpus"], 2.0 * se_12));
    // The same limit as without the flag, which takes twice the widest standard error too.
    let plain = tmp.path().join("plain.json");
    derive(&floor_args(&a, &b, Some(&c), &plain, false), "2026-12-11").unwrap();
    let p: Value = serde_json::from_str(&std::fs::read_to_string(&plain).unwrap()).unwrap();
    assert_eq!(p["epsilon_nll_corpus"], v["epsilon_nll_corpus"]);
    assert!(p.get("epsilon_nll_corpus_terms").is_none());
}

/// Writes the three-reference synthetic set of the byte-identity test into `dir` and derives it
/// (`--third`, and with `widest` `--widest-pair`) without `--corpus-gap-floor`.
fn no_flag_file(dir: &Path, widest: bool) -> String {
    let d = 0.0625;
    let second: Vec<f64> = (0..9).map(|i| if i < 5 { d } else { -d }).collect();
    let (a, b, c) = (dir.join("ref"), dir.join("ref-sdpa"), dir.join("ref-gemm"));
    write_prompts(&a, 9, None);
    write_prompts(&b, 9, Some(&second));
    write_prompts(&c, 9, Some(&[d / 8.0; 9]));
    let out = dir.join(if widest { "widest.json" } else { "third.json" });
    let mut options = floor_args(&a, &b, Some(&c), &out, false);
    options.widest_pair = widest;
    derive(&options, "2026-12-11").unwrap();
    std::fs::read_to_string(&out).unwrap()
}

#[test]
fn without_the_floor_the_files_are_byte_identical_to_the_earlier_method() {
    // The expected files were written by the code before --corpus-gap-floor existed (base
    // 60b8175) from this same set, and must stay byte for byte what it wrote: earlier files keep
    // reproducing.
    for (widest, expected) in [
        (
            false,
            include_str!("fixtures/tolerances-no-floor-third.json"),
        ),
        (
            true,
            include_str!("fixtures/tolerances-no-floor-widest.json"),
        ),
    ] {
        let tmp = tempfile::tempdir().unwrap();
        assert_eq!(
            no_flag_file(tmp.path(), widest),
            expected,
            "widest {widest}"
        );
    }
}

#[test]
fn corpus_gap_floor_with_the_widest_pair_the_second_and_third_gap_wins() {
    let tmp = tempfile::tempdir().unwrap();
    let (a, b, c) = (
        tmp.path().join("ref"),
        tmp.path().join("ref-sdpa"),
        tmp.path().join("ref-gemm"),
    );
    // The second is biased by +d on every prompt, the third by -d: each is d from the first
    // (standard error d/3), and 2d from each other (standard error 2d/3). The widest gap is the
    // second and third's, and twice it (4d) is above twice the widest standard error (4d/3).
    let d = 0.0625;
    write_prompts(&a, 9, None);
    write_prompts(&b, 9, Some(&[d; 9]));
    write_prompts(&c, 9, Some(&[-d; 9]));
    let out = tmp.path().join("tol.json");
    let mut options = floor_args(&a, &b, Some(&c), &out, true);
    options.widest_pair = true;
    derive(&options, "2026-12-11").unwrap();
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    let close = |x: &Value, y: f64| (x.as_f64().unwrap() - y).abs() < 1e-12;
    assert_eq!(v["limits_method"], "widest_pair");
    assert!(v["method"].as_str().unwrap().contains("--corpus-gap-floor"));
    let terms = &v["epsilon_nll_corpus_terms"];
    assert_eq!(terms["set_by"], "twice_corpus_difference");
    assert_eq!(terms["twice_corpus_difference"]["pair"], "second and third");
    assert!(close(&terms["twice_corpus_difference"]["value"], 4.0 * d));
    assert_eq!(terms["twice_standard_error"]["pair"], "second and third");
    assert!(close(
        &terms["twice_standard_error"]["value"],
        4.0 * d / 3.0
    ));
    assert!(close(&v["epsilon_nll_corpus"], 4.0 * d));
    // The per-prompt limits are the widest pair's too: top-1 2d apart, twice that.
    assert!(close(&v["epsilon"], 4.0 * d));
    // The widest-pair file keeps the general corpus text; an --exact file adds the first-pair
    // clause (below).
    assert!(
        !v["corpus_limit"]
            .as_str()
            .unwrap()
            .contains("twice the first pair's spread")
    );
}

#[test]
fn an_exact_file_with_the_floor_says_its_other_limits_are_the_first_pairs() {
    let tmp = tempfile::tempdir().unwrap();
    let d = 0.0625;
    let (a, b, c) = (
        tmp.path().join("ref"),
        tmp.path().join("ref-sdpa"),
        tmp.path().join("ref-gemm"),
    );
    write_prompts(&a, 9, None);
    write_prompts(&b, 9, Some(&[d; 9]));
    write_prompts(&c, 9, Some(&[d / 2.0; 9]));
    let out = tmp.path().join("tol.json");
    derive(&floor_args(&a, &b, Some(&c), &out, true), "2026-12-11").unwrap();
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    let text = v["corpus_limit"].as_str().unwrap();
    assert!(text.contains("10 and 11 December 2026"), "{text}");
    assert!(
        text.ends_with("the other tolerances are twice the first pair's spread"),
        "{text}"
    );
}
