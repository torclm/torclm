//! `cargo xtask oracle-quality`: top-1 agreement and KL on synthetic runs, and the file.

use std::path::Path;

use serde_json::{Value, json};
use torclm_oracle::quality::{kl_top_k, measure};
use torclm_oracle::{OracleFile, PositionScores, TeacherForced};
use xtask::quality::{Options, derive, parse_args};

fn top20(head: &[(u32, f64)]) -> Vec<(u32, f64)> {
    let mut top = head.to_vec();
    let mut id = 1000;
    while top.len() < 20 {
        top.push((id, -20.0 - f64::from(id)));
        id += 1;
    }
    top
}

/// A reference whose positions have the given top-20 rows (greedy id: each row's first).
fn reference(rows: &[Vec<(u32, f64)>]) -> OracleFile {
    OracleFile {
        id: "p".into(),
        input_ids: vec![1],
        greedy_ids: rows.iter().map(|r| r[0].0).collect(),
        top_logprobs: rows.to_vec(),
        teacher_forced: None,
    }
}

/// A candidate teacher-forced from `r`, with its own top-20 `own` and its log-probabilities of
/// the reference's top-20 `of_ref`, per position.
fn candidate(r: &OracleFile, own: &[Vec<(u32, f64)>], of_ref: &[Vec<f64>]) -> OracleFile {
    OracleFile {
        teacher_forced: Some(TeacherForced {
            ids: r.greedy_ids.clone(),
            reference_top_ids: r
                .top_logprobs
                .iter()
                .map(|t| t.iter().map(|e| e.0).collect())
                .collect(),
            scores: own
                .iter()
                .zip(of_ref)
                .map(|(top, lp)| PositionScores {
                    top: top.clone(),
                    of_reference_top: lp.clone(),
                })
                .collect(),
        }),
        ..r.clone()
    }
}

fn lps(row: &[(u32, f64)]) -> Vec<f64> {
    row.iter().map(|e| e.1).collect()
}

#[test]
fn identical_runs_give_zero_kl_and_full_agreement() {
    let rows = vec![
        top20(&[(10, 0.5f64.ln()), (11, 0.25f64.ln())]),
        top20(&[(12, -0.1), (13, -2.5)]),
    ];
    let r = reference(&rows);
    let c = candidate(&r, &rows, &rows.iter().map(|x| lps(x)).collect::<Vec<_>>());
    let q = measure(std::slice::from_ref(&r), &[c]).unwrap();
    assert_eq!(q.corpus.kl, 0.0);
    assert_eq!(q.corpus.top1_agreement, 1.0);
    assert_eq!(q.corpus.positions, 2);
    assert_eq!(q.prompts[0].figures, q.corpus);
}

#[test]
fn kl_on_a_hand_computed_pair() {
    // Position 0: the reference has p = (1/2, 1/4) on ids 10, 11 and 1/4 in the rest; the
    // candidate q = (1/4, 1/2), rest 1/4, and its top-1 is 11. KL = 1/2 ln 2 + 1/4 ln(1/2) + 0 =
    // ln 2 / 4. Position 1 identical: KL 0, the same top-1.
    let half = 0.5f64.ln();
    let quarter = 0.25f64.ln();
    let rows = vec![
        top20(&[(10, half), (11, quarter)]),
        top20(&[(12, -0.1), (13, -2.5)]),
    ];
    let r = reference(&rows);
    let swapped = top20(&[(11, half), (10, quarter)]);
    let mut of_ref0 = lps(&rows[0]);
    of_ref0[0] = quarter;
    of_ref0[1] = half;
    let c = candidate(
        &r,
        &[swapped, rows[1].clone()],
        &[of_ref0.clone(), lps(&rows[1])],
    );
    let q = measure(std::slice::from_ref(&r), &[c]).unwrap();
    let want = 2f64.ln() / 4.0;
    assert!((kl_top_k(&lps(&rows[0]), &of_ref0) - want).abs() < 1e-15);
    assert!((q.corpus.kl - want / 2.0).abs() < 1e-15, "{}", q.corpus.kl);
    assert_eq!(q.corpus.top1_agreement, 0.5);
    // A rest below the floor counts as the floor on both sides: nothing from rounding.
    let full = [0.0, -40.0];
    assert_eq!(kl_top_k(&full, &full), 0.0);
    // A candidate not teacher-forced from the reference is refused.
    assert!(measure(std::slice::from_ref(&r), std::slice::from_ref(&r)).is_err());
}

fn write_folder(dir: &Path, file: &OracleFile, manifest: Value) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    let mut doc = json!({"id": file.id, "input_ids": file.input_ids, "greedy_ids": file.greedy_ids,
        "top_logprobs": file.top_logprobs});
    if let Some(tf) = &file.teacher_forced {
        let own: Vec<&Vec<(u32, f64)>> = tf.scores.iter().map(|s| &s.top).collect();
        let of_ref: Vec<Vec<(u32, f64)>> = tf
            .reference_top_ids
            .iter()
            .zip(&tf.scores)
            .map(|(ids, s)| {
                ids.iter()
                    .copied()
                    .zip(s.of_reference_top.iter().copied())
                    .collect()
            })
            .collect();
        doc["teacher_forced"] =
            json!({"ids": tf.ids, "top_logprobs": own, "reference_top_logprobs": of_ref});
    }
    std::fs::write(dir.join(format!("{}.json", file.id)), doc.to_string()).unwrap();
}

fn manifest(model: &str, revision: &str, weights: Option<&str>, from: Option<&str>) -> Value {
    let mut m = json!({"model": model, "revision": revision, "eos_token_ids": [2],
        "new_tokens": 2, "attention_implementation": "eager"});
    if let Some(w) = weights {
        m["weights"] = json!(w);
    }
    if let Some(f) = from {
        m["teacher_forced_from"] = json!({"folder": f, "attention_implementation": "eager"});
    }
    m
}

#[test]
fn writes_the_figures_and_checks_what_it_compares() {
    let tmp = tempfile::tempdir().unwrap();
    let rows = vec![
        top20(&[(10, -0.1), (11, -2.5)]),
        top20(&[(12, -0.2), (13, -2.0)]),
    ];
    let r = reference(&rows);
    let c = candidate(&r, &rows, &rows.iter().map(|x| lps(x)).collect::<Vec<_>>());
    let (a, b) = (
        tmp.path().join("bf16-fp32r"),
        tmp.path().join("fp8-quality"),
    );
    write_folder(&a, &r, manifest("o/m", "r1", None, None));
    write_folder(
        &b,
        &c,
        manifest(
            "o/m-fp8",
            "r2",
            Some("fp8 e4m3 dequantized to bf16"),
            Some("bf16-fp32r"),
        ),
    );
    let options = Options {
        reference: a.clone(),
        candidate: b.clone(),
        out: tmp.path().join("quality-r2.json"),
    };
    derive(&options, "2026-12-10").unwrap();
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&options.out).unwrap()).unwrap();
    assert_eq!(v["corpus"]["top1_agreement"], 1.0);
    assert_eq!(v["corpus"]["kl"], 0.0);
    assert_eq!(v["reference"]["model"], "o/m");
    assert_eq!(v["candidate"]["revision"], "r2");
    assert_eq!(v["prompts"][0]["prompt"], "p");
    assert!(
        derive(&options, "2026-12-10")
            .unwrap_err()
            .contains("never overwritten")
    );
    // A candidate of BF16 weights, or teacher-forced from another folder: refused.
    let (c2, out2) = (tmp.path().join("bf16-again"), tmp.path().join("q2.json"));
    write_folder(&c2, &c, manifest("o/m", "r1", None, Some("bf16-fp32r")));
    let refused = derive(
        &Options {
            reference: a.clone(),
            candidate: c2,
            out: out2.clone(),
        },
        "2026-12-10",
    );
    assert!(refused.unwrap_err().contains("weights"));
    let c3 = tmp.path().join("fp8-from-elsewhere");
    write_folder(
        &c3,
        &c,
        manifest(
            "o/m-fp8",
            "r2",
            Some("fp8 e4m3 dequantized to bf16"),
            Some("other"),
        ),
    );
    let refused = derive(
        &Options {
            reference: a.clone(),
            candidate: c3,
            out: out2.clone(),
        },
        "2026-12-10",
    );
    assert!(refused.unwrap_err().contains("teacher-forced from"));
    assert!(!out2.exists());
    // 0.4.0: the BF16 model with an FP8 KV cache is a candidate too, and the file names its
    // configuration; a reference with a lossy configuration is not a reference.
    let kv8 = tmp.path().join("bf16-kv8-quality");
    let mut m = manifest("o/m", "r1", None, Some("bf16-fp32r"));
    m["kv_cache_dtype"] = json!("fp8");
    write_folder(&kv8, &c, m);
    let out3 = tmp.path().join("quality-r1-kv8.json");
    derive(
        &Options {
            reference: a.clone(),
            candidate: kv8.clone(),
            out: out3.clone(),
        },
        "2026-12-12",
    )
    .unwrap();
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&out3).unwrap()).unwrap();
    assert_eq!(
        (&v["candidate"]["kv_cache_dtype"], &v["candidate"]["gemm_a"]),
        (&json!("fp8"), &json!("bf16"))
    );
    let lossy_reference = derive(
        &Options {
            reference: kv8.clone(),
            candidate: kv8,
            out: tmp.path().join("q4.json"),
        },
        "2026-12-12",
    );
    assert!(
        lossy_reference
            .unwrap_err()
            .contains("BF16 model's reference")
    );
}

#[test]
fn arguments() {
    let a = |l: &[&str]| l.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let o = parse_args(&a(&[
        "--reference",
        "r",
        "--candidate",
        "c",
        "--out",
        "q.json",
    ]))
    .unwrap();
    assert_eq!(o.candidate, Path::new("c"));
    assert!(parse_args(&a(&["--reference", "r", "--out", "q.json"])).is_err());
}
