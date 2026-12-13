//! `cargo xtask oracle-ablation`: the W8A8 fallback projection named from quality files.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use xtask::ablation::{Options, derive, parse_args};

/// A quality file as `oracle-quality` writes it, with the candidate's `gemm_a` and corpus KL.
fn quality(dir: &Path, name: &str, gemm_a: &str, kl: f64) -> PathBuf {
    let doc = json!({
        "reference": {"folder": "bf16-fp32r", "model": "o/m", "revision": "r1", "weights": "bf16"},
        "candidate": {"folder": format!("r2-{name}-quality"), "model": "o/m-fp8", "revision": "r2",
                      "weights": "fp8 e4m3 dequantized to bf16", "kv_cache_dtype": "bf16",
                      "gemm_a": gemm_a},
        "corpus": {"positions": 10, "top1_agreement": 0.9, "kl": kl},
        "prompts": [],
    });
    let path = dir.join(format!("quality-r2-{name}.json"));
    std::fs::write(&path, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
    path
}

fn set(dir: &Path, kls: [f64; 4]) -> Options {
    let kept = ["qkv", "o", "gate_up", "down"]
        .iter()
        .zip(kls)
        .map(|(p, kl)| quality(dir, &format!("a8-keep-{p}"), &format!("fp8-except-{p}"), kl))
        .collect();
    Options {
        all_fp8: quality(dir, "a8", "fp8", 0.010),
        kept,
        out: dir.join("a8-ablation-r2.json"),
    }
}

#[test]
fn names_the_projection_that_lowers_the_kl_most() {
    let tmp = tempfile::tempdir().unwrap();
    let mut options = set(tmp.path(), [0.008, 0.009, 0.006, 0.007]);
    options.kept.reverse(); // order of the arguments does not matter
    let lines = derive(&options, "2026-12-12").unwrap();
    assert!(lines.contains("named: gate_up"), "{lines}");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&options.out).unwrap()).unwrap();
    assert_eq!(v["named"], "gate_up");
    assert_eq!(v["named_lowers_the_kl"], true);
    assert_eq!(v["kept"][0]["projection"], "qkv");
    assert_eq!(v["kept"][2]["kl_lowered_by"], json!(0.010 - 0.006));
    assert_eq!(v["all_fp8"]["gemm_a"], "fp8");
    assert_eq!(v["kept"][1]["sha256"].as_str().unwrap().len(), 64);
    assert!(
        derive(&options, "2026-12-12")
            .unwrap_err()
            .contains("never overwritten")
    );
}

#[test]
fn refuses_what_it_cannot_compare() {
    let tmp = tempfile::tempdir().unwrap();
    // A tie names nothing.
    let options = set(tmp.path(), [0.008, 0.006, 0.006, 0.007]);
    assert!(
        derive(&options, "d")
            .unwrap_err()
            .contains("no projection named")
    );
    assert!(!options.out.exists());
    // A projection missing, or given twice.
    let mut missing = set(tmp.path(), [0.008, 0.009, 0.006, 0.007]);
    missing.kept.pop();
    assert!(
        derive(&missing, "d")
            .unwrap_err()
            .contains("no run keeps down")
    );
    let mut twice = set(tmp.path(), [0.008, 0.009, 0.006, 0.007]);
    twice.kept[3] = twice.kept[0].clone();
    assert!(derive(&twice, "d").unwrap_err().contains("given twice"));
    // An all-FP8 run that keeps something, and a kept run of another checkpoint.
    let mut wrong = set(tmp.path(), [0.008, 0.009, 0.006, 0.007]);
    wrong.all_fp8 = wrong.kept[0].clone();
    assert!(derive(&wrong, "d").unwrap_err().contains("not fp8"));
    let other = set(tmp.path(), [0.008, 0.009, 0.006, 0.007]);
    let path = &other.kept[1];
    let mut doc: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    doc["candidate"]["revision"] = json!("r9");
    std::fs::write(path, doc.to_string()).unwrap();
    assert!(
        derive(&other, "d")
            .unwrap_err()
            .contains("/candidate/revision differs")
    );
}

#[test]
fn arguments() {
    let a = |l: &[&str]| l.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let o = parse_args(&a(&[
        "--all-fp8",
        "q.json",
        "--kept",
        "k1.json",
        "--kept",
        "k2.json",
        "--out",
        "x.json",
    ]))
    .unwrap();
    assert_eq!(o.kept.len(), 2);
    assert!(parse_args(&a(&["--all-fp8", "q.json", "--out", "x.json"])).is_err());
    assert!(parse_args(&a(&["--all-fp8", "q.json", "--kept"])).is_err());
}
