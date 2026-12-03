//! `cargo xtask oracle-tolerances`: arguments, the date, and an end-to-end derivation on small
//! synthetic oracle folders.

use std::path::Path;

use serde_json::{Value, json};
use xtask::tolerances::{Options, civil_date, derive, parse_args};

fn args(a: &[&str]) -> Vec<String> {
    a.iter().map(|s| s.to_string()).collect()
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
        out: out.clone(),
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
            out: out.clone(),
        },
        "2026-12-02",
    )
    .unwrap_err();
    assert!(err.contains("zero"), "{err}");
    assert!(!out.exists());
}
