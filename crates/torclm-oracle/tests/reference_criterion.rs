//! The references' own sensitivity criterion (0.6.0) on synthetic oracle files.

use torclm_oracle::sensitivity::{
    CRITERION_MARGIN, CRITERION_TOP1, apply_reference_criterion, measure,
};
use torclm_oracle::{OracleFile, PositionScores, TeacherForced, Tolerances};

/// A top-20 list: the given head, then ids far below it.
fn top20(head: &[(u32, f64)]) -> Vec<(u32, f64)> {
    let mut top = head.to_vec();
    let mut id = 1000;
    while top.len() < 20 {
        top.push((id, -20.0 - f64::from(id)));
        id += 1;
    }
    top
}

/// A reference prompt: position `i` has top-1 `ids[i]` at -0.5 and a top-2 `gaps[i]` below.
fn reference(prompt: &str, ids: &[u32], gaps: &[f64]) -> OracleFile {
    OracleFile {
        id: prompt.into(),
        input_ids: vec![7, 8],
        greedy_ids: ids.to_vec(),
        top_logprobs: ids
            .iter()
            .zip(gaps)
            .map(|(&id, &gap)| top20(&[(id, -0.5), (500 + id, -0.5 - gap)]))
            .collect(),
        teacher_forced: None,
    }
}

/// Another reference teacher-forced from `r`: its log-probabilities of `r`'s top ids shifted by
/// `shift` at the top-1, and its own top list `r`'s unless `swap` puts the top-2 first.
fn forced(r: &OracleFile, shift: f64, swap: Option<usize>) -> OracleFile {
    let scores = r
        .top_logprobs
        .iter()
        .enumerate()
        .map(|(pos, top)| {
            let mut own = top.clone();
            if swap == Some(pos) {
                own.swap(0, 1);
                own[0].1 = top[0].1;
                own[1].1 = top[0].1 - 0.01;
            }
            let mut of_ref: Vec<f64> = top.iter().map(|e| e.1).collect();
            of_ref[0] += shift;
            PositionScores {
                top: own,
                of_reference_top: of_ref,
            }
        })
        .collect();
    OracleFile {
        teacher_forced: Some(TeacherForced {
            ids: r.greedy_ids.clone(),
            reference_top_ids: r
                .top_logprobs
                .iter()
                .map(|t| t.iter().map(|e| e.0).collect())
                .collect(),
            scores,
        }),
        ..r.clone()
    }
}

fn tolerances() -> Tolerances {
    Tolerances {
        delta: 1.0,
        epsilon: 10.0,
        epsilon_mean: 10.0,
        epsilon_nll: 10.0,
        epsilon_nll_corpus: 10.0,
    }
}

#[test]
fn near_ties_and_disagreements_are_sensitive() {
    let refs = vec![
        reference("a-calm", &[1, 2], &[3.0, 3.0]),
        reference("b-near-tie", &[1, 2], &[3.0, 0.2]),
        reference("c-split", &[1, 2], &[3.0, 3.0]),
    ];
    // The second shifts the top-1 by 0.3 on every prompt: the widest gap. On c it ranks the
    // top-2 first at position 1.
    let second: Vec<OracleFile> = refs
        .iter()
        .map(|r| forced(r, 0.3, (r.id == "c-split").then_some(1)))
        .collect();
    let third: Vec<OracleFile> = refs.iter().map(|r| forced(r, -0.1, None)).collect();
    let nudged: Vec<OracleFile> = refs.iter().map(|r| forced(r, 0.0, None)).collect();
    let mut s = measure(&refs, &nudged, &tolerances()).unwrap();
    assert!(
        s.prompts.iter().all(|p| !p.sensitive),
        "no nudge moved anything"
    );
    let widest = apply_reference_criterion(&mut s, &refs, &[&second, &third]).unwrap();
    // The widest pair is second against third: 0.3 - (-0.1).
    assert!((widest - 0.4).abs() < 1e-12, "{widest}");
    let by = |i: usize| s.prompts[i].by.clone();
    assert!(!s.prompts[0].sensitive, "{:?}", s.prompts[0]);
    assert!(s.prompts[1].sensitive);
    assert_eq!(by(1), vec![CRITERION_MARGIN.to_string()]);
    assert_eq!(
        s.prompts[1].references.as_ref().unwrap().margin_below_at,
        vec![1]
    );
    assert!(s.prompts[2].sensitive);
    // The swapped list's own margin (0.01) is below the gap too.
    assert_eq!(
        by(2),
        vec![CRITERION_TOP1.to_string(), CRITERION_MARGIN.to_string()]
    );
    assert_eq!(
        s.prompts[2].references.as_ref().unwrap().top1_differs_at,
        vec![1]
    );
    assert_eq!(s.reference_criterion.as_ref().unwrap().widest_gap, widest);
}

#[test]
fn the_criterion_needs_other_references() {
    let refs = vec![reference("a", &[1], &[3.0])];
    let nudged: Vec<OracleFile> = refs.iter().map(|r| forced(r, 0.0, None)).collect();
    let mut s = measure(&refs, &nudged, &tolerances()).unwrap();
    assert!(apply_reference_criterion(&mut s, &refs, &[]).is_err());
    let not_forced = refs.clone();
    assert!(apply_reference_criterion(&mut s, &refs, &[&not_forced]).is_err());
}

#[test]
fn files_without_the_criterion_keep_their_shape() {
    let refs = vec![reference("a", &[1], &[3.0])];
    let nudged: Vec<OracleFile> = refs.iter().map(|r| forced(r, 0.0, None)).collect();
    let s = measure(&refs, &nudged, &tolerances()).unwrap();
    let text = serde_json::to_string(&s).unwrap();
    assert!(!text.contains("reference_criterion") && !text.contains("\"references\""));
}
