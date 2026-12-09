//! The comparison rule on synthetic oracle files, and the committed oracles read as data.

use std::path::PathBuf;

use torclm_oracle::{
    FreeRun, OracleError, OracleFile, PositionScores, Spread, TeacherForced, TeacherForcedFailure,
    Tolerances, corpus_nll, corpus_nll_diff, free_run, read_dir, read_tolerances_for, spread,
    teacher_forced, tolerances,
};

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

/// A reference whose position `i` has the top-1 `ids[i]` and a top-2 `gaps[i]` below it.
fn reference(ids: &[u32], gaps: &[f64], extra: &[(usize, (u32, f64))]) -> OracleFile {
    let top_logprobs = ids
        .iter()
        .zip(gaps)
        .enumerate()
        .map(|(i, (&id, &gap))| {
            let mut head = vec![(id, -0.5), (500 + id, -0.5 - gap)];
            head.extend(extra.iter().filter(|e| e.0 == i).map(|e| e.1));
            top20(&head)
        })
        .collect();
    OracleFile {
        id: "synthetic".into(),
        input_ids: vec![7, 8],
        greedy_ids: ids.to_vec(),
        top_logprobs,
        teacher_forced: None,
    }
}

#[test]
fn near_tie_exempts_and_stops_free_run() {
    let r = reference(&[1, 2, 3], &[1.0, 0.05, 1.0], &[(1, (9, -0.52))]);
    assert_eq!(
        free_run(&r, &[1, 9, 4], 0.1),
        FreeRun::Pass {
            compared: 1,
            near_tie_at: Some(1)
        }
    );
    // An id outside the tied set at the near-tie is a failure.
    assert_eq!(
        free_run(&r, &[1, 77, 4], 0.1),
        FreeRun::Fail {
            position: 1,
            expected: 2,
            got: 77
        }
    );
    // At the near-tie the candidate picks the reference's own id: the comparison goes on.
    assert_eq!(
        free_run(&r, &[1, 2, 3], 0.1),
        FreeRun::Pass {
            compared: 3,
            near_tie_at: None
        }
    );
    assert_eq!(
        free_run(&r, &[1, 2, 4], 0.1),
        FreeRun::Fail {
            position: 2,
            expected: 3,
            got: 4
        }
    );
    // No near-tie: the whole run is compared.
    assert_eq!(
        free_run(&r, &[1, 2, 3], 0.01),
        FreeRun::Pass {
            compared: 3,
            near_tie_at: None
        }
    );
}

#[test]
fn free_run_fails_at_first_difference() {
    let r = reference(&[1, 2, 3], &[1.0, 1.0, 1.0], &[]);
    assert_eq!(
        free_run(&r, &[1, 5, 3], 0.1),
        FreeRun::Fail {
            position: 1,
            expected: 2,
            got: 5
        }
    );
}

#[test]
fn free_run_length_mismatch_is_not_a_pass() {
    let r = reference(&[1, 2, 3], &[1.0, 1.0, 1.0], &[]);
    assert_eq!(
        free_run(&r, &[1, 2], 0.1),
        FreeRun::LengthMismatch {
            expected: 3,
            got: 2
        }
    );
    assert_eq!(
        free_run(&r, &[1, 2, 3, 4], 0.1),
        FreeRun::LengthMismatch {
            expected: 3,
            got: 4
        }
    );
}

fn tol(epsilon: f64) -> Tolerances {
    Tolerances {
        delta: 0.1,
        epsilon,
        epsilon_mean: 10.0,
        epsilon_nll: 10.0,
        epsilon_nll_corpus: 10.0,
    }
}

/// One position: reference top `[(10, -0.1), (11, -2.5)]`.
fn one_position() -> OracleFile {
    let mut r = reference(&[10], &[1.0], &[]);
    r.top_logprobs = vec![top20(&[(10, -0.1), (11, -2.5)])];
    r
}

/// A candidate with the given own top list; its log-probabilities of the reference's top-20 equal
/// the reference's (see `one_position`) except the first, `of_ref0`.
fn candidate(top: &[(u32, f64)], of_ref0: f64) -> PositionScores {
    let mut of_reference_top: Vec<f64> =
        one_position().top_logprobs[0].iter().map(|t| t.1).collect();
    of_reference_top[0] = of_ref0;
    PositionScores {
        top: top20(top),
        of_reference_top,
    }
}

#[test]
fn teacher_forced_checks_each_clause() {
    let r = one_position();

    // (a): the candidate's top-1 is 11, not 10, and there is no near-tie.
    let wrong_top1 = candidate(&[(11, -0.2), (10, -0.3)], -0.3);
    assert!(matches!(
        teacher_forced(&r, &[wrong_top1], &tol(0.25)),
        Err(TeacherForcedFailure::Top1 { position: 0, .. })
    ));

    // (c): the same top-1 but 0.3 away from the reference's log-probability.
    let off = candidate(&[(10, -0.4), (11, -2.0)], -0.4);
    match teacher_forced(&r, &[off], &tol(0.25)) {
        Err(TeacherForcedFailure::Top1Logprob {
            position: 0, diff, ..
        }) => assert!((diff - 0.3).abs() < 1e-12, "{diff}"),
        other => panic!("{other:?}"),
    }

    // Within ε: passes, and the report carries the measured difference.
    let near = candidate(&[(10, -0.2), (11, -2.0)], -0.2);
    let report = teacher_forced(&r, &[near], &tol(0.25)).unwrap();
    assert!((report.max_top1 - 0.1).abs() < 1e-12);
    assert!(report.near_ties.is_empty());
}

#[test]
fn teacher_forced_clause_b_needs_the_reference_top1_in_the_candidates_top() {
    // Near-tie (gap 0.05 < δ): the candidate's top-1 11 is allowed, but it dropped 10 from its top-20.
    let mut r = one_position();
    r.top_logprobs = vec![top20(&[(10, -0.1), (11, -0.15)])];
    let mut c = candidate(&[(11, -0.1)], -0.1);
    c.top.retain(|&(id, _)| id != 10);
    assert!(matches!(
        teacher_forced(&r, &[c], &tol(1.0)),
        Err(TeacherForcedFailure::Membership { position: 0, .. })
    ));
}

#[test]
fn teacher_forced_near_tie_accepts_the_tied_top1() {
    // The reference's gap is 0.05 < δ and 11 is inside the tied set.
    let mut r = one_position();
    r.top_logprobs = vec![top20(&[(10, -0.1), (11, -0.15)])];
    let c = candidate(&[(11, -0.1), (10, -0.12)], -0.12);
    let report = teacher_forced(&r, &[c], &tol(0.25)).unwrap();
    assert_eq!(report.near_ties, vec![0]);
}

#[test]
fn teacher_forced_clauses_d_and_e_are_per_prompt() {
    let r = one_position();
    let c = candidate(&[(10, -0.1), (11, -2.5)], -0.1);
    // Mean over the 20 ids: one id is 0.5 away, so the mean is 0.025.
    let c = PositionScores {
        of_reference_top: [vec![-0.1, -2.0], c.of_reference_top[2..].to_vec()].concat(),
        ..c
    };
    let strict = Tolerances {
        epsilon_mean: 0.001,
        ..tol(0.25)
    };
    assert!(matches!(
        teacher_forced(&r, std::slice::from_ref(&c), &strict),
        Err(TeacherForcedFailure::MeanAbs { .. })
    ));
    let nll = Tolerances {
        epsilon_nll: 0.0,
        ..tol(0.25)
    };
    let off = candidate(&[(10, -0.15), (11, -2.5)], -0.15);
    assert!(matches!(
        teacher_forced(&r, &[off], &nll),
        Err(TeacherForcedFailure::Nll { .. })
    ));
}

#[test]
fn tolerances_are_twice_the_spread() {
    // ε_nll_corpus is twice the standard error, not twice the (possibly cancelled) corpus value.
    let t = tolerances(&Spread {
        gap_shift: 0.0625,
        top1: 0.125,
        mean_abs: 0.01,
        nll: 0.003,
        nll_corpus: 0.0001,
        nll_corpus_standard_error: 0.004,
    })
    .unwrap();
    assert_eq!(
        t,
        Tolerances {
            delta: 0.125,
            epsilon: 0.25,
            epsilon_mean: 0.02,
            epsilon_nll: 0.006,
            epsilon_nll_corpus: 0.008
        }
    );
}

#[test]
fn zero_spread_is_refused() {
    let err = tolerances(&Spread {
        gap_shift: 0.0625,
        top1: 0.0,
        mean_abs: 0.01,
        nll: 0.003,
        nll_corpus: 0.004,
        nll_corpus_standard_error: 0.002,
    })
    .unwrap_err();
    assert!(matches!(err, OracleError::ZeroSpread { metric } if metric == "top1"));
}

#[test]
fn spread_measures_the_second_against_the_first() {
    let first = reference(&[10, 11], &[0.5, 0.5], &[]);
    let mut second = first.clone();
    // Position 0: top-1 moves by 0.1, top-2 by 0.02 (gap shift 0.08). Position 1: top-1 by 0.04.
    // Both are uncertain positions (gap 0.5 < 1).
    let mut p0 = vec![-3.0; 20];
    p0[0] = -0.6;
    p0[1] = -1.02;
    let mut p1 = vec![-3.0; 20];
    p1[0] = -0.54;
    p1[1] = -1.04;
    second.teacher_forced = Some(TeacherForced {
        ids: vec![10, 11],
        reference_top_ids: first
            .top_logprobs
            .iter()
            .map(|t| t.iter().map(|e| e.0).collect())
            .collect(),
        scores: vec![
            PositionScores {
                top: first.top_logprobs[0].clone(),
                of_reference_top: p0,
            },
            PositionScores {
                top: first.top_logprobs[1].clone(),
                of_reference_top: p1,
            },
        ],
    });
    let s = spread(&[first], &[second]).unwrap();
    assert!((s.gap_shift - 0.08).abs() < 1e-12, "{s:?}");
    assert!((s.top1 - 0.1).abs() < 1e-12, "{s:?}");
    assert!(s.mean_abs > 0.0 && s.nll > 0.0);
}

fn committed(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../oracles/qwen3-8b")
        .join(name)
}

#[test]
fn reads_the_committed_oracles() {
    let (manifest, files) =
        read_dir(&committed("b968826d9c46dd6066d109eabc6255188de91218")).unwrap();
    assert_eq!(files.len(), 8);
    assert_eq!(manifest.eos_token_ids, vec![151643, 151645]);
    assert_eq!(manifest.attention, "eager");
    assert_eq!(manifest.new_tokens, 64);
    let one = &files[0];
    assert_eq!(one.id, "01-one-line");
    assert_eq!((one.input_ids.len(), one.greedy_ids.len()), (19, 11));
    assert!(one.teacher_forced.is_none());
    let long = &files[1];
    assert_eq!(long.id, "02-long-text");
    let top = &long.top_logprobs[54];
    assert_eq!((top[0].0, top[1].0), (1033, 56287));
    assert_eq!(top[0].1 - top[1].1, 0.0);
    // The oracle's own greedy run passes the free-run rule against itself.
    for f in &files {
        assert!(matches!(
            free_run(f, &f.greedy_ids, 0.0625),
            FreeRun::Pass { .. }
        ));
    }
}

#[test]
fn confident_positions_and_the_implausible_tail_do_not_count() {
    // One confident position (gap 3.0 >= 1): its gap moves by 0.75, which must not count; the
    // ids below -10 move by 5, which must not count either.
    let first = reference(&[10], &[3.0], &[]);
    let mut second = first.clone();
    let mut of_ref: Vec<f64> = first.top_logprobs[0].iter().map(|t| t.1).collect();
    of_ref[1] -= 0.75;
    for lp in of_ref.iter_mut().skip(2) {
        *lp -= 5.0;
    }
    second.teacher_forced = Some(TeacherForced {
        ids: vec![10],
        reference_top_ids: vec![first.top_logprobs[0].iter().map(|e| e.0).collect()],
        scores: vec![PositionScores {
            top: first.top_logprobs[0].clone(),
            of_reference_top: of_ref,
        }],
    });
    let s = spread(&[first], &[second]).unwrap();
    assert_eq!(s.gap_shift, 0.0);
    // Plausible ids are the top-1 (-0.5) and the top-2 (-3.5): only the top-2 moved, by 0.75.
    assert!((s.mean_abs - 0.375).abs() < 1e-12, "{s:?}");
}

#[test]
fn the_committed_second_reference_and_tolerances_hold_together() {
    let rev = "b968826d9c46dd6066d109eabc6255188de91218";
    let (first_manifest, first) = read_dir(&committed(rev)).unwrap();
    let (manifest, second) = read_dir(&committed(&format!("{rev}-sdpa"))).unwrap();
    assert_eq!(manifest.attention, "sdpa");
    let measured = spread(&first, &second).unwrap();
    let derived = tolerances(&measured).unwrap();
    // The committed file is what this data derives: nothing was edited by hand.
    // The 2 December file's corpus limit was twice the corpus difference; every other value is
    // what this data derives.
    let old = read_tolerances_for(
        &committed("tolerances-b968826d.json"),
        &committed(rev),
        &first_manifest,
        &first,
    )
    .unwrap();
    assert_eq!(old.epsilon_nll_corpus, 2.0 * measured.nll_corpus);
    assert_eq!(
        torclm_oracle::Tolerances {
            epsilon_nll_corpus: derived.epsilon_nll_corpus,
            ..old
        },
        derived
    );
    let written = read_tolerances_for(
        &committed("tolerances-b968826d-v2.json"),
        &committed(rev),
        &first_manifest,
        &first,
    )
    .unwrap();
    assert_eq!(written, derived);
    for (r, s) in first.iter().zip(&second) {
        assert!(matches!(
            free_run(r, &s.greedy_ids, written.delta),
            FreeRun::Pass { .. }
        ));
        let scores = &s.teacher_forced.as_ref().unwrap().scores;
        teacher_forced(r, scores, &written).unwrap();
    }
    let scores: Vec<&[PositionScores]> = second
        .iter()
        .map(|s| s.teacher_forced.as_ref().unwrap().scores.as_slice())
        .collect();
    corpus_nll(&first, &scores, &written).unwrap();
}

#[test]
fn corpus_nll_pools_all_positions() {
    // Two prompts of 1 and 3 positions; the candidate is 0.4 worse at the first, 0.0 elsewhere:
    // pooled over 4 positions that is 0.1 (per-prompt means would give 0.4 and 0.0).
    let a = reference(&[10], &[2.0], &[]);
    let b = reference(&[10, 11, 12], &[2.0, 2.0, 2.0], &[]);
    let same = |f: &OracleFile, first: f64| -> Vec<PositionScores> {
        f.top_logprobs
            .iter()
            .enumerate()
            .map(|(i, top)| {
                let mut of_reference_top: Vec<f64> = top.iter().map(|t| t.1).collect();
                if i == 0 {
                    of_reference_top[0] += first;
                }
                PositionScores {
                    top: top.clone(),
                    of_reference_top,
                }
            })
            .collect()
    };
    let (ca, cb) = (same(&a, -0.4), same(&b, 0.0));
    let files = [a, b];
    let scores: Vec<&[PositionScores]> = vec![&ca, &cb];
    assert!((corpus_nll_diff(&files, &scores) - 0.1).abs() < 1e-12);
    let tight = Tolerances {
        epsilon_nll_corpus: 0.05,
        ..tol(1.0)
    };
    assert!(matches!(
        corpus_nll(&files, &scores, &tight),
        Err(TeacherForcedFailure::NllCorpus { .. })
    ));
    let loose = Tolerances {
        epsilon_nll_corpus: 0.1001,
        ..tight
    };
    assert!(corpus_nll(&files, &scores, &loose).is_ok());
}

#[test]
fn the_corpus_standard_error_does_not_cancel() {
    // Two prompts of 2 positions: the candidate is 0.3 worse over the first prompt and 0.3
    // better over the second. The corpus difference cancels to 0; its standard error is
    // sqrt(0.3² + 0.3²) / 4.
    let a = reference(&[10, 11], &[2.0, 2.0], &[]);
    let b = reference(&[12, 13], &[2.0, 2.0], &[]);
    let shifted = |f: &OracleFile, by: f64| -> Vec<PositionScores> {
        f.top_logprobs
            .iter()
            .enumerate()
            .map(|(i, top)| {
                let mut of_reference_top: Vec<f64> = top.iter().map(|t| t.1).collect();
                if i == 0 {
                    of_reference_top[0] += by;
                }
                PositionScores {
                    top: top.clone(),
                    of_reference_top,
                }
            })
            .collect()
    };
    let (ca, cb) = (shifted(&a, -0.3), shifted(&b, 0.3));
    let files = [a, b];
    let scores: Vec<&[PositionScores]> = vec![&ca, &cb];
    assert!(corpus_nll_diff(&files, &scores).abs() < 1e-12);
    let se = torclm_oracle::corpus_nll_standard_error(&files, &scores);
    assert!((se - (0.18f64).sqrt() / 4.0).abs() < 1e-12, "{se}");
}

#[test]
fn the_standard_error_between_two_candidates_pairs_them_directly() {
    // Against the same reference: `a` is 0.3 worse on prompt one, `b` 0.1 better on prompt two.
    // Between them (NLL of `b` minus `a`), S = (-0.3, -0.1) over 4 positions; a candidate
    // against itself gives zero.
    let r1 = reference(&[10, 11], &[2.0, 2.0], &[]);
    let r2 = reference(&[12, 13], &[2.0, 2.0], &[]);
    let shifted = |f: &OracleFile, by: f64| -> Vec<PositionScores> {
        f.top_logprobs
            .iter()
            .enumerate()
            .map(|(i, top)| {
                let mut of_reference_top: Vec<f64> = top.iter().map(|t| t.1).collect();
                if i == 0 {
                    of_reference_top[0] += by;
                }
                PositionScores {
                    top: top.clone(),
                    of_reference_top,
                }
            })
            .collect()
    };
    let (a1, a2) = (shifted(&r1, -0.3), shifted(&r2, 0.0));
    let (b1, b2) = (shifted(&r1, 0.0), shifted(&r2, 0.1));
    let files = [r1, r2];
    let a: Vec<&[PositionScores]> = vec![&a1, &a2];
    let b: Vec<&[PositionScores]> = vec![&b1, &b2];
    let se = torclm_oracle::corpus_nll_standard_error_between(&files, &a, &b);
    assert!((se - (0.1f64).sqrt() / 4.0).abs() < 1e-12, "{se}");
    assert_eq!(
        torclm_oracle::corpus_nll_standard_error_between(&files, &a, &a),
        0.0
    );
    // The pair (reference, candidate) is the one-candidate form.
    let exact: Vec<Vec<PositionScores>> = files.iter().map(|f| shifted(f, 0.0)).collect();
    let exact: Vec<&[PositionScores]> = exact.iter().map(Vec::as_slice).collect();
    let one = torclm_oracle::corpus_nll_standard_error(&files, &a);
    let between = torclm_oracle::corpus_nll_standard_error_between(&files, &exact, &a);
    assert!((one - between).abs() < 1e-15);
}

#[test]
fn corpus_nll_refuses_a_candidate_of_another_shape() {
    let r = reference(&[10, 11], &[2.0, 2.0], &[]);
    let full: Vec<PositionScores> = r
        .top_logprobs
        .iter()
        .map(|top| PositionScores {
            top: top.clone(),
            of_reference_top: top.iter().map(|t| t.1).collect(),
        })
        .collect();
    let files = [r];
    let shape_of = |scores: &[&[PositionScores]]| match corpus_nll(&files, scores, &tol(1.0)) {
        Err(TeacherForcedFailure::Shape {
            what,
            expected,
            got,
        }) => (what, expected, got),
        other => panic!("expected a Shape refusal, got {other:?}"),
    };
    // Another number of prompts, of positions, of log-probabilities at one position: each is
    // named, and none panics.
    assert_eq!(shape_of(&[]), ("prompts".to_string(), 1, 0));
    assert_eq!(
        shape_of(&[&full[..1]]),
        ("positions of synthetic".to_string(), 2, 1)
    );
    let mut short = full.clone();
    short[1].of_reference_top.pop();
    let (what, expected, got) = shape_of(&[&short]);
    assert!(what.contains("position 1"), "{what}");
    assert_eq!((expected, got), (20, 19));
    assert!(corpus_nll(&files, &[&full], &tol(1.0)).is_ok());
}

#[test]
fn corpus_nll_refuses_an_empty_corpus() {
    assert_eq!(
        corpus_nll(&[], &[], &tol(1.0)),
        Err(TeacherForcedFailure::NoPositions)
    );
    let empty = reference(&[], &[], &[]);
    assert_eq!(
        corpus_nll(&[empty], &[&[]], &tol(1.0)),
        Err(TeacherForcedFailure::NoPositions)
    );
}

#[test]
fn teacher_forced_refuses_no_positions_and_fails_on_nan() {
    let empty = reference(&[], &[], &[]);
    assert_eq!(
        teacher_forced(&empty, &[], &tol(1.0)),
        Err(TeacherForcedFailure::NoPositions)
    );
    // A NaN log-probability of the reference's top-1 fails clause (c); NaN in a limit too.
    let r = one_position();
    let nan = candidate(&[(10, -0.1), (11, -2.5)], f64::NAN);
    assert!(matches!(
        teacher_forced(&r, std::slice::from_ref(&nan), &tol(1.0)),
        Err(TeacherForcedFailure::Top1Logprob { .. })
    ));
    let good = candidate(&[(10, -0.1), (11, -2.5)], -0.1);
    let nan_limit = Tolerances {
        epsilon_mean: f64::NAN,
        ..tol(1.0)
    };
    assert!(matches!(
        teacher_forced(&r, std::slice::from_ref(&good), &nan_limit),
        Err(TeacherForcedFailure::MeanAbs { .. })
    ));
    let nan_corpus = Tolerances {
        epsilon_nll_corpus: f64::NAN,
        ..tol(1.0)
    };
    assert!(matches!(
        corpus_nll(
            std::slice::from_ref(&r),
            &[std::slice::from_ref(&good)],
            &nan_corpus
        ),
        Err(TeacherForcedFailure::NllCorpus { .. })
    ));
}

#[test]
fn tolerances_are_tied_to_their_oracle_folder() {
    let name = "b968826d9c46dd6066d109eabc6255188de91218";
    let dir = committed(name);
    let file = committed("tolerances-b968826d.json");
    let (manifest, files) = read_dir(&dir).unwrap();
    read_tolerances_for(&file, &dir, &manifest, &files).unwrap();

    let refused = |dir: &std::path::Path, m: &torclm_oracle::Manifest, f: &[OracleFile]| {
        match read_tolerances_for(&file, dir, m, f) {
            Err(OracleError::Inconsistent(msg)) => msg,
            other => panic!("expected a refusal, got {other:?}"),
        }
    };
    // Another folder (the second reference), another revision, a missing or renamed prompt.
    let sdpa = committed(&format!("{name}-sdpa"));
    let (sdpa_manifest, sdpa_files) = read_dir(&sdpa).unwrap();
    assert!(refused(&sdpa, &sdpa_manifest, &sdpa_files).contains("oracle folder"));
    let mut other = manifest.clone();
    other.revision = "0".repeat(40);
    assert!(refused(&dir, &other, &files).contains("revision"));
    assert!(refused(&dir, &manifest, &files[..7]).contains("prompts"));
    let mut renamed = files.clone();
    renamed[0].id = "01-other".into();
    assert!(refused(&dir, &manifest, &renamed).contains("prompts"));
}

#[test]
fn tolerances_with_other_thresholds_than_the_code_are_refused() {
    let name = "b968826d9c46dd6066d109eabc6255188de91218";
    let dir = committed(name);
    let (manifest, files) = read_dir(&dir).unwrap();
    let text = std::fs::read_to_string(committed("tolerances-b968826d.json")).unwrap();
    let scratch = tempfile::tempdir().unwrap();
    for (key, shifted) in [("uncertain_gap", 2.0), ("plausible_logprob", -20.0)] {
        let mut doc: serde_json::Value = serde_json::from_str(&text).unwrap();
        doc[key] = serde_json::json!(shifted);
        let path = scratch.path().join(format!("{key}.json"));
        std::fs::write(&path, doc.to_string()).unwrap();
        match read_tolerances_for(&path, &dir, &manifest, &files) {
            Err(OracleError::Inconsistent(msg)) => assert!(msg.contains(key), "{msg}"),
            other => panic!("expected a refusal for {key}, got {other:?}"),
        }
    }
}
