use super::*;

fn observe(cases: &[AccumulationCase], model: Accumulation) -> Vec<f32> {
    cases.iter().flat_map(|c| c.predict(model)).collect()
}

/// Every model of the references, observed as the GPU would return it, is recognised as itself
/// and as nothing else: the cases tell each pair apart. A model outside the family is refused,
/// and `diagnose` names it.
#[test]
fn classify_recognises_each_model() {
    let cases = cases();
    let candidates = Accumulation::candidates();
    assert_eq!(candidates.len(), 2 + 23 + 32);
    for model in &candidates {
        let observed = observe(&cases, *model);
        assert_eq!(classify(&cases, &observed), Ok(*model), "{model}");
    }
    // What the GB10's FP8 MMA does (0.4.0 K5a) is `truncated:26`, and `diagnose` finds it as one
    // model of its family, and only it.
    let gb10 = Accumulation::Truncated { bits: 26 };
    let observed = observe(&cases, gb10);
    assert_eq!(diagnose(&cases, &observed), vec![gb10.model().name()]);
    // The BF16 MMA's model (terms truncated to 26 bits below the largest term, blocks of 8, the
    // sum truncated): none of the references' models.
    let other = Model::Aligned {
        block: 8,
        kept: Some(26),
        truncate: true,
        by_operands: false,
    };
    let observed: Vec<f32> = cases.iter().flat_map(|c| c.predict_with(other)).collect();
    let err = classify(&cases, &observed).unwrap_err();
    assert!(err.starts_with("no model of the references"), "{err}");
    assert!(diagnose(&cases, &observed).contains(&other.name()));
    // One output off by one unit in the last place is enough to refuse the model.
    let mut nudged = observe(&cases, Accumulation::Wider);
    nudged[5] = f32::from_bits(nudged[5].to_bits() + 1);
    assert!(classify(&cases, &nudged).is_err());
    assert_eq!(fit(&cases, &nudged, Accumulation::Wider).mismatches, 1);
    assert!(classify(&cases, &nudged[1..]).is_err());
}

#[test]
fn oracle_names_are_w8a8s() {
    assert_eq!(Accumulation::Wider.oracle_name(), "wider");
    assert_eq!(Accumulation::Fp32Rn.oracle_name(), "fp32-rn");
    assert_eq!(
        Accumulation::Narrower { kept_bits: 10 }.to_string(),
        "narrower:10"
    );
    assert_eq!(
        Accumulation::Truncated { bits: 26 }.to_string(),
        "truncated:26"
    );
}

/// The models on hand-worked outputs, as `oracle/w8a8.py`'s `_mma` computes them.
#[test]
fn models_match_hand_worked_sums() {
    let cases = cases();
    let ladder = &cases[0];
    for (kept_bits, row) in [(1u32, 0usize), (2, 0), (12, 10), (12, 11), (17, 15)] {
        // Column 0, row r: 2^8 + 2^(7 - r), a gap of r + 1 bits, kept when r + 1 <= b - 1.
        let got = ladder.predict(Accumulation::Narrower { kept_bits })[row * COLS];
        let small = 2f32.powi(7 - row as i32);
        let want = if row as u32 + 1 < kept_bits {
            256.0 + small
        } else {
            256.0
        };
        assert_eq!(got, want, "narrower:{kept_bits} row {row}");
    }
    // Column 1, rows 14 and 15: 2^16 + 2^-7 (a gap of 23 bits, FP32 holds it) and 2^16 + 2^-8
    // (a gap of 24, a tie, to even: 2^16).
    let wider = ladder.predict(Accumulation::Wider);
    assert_eq!(wider[14 * COLS + 1], 65536.0 + 2f32.powi(-7));
    assert_eq!(wider[15 * COLS + 1], 65536.0);
    let narrow = ladder.predict(Accumulation::Narrower { kept_bits: 23 });
    assert_eq!(narrow[14 * COLS + 1], 65536.0);
    // 2^8 · 2^8 then 31 products 2 · 2^-9 = 2^-8 (row 1, column 3): half an FP32 step at 2^16
    // each. One at a time, every sum is a tie that rounds back to 2^16; the exact sum
    // 2^16 + 31 · 2^-8 rounds to 2^16 + 16 · 2^-7.
    let many = &cases[2];
    let i = COLS + 3;
    assert_eq!(many.predict(Accumulation::Fp32Rn)[i], 65536.0);
    assert_eq!(
        many.predict(Accumulation::Wider)[i],
        65536.0 + 16.0 * 2f32.powi(-7)
    );
    // 2^16 + 1.5 · 2^-7 (ladder with a negative small term, row 13, column 4, where B's -1 makes
    // it positive): halfway between two FP32 values. `wider` and `fp32-rn` round the tie to even,
    // 2^16 + 2^-6; `truncated:26` keeps the term (a quantum of 2^-9) and truncates the sum to
    // 2^16 + 2^-7. The GB10 gives the latter.
    let i = 13 * COLS + 4;
    assert_eq!(
        cases[1].predict(Accumulation::Wider)[i],
        65536.0 + 2f32.powi(-6)
    );
    assert_eq!(
        cases[1].predict(Accumulation::Fp32Rn)[i],
        65536.0 + 2f32.powi(-6)
    );
    assert_eq!(
        cases[1].predict(Accumulation::Truncated { bits: 26 })[i],
        65536.0 + 2f32.powi(-7)
    );
    // A negative term truncated toward zero: 2^8 - 1.5 · 2^5 (ladder, row 1, column 0) is 208
    // with 5 bits kept (a quantum of 2^4); with 4 (a quantum of 2^5), -48 truncates to -32, not
    // -64, giving 224; with 3 (2^6), to 0.
    for (kept_bits, want) in [(5, 208.0), (4, 224.0), (3, 256.0)] {
        let got = cases[1].predict(Accumulation::Narrower { kept_bits })[COLS];
        assert_eq!(got, want, "narrower:{kept_bits}");
    }
}

/// The exact-input case is exact under every model that keeps 11 bits or more, and its two
/// planted faults (the last MMA skipped, `C` ignored) change outputs.
#[test]
fn exact_case_is_exact_from_11_bits() {
    let case = exact_case();
    let exact: Vec<f32> = case.exact(4, true).iter().map(|&x| x as f32).collect();
    assert!(
        case.exact(4, true)
            .iter()
            .all(|x| x.abs() < 2048.0 && x.fract() == 0.0)
    );
    for model in Accumulation::candidates() {
        let keeps = match model {
            Accumulation::Narrower { kept_bits } => kept_bits >= 11,
            // The alignment is at most one bit below the largest term's: one more bit.
            Accumulation::Truncated { bits } => bits >= 12,
            Accumulation::Wider | Accumulation::Fp32Rn => true,
        };
        if keeps {
            assert_eq!(case.predict(model), exact, "{model}");
        }
    }
    let exact64 = case.exact(4, true);
    assert_ne!(case.exact(3, true), exact64);
    assert_ne!(case.exact(4, false), exact64);
}

/// The cases hold no NaN code, and every model of `diagnose`'s family runs on them with exact
/// float64 sums (`exact_sum` would panic otherwise).
#[test]
fn cases_are_well_formed() {
    let cases = cases();
    assert_eq!(cases.len(), 14);
    for case in cases.iter().chain([&exact_case()]) {
        let k = case.k();
        assert_eq!(
            (case.a.len(), case.b.len(), case.c.len()),
            (ROWS * k, COLS * k, OUTPUTS)
        );
        assert!(
            case.a
                .iter()
                .chain(&case.b)
                .all(|&b| e4m3_to_f32(b).is_some())
        );
        assert!(case.c.iter().all(|&c| {
            let scaled = f64::from(c) * 2f64.powi(18);
            scaled.fract() == 0.0 && f64::from(c).abs() < 2f64.powi(30)
        }));
    }
    let wider = observe(&cases, Accumulation::Wider);
    let names = diagnose(&cases, &wider);
    assert!(
        names.contains(&Accumulation::Wider.model().name()),
        "{names:?}"
    );
    assert!(!names.contains(&"fp32-rn".to_string()));
}
