//! The keyed CPU sampler: Philox known answers, the exponential race, the filters, resolution.

use std::collections::HashMap;
use torclm_engine::EngineError;
use torclm_engine::greedy::argmax_lowest_id;
use torclm_engine::philox::{philox4x32_10, uniform, unit_from_bits};

use torclm_engine::sample::{Sampling, SamplingRequest, apply_penalties, sample};
use torclm_model::generation::SamplingDefaults;

fn sampling(temperature: f32, top_k: usize, top_p: f32, seed: u64) -> Sampling {
    Sampling {
        temperature,
        top_k,
        top_p,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        seed,
    }
}

#[test]
fn philox_known_answers() {
    // Random123 kat_vectors (philox4x32, 10 rounds).
    assert_eq!(
        philox4x32_10([0; 4], [0; 2]),
        [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
    );
    assert_eq!(
        philox4x32_10([u32::MAX; 4], [u32::MAX; 2]),
        [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]
    );
    assert_eq!(
        philox4x32_10(
            [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344],
            [0xa409_3822, 0x299f_31d0]
        ),
        [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1]
    );
}

#[test]
fn uniform_is_in_zero_exclusive_one_inclusive() {
    for p in 0..2000 {
        let u = uniform(3, p, 17);
        assert!(u > 0.0 && u <= 1.0, "{u}");
    }
    // The extremes of the mapping: all-zero bits give 2^-53, all-one bits give exactly 1.
    assert_eq!(unit_from_bits(0), (-53_f64).exp2());
    assert_eq!(unit_from_bits((1 << 53) - 1), 1.0);
    assert_ne!(uniform(0, 0, 0), uniform(0, 1, 0));
    assert_ne!(uniform(0, 0, 0), uniform(1, 0, 0));
    assert_ne!(uniform(0, 0, 0), uniform(0, 0, 1));
    assert_ne!(uniform(1, 0, 0), uniform(1 << 32, 0, 0));
}

#[test]
fn temperature_zero_is_greedy() {
    let rows: [&[f32]; 3] = [&[0.1, 2.0, -1.0], &[1.0, 3.0, 3.0, 2.0], &[5.0]];
    for row in rows {
        for position in 0..5 {
            assert_eq!(
                sample(row, &sampling(0.0, 20, 0.95, 9), position).unwrap(),
                argmax_lowest_id(row).unwrap()
            );
        }
    }
}

#[test]
fn top_k_one_is_greedy() {
    let row = [0.5_f32, 2.0, 2.0, -3.0, 1.9];
    for position in 0..200 {
        assert_eq!(
            sample(&row, &sampling(1.5, 1, 1.0, 4), position).unwrap(),
            1
        );
    }
}

#[test]
fn signed_zeros_are_ties() {
    // -0.0 and +0.0 are equal logits: the lowest id wins, as in the greedy choice.
    for row in [[-0.0_f32, 0.0], [0.0, -0.0]] {
        assert_eq!(argmax_lowest_id(&row).unwrap(), 0);
        for position in 0..50 {
            assert_eq!(
                sample(&row, &sampling(1.5, 1, 1.0, 4), position).unwrap(),
                0
            );
            assert_eq!(
                sample(&row, &sampling(1.5, 1, 0.5, 4), position).unwrap(),
                0
            );
        }
    }
}

#[test]
fn same_key_same_token() {
    let row: Vec<f32> = (0..64).map(|i| (i % 7) as f32 * 0.3).collect();
    let s = sampling(1.0, 0, 1.0, 11);
    let first: Vec<u32> = (0..50).map(|p| sample(&row, &s, p).unwrap()).collect();
    let again: Vec<u32> = (0..50).map(|p| sample(&row, &s, p).unwrap()).collect();
    assert_eq!(first, again);
    // Another seed draws another sequence.
    let other: Vec<u32> = (0..50)
        .map(|p| sample(&row, &sampling(1.0, 0, 1.0, 12), p).unwrap())
        .collect();
    assert_ne!(first, other);
}

#[test]
fn frequencies_follow_the_distribution() {
    let row = [0.0_f32, 3.0_f32.ln()];
    let s = sampling(1.0, 0, 1.0, 7);
    let n = 20_000;
    let ones = (0..n)
        .filter(|&p| sample(&row, &s, p).unwrap() == 1)
        .count();
    let share = ones as f64 / f64::from(n);
    assert!((share - 0.75).abs() < 0.01, "{share}");
}

#[test]
fn top_p_cuts_the_tail() {
    let row = [0.6_f32.ln(), 0.3_f32.ln(), 0.1_f32.ln()];
    let s = sampling(1.0, 0, 0.85, 5);
    let mut seen = [0usize; 3];
    for p in 0..10_000 {
        seen[sample(&row, &s, p).unwrap() as usize] += 1;
    }
    assert_eq!(seen[2], 0);
    assert!(seen[0] > 0 && seen[1] > 0);
}

#[test]
fn top_p_keeps_at_least_one() {
    let row = [0.6_f32.ln(), 0.3_f32.ln(), 0.1_f32.ln()];
    let s = sampling(1.0, 0, 0.1, 5);
    for p in 0..1000 {
        assert_eq!(sample(&row, &s, p).unwrap(), 0);
    }
}

#[test]
fn non_finite_and_empty_rows_are_refused() {
    let s = sampling(1.0, 0, 1.0, 1);
    assert!(matches!(
        sample(&[0.0, f32::NAN], &s, 0),
        Err(EngineError::NonFinite { index: 1, .. })
    ));
    assert!(matches!(
        sample(&[f32::INFINITY, 0.0], &s, 0),
        Err(EngineError::NonFinite { index: 0, .. })
    ));
    assert!(matches!(sample(&[], &s, 0), Err(EngineError::Shape(_))));
}

#[test]
fn large_logits_do_not_overflow() {
    let row = [1000.0_f32, 999.0, -1000.0];
    let s = sampling(0.5, 0, 1.0, 2);
    for p in 0..100 {
        assert!(sample(&row, &s, p).unwrap() < 2);
    }
}

#[test]
fn resolve_prefers_request_then_checkpoint() {
    let defaults = SamplingDefaults {
        temperature: 0.6,
        top_k: 20,
        top_p: 0.95,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
    };
    // Nothing at all: greedy.
    let none = SamplingRequest::default();
    assert_eq!(Sampling::resolve(&none, None, 5).unwrap().temperature, 0.0);
    // The checkpoint's values, the fallback seed.
    let s = Sampling::resolve(&none, Some(&defaults), 5).unwrap();
    assert_eq!(
        (s.temperature, s.top_k, s.top_p, s.seed),
        (0.6, 20, 0.95, 5)
    );
    // The request wins field by field.
    let req = SamplingRequest {
        temperature: Some(1.0),
        top_k: Some(-1),
        top_p: None,
        presence_penalty: None,
        frequency_penalty: None,
        seed: Some(42),
    };
    let s = Sampling::resolve(&req, Some(&defaults), 5).unwrap();
    assert_eq!(
        (s.temperature, s.top_k, s.top_p, s.seed),
        (1.0, 0, 0.95, 42)
    );
    // Request fields without a temperature and no checkpoint stay greedy.
    let req = SamplingRequest {
        top_p: Some(0.5),
        ..SamplingRequest::default()
    };
    assert_eq!(Sampling::resolve(&req, None, 5).unwrap().temperature, 0.0);
    // top_k 0 and -1 both mean off.
    for k in [0, -1] {
        let req = SamplingRequest {
            top_k: Some(k),
            ..SamplingRequest::default()
        };
        assert_eq!(Sampling::resolve(&req, None, 5).unwrap().top_k, 0);
    }
}

#[test]
fn resolve_refuses_out_of_range() {
    let bad = |req: SamplingRequest| Sampling::resolve(&req, None, 0).unwrap_err();
    let r = SamplingRequest::default();
    let message = bad(SamplingRequest {
        top_p: Some(0.0),
        ..r
    })
    .to_string();
    assert!(message.contains("(0, 1]"), "{message}");
    assert!(matches!(
        bad(SamplingRequest {
            temperature: Some(2.5),
            ..r
        }),
        EngineError::Sampling {
            field: "temperature",
            ..
        }
    ));
    assert!(matches!(
        bad(SamplingRequest {
            temperature: Some(-0.1),
            ..r
        }),
        EngineError::Sampling {
            field: "temperature",
            ..
        }
    ));
    assert!(matches!(
        bad(SamplingRequest {
            temperature: Some(f32::NAN),
            ..r
        }),
        EngineError::Sampling {
            field: "temperature",
            ..
        }
    ));
    assert!(matches!(
        bad(SamplingRequest {
            top_p: Some(0.0),
            ..r
        }),
        EngineError::Sampling { field: "top_p", .. }
    ));
    assert!(matches!(
        bad(SamplingRequest {
            top_p: Some(1.5),
            ..r
        }),
        EngineError::Sampling { field: "top_p", .. }
    ));
    assert!(matches!(
        bad(SamplingRequest {
            top_k: Some(-2),
            ..r
        }),
        EngineError::Sampling { field: "top_k", .. }
    ));
}

#[test]
fn fallback_seeds_differ() {
    let a = torclm_engine::sample::fallback_seed();
    let b = torclm_engine::sample::fallback_seed();
    assert_ne!(a, b);
}

/// Information for the PR: microseconds per row on the vocabulary of Qwen3.
/// `cargo test --release -p torclm-engine --test sample -- --ignored --nocapture`
#[test]
#[ignore = "a measurement, not a check"]
fn measure_row_cost() {
    let n = 151_936;
    let row: Vec<f32> = (0..n)
        .map(|i| ((i as u64).wrapping_mul(2_654_435_761) % 1000) as f32 / 50.0)
        .collect();
    for (label, top_k, top_p) in [
        ("top-k 20, top-p 0.95", 20, 0.95),
        ("top-k off, top-p 0.95", 0, 0.95),
        ("top-k off, top-p 1", 0, 1.0),
    ] {
        let s = sampling(0.6, top_k, top_p, 1);
        let reps = 200;
        let start = std::time::Instant::now();
        for p in 0..reps {
            std::hint::black_box(sample(&row, &s, p).unwrap());
        }
        let us = start.elapsed().as_secs_f64() * 1e6 / f64::from(reps);
        println!("{label}: {us:.0} us per row of {n} logits");
    }
}

fn penalized(presence: f32, frequency: f32) -> Sampling {
    Sampling {
        presence_penalty: presence,
        frequency_penalty: frequency,
        ..sampling(0.6, 20, 0.95, 7)
    }
}

#[test]
fn presence_once_and_frequency_per_occurrence() {
    let mut row = vec![0.0_f32; 8];
    // Id 2 generated three times, id 5 once, the others never (a prompt id is not in the map).
    let counts = HashMap::from([(2_u32, 3_u32), (5, 1)]);
    apply_penalties(&mut row, &penalized(0.5, 0.25), &counts);
    assert_eq!(row[2], -(0.25 * 3.0) - 0.5);
    assert_eq!(row[5], -0.25 - 0.5);
    for id in [0, 1, 3, 4, 6, 7] {
        assert_eq!(row[id], 0.0, "id {id}");
    }
    // Each alone, and negative values raise the logit.
    let mut row = vec![1.0_f32; 8];
    apply_penalties(&mut row, &penalized(1.0, 0.0), &counts);
    assert_eq!((row[2], row[5], row[0]), (0.0, 0.0, 1.0));
    let mut row = vec![1.0_f32; 8];
    apply_penalties(&mut row, &penalized(0.0, -0.5), &counts);
    assert_eq!((row[2], row[5], row[0]), (2.5, 1.5, 1.0));
    // An id past the row is ignored.
    let mut row = vec![1.0_f32; 2];
    apply_penalties(&mut row, &penalized(1.0, 1.0), &HashMap::from([(9, 1)]));
    assert_eq!(row, vec![1.0, 1.0]);
}

#[test]
fn penalties_of_zero_leave_the_row_and_the_draw_bit_identical() {
    let row: Vec<f32> = (0..500).map(|i| ((i * 37) % 101) as f32 / 10.0).collect();
    let counts = HashMap::from([(3_u32, 2_u32), (40, 1)]);
    let s = penalized(0.0, 0.0);
    assert!(!s.penalized());
    let mut copy = row.clone();
    apply_penalties(&mut copy, &s, &counts);
    let same = row
        .iter()
        .zip(&copy)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(same);
    for p in 0..50 {
        assert_eq!(
            sample(&row, &s, p).unwrap(),
            sample(&row, &sampling(0.6, 20, 0.95, 7), p).unwrap()
        );
    }
}

#[test]
fn the_greedy_path_applies_the_penalties_before_the_argmax() {
    let row = [0.0_f32, 3.0, 2.5, 0.0];
    let counts = HashMap::from([(1_u32, 1_u32)]);
    let s = Sampling {
        temperature: 0.0,
        ..penalized(1.0, 0.0)
    };
    assert_eq!(sample(&row, &s, 0).unwrap(), 1);
    let mut penalized_row = row;
    apply_penalties(&mut penalized_row, &s, &counts);
    assert_eq!(sample(&penalized_row, &s, 0).unwrap(), 2);
}

#[test]
fn resolve_takes_and_checks_the_penalties() {
    let ask = |presence, frequency| SamplingRequest {
        presence_penalty: presence,
        frequency_penalty: frequency,
        ..SamplingRequest::default()
    };
    let s = Sampling::resolve(&ask(Some(-2.0), Some(2.0)), None, 0).unwrap();
    assert_eq!((s.presence_penalty, s.frequency_penalty), (-2.0, 2.0));
    let none = Sampling::resolve(&ask(None, None), None, 0).unwrap();
    assert_eq!((none.presence_penalty, none.frequency_penalty), (0.0, 0.0));
    // The checkpoint-side defaults (the override), the request wins.
    let defaults = SamplingDefaults {
        temperature: 0.6,
        top_k: 20,
        top_p: 0.95,
        presence_penalty: 1.5,
        frequency_penalty: 0.5,
    };
    let s = Sampling::resolve(&ask(None, Some(0.0)), Some(&defaults), 0).unwrap();
    assert_eq!((s.presence_penalty, s.frequency_penalty), (1.5, 0.0));
    for (presence, frequency, field) in [
        (Some(2.01), None, "presence_penalty"),
        (Some(-2.01), None, "presence_penalty"),
        (Some(f32::NAN), None, "presence_penalty"),
        (None, Some(f32::INFINITY), "frequency_penalty"),
        (None, Some(-3.0), "frequency_penalty"),
    ] {
        match Sampling::resolve(&ask(presence, frequency), None, 0).unwrap_err() {
            EngineError::Sampling { field: got, .. } => assert_eq!(got, field),
            other => panic!("{other:?}"),
        }
    }
}

/// A tiny deterministic generator for the batches (SplitMix64).
struct Mix(u64);

impl Mix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

#[test]
fn parallel_sampling_equals_serial() {
    use torclm_engine::sample::{SampleInput, sample_rows};
    let mut rng = Mix(7);
    for _ in 0..64 {
        let n = 1 + rng.below(32) as usize;
        let vocab = 64 + rng.below(200) as usize;
        let mut counts = Vec::new();
        for _ in 0..n {
            let mut c = HashMap::new();
            for _ in 0..rng.below(6) {
                c.insert(rng.below(vocab as u64) as u32, 1 + rng.below(3) as u32);
            }
            counts.push(c);
        }
        let mut rows = Vec::new();
        for _ in 0..n {
            let mut row: Vec<f32> = (0..vocab).map(|_| rng.unit() * 12.0 - 6.0).collect();
            if rng.below(16) == 0 {
                row[rng.below(vocab as u64) as usize] = f32::NAN;
            }
            rows.push(row);
        }
        let inputs: Vec<_> = (0..n)
            .map(|i| {
                let penalized = rng.below(2) == 0;
                let sampling = Sampling {
                    temperature: [0.0, 0.3, 0.7, 1.0, 1.7][rng.below(5) as usize],
                    top_k: [0, 1, 5, 40][rng.below(4) as usize],
                    top_p: [1.0, 0.95, 0.5][rng.below(3) as usize],
                    presence_penalty: if penalized { 0.5 } else { 0.0 },
                    frequency_penalty: if penalized { -0.25 } else { 0.0 },
                    seed: rng.next(),
                };
                (
                    (rng.below(8) == 0).then_some(rng.below(8) as u32),
                    sampling,
                    rng.below(5000) as u32,
                    (penalized && !counts[i].is_empty()).then_some(i),
                    [0, 0, 3][rng.below(3) as usize],
                )
            })
            .collect();
        let batch = || -> Vec<_> {
            rows.iter()
                .zip(&inputs)
                .map(
                    |(row, &(forced, sampling, position, counts_of, top_logprobs))| {
                        (
                            row.clone(),
                            SampleInput {
                                forced,
                                sampling,
                                position,
                                penalty_counts: counts_of.map(|i| &counts[i]),
                                top_logprobs,
                            },
                        )
                    },
                )
                .collect()
        };
        let serial = sample_rows(batch(), 1);
        assert_eq!(serial.len(), n);
        for threads in [2, 4] {
            let parallel = sample_rows(batch(), threads);
            assert_eq!(parallel.len(), n);
            for (a, b) in serial.iter().zip(&parallel) {
                match (&a.chosen, &b.chosen) {
                    (Ok(x), Ok(y)) => assert_eq!(x, y),
                    (Err(x), Err(y)) => assert_eq!(x.to_string(), y.to_string()),
                    other => panic!("serial and {threads} threads differ: {other:?}"),
                }
                assert_eq!(a.top_logprobs, b.top_logprobs);
                let same_bits = a
                    .row
                    .iter()
                    .zip(&b.row)
                    .all(|(x, y)| x.to_bits() == y.to_bits());
                assert!(same_bits && a.row.len() == b.row.len());
            }
        }
    }
}
