//! The device sampler's CPU model against the host sampler (0.9.0 W7, step 1): every id the
//! model gives is [`sample`]'s, bound zero, over random rows, every combination of the settings
//! and 10,000 seeds; the degenerate rows of Review Focus 2; the planted faults of Review Focus 3;
//! and which rows take the device path.

use std::collections::HashMap;

use torclm_kernels::sample::{self as device, Fallback, Fault, Plan};

use super::*;

/// BF16-exact values (8 significant bits, so ties are frequent) in `[-span/2, span/2)`.
fn coarse(seed: u64, n: usize, span: f32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let v = ((state >> 40) as f32 / 16_777_216.0 - 0.5) * span;
            f32::from_bits(v.to_bits() & 0xffff_0000)
        })
        .collect()
}

fn settings(temperature: f32, top_k: usize, top_p: f32, seed: u64) -> Sampling {
    Sampling {
        temperature,
        top_k,
        top_p,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        seed,
    }
}

/// What one (row, settings) pair gave: rows decided on the device, races decided, fallbacks.
#[derive(Default, Debug)]
struct Tally {
    device_rows: usize,
    fallback_rows: usize,
    draws: usize,
    ties: usize,
}

/// Checks the model against the host for one row and settings over `seeds` seeds at `position`:
/// the plan's kept ids are the host's, in its order, and every race the model decides draws the
/// host's id. A fallback is the host's answer by construction, counted.
fn check_row(row: &[f32], s: &Sampling, position: u32, seeds: u64, tally: &mut Tally) {
    let host = probabilities(row, s, &HashMap::new()).expect("finite rows");
    let p = device_params(s, position, false);
    match device::plan(row, &p, DEVICE_CANDIDATE_LIMIT) {
        Err(_) => tally.fallback_rows += 1,
        Ok(Plan::Greedy(id)) => {
            tally.device_rows += 1;
            assert_eq!(id, host.draw(s.seed, position), "greedy {s:?}");
        }
        Ok(Plan::Race { ids, w }) => {
            tally.device_rows += 1;
            assert_eq!(
                ids,
                host.ids(),
                "candidates {s:?} over {} values",
                row.len()
            );
            let seeds = if ids.len() > 100 {
                seeds.min(500)
            } else {
                seeds
            };
            for seed in 0..seeds {
                let seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ s.seed;
                let word = device::race(&ids, &w, seed, position);
                tally.draws += 1;
                match device::decode(word) {
                    Ok(id) => assert_eq!(id, host.draw(seed, position), "seed {seed} {s:?}"),
                    Err(Fallback::Tie) => tally.ties += 1,
                    Err(why) => panic!("a race gave {why:?}"),
                }
            }
        }
    }
}

const TEMPERATURES: [f32; 6] = [0.0, 0.05, 0.3, 0.6, 1.0, 2.0];
const TOP_KS: [usize; 8] = [0, 1, 2, 20, 64, 500, 2048, 5000];
const TOP_PS: [f32; 6] = [1.0, 0.999, 0.95, 0.8, 0.3, 0.01];

#[test]
fn device_model_equals_host_sample() {
    let rows = [
        coarse(1, 1000, 20.0),
        coarse(2, 4096, 40.0),
        coarse(3, 37, 6.0),
        // Logits of a trained model's shape: one clear leader, a long low tail.
        {
            let mut r = coarse(4, 3000, 8.0);
            r[17] = 24.0;
            r[900] = 23.5;
            r
        },
    ];
    let mut tally = Tally::default();
    for row in &rows {
        for &t in &TEMPERATURES {
            for &k in &TOP_KS {
                for &top_p in &TOP_PS {
                    check_row(row, &settings(t, k, top_p, 11), 57, 10_000, &mut tally);
                }
            }
        }
    }
    // The margins leave a race to the host at a rate of order 2^-40: none expected here.
    assert!(tally.ties * 1000 <= tally.draws, "{tally:?}");
    assert!(tally.device_rows > tally.fallback_rows, "{tally:?}");
    eprintln!("INFO {tally:?}");
}

/// A row of the served vocabulary's width, fewer seeds (each host draw sorts 151,936 values
/// when only top-p is on).
#[test]
fn device_model_equals_host_sample_at_the_vocabulary() {
    let mut row = coarse(9, 151_936, 30.0);
    row[4242] = 31.0;
    let mut tally = Tally::default();
    for (t, k, top_p) in [
        (0.6, 20, 0.95),
        (0.7, 0, 0.9),
        (1.0, 50, 1.0),
        (0.0, 0, 1.0),
        (1.3, 0, 0.5),
    ] {
        check_row(&row, &settings(t, k, top_p, 5), 1000, 2000, &mut tally);
    }
    assert!(tally.device_rows >= 4, "{tally:?}");
}

/// Equal values straddling the nucleus's threshold: the host cuts inside a run of ties, keeping
/// the lowest ids; so must the model.
#[test]
fn device_sampler_equals_host_ties_at_threshold() {
    let mut row = vec![-10.0f32; 500];
    for id in [3usize, 40, 41, 77, 200, 201, 202, 499] {
        row[id] = 2.0;
    }
    row[10] = 3.0;
    let mut tally = Tally::default();
    for top_p in [0.3, 0.5, 0.55, 0.7, 0.9] {
        for k in [0, 3, 5] {
            check_row(&row, &settings(1.0, k, top_p, 2), 8, 10_000, &mut tally);
        }
    }
    assert!(tally.device_rows > 0, "{tally:?}");
}

#[test]
fn device_sampler_equals_host_single_candidate() {
    let mut row = coarse(5, 800, 4.0);
    row[123] = 60.0;
    let mut tally = Tally::default();
    for (k, top_p) in [(1, 1.0), (0, 0.5), (20, 0.9)] {
        check_row(&row, &settings(0.8, k, top_p, 3), 4, 10_000, &mut tally);
        let plan = device::plan(
            &row,
            &device_params(&settings(0.8, k, top_p, 3), 4, false),
            64,
        );
        if top_p < 1.0 || k == 1 {
            assert_eq!(
                plan,
                Ok(Plan::Race {
                    ids: vec![123],
                    w: vec![1.0]
                }),
                "k {k} top_p {top_p}"
            );
        }
    }
}

/// Top-p 1 keeps every top-k id; with top-k off too the host races over the whole row, which
/// the device leaves to it.
#[test]
fn device_sampler_equals_host_top_p_one() {
    let row = coarse(6, 2000, 10.0);
    let mut tally = Tally::default();
    for k in [1, 7, 64, 1999] {
        check_row(&row, &settings(0.9, k, 1.0, 4), 100, 10_000, &mut tally);
    }
    assert_eq!(tally.fallback_rows, 0, "{tally:?}");
    let full = device_params(&settings(0.9, 0, 1.0, 4), 100, false);
    assert_eq!(
        device::decode(device::model(&row, &full, DEVICE_CANDIDATE_LIMIT)),
        Err(Fallback::Full)
    );
    assert!(!takes_device_path(&settings(0.9, 0, 1.0, 4), false));
}

/// Top-k 0 (and top-k at or past the vocabulary, the host's "off") with top-p: the nucleus over
/// the whole row, found without a sort.
#[test]
fn device_sampler_equals_host_top_k_zero() {
    let row = coarse(7, 3000, 16.0);
    let mut tally = Tally::default();
    for k in [0, 3000, 100_000] {
        for top_p in [0.5, 0.9, 0.99] {
            check_row(&row, &settings(0.7, k, top_p, 6), 12, 10_000, &mut tally);
        }
    }
    assert!(tally.device_rows >= 6, "{tally:?}");
}

/// Temperatures near 0: terms underflow to 0 in `f64` (skipped by both races), the leader
/// alone has mass.
#[test]
fn device_sampler_equals_host_tiny_temperature() {
    let row = coarse(8, 1500, 12.0);
    let mut tally = Tally::default();
    for t in [1e-6, 1e-4, 0.001, 0.01] {
        for (k, top_p) in [(20, 1.0), (0, 0.95), (50, 0.5)] {
            check_row(&row, &settings(t, k, top_p, 8), 3, 10_000, &mut tally);
        }
    }
    assert!(tally.device_rows > 0, "{tally:?}");
}

/// More candidates than the limit: the host's, named.
#[test]
fn device_sampler_equals_host_fallback_above_limit() {
    let flat = vec![0.5f32; 5000];
    let s = settings(1.0, 0, 0.9, 1);
    let p = device_params(&s, 0, false);
    assert_eq!(
        device::decode(device::model(&flat, &p, DEVICE_CANDIDATE_LIMIT)),
        Err(Fallback::Limit)
    );
    assert_eq!(
        device_model_sample(&flat, &s, 0).unwrap(),
        sample(&flat, &s, 0).unwrap()
    );
    let big_k = settings(1.0, DEVICE_CANDIDATE_LIMIT + 1, 1.0, 1);
    assert!(!takes_device_path(&big_k, false));
    assert_eq!(
        device_model_sample(&flat, &big_k, 0).unwrap(),
        sample(&flat, &big_k, 0).unwrap()
    );
}

/// Counts the seeds among `seeds` where the model with `fault` gives another id than the host.
fn planted_misses(row: &[f32], s: &Sampling, fault: Fault, seeds: u64) -> usize {
    let host = probabilities(row, s, &HashMap::new()).unwrap();
    (0..seeds)
        .filter(|&seed| {
            let p = device_params(&Sampling { seed, ..*s }, 30, false);
            let word = device::model_with(row, &p, DEVICE_CANDIDATE_LIMIT, fault);
            device::decode(word).is_ok_and(|id| id != host.draw(seed, 30))
        })
        .count()
}

/// A 24-bit draw (the December spike's FP32 race) changes a race's winner only when two times
/// are within about 2^-24 of each other, too rarely for a test over ids to see; so the fault is
/// caught at the draw itself: the model's uniform is the host's to the last bit on every key, the
/// planted one is not on almost any.
#[test]
fn device_sampler_planted_24_bit_draw() {
    let (mut same, mut planted_same) = (0, 0);
    for key in 0..10_000u32 {
        let (seed, position, id) = (u64::from(key) * 0x9E37_79B9, key / 7, key % 151_936);
        let host = crate::philox::uniform(seed, position, id);
        same += usize::from(device::uniform_with(seed, position, id, Fault::None) == host);
        planted_same +=
            usize::from(device::uniform_with(seed, position, id, Fault::Draw24Bit) == host);
    }
    assert_eq!(same, 10_000);
    assert!(planted_same < 10, "{planted_same}");
}

#[test]
fn device_sampler_planted_position_off_by_one() {
    let row = coarse(10, 500, 6.0);
    let s = settings(1.0, 20, 0.95, 0);
    assert_eq!(planted_misses(&row, &s, Fault::None, 2000), 0);
    assert!(planted_misses(&row, &s, Fault::PositionOffByOne, 2000) > 100);
}

#[test]
fn device_sampler_planted_top_p_unsorted_mass() {
    let row = coarse(11, 500, 6.0);
    let s = settings(1.0, 0, 0.5, 0);
    assert_eq!(planted_misses(&row, &s, Fault::None, 2000), 0);
    assert!(planted_misses(&row, &s, Fault::TopPUnsortedMass, 2000) > 100);
}

/// Review Focus 3's fourth fault, the acceptance key reused for the residual, has no device
/// counterpart: sampled drafts are point masses (0.7.0's `Draft::OneHot`, kept by W4), whose
/// verify is the plain draw at each row's position compared with the draft, so the device
/// draws no acceptance and no residual. The host's test of that fault stays in `spec::reject`.
#[test]
fn device_sampler_verify_rows_are_plain_draws() {
    let row = coarse(12, 700, 8.0);
    let s = settings(0.8, 20, 0.95, 77);
    let host = probabilities(&row, &s, &HashMap::new()).unwrap();
    for j in 0..4u32 {
        let position = 200 + j;
        assert_eq!(
            device_model_sample(&row, &s, position).unwrap(),
            host.draw(s.seed, position)
        );
    }
}

#[test]
fn takes_device_path_table() {
    let plain = settings(0.6, 20, 0.95, 1);
    let cases = [
        (plain, false, true),
        (plain, true, false),
        (settings(0.0, 0, 1.0, 1), false, true),
        (settings(0.0, 0, 1.0, 1), true, false),
        (settings(0.7, 0, 0.9, 1), false, true),
        (settings(0.7, 0, 1.0, 1), false, false),
        (settings(0.7, DEVICE_CANDIDATE_LIMIT, 1.0, 1), false, true),
        (
            settings(0.7, DEVICE_CANDIDATE_LIMIT + 1, 0.9, 1),
            false,
            false,
        ),
        (
            Sampling {
                presence_penalty: 0.5,
                ..plain
            },
            false,
            false,
        ),
        (
            Sampling {
                frequency_penalty: -0.1,
                ..settings(0.0, 0, 1.0, 1)
            },
            false,
            false,
        ),
    ];
    for (s, needs_row, want) in cases {
        assert_eq!(
            takes_device_path(&s, needs_row),
            want,
            "{s:?} needs_row {needs_row}"
        );
    }
}
