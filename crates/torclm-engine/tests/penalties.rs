//! The penalties through the engine, on the fake model: they count the ids of this reply only,
//! change what a request says, and keep a request's reply independent of its companions.

mod common;

use common::{VOCAB, config, core, prompt, run, solo};
use torclm_engine::{RequestOptions, Sampling};

fn options(max_tokens: usize, temperature: f32, presence: f32, frequency: f32) -> RequestOptions {
    RequestOptions {
        max_tokens: Some(max_tokens),
        sampling: Sampling {
            temperature,
            top_k: 0,
            top_p: 1.0,
            presence_penalty: presence,
            frequency_penalty: frequency,
            seed: 11,
        },
        ..RequestOptions::default()
    }
}

fn ids(requests: &[(Vec<u32>, RequestOptions)]) -> Vec<Vec<u32>> {
    let cfg = config(4, 64, 64);
    let mut c = core(cfg.clone(), 128, 64);
    run(&mut c, requests).0.into_iter().map(|r| r.ids).collect()
}

fn has_duplicate(ids: &[u32]) -> bool {
    let mut seen = std::collections::HashSet::new();
    ids.iter().any(|id| !seen.insert(*id))
}

#[test]
fn a_presence_penalty_stops_greedy_repeating_an_id() {
    let p = prompt(6, 1);
    let free = &ids(&[(p.clone(), options(24, 0.0, 0.0, 0.0))])[0];
    assert!(
        has_duplicate(free),
        "the fake repeats without a penalty: {free:?}"
    );
    let penalized = &ids(&[(p, options(24, 0.0, 2.0, 0.0))])[0];
    assert_eq!(penalized.len(), 24);
    assert!(!has_duplicate(penalized), "{penalized:?}");
    assert_ne!(free, penalized);
}

#[test]
fn the_prompt_ids_are_not_counted() {
    // A prompt that holds the id the fake favours first: the first reply id is unchanged.
    let found = (0..200).find_map(|salt| {
        let p = prompt(12, salt);
        let first = ids(&[(p.clone(), options(1, 0.0, 0.0, 0.0))])[0][0];
        p.contains(&first).then_some((p, first))
    });
    let (p, first) = found.expect("a prompt holding its own first id");
    let with = ids(&[(p, options(1, 0.0, 2.0, 2.0))]);
    assert_eq!(with[0], vec![first]);
}

#[test]
fn zero_penalties_change_nothing() {
    let p = prompt(9, 2);
    let a = ids(&[(p.clone(), options(30, 0.6, 0.0, 0.0))]);
    let plain = RequestOptions {
        max_tokens: Some(30),
        sampling: Sampling {
            temperature: 0.6,
            top_k: 0,
            top_p: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 11,
        },
        ..RequestOptions::default()
    };
    assert_eq!(a, ids(&[(p, plain)]));
}

#[test]
fn a_penalized_reply_is_the_same_alone_and_among_companions() {
    // The deterministic path: the draw depends on (seed, position, penalized logits) only.
    let cfg = config(4, 64, 64);
    let requests: Vec<_> = (0..3)
        .map(|i| {
            (
                prompt(5 + i as usize, i),
                options(20, if i == 1 { 0.0 } else { 0.6 }, 1.0, 0.5),
            )
        })
        .collect();
    let alone = solo(cfg.clone(), 128, 64, &requests);
    let mut c = core(cfg.clone(), 128, 64);
    let (together, _) = run(&mut c, &requests);
    assert_eq!(alone, together);
    let again = ids(&requests);
    let got: Vec<_> = together.iter().map(|r| r.ids.clone()).collect();
    assert_eq!(again, got);
    assert!(
        got.iter()
            .all(|r| r.len() == 20 && r.iter().all(|&id| (id as usize) < VOCAB))
    );
}
