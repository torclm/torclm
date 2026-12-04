//! The checks' machinery on the CPU, over the engine's paged fake: arrivals, cancels, preemption
//! counts, and the two judges (against a solo run, bit for bit), each made to fail once.

use torclm_engine::testing::PagedFake;
use torclm_engine::{EngineConfig, EngineCore, Event, FinishReason, RequestOptions, StepReport};

use super::{Reply, Submission, against_solo, bitwise, drive, finished, no_cancel};

const VOCAB: usize = 32;

fn core(blocks: usize, max_running: usize) -> EngineCore<PagedFake> {
    let config = EngineConfig {
        max_running,
        step_rows: 64,
        prefill_cap: 16,
        ..EngineConfig::default()
    };
    EngineCore::new(PagedFake::new(VOCAB, 256, blocks, 64), config).unwrap()
}

fn options(max_tokens: usize) -> RequestOptions {
    RequestOptions {
        max_tokens: Some(max_tokens),
        top_logprobs: 4,
        capture_logits: true,
        ..RequestOptions::default()
    }
}

fn prompt(len: usize, seed: u32) -> Vec<u32> {
    (0..len as u32)
        .map(|i| (i * 7 + seed) % VOCAB as u32)
        .collect()
}

#[test]
fn drive_runs_every_arrival_to_its_end_and_frees_the_blocks() {
    let mut core = core(64, 4);
    let submissions: Vec<Submission> = (0..3)
        .map(|k| Submission::at(prompt(20 + k, k as u32), options(5), 3 * k))
        .collect();
    let outcome = drive(&mut core, &submissions, &mut no_cancel).unwrap();
    for reply in &outcome.replies {
        assert_eq!(finished(reply), Ok(FinishReason::MaxTokens));
        assert_eq!(
            (reply.ids.len(), reply.top.len(), reply.logits.len()),
            (5, 5, 5)
        );
    }
    assert_eq!(outcome.free_blocks, outcome.total_blocks);
    assert_eq!(outcome.preemptions, 0);
}

#[test]
fn drive_cancels_what_on_step_names() {
    let mut core = core(64, 4);
    let submissions = vec![
        Submission::at(prompt(10, 1), options(8), 0),
        Submission::at(prompt(10, 2), options(8), 0),
    ];
    let mut on_step = |_: &StepReport, replies: &[Reply], _: usize| {
        if replies[1].ids.len() == 2 {
            vec![1]
        } else {
            Vec::new()
        }
    };
    let outcome = drive(&mut core, &submissions, &mut on_step).unwrap();
    assert_eq!(finished(&outcome.replies[0]), Ok(FinishReason::MaxTokens));
    assert!(matches!(
        outcome.replies[1].end,
        Some(Event::Finished {
            reason: FinishReason::Cancelled,
            completion_tokens: 2,
            ..
        })
    ));
    assert_eq!(outcome.free_blocks, outcome.total_blocks);
}

#[test]
fn preempted_requests_are_counted_and_answer_as_alone() {
    // Each needs 4 blocks at the end (40 + 20 tokens); 3 of them do not fit in 8.
    let submissions: Vec<Submission> = (0..3)
        .map(|k| Submission::at(prompt(40, k), options(20), 0))
        .collect();
    let together = drive(&mut core(8, 4), &submissions, &mut no_cancel).unwrap();
    assert!(together.preemptions > 0);
    // Every preemption is recorded with the ids its victim had then, which it later exceeds.
    assert_eq!(together.victims.len(), together.preemptions);
    for &(i, ids) in &together.victims {
        assert!(i < submissions.len() && ids < together.replies[i].ids.len());
    }
    for (k, s) in submissions.iter().enumerate() {
        let alone = drive(&mut core(8, 4), std::slice::from_ref(s), &mut no_cancel).unwrap();
        assert_eq!(bitwise(&alone.replies[0], &together.replies[k]), Ok(()));
    }
}

/// A finished reply of `ids` whose top pairs give each chosen id a gap of `gap` to the next.
fn reply(ids: &[u32], gap: f64) -> Reply {
    Reply {
        ids: ids.to_vec(),
        top: ids
            .iter()
            .map(|&id| vec![(id, -0.1), ((id + 1) % VOCAB as u32, -0.1 - gap)])
            .collect(),
        logits: Vec::new(),
        end: Some(Event::Finished {
            reason: FinishReason::MaxTokens,
            prompt_tokens: 3,
            completion_tokens: ids.len(),
        }),
        refused: None,
    }
}

fn reference() -> torclm_oracle::OracleFile {
    torclm_oracle::OracleFile {
        id: "p".to_string(),
        input_ids: vec![1, 2, 3],
        greedy_ids: Vec::new(),
        top_logprobs: Vec::new(),
        teacher_forced: None,
    }
}

#[test]
fn against_solo_passes_the_same_ids_and_a_near_tie_and_fails_a_confident_difference() {
    let solo = reply(&[4, 5, 6], 5.0);
    let same = against_solo(&reference(), &solo, &reply(&[4, 5, 6], 5.0), 1.0).unwrap();
    assert_eq!(same.near_tie_at, None);
    // Position 1 is confident (gap 5 > δ): another id there fails.
    assert!(against_solo(&reference(), &solo, &reply(&[4, 9, 6], 5.0), 1.0).is_err());
    // The same difference at a near tie (gap 0.5 < δ, the candidate is the solo run's second).
    let tied = reply(&[4, 5, 6], 0.5);
    let other = reply(&[4, 6, 7], 0.5);
    let at = against_solo(&reference(), &tied, &other, 1.0).unwrap();
    assert_eq!(at.near_tie_at, Some(1));
    // A shorter run is a difference.
    assert!(against_solo(&reference(), &solo, &reply(&[4, 5], 5.0), 1.0).is_err());
}

#[test]
fn bitwise_sees_a_sign_of_zero_and_a_different_id() {
    let mut a = reply(&[1, 2], 5.0);
    a.logits = vec![vec![0.0, 1.0], vec![2.0, 3.0]];
    let mut b = a.clone();
    assert_eq!(bitwise(&a, &b), Ok(()));
    b.logits[1][0] = 2.0 + f32::EPSILON * 2.0;
    assert!(bitwise(&a, &b).unwrap_err().starts_with("row 1"));
    let mut c = a.clone();
    c.logits[0][0] = -0.0;
    assert!(bitwise(&a, &c).unwrap_err().starts_with("row 0"));
    let mut d = a.clone();
    d.ids[1] = 3;
    assert!(bitwise(&a, &d).unwrap_err().starts_with("id 1"));
}

#[test]
fn e5_needs_a_victim_with_a_generated_id_compared_past_its_preemption() {
    use super::pressure::resumed_judged;
    // Submission 0 preempted with 3 ids, compared through 10: judged.
    assert!(resumed_judged(&[(0, 3)], &[Some(10)]));
    // Compared only up to its preemption point: says nothing about the resume.
    assert!(!resumed_judged(&[(0, 3)], &[Some(3)]));
    // Preempted before its first id: the resume recomputed no generated token.
    assert!(!resumed_judged(&[(0, 0)], &[Some(10)]));
    // Not judged (failed): not counted.
    assert!(!resumed_judged(&[(0, 3)], &[None]));
    // One good victim among others is enough.
    assert!(resumed_judged(&[(0, 0), (1, 2)], &[Some(10), Some(5)]));
}
