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
        prompt_rows_alone: 64,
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
            cached_tokens: 0,
            spec: None,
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

/// Stand-ins for the 8 oracle prompts with the lengths of the 8B model's oracle files, distinct from their first token
/// except `06-thinking-off`, which starts with all of `05-thinking-on` (as the real pair does).
fn oracle_shaped() -> Vec<torclm_oracle::OracleFile> {
    let lengths = [
        ("01-one-line", 19),
        ("02-long-text", 1143),
        ("03-three-turns", 93),
        ("04-tools", 348),
        ("05-thinking-on", 40),
        ("06-thinking-off", 44),
        ("07-french-chinese", 45),
        ("08-code-emoji-literal", 88),
    ];
    let mut files: Vec<torclm_oracle::OracleFile> = lengths
        .iter()
        .enumerate()
        .map(|(k, &(id, len))| torclm_oracle::OracleFile {
            id: id.to_string(),
            input_ids: (0..len as u32)
                .map(|i| (i * 7 + 3 * k as u32 + 1) % VOCAB as u32)
                .collect(),
            greedy_ids: Vec::new(),
            top_logprobs: Vec::new(),
            teacher_forced: None,
        })
        .collect();
    let on = files[4].input_ids.clone();
    files[5].input_ids[..on.len()].copy_from_slice(&on);
    files
}

/// A core of the checks' shape (steps of 2,048 rows, the cache on) over the paged fake.
fn cached_core(block_limit: Option<u32>) -> EngineCore<PagedFake> {
    let config = EngineConfig {
        step_rows: 2048,
        prompt_rows_alone: 2048,
        block_limit,
        prefix_cache: Some(torclm_engine::prefix_root(
            "the checks' fake",
            torclm_model::WeightFormat::Bf16,
            torclm_engine::ROPE_AS_CONFIGURED,
            torclm_model::PrecisionConfig::default(),
            true,
        )),
        ..EngineConfig::default()
    };
    EngineCore::new(PagedFake::new(VOCAB, 4096, 2048, 2048), config).unwrap()
}

#[test]
fn the_cache_scenarios_hit_preempt_and_evict_and_warm_equals_cold_on_the_fake() {
    use super::cache::{PRESSURE_IDS, fixed, requirements, scenarios};
    let references = oracle_shaped();
    let free = RequestOptions {
        max_tokens: Some(64),
        top_logprobs: 2,
        ..RequestOptions::default()
    };
    let all = scenarios(&references, &free, &fixed(PRESSURE_IDS, 2, false)).unwrap();
    assert_eq!(all.len(), 3);
    for scenario in &all {
        let mut core = cached_core(scenario.block_limit);
        let warm = super::warm_runs(&mut core, &scenario.runs).unwrap();
        assert_eq!(requirements(scenario, &warm), Vec::<String>::new());
        assert_eq!(core.model_mut().misreads(), 0, "{}", scenario.name);
        for (run, outcome) in scenario.runs.iter().zip(&warm) {
            for (submission, reply) in run.submissions.iter().zip(&outcome.replies) {
                let one = [Submission::at(
                    submission.prompt.clone(),
                    submission.options.clone(),
                    0,
                )];
                let cold =
                    drive(&mut cached_core(scenario.block_limit), &one, &mut no_cancel).unwrap();
                assert_eq!(reply.ids, cold.replies[0].ids, "{}", scenario.name);
                assert_eq!(finished(reply), finished(&cold.replies[0]));
            }
        }
    }
    // The hits the module documentation states.
    let hits = |s: usize| -> Vec<usize> {
        let mut core = cached_core(all[s].block_limit);
        super::warm_runs(&mut core, &all[s].runs)
            .unwrap()
            .iter()
            .map(super::Outcome::hit_tokens)
            .collect()
    };
    assert_eq!(hits(0), [0, 1136]);
    assert_eq!(hits(1), [0, 320, 0, 32, 0]);
    // (c): the five later arrivals each find the 512-token prefix the first published (on the
    // fake: 3 preemptions, 8 evictions, readmissions hitting again).
    let pressure = super::warm_runs(&mut cached_core(all[2].block_limit), &all[2].runs).unwrap();
    let first: Vec<(usize, usize)> = pressure[0].hits.iter().copied().take(5).collect();
    assert_eq!(first, [(1, 512), (2, 512), (3, 512), (4, 512), (5, 512)]);
}

#[test]
fn a_warm_run_that_hits_nothing_fails_its_requirements() {
    use super::cache::{fixed, requirements, scenarios};
    let references = oracle_shaped();
    let all = scenarios(&references, &fixed(4, 2, false), &fixed(4, 2, false)).unwrap();
    // (a) run on two cores: the second run is cold, and fails.
    let cold: Vec<_> = all[0]
        .runs
        .iter()
        .map(|run| super::warm_runs(&mut cached_core(None), std::slice::from_ref(run)).unwrap())
        .map(|mut o| o.remove(0))
        .collect();
    let failures = requirements(&all[0], &cold);
    assert_eq!(failures.len(), 1, "{failures:?}");
    assert!(failures[0].contains("run 1 hit nothing"));
}

/// E1 judges a prompt as `oracle_match` does: in the default mode a sensitive prompt over its
/// limit is information, over twice it a failure; a prompt that is not sensitive keeps E1's own
/// messages. (Whether the file is read at all, default mode only, is `sensitivity_for`'s.)
#[test]
fn e1_reads_sensitivity_as_oracle_match_does() {
    use torclm_oracle::{OracleFile, PositionScores, Tolerances};

    use super::oracle::judge_e1_prompt;

    let mut top = vec![(10, -0.5), (11, -4.5)];
    top.extend((0..18).map(|i| (1000 + i, -30.0 - f64::from(i))));
    let r = OracleFile {
        id: "p".into(),
        input_ids: vec![1],
        greedy_ids: vec![10],
        top_logprobs: vec![top.clone()],
        teacher_forced: None,
    };
    let scores = |shift: f64| {
        vec![PositionScores {
            top: top.clone(),
            of_reference_top: top.iter().map(|e| e.1 - shift).collect(),
        }]
    };
    let tol = Tolerances {
        delta: 1.0,
        epsilon: 10.0,
        epsilon_mean: 10.0,
        epsilon_nll: 0.01,
        epsilon_nll_corpus: 0.01,
    };
    let ids: &[u32] = &[10];
    assert_eq!(
        judge_e1_prompt(&r, Some(ids), &scores(0.005), &tol, true),
        (vec![], None)
    );
    // Over its limit, within twice it.
    let (broken, info) = judge_e1_prompt(&r, Some(ids), &scores(0.015), &tol, true);
    assert!(broken.is_empty());
    assert!(info.is_some_and(|i| i.contains("p sensitive: OVER LIMIT")));
    let (broken, info) = judge_e1_prompt(&r, Some(ids), &scores(0.015), &tol, false);
    assert_eq!(broken.len(), 1);
    assert!(broken[0].starts_with("p teacher-forced: "), "{broken:?}");
    assert!(info.is_none());
    // Over twice it: a failure, sensitive or not.
    let (broken, _) = judge_e1_prompt(&r, Some(ids), &scores(0.025), &tol, true);
    assert!(broken[0].contains("over twice its limit"), "{broken:?}");
    // A free run outside the tied set, with no forced scores: E1's own free-run message.
    let (broken, _) = judge_e1_prompt(&r, Some(&[11]), &[], &tol, true);
    assert!(broken[0].starts_with("p free run: Fail"), "{broken:?}");
}

#[test]
fn pressure_blocks_keep_128_for_0_3_0_and_fill_for_shorter_runs() {
    use super::pressure::pressure_blocks;
    // The 8 prompts' tokens, and the ids of 0.3.0's BF16 and FP8 runs (408 and 404 ids): 128.
    let prompts = [19, 1143, 93, 348, 40, 44, 45, 88];
    let with = |ids: [usize; 8]| -> Vec<(usize, usize)> { prompts.into_iter().zip(ids).collect() };
    assert_eq!(
        pressure_blocks(&with([11, 64, 16, 62, 64, 64, 63, 64])),
        128
    );
    assert_eq!(
        pressure_blocks(&with([11, 64, 11, 62, 64, 64, 64, 64])),
        128
    );
    // The block-scaled FP8 checkpoint on an FP8 KV cache (393 ids): fewer, so the pool still fills.
    assert_eq!(
        pressure_blocks(&with([11, 64, 11, 62, 64, 64, 53, 64])),
        123
    );
}
