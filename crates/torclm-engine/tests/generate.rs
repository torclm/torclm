//! The loop and teacher-forced scoring against a fake model whose logits favour `last token + 1`.

use torclm_engine::{EngineError, GenerateOptions, Step, StopReason, generate, score};
use torclm_model::{BatchError, StepBatch};

/// A fake model: for each logit row, the logits favour the row's token + 1 (logit 1.0 for it,
/// 0.0 for the rest), over a vocabulary of `VOCAB`. It records every batch it is given and
/// refuses one that does not fit its capacity or its step rows, as a real session does.
struct Fake {
    capacity: usize,
    max_rows: usize,
    batches: Vec<StepBatch>,
    /// When set, the logit at this index is NaN in every row.
    nan_at: Option<usize>,
}

const VOCAB: usize = 16;

impl Fake {
    fn new(capacity: usize) -> Fake {
        Fake {
            capacity,
            max_rows: capacity,
            batches: Vec::new(),
            nan_at: None,
        }
    }
}

impl Step for Fake {
    fn step(&mut self, batch: &StepBatch) -> Result<Vec<Vec<f32>>, EngineError> {
        batch.check_fits(self.capacity)?;
        batch.check_tokens(VOCAB)?;
        assert!(
            batch.rows().len() <= self.max_rows,
            "a step of {} rows, the model holds {}",
            batch.rows().len(),
            self.max_rows
        );
        self.batches.push(batch.clone());
        Ok(batch
            .logit_rows()
            .iter()
            .map(|&r| {
                let next = (batch.rows()[r].token as usize + 1) % VOCAB;
                let mut row = vec![0.0_f32; VOCAB];
                row[next] = 1.0;
                if let Some(i) = self.nan_at {
                    row[i] = f32::NAN;
                }
                row
            })
            .collect())
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn max_rows(&self) -> usize {
        self.max_rows
    }

    fn pool_blocks(&self) -> usize {
        self.capacity.div_ceil(16)
    }

    fn vocab(&self) -> usize {
        VOCAB
    }
}

fn options(max_tokens: Option<usize>, eos: &[u32]) -> GenerateOptions {
    GenerateOptions {
        max_tokens,
        eos: eos.to_vec(),
        top_logprobs: 0,
    }
}

/// (token, position) of every row of a batch.
fn rows(batch: &StepBatch) -> Vec<(u32, u32)> {
    batch.rows().iter().map(|r| (r.token, r.position)).collect()
}

#[test]
fn stops_at_eos() {
    let mut model = Fake::new(64);
    let mut streamed = Vec::new();
    let out = generate(&mut model, &[1, 2, 3, 4], &options(None, &[7]), &mut |id| {
        streamed.push(id)
    })
    .unwrap();
    assert_eq!(out.ids, vec![5, 6, 7]);
    assert_eq!(out.stop, StopReason::Eos(7));
    assert_eq!(streamed, out.ids, "every id is streamed, the EOS included");
    assert_eq!(out.prompt_tokens, 4);
    // One prefill of the whole prompt (logits of its last row), then one row per decode step.
    assert_eq!(model.batches.len(), 3);
    assert_eq!(
        rows(&model.batches[0]),
        vec![(1, 0), (2, 1), (3, 2), (4, 3)]
    );
    assert_eq!(model.batches[0].logit_rows(), &[3]);
    assert_eq!(rows(&model.batches[1]), vec![(5, 4)]);
    assert_eq!(rows(&model.batches[2]), vec![(6, 5)]);
    assert_eq!(model.batches[2].logit_rows(), &[0]);
}

#[test]
fn stops_at_max_tokens() {
    let mut model = Fake::new(64);
    let out = generate(
        &mut model,
        &[1, 2, 3, 4],
        &options(Some(2), &[7]),
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(out.ids, vec![5, 6]);
    assert_eq!(out.stop, StopReason::MaxTokens);
    assert_eq!(model.batches.len(), 2, "no step after the last token");
}

#[test]
fn stops_when_context_full() {
    let mut model = Fake::new(6);
    let out = generate(&mut model, &[1, 2, 3, 4], &options(None, &[]), &mut |_| {}).unwrap();
    // Positions 0-3 prompt, 4 and 5 for the first two generated ids; the third id has no
    // position to be fed at.
    assert_eq!(out.ids, vec![5, 6, 7]);
    assert_eq!(out.stop, StopReason::ContextFull);
    let last = model.batches.last().unwrap();
    assert_eq!(
        rows(last),
        vec![(6, 5)],
        "never a position at or past the capacity"
    );
}

#[test]
fn prompt_too_long_is_refused() {
    let mut model = Fake::new(6);
    let err = generate(&mut model, &[1; 7], &options(None, &[]), &mut |_| {}).unwrap_err();
    assert!(
        matches!(
            err,
            EngineError::PromptTooLong {
                tokens: 7,
                context: 6
            }
        ),
        "{err:?}"
    );
    assert!(model.batches.is_empty(), "refused before any step");

    let out = generate(&mut model, &[1; 6], &options(None, &[]), &mut |_| {}).unwrap();
    assert_eq!(out.ids, vec![2]);
    assert_eq!(out.stop, StopReason::ContextFull);
}

#[test]
fn eos_wins_over_max_tokens_and_a_full_context() {
    let mut model = Fake::new(5);
    let out = generate(
        &mut model,
        &[1, 2, 3, 4],
        &options(Some(1), &[5]),
        &mut |_| {},
    )
    .unwrap();
    assert_eq!((out.ids, out.stop), (vec![5], StopReason::Eos(5)));
}

#[test]
fn empty_prompt_and_out_of_vocabulary_ids_are_refused() {
    let mut model = Fake::new(8);
    let err = generate(&mut model, &[], &options(None, &[]), &mut |_| {}).unwrap_err();
    assert!(matches!(err, EngineError::EmptyPrompt), "{err:?}");
    let err = generate(&mut model, &[1, 16], &options(None, &[]), &mut |_| {}).unwrap_err();
    assert!(
        matches!(
            err,
            EngineError::Batch(BatchError::TokenOutOfRange {
                row: 1,
                token: 16,
                ..
            })
        ),
        "{err:?}"
    );
    assert!(model.batches.is_empty(), "refused before any step");
}

#[test]
fn non_finite_logits_name_the_position() {
    let mut model = Fake::new(8);
    model.nan_at = Some(3);
    let err = generate(&mut model, &[1, 2], &options(None, &[]), &mut |_| {}).unwrap_err();
    assert!(
        matches!(
            err,
            EngineError::NonFinite {
                position: Some(0),
                index: 3
            }
        ),
        "{err:?}"
    );
}

#[test]
fn top_logprobs_are_kept_per_generated_id() {
    let mut model = Fake::new(64);
    let opts = GenerateOptions {
        top_logprobs: 2,
        ..options(Some(2), &[])
    };
    let out = generate(&mut model, &[1], &opts, &mut |_| {}).unwrap();
    assert_eq!(out.top_logprobs.len(), 2);
    let top = &out.top_logprobs[0];
    assert_eq!(top.len(), 2);
    assert_eq!(top[0].0, 2, "the first entry is the greedy id");
    assert_eq!(top[1].0, 0, "ties to the lower id");
    let z = (1.0_f64).exp() + 15.0;
    assert!((top[0].1 - (1.0 - z.ln())).abs() < 1e-12);
}

#[test]
fn score_asks_for_the_right_rows() {
    // The forced-decode shape of the references (owner's decision): the prompt prefilled, its
    // last row scored, then each continuation id but the last fed alone at the next position.
    let mut model = Fake::new(64);
    let reference_top = vec![vec![8, 9]; 4];
    let scores = score(&mut model, &[1, 2, 3], &[9, 4, 6, 2], &reference_top).unwrap();
    assert_eq!(model.batches.len(), 4);
    assert_eq!(rows(&model.batches[0]), vec![(1, 0), (2, 1), (3, 2)]);
    assert_eq!(model.batches[0].logit_rows(), &[2]);
    for (step, (id, position)) in [(9, 3), (4, 4), (6, 5)].into_iter().enumerate() {
        let batch = &model.batches[step + 1];
        assert_eq!(rows(batch), vec![(id, position)]);
        assert_eq!(batch.logit_rows(), &[0]);
    }
    assert_eq!(scores.len(), 4);
    // Position 0 follows token 3 (favours 4); position 1 follows the fed 9 (favours 10).
    assert_eq!(scores[0].top[0].0, 4);
    assert_eq!(scores[1].top[0].0, 10);
    assert_eq!(scores[0].top.len(), 20.min(VOCAB));
    let z = (1.0_f64).exp() + 15.0;
    let other = -z.ln();
    // Of the reference's ids 8 and 9: at position 1 (favouring 10) both are "other".
    assert_eq!(scores[1].of_reference_top.len(), 2);
    assert!(
        scores[1]
            .of_reference_top
            .iter()
            .all(|lp| (lp - other).abs() < 1e-12)
    );
    // At position 3 (after the fed 6, favouring 7), and at position 0, likewise; the reference
    // order is kept.
    let mut model = Fake::new(64);
    let s = score(&mut model, &[7], &[1], &[vec![9, 8, 0]]).unwrap();
    let favoured = 1.0 - z.ln();
    assert!((s[0].of_reference_top[0] - other).abs() < 1e-12);
    assert!((s[0].of_reference_top[1] - favoured).abs() < 1e-12);
    assert_eq!(model.batches.len(), 1, "one id scored: the prefill alone");
}

#[test]
fn score_refuses_what_does_not_fit_or_match() {
    let mut model = Fake::new(5);
    // 3 prompt tokens + 3 fed ids = positions 0..6, one more than the capacity.
    let err = score(&mut model, &[1, 2, 3], &[1, 2, 3, 4], &vec![vec![1]; 4]).unwrap_err();
    assert!(
        matches!(
            err,
            EngineError::PromptTooLong {
                tokens: 6,
                context: 5
            }
        ),
        "{err:?}"
    );
    let err = score(&mut model, &[1, 2], &[1, 2], &[vec![1]]).unwrap_err();
    assert!(matches!(err, EngineError::Shape(_)), "{err:?}");
    let err = score(&mut model, &[1, 2], &[1, 2], &[vec![1], vec![99]]).unwrap_err();
    assert!(matches!(err, EngineError::Shape(_)), "{err:?}");
    assert!(model.batches.is_empty(), "refused before any step");
}

#[test]
fn score_refuses_non_finite_logits_naming_the_position() {
    // Prefill (position 0) is clean; the NaN appears from the first fed id on (position 1).
    struct NanAfterPrefill(Fake);
    impl Step for NanAfterPrefill {
        fn step(&mut self, batch: &StepBatch) -> Result<Vec<Vec<f32>>, EngineError> {
            self.0.nan_at = (!self.0.batches.is_empty()).then_some(5);
            self.0.step(batch)
        }
        fn capacity(&self) -> usize {
            self.0.capacity()
        }
        fn max_rows(&self) -> usize {
            self.0.max_rows()
        }
        fn pool_blocks(&self) -> usize {
            self.0.pool_blocks()
        }
        fn vocab(&self) -> usize {
            self.0.vocab()
        }
    }
    let mut model = NanAfterPrefill(Fake::new(64));
    let err = score(
        &mut model,
        &[1, 2],
        &[3, 4, 5],
        &[vec![1], vec![1], vec![1]],
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            EngineError::NonFinite {
                position: Some(1),
                index: 5
            }
        ),
        "{err:?}"
    );
}

#[test]
fn long_prompt_is_chunked() {
    // Steps of at most 4 rows: a prompt of 10 is prefilled in steps of 4, 4 and 2 rows at
    // consecutive positions, with logits only on the last row of the last step.
    let prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let mut chunked = Fake::new(64);
    chunked.max_rows = 4;
    let out = generate(&mut chunked, &prompt, &options(Some(3), &[]), &mut |_| {}).unwrap();
    let prefill: Vec<Vec<(u32, u32)>> = chunked.batches[..3].iter().map(rows).collect();
    assert_eq!(
        prefill,
        vec![
            vec![(1, 0), (2, 1), (3, 2), (4, 3)],
            vec![(5, 4), (6, 5), (7, 6), (8, 7)],
            vec![(9, 8), (10, 9)],
        ]
    );
    let logit_rows: Vec<&[usize]> = chunked.batches[..3]
        .iter()
        .map(|b| b.logit_rows())
        .collect();
    assert_eq!(logit_rows, vec![&[][..], &[][..], &[1][..]]);
    assert_eq!(
        rows(&chunked.batches[3]),
        vec![(11, 10)],
        "then one row a step"
    );

    // The same ids as a model that prefills the prompt in one step, and the same for scoring.
    let mut whole = Fake::new(64);
    let unchunked = generate(&mut whole, &prompt, &options(Some(3), &[]), &mut |_| {}).unwrap();
    assert_eq!(out.ids, unchunked.ids);
    assert_eq!(whole.batches[0].rows().len(), 10);
    let reference_top = vec![vec![11], vec![12]];
    let mut chunked = Fake::new(64);
    chunked.max_rows = 4;
    let scored = score(&mut chunked, &prompt, &[11, 12], &reference_top).unwrap();
    let mut whole = Fake::new(64);
    assert_eq!(
        scored,
        score(&mut whole, &prompt, &[11, 12], &reference_top).unwrap()
    );
    assert_eq!(
        chunked.batches.len(),
        3 + 1,
        "three prefill steps, one forced decode"
    );
    // A prompt that is exactly a whole number of steps ends on a full step.
    let mut exact = Fake::new(64);
    exact.max_rows = 5;
    generate(&mut exact, &prompt, &options(Some(1), &[]), &mut |_| {}).unwrap();
    let sizes: Vec<usize> = exact.batches.iter().map(|b| b.rows().len()).collect();
    assert_eq!(sizes, vec![5, 5]);
    assert_eq!(exact.batches[1].logit_rows(), &[4]);
}
