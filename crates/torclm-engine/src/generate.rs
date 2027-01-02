//! The single-request loop and teacher-forced scoring, over anything that runs a step.
//!
//! Both have the shape of the reference outputs (`transformers` decoding with a KV cache): one
//! prefill step over the whole prompt, whose last row gives the first token's logits, then one row
//! per step at the next position. A prompt longer than a step's rows ([`Step::max_rows`]) is
//! prefilled in chunks of that many rows, the logits on the last. [`generate`] feeds back its own
//! greedy choice; [`score`] feeds the ids it is given (the reference's), which is the "forced
//! decode" the oracle rule compares (owner's decision: the same shape as the references, not one
//! pass over the whole sequence, so the two differ by the implementation and not by the matrix
//! shapes).

use std::time::Instant;

use torclm_model::{RequestId, Row, RowKind, StepBatch};
use torclm_oracle::PositionScores;

use crate::EngineError;
use crate::greedy::{argmax_lowest_id, check_finite, log_softmax, top_k};

/// How many `(id, log-probability)` pairs [`score`] keeps of the candidate's own ranking: the
/// reference's top-k.
pub const SCORED_TOP: usize = 20;

/// Something that runs one forward step: a loaded model ([`crate::Session`]) or a test's fake.
pub trait Step {
    /// Runs `batch` and returns the logits of its logit rows, in the order of
    /// `batch.logit_rows()`, each `vocab()` wide.
    fn step(&mut self, batch: &StepBatch) -> Result<Vec<Vec<f32>>, EngineError>;

    /// Runs `batch` and returns, for each of its logit rows in the order of
    /// `batch.logit_rows()`, its greedy id (the largest logit, ties to the lowest id, as
    /// [`argmax_lowest_id`]) or the index of its first non-finite logit, and the rows' logits
    /// when the batch asks for them ([`StepBatch::want_logits`]). A non-finite row fails only
    /// that row (the engine fails only the request that owns it).
    ///
    /// By default the host's choice over [`step`](Step::step)'s logits (a test's fake); a loaded
    /// model ([`crate::Session`]) chooses on the device and copies one word a row (0.7.0).
    fn step_choices(&mut self, batch: &StepBatch) -> Result<StepChoices, EngineError> {
        let logits = self.step(batch)?;
        let choices = logits
            .iter()
            .map(|row| match argmax_lowest_id(row) {
                Ok(id) => Ok(Ok(id)),
                Err(EngineError::NonFinite { index, .. }) => Ok(Err(index)),
                Err(e) => Err(e),
            })
            .collect::<Result<Vec<_>, EngineError>>()?;
        Ok(StepChoices {
            choices,
            logits: batch.wants_logits().then_some(logits),
        })
    }

    /// [`step_choices`](Step::step_choices) for a caller that has no use for a non-finite row:
    /// the greedy ids, or an error naming the first such row's index
    /// ([`EngineError::NonFinite`]), as on the host.
    fn step_argmax(&mut self, batch: &StepBatch) -> Result<StepOut, EngineError> {
        let out = self.step_choices(batch)?;
        let ids = out
            .choices
            .into_iter()
            .map(|c| {
                c.map_err(|index| EngineError::NonFinite {
                    position: None,
                    index,
                })
            })
            .collect::<Result<Vec<u32>, EngineError>>()?;
        Ok(StepOut {
            ids,
            logits: out.logits,
        })
    }

    /// Runs `batch` and samples each of its logit rows, in the order of `batch.logit_rows()`,
    /// under `rows[i]` (0.9.0 W7): the id the host sampler draws, or the row's logits when the
    /// host must decide it (the row asked for it, or the device sampler fell back). A loaded
    /// model ([`crate::Session`]) samples on the device and copies one word a row, and the
    /// logits of the rows left to the host.
    ///
    /// By default the device sampler's CPU model over [`step`](Step::step)'s logits (a test's
    /// fake): a row that is not BF16-exact, which a device never holds, is left to the host.
    fn step_sampled(
        &mut self,
        batch: &StepBatch,
        rows: &[torclm_kernels::sample::select::Params],
    ) -> Result<Vec<Sampled>, EngineError> {
        let logits = self.step(batch)?;
        if logits.len() != rows.len() {
            return Err(EngineError::Shape(format!(
                "{} sampler rows for {} logit rows",
                rows.len(),
                logits.len()
            )));
        }
        Ok(logits
            .into_iter()
            .zip(rows)
            .map(|(row, p)| {
                let exact = row.iter().all(|v| v.to_bits() & 0xffff == 0);
                let word =
                    torclm_kernels::sample::model(&row, p, crate::sample::DEVICE_CANDIDATE_LIMIT);
                match torclm_kernels::sample::decode(word) {
                    Ok(id) if exact && !row.is_empty() => Sampled::Id(id),
                    _ => Sampled::Logits(row),
                }
            })
            .collect())
    }

    /// Positions one request may use (its context cap).
    fn capacity(&self) -> usize;

    /// The most rows one step may hold.
    fn max_rows(&self) -> usize;

    /// The most requests one step may hold (an engine over the model runs at most this many at
    /// once). By default one a row: a model whose steps take any batch of `max_rows` rows.
    fn max_sequences(&self) -> usize {
        self.max_rows()
    }

    /// Blocks of 16 token slots in the KV pool, shared by every request.
    fn pool_blocks(&self) -> usize;

    /// Width of a row of logits; token ids are below it.
    fn vocab(&self) -> usize;

    /// Switches the recording of [`last_phases`](Step::last_phases) on or off (off by default:
    /// a model that records nothing ignores it).
    fn set_phase_timing(&mut self, _on: bool) {}

    /// Whether the last step replayed a captured graph (`None`: the model does not say). Read by
    /// the event stream's `step.decode`; a model with no graphs keeps the default.
    fn last_replayed(&self) -> Option<bool> {
        None
    }

    /// Where the last step's time went, when recording is on and the model records it.
    fn last_phases(&self) -> Option<StepPhases> {
        None
    }

    /// The model's EAGLE-3 draft head, when it has one (0.7.0 V11): the rows a draft pass holds
    /// and the slots that keep a request's last draft output. `None` by default.
    fn draft_head(&self) -> Option<crate::spec::DraftLimits> {
        None
    }

    /// Runs one draft pass ([`crate::spec::DraftPass`]) and returns the draft of each of its
    /// outputs (`None`: not finite). Refused by a model without a draft head.
    fn draft(&mut self, _pass: &crate::spec::DraftPass) -> Result<Vec<Option<u32>>, EngineError> {
        Err(EngineError::Options(
            "this model has no EAGLE-3 draft head".to_string(),
        ))
    }

    /// Runs a step's EAGLE-3 chain ([`crate::spec::eagle3`]) on the device as one sequence of
    /// captured passes (0.8.0 W5), when the model has it graphed for this chain: for each of
    /// `rows`, its drafts after the first, in order (`None` where one is not finite; the
    /// caller stops that request's drafts there). `Ok(None)`, the default, when it does not:
    /// the caller then runs the chain pass by pass with [`draft`](Step::draft).
    fn draft_chain(
        &mut self,
        _rows: &[torclm_model::draft::ChainRow],
    ) -> Result<Option<Vec<Vec<Option<u32>>>>, EngineError> {
        Ok(None)
    }

    /// Whether [`draft_chain`](Step::draft_chain) may run a chain on the device (graphs captured
    /// and on): the caller builds the chain's rows only then. False by default.
    fn draft_chain_on(&self) -> bool {
        false
    }
}

/// What [`Step::step_argmax`] returns: the greedy id of each logit row, and their logits when
/// the batch asked for them.
#[derive(Debug, Clone, PartialEq)]
pub struct StepOut {
    /// The greedy ids, in the order of `batch.logit_rows()`.
    pub ids: Vec<u32>,
    /// The logits of the same rows (`vocab` wide), when `batch.wants_logits()`.
    pub logits: Option<Vec<Vec<f32>>>,
}

/// What [`Step::step_choices`] returns: each logit row's greedy id, or the index of its first
/// non-finite logit, and the rows' logits when the batch asked for them.
#[derive(Debug, Clone, PartialEq)]
pub struct StepChoices {
    /// Per logit row, in the order of `batch.logit_rows()`.
    pub choices: Vec<Result<u32, usize>>,
    /// The logits of the same rows, when `batch.wants_logits()`.
    pub logits: Option<Vec<Vec<f32>>>,
}

/// What [`Step::step_sampled`] gives a logit row.
#[derive(Debug, Clone, PartialEq)]
pub enum Sampled {
    /// The id drawn (the host sampler's for the row's settings, seed and position).
    Id(u32),
    /// The row's logits: the host decides it.
    Logits(Vec<f32>),
}

/// Where one model step's host time went (the bench's phase times, [`crate::PhaseTimes`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepPhases {
    /// Laying out the inputs and copying them to the device.
    pub stage: std::time::Duration,
    /// Launching the kernels, or replaying their graph.
    pub launch: std::time::Duration,
    /// Waiting for the logits to reach the host.
    pub wait: std::time::Duration,
    /// Whether the step replayed a captured graph.
    pub replayed: bool,
}

/// What a generation is asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerateOptions {
    /// Stop after this many generated ids (`None`: only an EOS or the context stops it).
    pub max_tokens: Option<usize>,
    /// Ids that end the reply. The EOS id itself is returned and streamed.
    pub eos: Vec<u32>,
    /// How many `(id, log-probability)` pairs to keep at each generated position (0: none).
    pub top_logprobs: usize,
}

/// Why a generation stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The model chose this end-of-sequence id (the last of the ids).
    Eos(u32),
    /// `max_tokens` ids were generated.
    MaxTokens,
    /// The next id would need a position at or past the context capacity.
    ContextFull,
}

/// A finished generation.
#[derive(Debug, Clone, PartialEq)]
pub struct Generated {
    /// The generated ids, in order.
    pub ids: Vec<u32>,
    /// At each generated position, the best `top_logprobs` `(id, log-probability)` pairs (empty
    /// lists when none were asked for).
    pub top_logprobs: Vec<Vec<(u32, f64)>>,
    /// Why it stopped.
    pub stop: StopReason,
    /// Tokens of the prompt.
    pub prompt_tokens: usize,
    /// Wall-clock seconds of the prefill step, logits included.
    pub prefill_seconds: f64,
    /// Wall-clock seconds of the decode steps, all together.
    pub decode_seconds: f64,
}

/// Rows of request 0: `tokens` at positions `first..`, with the logits of `logit_rows`.
fn batch(
    tokens: &[u32],
    first: usize,
    kind: RowKind,
    logit_rows: Vec<usize>,
) -> Result<StepBatch, EngineError> {
    let rows = tokens
        .iter()
        .enumerate()
        .map(|(i, &token)| {
            let position = u32::try_from(first + i)
                .map_err(|_| EngineError::Shape(format!("position {} past u32", first + i)))?;
            Ok(Row {
                request: RequestId(0),
                position,
                token,
                kind,
            })
        })
        .collect::<Result<Vec<_>, EngineError>>()?;
    Ok(StepBatch::new(rows, logit_rows)?)
}

/// Runs `batch` and returns its one logit row, refusing another count or width.
fn one_row<S: Step>(model: &mut S, batch: &StepBatch) -> Result<Vec<f32>, EngineError> {
    let mut rows = model.step(batch)?;
    if rows.len() != 1 || rows[0].len() != model.vocab() {
        return Err(EngineError::Shape(format!(
            "a step asked for 1 row of {} logits returned {} rows (first {} wide)",
            model.vocab(),
            rows.len(),
            rows.first().map_or(0, Vec::len)
        )));
    }
    Ok(rows.remove(0))
}

/// Prefills every chunk of `prompt` but the last, in steps of at most `model.max_rows()` rows
/// at positions `0..`, asking for no logits; returns the first position of the last chunk.
fn prefill_head<S: Step>(model: &mut S, prompt: &[u32]) -> Result<usize, EngineError> {
    let chunk = model.max_rows();
    if chunk == 0 {
        return Err(EngineError::Shape(
            "a model whose steps hold no rows".to_string(),
        ));
    }
    let mut first = 0;
    while prompt.len() - first > chunk {
        let rows = model.step(&batch(
            &prompt[first..first + chunk],
            first,
            RowKind::Prompt,
            Vec::new(),
        )?)?;
        if !rows.is_empty() {
            return Err(EngineError::Shape(format!(
                "a step asked for no logits returned {} rows",
                rows.len()
            )));
        }
        first += chunk;
    }
    Ok(first)
}

/// The last chunk of `prompt` from `first`, with the logits of its last row asked for.
fn last_chunk(prompt: &[u32], first: usize) -> Result<StepBatch, EngineError> {
    let last = prompt.len() - first - 1;
    batch(&prompt[first..], first, RowKind::Prompt, vec![last])
}

/// Prefills `prompt` at positions `0..` in steps of at most `model.max_rows()` rows, and returns
/// the logits of its last row (asked for only in the last step).
fn prefill<S: Step>(model: &mut S, prompt: &[u32]) -> Result<Vec<f32>, EngineError> {
    let first = prefill_head(model, prompt)?;
    one_row(model, &last_chunk(prompt, first)?)
}

/// Runs `batch` (one logit row) through [`Step::step_argmax`] and returns its greedy id, with
/// its logits when the batch asks for them; refuses another count or width.
fn one_choice<S: Step>(
    model: &mut S,
    batch: &StepBatch,
) -> Result<(u32, Option<Vec<f32>>), EngineError> {
    let out = model.step_argmax(batch)?;
    let logits = match out.logits {
        Some(mut rows) if batch.wants_logits() => {
            if rows.len() != 1 || rows[0].len() != model.vocab() {
                return Err(EngineError::Shape(format!(
                    "a step asked for 1 row of {} logits returned {} rows",
                    model.vocab(),
                    rows.len()
                )));
            }
            Some(rows.remove(0))
        }
        None if !batch.wants_logits() => None,
        _ => {
            return Err(EngineError::Shape(
                "a step returned logits it was not asked for, or none it was".to_string(),
            ));
        }
    };
    match out.ids[..] {
        [id] if (id as usize) < model.vocab() => Ok((id, logits)),
        _ => Err(EngineError::Shape(format!(
            "a step asked for 1 greedy id returned {:?}",
            out.ids
        ))),
    }
}

/// Names the generated position in a non-finite error from the greedy functions.
fn at_position(position: usize) -> impl Fn(EngineError) -> EngineError {
    move |e| match e {
        EngineError::NonFinite { index, .. } => EngineError::NonFinite {
            position: Some(position),
            index,
        },
        other => other,
    }
}

/// Refuses an empty prompt, ids outside the vocabulary and `tokens` positions past the capacity,
/// before any step.
fn check_request<S: Step>(model: &S, prompt: &[u32], tokens: usize) -> Result<(), EngineError> {
    if prompt.is_empty() {
        return Err(EngineError::EmptyPrompt);
    }
    if tokens > model.capacity() {
        return Err(EngineError::PromptTooLong {
            tokens,
            context: model.capacity(),
        });
    }
    batch(prompt, 0, RowKind::Prompt, Vec::new())?.check_tokens(model.vocab())?;
    Ok(())
}

/// Generates greedily after `prompt`: a prefill over every prompt row (one step, or chunks of
/// [`Step::max_rows`] rows; the logits of the last row), then one row per step at the next
/// position, each new id streamed to `on_token` as soon as it is chosen. Stops at an id of
/// `options.eos` (returned), after `options.max_tokens` ids, or when the next id would need a
/// position at or past the capacity. Refused before any step when the prompt is empty, longer than
/// the capacity ([`EngineError::PromptTooLong`]) or holds an id outside the vocabulary; a
/// non-finite logit is an error naming the generated position and the token index.
pub fn generate<S: Step>(
    model: &mut S,
    prompt: &[u32],
    options: &GenerateOptions,
    on_token: &mut dyn FnMut(u32),
) -> Result<Generated, EngineError> {
    check_request(model, prompt, prompt.len())?;
    let mut out = Generated {
        ids: Vec::new(),
        top_logprobs: Vec::new(),
        stop: StopReason::MaxTokens,
        prompt_tokens: prompt.len(),
        prefill_seconds: 0.0,
        decode_seconds: 0.0,
    };
    if options.max_tokens == Some(0) {
        return Ok(out);
    }
    // The greedy id comes from the device (`Step::step_argmax`); the logits cross only when
    // log-probabilities are asked for.
    let want_logits = options.top_logprobs > 0;
    let start = Instant::now();
    let first = prefill_head(model, prompt)?;
    let mut choice = one_choice(model, &last_chunk(prompt, first)?.want_logits(want_logits))
        .map_err(at_position(0))?;
    out.prefill_seconds = start.elapsed().as_secs_f64();
    loop {
        let (id, logits) = choice;
        let top = match &logits {
            Some(logits) => top_k(&log_softmax(logits), options.top_logprobs),
            None => Vec::new(),
        };
        out.ids.push(id);
        out.top_logprobs.push(top);
        on_token(id);

        if options.eos.contains(&id) {
            out.stop = StopReason::Eos(id);
            return Ok(out);
        }
        if options.max_tokens == Some(out.ids.len()) {
            out.stop = StopReason::MaxTokens;
            return Ok(out);
        }
        // The new id is fed at the position after the last one computed.
        let next = prompt.len() + out.ids.len() - 1;
        if next >= model.capacity() {
            out.stop = StopReason::ContextFull;
            return Ok(out);
        }
        let step = batch(&[id], next, RowKind::Decode, vec![0])?.want_logits(want_logits);
        let start = Instant::now();
        choice = one_choice(model, &step).map_err(at_position(out.ids.len()))?;
        out.decode_seconds += start.elapsed().as_secs_f64();
    }
}

/// Teacher-forced scoring in the references' forced-decode shape: the prefill of `prompt` (one
/// step, or chunks of [`Step::max_rows`] rows) scores position 0 (its last row), then
/// `continuation[i]` is fed alone at position `prompt.len() + i` to score position `i + 1`, through
/// the KV cache, for every id but the last. At each position: the candidate's own
/// top-[`SCORED_TOP`] (log-probability descending, ties to the lower id, so `top[0]` is the greedy
/// choice) and its log-probabilities of the ids `reference_top[i]`, in that order.
///
/// Refused before any step when `reference_top` does not have one list per continuation id,
/// an id is outside the vocabulary, or the prompt and the fed ids need more positions than
/// the capacity ([`EngineError::PromptTooLong`]).
pub fn score<S: Step>(
    model: &mut S,
    prompt: &[u32],
    continuation: &[u32],
    reference_top: &[Vec<u32>],
) -> Result<Vec<PositionScores>, EngineError> {
    let n = continuation.len();
    if reference_top.len() != n {
        return Err(EngineError::Shape(format!(
            "{n} continuation ids but {} reference top-k lists",
            reference_top.len()
        )));
    }
    let vocab = model.vocab();
    let outside = continuation
        .iter()
        .chain(reference_top.iter().flatten())
        .find(|&&id| id as usize >= vocab);
    if let Some(id) = outside {
        return Err(EngineError::Shape(format!(
            "id {id} to score is outside the vocabulary of {vocab}"
        )));
    }
    check_request(model, prompt, prompt.len() + n.saturating_sub(1))?;

    let mut scores = Vec::with_capacity(n);
    for (i, wanted) in reference_top.iter().enumerate() {
        let logits = if i == 0 {
            prefill(model, prompt)?
        } else {
            let step = batch(
                &continuation[i - 1..i],
                prompt.len() + i - 1,
                RowKind::Decode,
                vec![0],
            )?;
            one_row(model, &step)?
        };
        scores.push(position_scores(&logits, wanted).map_err(at_position(i))?);
    }
    Ok(scores)
}

/// The scores of one position from its row of logits: the candidate's own top-[`SCORED_TOP`]
/// (log-probability descending, ties to the lower id) and its log-probabilities of the ids
/// `reference_top`, in that order. [`score`]'s arithmetic, for a caller that has the logits
/// (the engine's captured rows). Refused when a logit is not finite or an id is outside the row.
pub fn position_scores(
    logits: &[f32],
    reference_top: &[u32],
) -> Result<PositionScores, EngineError> {
    check_finite(logits)?;
    if let Some(id) = reference_top
        .iter()
        .find(|&&id| id as usize >= logits.len())
    {
        return Err(EngineError::Shape(format!(
            "id {id} to score is outside a row of {} logits",
            logits.len()
        )));
    }
    let logprobs = log_softmax(logits);
    Ok(PositionScores {
        top: top_k(&logprobs, SCORED_TOP),
        of_reference_top: reference_top
            .iter()
            .map(|&id| logprobs[id as usize])
            .collect(),
    })
}
