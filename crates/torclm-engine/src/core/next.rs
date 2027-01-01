//! A request's next id from its step's row: the logits (forced, sampled) or the device's
//! greedy choice (0.7.0), then the stops.

use super::{Ending, Request};
use crate::events::{Event, FinishReason};
use crate::greedy::{check_finite, log_softmax, top_k};
use crate::request::Seq;
use crate::{EngineError, apply_penalties, sample};

impl Request {
    /// Whether the device's greedy choice is the id the host would give from this request's
    /// next row: greedy (temperature 0) with no penalty, no log-probabilities and no captured
    /// logits (a forced id needs only the row to be finite, which the device checks too).
    pub(super) fn greedy_on_device(&self) -> bool {
        let o = &self.options;
        o.sampling.temperature == 0.0
            && !o.sampling.penalized()
            && o.top_logprobs == 0
            && !o.capture_logits
    }
}

/// What a step gave a logit row: its logits, or its greedy id chosen on the device, or (on the
/// device) the index of a value that is not finite.
#[derive(Clone)]
pub(super) enum Choice {
    Logits(Vec<f32>),
    Id(u32),
    NotFinite(usize),
}

/// Chooses `seq`'s next id from its logits `row` (forced, else sampled keyed by the id's
/// position), sends it, and returns how the request ends, if it does.
pub(super) fn next_id(
    seq: &mut Seq,
    request: &mut Request,
    row: Choice,
    bound: usize,
) -> Option<Ending> {
    let index = request.generated;
    // The id's position: the prompt length plus its index in the reply.
    let position = seq.tokens.len();
    let options = &request.options;
    let row = match row {
        Choice::Logits(row) => row,
        Choice::Id(device) => {
            // `greedy_on_device`: a forced id, or the greedy choice made on the device (the row
            // was finite, or the step would have said so).
            let id = options.forced.get(index).copied().unwrap_or(device);
            return emit(seq, request, id, Vec::new(), None, bound);
        }
        Choice::NotFinite(at) => {
            let e = EngineError::NonFinite {
                position: None,
                index: at,
            };
            return Some(Ending::Failed(format!("generated position {index}: {e}")));
        }
    };
    let chosen = match options.forced.get(index) {
        Some(&id) => check_finite(&row).map(|()| id),
        None => {
            let position = u32::try_from(position).unwrap_or(u32::MAX);
            if options.sampling.penalized() && !request.counts.is_empty() {
                // The penalties apply to a copy: the logprobs and captured logits stay raw (as
                // vLLM's default `raw_logprobs`).
                let mut penalized = row.clone();
                apply_penalties(&mut penalized, &options.sampling, &request.counts);
                sample(&penalized, &options.sampling, position)
            } else {
                sample(&row, &options.sampling, position)
            }
        }
    };
    let id = match chosen {
        Ok(id) => id,
        Err(e) => {
            return Some(Ending::Failed(format!("generated position {index}: {e}")));
        }
    };
    let top_logprobs = if options.top_logprobs > 0 {
        top_k(&log_softmax(&row), options.top_logprobs)
    } else {
        Vec::new()
    };
    let logits = options.capture_logits.then_some(row);
    emit(seq, request, id, top_logprobs, logits, bound)
}

/// Records the request's next `id` and sends it with its log-probabilities and logits, then
/// says whether the request ends.
fn emit(
    seq: &mut Seq,
    request: &mut Request,
    id: u32,
    top_logprobs: Vec<(u32, f64)>,
    logits: Option<Vec<f32>>,
    bound: usize,
) -> Option<Ending> {
    let index = request.generated;
    let options = &request.options;
    // The first token says how much of the prompt the cache held (admitted before it was sent).
    let cached_tokens = (index == 0).then(|| seq.cached_tokens.unwrap_or(0));
    seq.tokens.push(id);
    request.generated += 1;
    if options.sampling.penalized() {
        *request.counts.entry(id).or_insert(0) += 1;
    }
    let sent = request.events.send(Event::Token {
        id,
        top_logprobs,
        logits,
        cached_tokens,
        queued: if index == 0 {
            request.clock.queued()
        } else {
            None
        },
    });
    if sent.is_err() {
        // Nobody listens: a cancel.
        return Some(Ending::Gone);
    }
    if options.stop_ids.contains(&id) {
        Some(Ending::Finished(FinishReason::Eos))
    } else if options.max_tokens == Some(request.generated) {
        Some(Ending::Finished(FinishReason::MaxTokens))
    } else if seq.tokens.len() >= bound {
        // Prompt + reply fill the bound: there is no position for another id.
        Some(Ending::Finished(FinishReason::ContextFull))
    } else {
        None
    }
}
