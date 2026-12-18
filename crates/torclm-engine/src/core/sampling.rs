//! Choosing the next id of every row a step produced, and sending it.

use torclm_model::RequestId;

use super::{Ending, EngineCore, Request};
use crate::events::{Event, FinishReason};
use crate::request::Seq;
use crate::sample::{SampleInput, SampleOutput, sample_rows, threads_for};
use crate::{EngineError, Step};

impl<S: Step> EngineCore<S> {
    /// Chooses the next id of each `(request, row)`, the rows together (each draw is keyed by its
    /// own seed, position and token, so the threads change nothing), then sends them in the
    /// order given. Returns the requests that ended.
    pub(super) fn choose_and_send(
        &mut self,
        from: Vec<(RequestId, Vec<f32>)>,
        bound: usize,
    ) -> Vec<(RequestId, Ending)> {
        let threads = threads_for(from.len());
        let ids: Vec<RequestId> = from.iter().map(|(id, _)| *id).collect();
        let jobs: Vec<(Vec<f32>, SampleInput<'_>)> = from
            .into_iter()
            .map(|(id, row)| {
                // `choose_and_send`'s caller found both, and nothing ran since.
                let request = &self.requests[&id];
                let seq = self
                    .queue
                    .running
                    .iter()
                    .find(|s| s.id == id)
                    .expect("a row's request is running");
                let options = &request.options;
                let position = u32::try_from(seq.tokens.len()).unwrap_or(u32::MAX);
                // The penalties apply to a copy: the logprobs and captured logits stay raw (as
                // vLLM's default `raw_logprobs`).
                let penalized = options.sampling.penalized() && !request.counts.is_empty();
                let input = SampleInput {
                    forced: options.forced.get(request.generated).copied(),
                    sampling: options.sampling,
                    position,
                    penalty_counts: penalized.then_some(&request.counts),
                    top_logprobs: options.top_logprobs,
                };
                (row, input)
            })
            .collect();
        let outputs = sample_rows(jobs, threads);
        let mut endings = Vec::new();
        for (id, output) in ids.into_iter().zip(outputs) {
            let Some(seq) = self.queue.running.iter_mut().find(|s| s.id == id) else {
                continue;
            };
            let Some(request) = self.requests.get_mut(&id) else {
                continue;
            };
            if let Some(ending) = send_id(seq, request, output, bound) {
                endings.push((id, ending));
            }
        }
        endings
    }
}

/// Sends `seq`'s chosen id, and returns how the request ends, if it does.
fn send_id(
    seq: &mut Seq,
    request: &mut Request,
    output: SampleOutput,
    bound: usize,
) -> Option<Ending> {
    let index = request.generated;
    let options = &request.options;
    let id = match output.chosen {
        Ok(id) => id,
        Err(e) => return Some(fail_ending(index, e)),
    };
    let logits = options.capture_logits.then_some(output.row);
    // The first token says how much of the prompt the cache held (admitted before it was sent).
    let cached_tokens = (index == 0).then(|| seq.cached_tokens.unwrap_or(0));
    seq.tokens.push(id);
    request.generated += 1;
    if options.sampling.penalized() {
        *request.counts.entry(id).or_insert(0) += 1;
    }
    let sent = request.events.send(Event::Token {
        id,
        top_logprobs: output.top_logprobs,
        logits,
        cached_tokens,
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

fn fail_ending(index: usize, e: EngineError) -> Ending {
    Ending::Failed(format!("generated position {index}: {e}"))
}
