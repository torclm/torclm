//! One reply's text from the engine's events: the one path the JSON body, the SSE stream and
//! `torclm chat` share.
//!
//! Ids become text through a [`TextStream`] (whole characters only), then pass the request's
//! [`StopMatcher`]. The tail rule is the same for every caller: when the reply ends, what the stop
//! matcher held back is released, and a character still incomplete in the decoder is dropped
//! (a reply cut by `max_tokens` in the middle of an emoji ends at the last whole character).

use std::sync::Arc;

use torclm_api::{StopMatcher, StopOutcome, TextStream, Tokenizer};
use torclm_engine::{Event, FinishReason, SpecStats};

/// Why a reply ended, as the caller reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ending {
    /// The engine ended it ([`FinishReason::Eos`], [`FinishReason::MaxTokens`] or
    /// [`FinishReason::ContextFull`]).
    Engine(FinishReason),
    /// A stop string completed: the caller cancels the request in the engine.
    StopString,
}

impl Ending {
    /// The OpenAI finish reason: `stop` for an end-of-sequence id or a stop string, `length` for
    /// `max_tokens` or the context.
    pub fn api(self) -> torclm_api::FinishReason {
        match self {
            Ending::StopString | Ending::Engine(FinishReason::Eos) => {
                torclm_api::FinishReason::Stop
            }
            Ending::Engine(_) => torclm_api::FinishReason::Length,
        }
    }

    /// A word for the request's log line: `stop`, `length` or `cancelled`.
    pub fn word(self) -> &'static str {
        match self {
            Ending::Engine(FinishReason::Eos) | Ending::StopString => "stop",
            Ending::Engine(FinishReason::MaxTokens | FinishReason::ContextFull) => "length",
            Ending::Engine(FinishReason::Cancelled) => "cancelled",
        }
    }
}

/// The word of a request's log line for a finished reply: the reply's own `finish_reason`
/// (`tool_calls` when it holds function calls), else the ending's word.
pub(crate) fn finish_word(ending: Ending, finish: torclm_api::FinishReason) -> &'static str {
    match finish {
        torclm_api::FinishReason::ToolCalls => "tool_calls",
        _ => ending.word(),
    }
}

/// What one event (or the end of the events) means for the reply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// More text (often empty: a split character, a skipped control token, a held stop prefix).
    Text(String),
    /// The reply is complete: its last text, why it ended, and the counts.
    Done {
        /// The last text (released by the stop matcher, or the text before a stop string).
        text: String,
        /// Why it ended.
        ending: Ending,
        /// Tokens of the prompt.
        prompt_tokens: usize,
        /// Tokens generated (up to the one that completed a stop string).
        completion_tokens: usize,
        /// Prompt tokens the prefix cache held (from the first token, or the end).
        cached_tokens: usize,
    },
    /// The reply failed: the engine's error, its events ended without an end (the engine
    /// thread is gone: `engine_gone` is set), or the text side failed (the reply could not be
    /// decoded) while the request still runs in the engine.
    Failed {
        /// What happened (the engine's words; never the client's text).
        message: String,
        /// The events stopped without a `Finished` or an `Error`.
        engine_gone: bool,
        /// The engine has ended the request (an `Error`, a cancel, or no engine any more):
        /// nothing to cancel. `false` for a failure of the text side: the caller cancels.
        engine_ended: bool,
    },
}

/// The text side of one reply.
pub struct Reply {
    text: TextStream,
    stops: StopMatcher,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: Option<usize>,
    queued: Option<std::time::Duration>,
    spec: Option<SpecStats>,
    ended: bool,
}

impl Reply {
    /// A reply to a prompt of `prompt_tokens` ids, decoded by `tokenizer` (control tokens
    /// skipped), ended early by any of `stops`.
    pub fn new(tokenizer: &Arc<Tokenizer>, stops: Vec<String>, prompt_tokens: usize) -> Reply {
        Reply {
            text: tokenizer.text_stream(true),
            stops: StopMatcher::new(stops),
            prompt_tokens,
            completion_tokens: 0,
            cached_tokens: None,
            queued: None,
            spec: None,
            ended: false,
        }
    }

    /// Tokens of the prompt.
    pub fn prompt_tokens(&self) -> usize {
        self.prompt_tokens
    }

    /// Tokens generated so far.
    pub fn completion_tokens(&self) -> usize {
        self.completion_tokens
    }

    /// Prompt tokens the prefix cache held, once the engine said (its first token, or the end).
    pub fn cached_tokens(&self) -> Option<usize> {
        self.cached_tokens
    }

    /// The request's wait in the engine's queue, once the engine said (its first token).
    pub fn queued(&self) -> Option<std::time::Duration> {
        self.queued
    }

    /// The request's speculative decoding counts, once it finished having speculated.
    pub fn spec(&self) -> Option<SpecStats> {
        self.spec.clone()
    }

    /// Folds the next event (`None`: the events ended) into the reply. After an outcome other
    /// than [`Outcome::Text`], the reply is over and every later call fails.
    pub fn on_event(&mut self, event: Option<Event>) -> Outcome {
        if self.ended {
            return self.fail("the reply already ended".to_string(), false, true);
        }
        match event {
            Some(Event::Token {
                id,
                cached_tokens,
                queued,
                ..
            }) => {
                if cached_tokens.is_some() {
                    self.cached_tokens = cached_tokens;
                }
                if queued.is_some() {
                    self.queued = queued;
                }
                self.completion_tokens += 1;
                let piece = match self.text.push(id) {
                    Ok(piece) => piece,
                    Err(e) => return self.fail(format!("decoding the reply: {e}"), false, false),
                };
                match self.stops.push(&piece) {
                    StopOutcome::Emit(text) => Outcome::Text(text),
                    StopOutcome::Stopped(text) => self.done(text, Ending::StopString),
                }
            }
            Some(Event::Finished {
                reason: FinishReason::Cancelled,
                ..
            }) => self.fail("the request was cancelled".to_string(), false, true),
            Some(Event::Finished {
                reason,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                spec,
            }) => {
                self.spec = spec;
                self.prompt_tokens = prompt_tokens;
                self.completion_tokens = completion_tokens;
                self.cached_tokens = Some(cached_tokens);
                let tail = self.stops.finish();
                self.done(tail, Ending::Engine(reason))
            }
            Some(Event::Error(message)) => self.fail(message, false, true),
            None => self.fail(
                "the engine stopped without ending the reply".to_string(),
                true,
                true,
            ),
        }
    }

    fn done(&mut self, text: String, ending: Ending) -> Outcome {
        self.ended = true;
        Outcome::Done {
            text,
            ending,
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            // Every reply that ends has had a first token or a `Finished`, which both say.
            cached_tokens: self.cached_tokens.unwrap_or(0),
        }
    }

    fn fail(&mut self, message: String, engine_gone: bool, engine_ended: bool) -> Outcome {
        self.ended = true;
        Outcome::Failed {
            message,
            engine_gone,
            engine_ended,
        }
    }
}

/// What an event after a stop string means: the server cancelled the request when the stop
/// string completed, but the engine may have emitted ids past it in the same step (a verify step
/// gives several), and its counts come with its end. `Some(spec)` once the engine ended the
/// request (`Finished`, an error, or no engine), with its counts cut at the `kept` ids the reply
/// kept ([`SpecStats::kept`]); `None` while more events may come.
pub(crate) fn spec_after_stop(event: Option<Event>, kept: usize) -> Option<Option<SpecStats>> {
    match event {
        Some(Event::Finished { spec, .. }) => Some(spec.map(|s| s.kept(kept))),
        Some(Event::Error(_)) | None => Some(None),
        Some(Event::Token { .. }) => None,
    }
}

/// Reads `events` until the engine ends a request a stop string ended
/// ([`spec_after_stop`]): its counts for the `kept` ids.
pub(crate) async fn await_spec_after_stop(
    events: &mut tokio::sync::mpsc::UnboundedReceiver<Event>,
    kept: usize,
) -> Option<SpecStats> {
    loop {
        if let Some(spec) = spec_after_stop(events.recv().await, kept) {
            return spec;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn token(id: u32) -> Event {
        Event::Token {
            id,
            top_logprobs: Vec::new(),
            logits: None,
            cached_tokens: None,
            queued: None,
        }
    }

    /// A fake engine's events: three verify steps of 3 drafts, 2 kept (3 ids each) after the
    /// prompt's id; a stop string completes on the second id of step 2. The engine, cancelled
    /// then, has already emitted step 2's last id and ends with its whole counts; the reply
    /// reports the counts of the ids it kept.
    #[tokio::test]
    async fn spec_stats_cut_at_stop_string() {
        let fixtures = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let tokenizer = Arc::new(Tokenizer::from_dir(&fixtures).unwrap());
        // Ten ids whose text is plain, no two the same, so the stop string is one id's text.
        let ids: Vec<u32> = (0..64u32)
            .filter(|&id| {
                tokenizer
                    .decode(&[id], true)
                    .is_ok_and(|t| t.chars().count() == 1 && t.chars().all(char::is_alphanumeric))
            })
            .take(10)
            .collect();
        assert_eq!(
            ids.len(),
            10,
            "the fixture's vocabulary has ten one-letter ids"
        );
        // The prompt's id, then steps 1, 2, 3 (three ids each); the stop at the 6th id: step 2's
        // second.
        let stop = tokenizer.decode(&[ids[5]], true).unwrap();
        let mut reply = Reply::new(&tokenizer, vec![stop], 4);
        let mut done = None;
        for &id in &ids[..6] {
            if let Outcome::Done {
                ending,
                completion_tokens,
                ..
            } = reply.on_event(Some(token(id)))
            {
                done = Some((ending, completion_tokens));
            }
        }
        let (ending, kept) = done.expect("the stop string ended the reply");
        assert_eq!((ending, kept), (Ending::StopString, 6));

        let mut whole = SpecStats::default();
        for _ in 0..3 {
            whole.record_step(3, 2);
        }
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        tx.send(token(ids[6])).unwrap();
        tx.send(Event::Finished {
            reason: FinishReason::Cancelled,
            prompt_tokens: 4,
            completion_tokens: 7,
            cached_tokens: 0,
            spec: Some(whole),
        })
        .unwrap();
        let spec = await_spec_after_stop(&mut rx, kept)
            .await
            .expect("the request speculated");
        // Step 1 whole (3 drafted, 2 kept); step 2 cut after 2 ids: both drafts at those
        // positions checked and kept.
        assert_eq!((spec.drafted, spec.accepted, spec.steps), (5, 4, 2));
        assert!(spec.accepted <= spec.drafted);
        assert!(spec.steps <= kept);
        // An engine gone or failing gives no counts, and ends the wait.
        assert_eq!(spec_after_stop(None, kept), Some(None));
        assert_eq!(spec_after_stop(Some(token(1)), kept), None);
    }

    #[test]
    fn the_log_word_is_the_replys_finish_reason() {
        use torclm_api::FinishReason as Api;
        let eos = Ending::Engine(FinishReason::Eos);
        assert_eq!(finish_word(eos, Api::ToolCalls), "tool_calls");
        assert_eq!(finish_word(eos, eos.api()), "stop");
        let full = Ending::Engine(FinishReason::ContextFull);
        assert_eq!(finish_word(full, full.api()), "length");
        assert_eq!(finish_word(Ending::StopString, Api::Stop), "stop");
    }
}
