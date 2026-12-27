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

    /// The request's speculative decoding counts, once it finished having speculated.
    pub fn spec(&self) -> Option<SpecStats> {
        self.spec
    }

    /// Folds the next event (`None`: the events ended) into the reply. After an outcome other
    /// than [`Outcome::Text`], the reply is over and every later call fails.
    pub fn on_event(&mut self, event: Option<Event>) -> Outcome {
        if self.ended {
            return self.fail("the reply already ended".to_string(), false, true);
        }
        match event {
            Some(Event::Token {
                id, cached_tokens, ..
            }) => {
                if cached_tokens.is_some() {
                    self.cached_tokens = cached_tokens;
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

#[cfg(test)]
mod tests {
    use super::*;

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
