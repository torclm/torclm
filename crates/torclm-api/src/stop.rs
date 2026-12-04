//! Stop strings over a stream of text pieces.

/// What [`StopMatcher::push`] decided about a piece of text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopOutcome {
    /// This text is safe to send (possibly empty); more may follow.
    Emit(String),
    /// A stop string completed: this is the text before it, and the reply ends.
    Stopped(String),
}

/// Finds the stop strings of a request in streamed text, wherever the pieces cut them.
///
/// It holds back the longest tail of what it has seen that is a prefix of a stop string (that
/// tail may be the start of one), so no piece of a stop string is ever emitted. When several
/// stop strings occur, the one that completes first wins (the one a character-by-character
/// stream would meet first), whatever the piece sizes were.
#[derive(Debug, Clone)]
pub struct StopMatcher {
    stops: Vec<String>,
    held: String,
    stopped: bool,
}

impl StopMatcher {
    /// A matcher for `stops`; empty strings are ignored (they would match everywhere).
    pub fn new(stops: Vec<String>) -> StopMatcher {
        StopMatcher {
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            held: String::new(),
            stopped: false,
        }
    }

    /// Adds the next piece of text.
    pub fn push(&mut self, text: &str) -> StopOutcome {
        if self.stopped {
            return StopOutcome::Stopped(String::new());
        }
        self.held.push_str(text);
        // The match that ends first; on a tie, the one that starts first.
        let found = self
            .stops
            .iter()
            .filter_map(|stop| {
                self.held
                    .find(stop.as_str())
                    .map(|at| (at + stop.len(), at))
            })
            .min();
        if let Some((_, at)) = found {
            self.stopped = true;
            self.held.truncate(at);
            return StopOutcome::Stopped(std::mem::take(&mut self.held));
        }
        let keep = self.held_tail_len();
        let release = self.held.len() - keep;
        let out = self.held[..release].to_string();
        self.held.drain(..release);
        StopOutcome::Emit(out)
    }

    /// The reply ended without a stop string: releases what was held back.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }

    /// Length in bytes of the longest tail of `held` that is a proper prefix of a stop string.
    fn held_tail_len(&self) -> usize {
        let longest = self.stops.iter().map(String::len).max().unwrap_or(0);
        (1..longest.min(self.held.len() + 1))
            .rev()
            .find(|&k| {
                let from = self.held.len() - k;
                self.held.is_char_boundary(from)
                    && self.stops.iter().any(|s| {
                        s.len() > k && s.as_bytes().starts_with(&self.held.as_bytes()[from..])
                    })
            })
            .unwrap_or(0)
    }
}
