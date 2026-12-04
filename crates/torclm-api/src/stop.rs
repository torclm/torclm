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
    stops: Vec<Stop>,
    held: String,
    stopped: bool,
}

impl StopMatcher {
    /// A matcher for `stops`; empty strings are ignored (they would match everywhere).
    pub fn new(stops: Vec<String>) -> StopMatcher {
        StopMatcher {
            stops: stops
                .into_iter()
                .filter(|s| !s.is_empty())
                .map(Stop::new)
                .collect(),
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
                    .find(stop.text.as_str())
                    .map(|at| (at + stop.text.len(), at))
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

    /// Length in bytes of the longest tail of `held` that is a proper prefix of a stop string:
    /// one Knuth-Morris-Pratt pass per stop over at most `stop.len() - 1` bytes, so linear in
    /// the stop strings' lengths whatever the piece sizes.
    fn held_tail_len(&self) -> usize {
        let held = self.held.as_bytes();
        self.stops
            .iter()
            .map(|stop| {
                let pat = stop.text.as_bytes();
                let mut state = 0;
                for &b in &held[held.len().saturating_sub(pat.len() - 1)..] {
                    while state > 0 && pat[state] != b {
                        state = stop.fail[state - 1];
                    }
                    if pat[state] == b {
                        state += 1;
                    }
                }
                state
            })
            .max()
            .unwrap_or(0)
    }
}

/// A stop string with its Knuth-Morris-Pratt failure table.
#[derive(Debug, Clone)]
struct Stop {
    text: String,
    fail: Vec<usize>,
}

impl Stop {
    fn new(text: String) -> Stop {
        let pat = text.as_bytes();
        let mut fail = vec![0; pat.len()];
        let mut k = 0;
        for i in 1..pat.len() {
            while k > 0 && pat[i] != pat[k] {
                k = fail[k - 1];
            }
            if pat[i] == pat[k] {
                k += 1;
            }
            fail[i] = k;
        }
        Stop { text, fail }
    }
}
