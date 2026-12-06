//! How many tokens a reply may hold: the one place the limit is computed.

/// A request's reply limit, in tokens: `min(the request's value, else the cap; the cap; the
/// context left)`.
///
/// - `requested`: the request's `max_completion_tokens`, else its `max_tokens`.
/// - `cap`: `--override-generation-config`'s `max_new_tokens`, a default when the request says
///   nothing and an upper bound when it asks for more (clamped silently, as in vLLM).
/// - `bound`: the tokens a request may hold, prompt and reply (the served `--max-model-len`).
/// - `prompt`: the tokens of the prompt.
///
/// A reply that reaches the limit ends with `finish_reason: "length"`. The result is 0 only when
/// the prompt fills the bound, which the caller refuses before asking.
pub fn reply_limit(
    requested: Option<usize>,
    cap: Option<usize>,
    bound: usize,
    prompt: usize,
) -> usize {
    let left = bound.saturating_sub(prompt);
    let wanted = requested.or(cap).unwrap_or(left);
    wanted.min(cap.unwrap_or(usize::MAX)).min(left)
}

#[cfg(test)]
mod tests {
    use super::reply_limit;

    #[test]
    fn without_a_cap_the_request_or_the_context_left() {
        assert_eq!(reply_limit(None, None, 1000, 100), 900);
        assert_eq!(reply_limit(Some(50), None, 1000, 100), 50);
        assert_eq!(reply_limit(Some(5000), None, 1000, 100), 900);
    }

    #[test]
    fn the_cap_is_a_default_and_an_upper_bound() {
        assert_eq!(reply_limit(None, Some(64), 1000, 100), 64);
        assert_eq!(reply_limit(Some(10), Some(64), 1000, 100), 10);
        assert_eq!(reply_limit(Some(500), Some(64), 1000, 100), 64);
    }

    #[test]
    fn the_context_left_wins_over_both() {
        assert_eq!(reply_limit(None, Some(64), 1000, 990), 10);
        assert_eq!(reply_limit(Some(500), Some(64), 1000, 990), 10);
        assert_eq!(reply_limit(None, Some(5000), 1000, 100), 900);
    }

    #[test]
    fn a_full_context_leaves_nothing() {
        assert_eq!(reply_limit(Some(5), Some(64), 1000, 1000), 0);
        assert_eq!(reply_limit(None, None, 1000, 2000), 0);
    }
}
