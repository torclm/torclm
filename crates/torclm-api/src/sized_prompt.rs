//! A prompt of a chosen length, for measurements: one user message repeated, then cut at a word,
//! so that the rendered and tokenized prompt has a number of tokens inside a given range.

use std::ops::RangeInclusive;

use crate::error::ApiError;
use crate::template::{ChatTemplate, Message, RenderOptions};
use crate::tokenizer::Tokenizer;

/// A prompt made by [`sized_prompt`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SizedPrompt {
    /// The message's text: the original repeated (separated by a blank line), cut after a word.
    pub content: String,
    /// The rendered conversation's token ids.
    pub ids: Vec<u32>,
}

/// The conversation `[message]` with its content repeated, separated by a blank line, and cut
/// after a whole word, so that the rendered prompt (`template`, `options`) tokenizes to a number
/// of ids inside `tokens`. The cut is the shortest word prefix that reaches the range's start.
/// Refused ([`ApiError::PromptLength`]) when the message has no word, or when that shortest
/// prefix lands past the range's end (a range narrower than the tokens one word adds).
pub fn sized_prompt(
    template: &ChatTemplate,
    tokenizer: &Tokenizer,
    message: &Message,
    options: &RenderOptions,
    tokens: RangeInclusive<usize>,
) -> Result<SizedPrompt, ApiError> {
    let (min, max) = (*tokens.start(), *tokens.end());
    if message.content.split_whitespace().next().is_none() {
        return Err(ApiError::PromptLength(
            "the message has no word to repeat".to_owned(),
        ));
    }
    let encode = |content: &str| -> Result<Vec<u32>, ApiError> {
        let one = Message {
            content: content.to_owned(),
            ..message.clone()
        };
        let text = template.render(std::slice::from_ref(&one), options)?;
        tokenizer.encode(&text, false)
    };
    // Repeat until the whole text reaches the range's start.
    let mut content = message.content.clone();
    while encode(&content)?.len() < min {
        content.push_str("\n\n");
        content.push_str(&message.content);
    }
    // Every place a word ends: before a whitespace that follows a non-whitespace, and the end.
    let mut ends: Vec<usize> = content
        .char_indices()
        .zip(content.chars().skip(1))
        .filter(|((_, c), next)| !c.is_whitespace() && next.is_whitespace())
        .map(|((i, c), _)| i + c.len_utf8())
        .collect();
    if content.chars().last().is_some_and(|c| !c.is_whitespace()) {
        ends.push(content.len());
    }
    // The shortest word prefix with at least `min` ids (a binary search: more words never make
    // fewer ids, up to the tokenizer's merges across the cut, which the final check covers).
    let (mut lo, mut hi) = (0, ends.len() - 1);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if encode(&content[..ends[mid]])?.len() >= min {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    content.truncate(ends[lo]);
    let ids = encode(&content)?;
    if !tokens.contains(&ids.len()) {
        return Err(ApiError::PromptLength(format!(
            "the shortest cut at a word gives {} ids, outside {min} to {max}",
            ids.len()
        )));
    }
    Ok(SizedPrompt { content, ids })
}
