//! Incremental decoding of generated ids to text.

use std::sync::Arc;

use crate::error::ApiError;
use crate::tokenizer::Tokenizer;

/// Turns the ids of one reply into text as they arrive.
///
/// It runs the `tokenizers` crate's own streaming algorithm (`step_decode_stream`, the function
/// behind its `DecodeStream`): it keeps a short window of recent ids and decodes only that
/// window, so the cost per id does not grow with the reply (re-decoding the whole reply at each
/// id, as M2's chat did, is quadratic). A character split over several ids (an emoji, a
/// Chinese character) is held back until it is complete: no piece ever contains U+FFFD.
///
/// A reply that is cut in the middle of a character (at `max_tokens`, say) never shows it: the
/// incomplete trailing bytes are dropped, so the text ends at the last whole character. While the
/// text so far ends in U+FFFD, each `push` decodes the held ids again; that window only grows
/// until the character completes, and a reply is at most `max_tokens` ids, so the work is bounded
/// by it.
///
/// `DecodeStream` itself borrows the tokenizer; this type holds an `Arc` instead, so a server's
/// `'static` response stream can own it.
pub struct TextStream {
    tokenizer: Arc<Tokenizer>,
    skip_special_tokens: bool,
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
}

impl TextStream {
    pub(crate) fn new(tokenizer: Arc<Tokenizer>, skip_special_tokens: bool) -> TextStream {
        TextStream {
            tokenizer,
            skip_special_tokens,
            ids: Vec::new(),
            prefix: String::new(),
            prefix_index: 0,
        }
    }

    /// Adds one generated id; returns the text that became complete (often empty: a split
    /// character, or a control token that is skipped).
    pub fn push(&mut self, id: u32) -> Result<String, ApiError> {
        let step = tokenizers::step_decode_stream(
            &*self.tokenizer.inner,
            vec![id],
            self.skip_special_tokens,
            &mut self.ids,
            &mut self.prefix,
            &mut self.prefix_index,
        )
        .map_err(|e| ApiError::Tokenizer(e.to_string()))?;
        Ok(step.unwrap_or_default())
    }
}
