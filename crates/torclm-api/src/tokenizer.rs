//! The tokenizer: text to token ids and back, from a model folder's `tokenizer.json`.

use std::path::Path;
use std::sync::Arc;

use crate::error::ApiError;
use crate::text_stream::TextStream;

/// A byte-level BPE tokenizer loaded from the `tokenizer.json` of a model folder.
///
/// This is a thin, typed wrapper over the Hugging Face `tokenizers` crate: the file defines the
/// whole behaviour (normalizer, pre-tokenizer, merges, added tokens, decoder), so the ids are
/// those the reference implementation produces for the same file.
///
/// Added tokens (the control tokens such as the ones a chat template emits) are recognised
/// anywhere in the text, user-supplied text included: `<|im_start|>` typed by a user becomes the
/// control token, exactly as in the reference implementation.
pub struct Tokenizer {
    pub(crate) inner: tokenizers::Tokenizer,
}

impl Tokenizer {
    /// Loads `tokenizer.json` from a model folder.
    pub fn from_dir(dir: &Path) -> Result<Tokenizer, ApiError> {
        let path = dir.join("tokenizer.json");
        let inner = tokenizers::Tokenizer::from_file(&path)
            .map_err(|e| ApiError::Tokenizer(format!("{}: {e}", path.display())))?;
        Ok(Tokenizer { inner })
    }

    /// Token ids of `text`. `add_special_tokens` asks the tokenizer's post-processor to add its
    /// own (the begin-of-text token of models that have one); a rendered chat prompt already
    /// carries its control tokens, so callers pass `false` for it.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, ApiError> {
        let encoding = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|e| ApiError::Tokenizer(e.to_string()))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Text of `ids`. With `skip_special_tokens` the control tokens are left out.
    ///
    /// No whitespace clean-up is applied (the models this engine serves set
    /// `clean_up_tokenization_spaces` to false).
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, ApiError> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|e| ApiError::Tokenizer(e.to_string()))
    }

    /// An incremental decoder for one reply, linear in its length: feed it the generated ids one
    /// at a time. It owns a handle on the tokenizer, so it can live in a `'static` stream.
    pub fn text_stream(self: &Arc<Self>, skip_special_tokens: bool) -> TextStream {
        TextStream::new(Arc::clone(self), skip_special_tokens)
    }
}
