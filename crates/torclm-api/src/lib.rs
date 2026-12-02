//! TorcLM serving API: the text side of a request.
//!
//! - [`Tokenizer`]: text to token ids and back.
//! - [`ChatTemplate`]: a conversation to the prompt text the model was trained on, by running
//!   the model's own Jinja template.
//!
//! Both read the files of a model folder and are checked byte for byte against reference
//! outputs (`oracles/`) produced by the Hugging Face implementation.

mod error;
mod template;
mod tokenizer;

pub use error::ApiError;
pub use template::{ChatTemplate, Message, RenderOptions};
pub use tokenizer::Tokenizer;
