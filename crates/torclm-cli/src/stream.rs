//! Streaming a reply as text.
//!
//! A reply is streamed by decoding every id chosen so far and printing only what is new. A
//! character that is split across tokens (a Chinese character or an emoji is several bytes, and
//! the byte-level tokenizer may cut it between two ids) decodes to U+FFFD until its last byte
//! arrives, so a trailing U+FFFD is held back instead of printed.

/// The part of `decoded` beyond `printed`, without trailing U+FFFD (an incomplete character,
/// held back until it is whole). `None` when `printed` is not a prefix of `decoded`: the
/// decoder revised text that was already shown, and nothing is printed until it agrees again.
pub fn new_text<'a>(printed: &str, decoded: &'a str) -> Option<&'a str> {
    if !decoded.starts_with(printed) {
        return None;
    }
    // `printed` is a prefix of `decoded`, so its length is a character boundary of both.
    let complete = decoded.trim_end_matches('\u{FFFD}');
    Some(complete.get(printed.len()..).unwrap_or(""))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_holds_incomplete_characters() {
        assert_eq!(new_text("", "ab\u{FFFD}"), Some("ab"));
        assert_eq!(new_text("ab", "ab\u{FFFD}"), Some(""));
        assert_eq!(new_text("ab", "ab好"), Some("好"));
        assert_eq!(new_text("ab", "ax"), None);
    }

    #[test]
    fn several_incomplete_characters_are_all_held_back() {
        assert_eq!(new_text("", "a\u{FFFD}\u{FFFD}"), Some("a"));
        assert_eq!(new_text("a", "a"), Some(""));
    }

    #[test]
    fn a_replacement_character_inside_the_text_is_kept() {
        // Only the tail can still become a character; one in the middle is final.
        assert_eq!(new_text("", "a\u{FFFD}b"), Some("a\u{FFFD}b"));
    }
}
