//! Ids for replies and function calls.
//!
//! Ids must be unique, not secret, and must show nothing else: a process-wide counter through
//! two randomly keyed hashers (the standard library's SipHash). No dependency, and not the
//! sampler's seed sequence, whose next values an id would otherwise reveal.

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use torclm_api::chat_completion_id;

/// 128 random bits, never repeated within the process.
fn draw() -> u128 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    static KEYS: OnceLock<(RandomState, RandomState)> = OnceLock::new();
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let (high, low) = KEYS.get_or_init(|| (RandomState::new(), RandomState::new()));
    u128::from(high.hash_one(n)) << 64 | u128::from(low.hash_one(n))
}

/// A fresh `chatcmpl-` id.
pub(crate) fn new_chat_id() -> String {
    chat_completion_id(draw())
}

const ALPHABET: &[u8; 62] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// A fresh function-call id: `call_` and 24 letters and digits (OpenAI's shape).
pub(crate) fn new_call_id() -> String {
    let mut id = String::from("call_");
    // 128 bits per draw feed 21 characters of 6 bits; two draws give the 24 needed. Taking each
    // character modulo 62 leaves a bias far below what an id's uniqueness needs.
    let mut bits = draw();
    for i in 0..24 {
        if i == 16 {
            bits = draw();
        }
        id.push(char::from(ALPHABET[(bits % 62) as usize]));
        bits /= 62;
    }
    id
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_id_is_call_and_24_alphanumerics() {
        let ids: Vec<String> = (0..200).map(|_| new_call_id()).collect();
        for id in &ids {
            let tail = id.strip_prefix("call_").expect("the prefix");
            assert_eq!(tail.len(), 24, "{id}");
            assert!(tail.bytes().all(|b| b.is_ascii_alphanumeric()), "{id}");
        }
        let mut sorted = ids.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), ids.len(), "ids repeat");
    }

    #[test]
    fn a_chat_id_has_32_hex_digits() {
        let id = new_chat_id();
        assert!(id.starts_with("chatcmpl-") && id.len() == "chatcmpl-".len() + 32);
    }
}
