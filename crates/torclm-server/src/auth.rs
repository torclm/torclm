//! The optional API key: `Authorization: Bearer <key>` (RFC 6750 §2.1) on every `/v1/` route.
//!
//! The key is compared through SHA-256 digests: the server keeps the digest of its key, hashes
//! what the client sent, and compares the two digests. How long the comparison takes then
//! depends on where two digests first differ, which says nothing usable about the key (finding a
//! text whose digest starts a certain way is the preimage problem), so the comparison leaks no
//! timing about the key itself. Neither the key nor what a client sent is ever logged.

use axum::extract::{Request, State};
use axum::http::header;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use sha2::{Digest, Sha256};
use torclm_api::ApiErrorBody;

use crate::error::HttpError;

/// The SHA-256 digest of the server's key.
#[derive(Clone)]
pub(crate) struct KeyDigest([u8; 32]);

impl KeyDigest {
    pub fn of(key: &str) -> KeyDigest {
        KeyDigest(Sha256::digest(key.as_bytes()).into())
    }

    /// Whether the `Authorization` header value carries the key as a bearer token. The scheme is
    /// matched without regard to case (RFC 9110 §11.1), followed by one or more spaces.
    fn admits(&self, authorization: &[u8]) -> bool {
        const SCHEME: &[u8] = b"bearer";
        if authorization.len() <= SCHEME.len()
            || !authorization[..SCHEME.len()].eq_ignore_ascii_case(SCHEME)
            || authorization[SCHEME.len()] != b' '
        {
            return false;
        }
        let token = authorization[SCHEME.len()..].trim_ascii_start();
        let sent: [u8; 32] = Sha256::digest(token).into();
        sent == self.0
    }
}

/// Lets a request through only with the key; 401 `invalid_api_key` otherwise.
pub(crate) async fn require_key(
    State(key): State<KeyDigest>,
    request: Request,
    next: Next,
) -> Response {
    let admitted = request
        .headers()
        .get(header::AUTHORIZATION)
        .is_some_and(|value| key.admits(value.as_bytes()));
    if admitted {
        next.run(request).await
    } else {
        let error = HttpError::from_body(ApiErrorBody::invalid_api_key());
        eprintln!("request -: status {}", error.status.as_u16());
        error.into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_bearer_key_is_admitted() {
        let key = KeyDigest::of("s3cret");
        assert!(key.admits(b"Bearer s3cret"));
        assert!(key.admits(b"bearer s3cret"));
        assert!(key.admits(b"BEARER   s3cret"));
        assert!(!key.admits(b"Bearer s3cret "));
        assert!(!key.admits(b"Bearer"));
        assert!(!key.admits(b"Bearer "));
        assert!(!key.admits(b"Bearers3cret"));
        assert!(!key.admits(b"Basic s3cret"));
        assert!(!key.admits(b"s3cret"));
        assert!(!key.admits(b"Bearer S3cret"));
    }
}
