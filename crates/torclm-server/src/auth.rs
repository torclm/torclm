//! Who may call: the `Host` check on every route (see the crate documentation), and the
//! optional API key, `Authorization: Bearer <key>` (RFC 6750 §2.1), on every `/v1/` route.
//!
//! The key is compared through SHA-256 digests: the server keeps the digest of its key, hashes
//! what the client sent, and compares the two digests in constant time (every byte, no early
//! exit). Hashing first means that even a timing difference could reveal at most something about
//! the digest, not the key; use a long random key all the same. Neither the key nor what a
//! client sent is ever logged.

use std::net::IpAddr;
use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::StatusCode;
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
        same_bytes(&sent, &self.0)
    }
}

/// Whether two digests are equal, looking at every byte whatever the first difference (no
/// short-circuit; `black_box` keeps the compiler from turning the fold into an early exit).
fn same_bytes(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let diff = a
        .iter()
        .zip(b)
        .fold(0u8, |acc, (x, y)| acc | std::hint::black_box(x ^ y));
    std::hint::black_box(diff) == 0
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

/// The `Host` values a request may carry (DNS-rebinding defence, see the crate documentation).
#[derive(Clone)]
pub(crate) struct AllowedHosts {
    /// The address the server was configured with.
    host: IpAddr,
    /// Extra names, lowercase.
    names: Arc<Vec<String>>,
}

impl AllowedHosts {
    pub fn new(host: IpAddr, names: &[String]) -> AllowedHosts {
        AllowedHosts {
            host,
            names: Arc::new(names.iter().map(|n| normalize_host(n)).collect()),
        }
    }

    /// Whether a `Host` header value (`name`, `name:port`, `[v6]`, `[v6]:port`) is allowed:
    /// `localhost`, a loopback address, the configured address, any IP literal when the server
    /// listens on all addresses (a rebinding page always sends a name, never an address), or one
    /// of the extra names.
    pub fn admits(&self, value: &str) -> bool {
        let Some(name) = host_name(value) else {
            return false;
        };
        let name = name.to_ascii_lowercase();
        // A fully qualified name may end in one dot (`localhost.`): the same host.
        let name = name.strip_suffix('.').unwrap_or(&name).to_string();
        if name == "localhost" || self.names.contains(&name) {
            return true;
        }
        match name.parse::<IpAddr>() {
            Ok(ip) => ip.is_loopback() || ip == self.host || self.host.is_unspecified(),
            Err(_) => false,
        }
    }
}

/// A host name as compared: lowercase, without one trailing dot.
pub fn normalize_host(name: &str) -> String {
    let name = name.to_ascii_lowercase();
    name.strip_suffix('.').unwrap_or(&name).to_string()
}

/// The host part of a `Host` value, without the port: `None` when it is malformed.
fn host_name(value: &str) -> Option<&str> {
    let value = value.trim();
    if let Some(rest) = value.strip_prefix('[') {
        let (inside, after) = rest.split_once(']')?;
        return (after.is_empty() || port(after.strip_prefix(':')?)).then_some(inside);
    }
    let (name, after) = match value.split_once(':') {
        Some((name, after)) => (name, Some(after)),
        None => (value, None),
    };
    if name.is_empty() || after.is_some_and(|p| !port(p)) {
        return None;
    }
    Some(name)
}

fn port(text: &str) -> bool {
    !text.is_empty() && text.len() <= 5 && text.bytes().all(|b| b.is_ascii_digit())
}

/// Refuses (403) a request whose `Host` is missing or not allowed.
pub(crate) async fn require_host(
    State(hosts): State<AllowedHosts>,
    request: Request,
    next: Next,
) -> Response {
    let admitted = request
        .headers()
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| hosts.admits(v));
    if admitted {
        next.run(request).await
    } else {
        let error = HttpError::with_status(
            StatusCode::FORBIDDEN,
            "the Host header names a host this server does not answer for (a missing Host, or \
             a name not given with --allowed-host)",
        );
        eprintln!("request -: status {}, host refused", error.status.as_u16());
        error.into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_loopback_the_configured_address_and_given_names_are_hosts() {
        let local = AllowedHosts::new("127.0.0.1".parse().unwrap(), &["Box.lan".to_string()]);
        for ok in [
            "localhost",
            "LOCALHOST:8000",
            "127.0.0.1",
            "127.0.0.1:8000",
            "[::1]",
            "[::1]:8000",
            "box.lan:8000",
            "box.lan.",
            "localhost.:8000",
        ] {
            assert!(local.admits(ok), "{ok}");
        }
        for bad in [
            "",
            "evil.example",
            "evil.example:8000",
            "localhost.evil.example",
            "198.51.100.5:8000",
            "127.0.0.1:x",
            "[::1",
            "::1",
            "localhost:8000:1",
        ] {
            assert!(!local.admits(bad), "{bad}");
        }
        let lan = AllowedHosts::new("192.0.2.9".parse().unwrap(), &[]);
        assert!(lan.admits("192.0.2.9:8000"));
        assert!(!lan.admits("198.51.100.5:8000"));
        let all = AllowedHosts::new("0.0.0.0".parse().unwrap(), &[]);
        assert!(all.admits("198.51.100.5:8000"));
        assert!(!all.admits("evil.example"));
    }

    #[test]
    fn digests_compare_on_every_byte() {
        let a = [7u8; 32];
        let mut b = a;
        assert!(same_bytes(&a, &b));
        b[31] ^= 1;
        assert!(!same_bytes(&a, &b));
        b = a;
        b[0] ^= 0x80;
        assert!(!same_bytes(&a, &b));
    }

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
