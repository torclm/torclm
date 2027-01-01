//! The capability handshake: what a reader asks for (the spec version, the event types, a rate
//! cap, where it resumes) and what it is granted, or why it is refused.
//!
//! - Version: `?v=<major>` or `Accept: text/event-stream; version=<major>[.<minor>]`; neither
//!   asks for the highest major served. A major not served is a `406` naming the ones that are,
//!   as is an `Accept` that admits no `text/event-stream`.
//! - Types: `?types=request,step.decode` (comma-separated; each matches a type or, on a dot
//!   boundary, a family of types). Unknown names are ignored (a newer reader on an older
//!   producer); `hello` and `stream.gap` are always granted. Absent: every type.
//! - Rate: `?max_rate=<events/s>`, at least 1, lowered to the producer's ceiling.
//! - Resume: `Last-Event-ID: <seq>` (or `?last_event_id=`).

use axum::http::{HeaderMap, StatusCode, header};
use serde_json::json;

use crate::data::TYPES;
use crate::{SPEC_MAJORS, SPEC_MINOR};

/// What a connection was granted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grant {
    /// The spec version spoken: `(major, minor)`.
    pub version: (u32, u32),
    /// The event types the reader receives, in the spec's order.
    pub types: Vec<&'static str>,
    /// Events a second at most.
    pub max_rate: u32,
    /// The SSE id the reader saw last (`<instance>:<seq>`), when it resumes.
    pub last_event_id: Option<String>,
}

impl Grant {
    /// Whether the reader receives events of type `kind`.
    pub fn wants(&self, kind: &str) -> bool {
        self.types.contains(&kind)
    }

    /// `1.0`.
    pub fn version_string(&self) -> String {
        format!("{}.{}", self.version.0, self.version.1)
    }
}

/// A refused handshake: the status and a JSON body saying why.
#[derive(Debug, Clone, PartialEq)]
pub struct Refusal {
    /// `400` (a malformed parameter) or `406` (no version or media type in common).
    pub status: StatusCode,
    /// `{"error": {...}, "spec_majors": [...]}`.
    pub body: serde_json::Value,
}

fn refuse(status: StatusCode, message: String) -> Refusal {
    Refusal {
        status,
        body: json!({
            "error": {"message": message, "type": "invalid_request_error"},
            "spec_majors": SPEC_MAJORS,
        }),
    }
}

/// The handshake of a request with query string `query` (without the `?`) and `headers`;
/// `ceiling` is the producer's rate cap (and the default rate).
pub fn negotiate(query: Option<&str>, headers: &HeaderMap, ceiling: u32) -> Result<Grant, Refusal> {
    let params: Vec<(&str, &str)> = query
        .unwrap_or("")
        .split('&')
        .filter(|p| !p.is_empty())
        .map(|p| p.split_once('=').unwrap_or((p, "")))
        .collect();
    let param = |name: &str| params.iter().find(|(k, _)| *k == name).map(|&(_, v)| v);

    let accept = headers
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .map(accepted_version)
        .transpose()?
        .flatten();
    let asked = match param("v") {
        Some(v) => Some(major_of(v)?),
        None => accept,
    };
    let major = asked.unwrap_or(SPEC_MAJORS[SPEC_MAJORS.len() - 1]);
    if !SPEC_MAJORS.contains(&major) {
        return Err(refuse(
            StatusCode::NOT_ACCEPTABLE,
            format!("spec major {major} is not served; served: {SPEC_MAJORS:?}"),
        ));
    }

    let types = match param("types") {
        None => TYPES.to_vec(),
        Some(list) => {
            let asked: Vec<String> = list.split(',').map(decode).collect();
            TYPES
                .iter()
                .copied()
                .filter(|t| {
                    matches!(*t, "hello" | "stream.gap")
                        || asked.iter().any(|a| {
                            t == a
                                || t.strip_prefix(a.as_str())
                                    .is_some_and(|r| r.starts_with('.'))
                        })
                })
                .collect()
        }
    };

    let max_rate = match param("max_rate") {
        None => ceiling,
        Some(v) => match v.parse::<u32>() {
            Ok(rate) if rate >= 1 => rate.min(ceiling),
            _ => {
                return Err(refuse(
                    StatusCode::BAD_REQUEST,
                    "max_rate must be a whole number of events a second, at least 1".to_string(),
                ));
            }
        },
    };

    let last_event_id = headers
        .get("last-event-id")
        .and_then(|v| v.to_str().ok())
        .or_else(|| param("last_event_id"))
        .map(|v| v.trim().replace("%3A", ":").replace("%3a", ":"))
        .filter(|v| !v.is_empty() && v.len() <= 64);

    Ok(Grant {
        version: (major, SPEC_MINOR),
        types,
        max_rate,
        last_event_id,
    })
}

/// The major of `1`, `1.0` or `1.3`; a `400` for anything else.
fn major_of(v: &str) -> Result<u32, Refusal> {
    let major = v.split_once('.').map_or(v, |(m, _)| m);
    major.trim().parse::<u32>().map_err(|_| {
        refuse(
            StatusCode::BAD_REQUEST,
            format!("version {v:?} is not MAJOR or MAJOR.MINOR"),
        )
    })
}

/// The major an `Accept` header asks of `text/event-stream` (`None`: any), or a `406` when it
/// admits no event stream at all.
fn accepted_version(accept: &str) -> Result<Option<u32>, Refusal> {
    let mut any = false;
    for range in accept.split(',') {
        let mut parts = range.split(';').map(str::trim);
        let media = parts.next().unwrap_or("").to_ascii_lowercase();
        let mut version = None;
        let mut q_zero = false;
        for p in parts {
            if let Some((k, v)) = p.split_once('=') {
                let v = v.trim().trim_matches('"');
                match k.trim().to_ascii_lowercase().as_str() {
                    "version" => version = Some(major_of(v)?),
                    "q" => q_zero = v.parse::<f32>().is_ok_and(|q| q <= 0.0),
                    _ => {}
                }
            }
        }
        if q_zero {
            continue;
        }
        match media.as_str() {
            "text/event-stream" => {
                if version.is_some() {
                    return Ok(version);
                }
                any = true;
            }
            "*/*" | "text/*" => any = true,
            _ => {}
        }
    }
    if any {
        Ok(None)
    } else {
        Err(refuse(
            StatusCode::NOT_ACCEPTABLE,
            "the event stream is text/event-stream; Accept admits none".to_string(),
        ))
    }
}

/// Percent-decoding of a query value (the few escapes a type list can hold).
fn decode(s: &str) -> String {
    s.replace("%2C", ",")
        .replace("%2c", ",")
        .replace("%2E", ".")
        .replace("%2e", ".")
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    fn accept(v: &str) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(header::ACCEPT, HeaderValue::from_str(v).unwrap());
        h
    }

    #[test]
    fn no_ask_gets_the_highest_major_every_type_and_the_ceiling() {
        let g = negotiate(None, &HeaderMap::new(), 500).unwrap();
        assert_eq!(g.version, (1, 0));
        assert_eq!(g.types, TYPES.to_vec());
        assert_eq!(g.max_rate, 500);
    }

    #[test]
    fn version_from_accept_or_query() {
        let g = negotiate(None, &accept("text/event-stream; version=1"), 5).unwrap();
        assert_eq!(g.version_string(), "1.0");
        let r = negotiate(None, &accept("text/event-stream; version=2"), 5).unwrap_err();
        assert_eq!(r.status, StatusCode::NOT_ACCEPTABLE);
        assert_eq!(r.body["spec_majors"], json!([1]));
        let r = negotiate(Some("v=3"), &HeaderMap::new(), 5).unwrap_err();
        assert_eq!(r.status, StatusCode::NOT_ACCEPTABLE);
        let r = negotiate(None, &accept("application/json"), 5).unwrap_err();
        assert_eq!(r.status, StatusCode::NOT_ACCEPTABLE);
        assert!(negotiate(None, &accept("*/*"), 5).is_ok());
    }

    #[test]
    fn types_match_by_family_and_rate_is_capped() {
        let g = negotiate(
            Some("types=request,step.decode,future&max_rate=9"),
            &HeaderMap::new(),
            5,
        )
        .unwrap();
        assert!(g.wants("request.finished") && g.wants("step.decode") && g.wants("hello"));
        assert!(g.wants("stream.gap") && !g.wants("step.prompt") && !g.wants("kv.blocks"));
        assert_eq!(g.max_rate, 5);
        // `req` is not a family prefix of `request.*`.
        let g = negotiate(Some("types=req"), &HeaderMap::new(), 5).unwrap();
        assert_eq!(g.types, vec!["hello", "stream.gap"]);
        let bad = negotiate(Some("max_rate=0"), &HeaderMap::new(), 5).unwrap_err();
        assert_eq!(bad.status, StatusCode::BAD_REQUEST);
    }

    #[test]
    fn last_event_id_from_the_header() {
        let mut h = HeaderMap::new();
        h.insert("last-event-id", HeaderValue::from_static("ab12:42"));
        let id = negotiate(None, &h, 5).unwrap().last_event_id;
        assert_eq!(id.as_deref(), Some("ab12:42"));
    }
}
