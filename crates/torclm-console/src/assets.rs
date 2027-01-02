//! The console's files (`web/`: HTML, ES modules, CSS, the vendored Preact and htm, the fonts),
//! embedded at build time with `rust-embed` (read from disk in debug builds, for the edit loop),
//! served with a strong `ETag` (their SHA-256) and `Cache-Control: no-cache`, so a browser asks
//! again each time and gets a 304 when nothing changed.

use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use rust_embed::RustEmbed;

/// The embedded files.
#[derive(RustEmbed)]
#[folder = "web/"]
pub struct Web;

/// The media type of a file, by its extension; `None` for a kind the console does not serve.
pub fn media_type(path: &str) -> Option<&'static str> {
    let ext = path.rsplit_once('.').map(|(_, e)| e)?;
    Some(match ext {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "woff2" => "font/woff2",
        "svg" => "image/svg+xml",
        "json" => "application/json",
        _ => return None,
    })
}

/// Every embedded file's path (tests, the no-external-request scan).
pub fn paths() -> impl Iterator<Item = String> {
    Web::iter().map(|p| p.into_owned())
}

/// The bytes of an embedded file.
pub fn bytes(path: &str) -> Option<Vec<u8>> {
    Web::get(path).map(|f| f.data.into_owned())
}

/// The response for `path` (relative to `web/`): the file, a 304, or a 404.
pub fn respond(path: &str, headers: &HeaderMap) -> Response {
    // Files whose name starts with a dot, and folders the page never loads, are not served.
    let servable = !path.split('/').any(|c| c.is_empty() || c.starts_with('.'));
    let (Some(file), Some(kind)) = (servable.then(|| Web::get(path)).flatten(), media_type(path))
    else {
        return crate::api::error(StatusCode::NOT_FOUND, "no such file");
    };
    let hash = file.metadata.sha256_hash();
    let hex: String = hash[..16].iter().map(|b| format!("{b:02x}")).collect();
    let etag = format!("\"{hex}\"");
    let etag_value = HeaderValue::from_str(&etag).unwrap_or(HeaderValue::from_static("\"\""));
    let cache = (header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    let hit = headers
        .get_all(header::IF_NONE_MATCH)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .any(|t| {
            let t = t.trim();
            t == "*" || t.strip_prefix("W/").unwrap_or(t) == etag
        });
    if hit {
        return (
            StatusCode::NOT_MODIFIED,
            [(header::ETAG, etag_value), cache],
        )
            .into_response();
    }
    (
        StatusCode::OK,
        [
            (header::ETAG, etag_value),
            cache,
            (header::CONTENT_TYPE, HeaderValue::from_static(kind)),
        ],
        file.data.into_owned(),
    )
        .into_response()
}
