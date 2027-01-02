//! The console's routes over a stand-in backend: the strict headers on every answer, sign-in,
//! sessions, origin and rate checks, the `Host` check, and what the embedded files may hold.

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::routing::get;
use http_body_util::BodyExt;
use serde_json::json;
use torclm_console::auth::ConsoleKey;
use torclm_console::{Backend, CSP, ConsoleConfig, assets, listener_router, router};
use tower::ServiceExt;

const KEY: &str = "a-console-key-of-16+";

fn backend() -> Backend {
    Backend {
        router: Router::new()
            .route(
                "/v1/engine/describe",
                get(|| async { json!({"schema_version": "1.0"}).to_string() }),
            )
            .route(
                "/v1/engine/events",
                get(|| async { Body::from_stream(Endless(false)) }),
            ),
        snapshot: Arc::new(|| json!({"health": "ok"})),
    }
}

/// A stream that sends one hello, then stays open for ever (a live event stream).
struct Endless(bool);

impl futures_core::Stream for Endless {
    type Item = Result<&'static str, std::convert::Infallible>;
    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        if self.0 {
            return std::task::Poll::Pending;
        }
        self.0 = true;
        std::task::Poll::Ready(Some(Ok("event: hello\ndata: {}\n\n")))
    }
}

fn config(key: Option<&str>) -> ConsoleConfig {
    ConsoleConfig::new("127.0.0.1".parse().unwrap(), &[], key.map(ConsoleKey::new))
}

fn get_req(path: &str) -> Request<Body> {
    Request::get(path)
        .header("host", "127.0.0.1:8080")
        .body(Body::empty())
        .unwrap()
}

fn login(key: &str, origin: Option<&str>, content_type: &str) -> Request<Body> {
    login_from(key, origin, content_type, "192.0.2.7")
}

fn login_from(key: &str, origin: Option<&str>, content_type: &str, peer: &str) -> Request<Body> {
    let mut r = Request::post("/console/api/login")
        .extension(torclm_console::PeerIp(peer.parse().unwrap()))
        .header("host", "127.0.0.1:8080")
        .header("content-type", content_type);
    if let Some(o) = origin {
        r = r.header("origin", o);
    }
    r.body(Body::from(json!({"key": key}).to_string())).unwrap()
}

async fn send(app: &Router, r: Request<Body>) -> axum::http::Response<Body> {
    app.clone().oneshot(r).await.unwrap()
}

#[tokio::test]
async fn every_answer_carries_the_csp_and_hardening_headers() {
    let app = listener_router(config(Some(KEY)), backend());
    let requests = vec![
        get_req("/"),
        get_req("/console"),
        get_req("/console/"),
        get_req("/console/app.js"),
        get_req("/console/style.css"),
        get_req("/console/fonts/inter-latin-400-normal.woff2"),
        get_req("/console/missing.js"),
        get_req("/console/../Cargo.toml"),
        get_req("/console/api/session"),
        get_req("/console/api/describe"),
        get_req("/console/api/events"),
        get_req("/console/api/metrics-snapshot"),
        get_req("/console/api/nothing"),
        get_req("/elsewhere"),
        login("x", None, "application/json"),
        Request::get("/console/")
            .header("host", "evil.example")
            .body(Body::empty())
            .unwrap(),
    ];
    for r in requests {
        let path = r.uri().to_string();
        let response = send(&app, r).await;
        let h = response.headers();
        assert_eq!(h["content-security-policy"], CSP, "{path}");
        assert_eq!(h["x-content-type-options"], "nosniff", "{path}");
        assert_eq!(h["referrer-policy"], "no-referrer", "{path}");
        assert_eq!(h["cross-origin-opener-policy"], "same-origin", "{path}");
    }
    assert!(
        !CSP.contains(concat!("un", "safe")),
        "no exception to the policy"
    );
}

#[tokio::test]
async fn host_check_refuses_a_rebinding_name() {
    let app = router(config(None), backend());
    let r = Request::get("/console/api/describe")
        .header("host", "evil.example")
        .body(Body::empty())
        .unwrap();
    assert_eq!(send(&app, r).await.status(), StatusCode::FORBIDDEN);
    assert_eq!(
        send(&app, get_req("/console/api/describe")).await.status(),
        StatusCode::OK
    );
}

#[tokio::test]
async fn assets_have_types_etags_and_no_cache() {
    let app = router(config(None), backend());
    let r = send(&app, get_req("/console/app.js")).await;
    assert_eq!(r.status(), StatusCode::OK);
    assert_eq!(
        r.headers()["content-type"],
        "text/javascript; charset=utf-8"
    );
    assert_eq!(r.headers()["cache-control"], "no-cache");
    let etag = r.headers()["etag"].clone();
    let again = Request::get("/console/app.js")
        .header("host", "127.0.0.1:8080")
        .header("if-none-match", etag)
        .body(Body::empty())
        .unwrap();
    assert_eq!(send(&app, again).await.status(), StatusCode::NOT_MODIFIED);
}

#[tokio::test]
async fn sign_in_session_origin_and_rate() {
    // A clock the test moves (the sign-in waits).
    let now = Arc::new(std::sync::Mutex::new(std::time::Instant::now()));
    let read = Arc::clone(&now);
    let mut cfg = config(Some(KEY));
    cfg.clock = Arc::new(move || *read.lock().unwrap());
    let app = router(cfg, backend());
    let session = send(&app, get_req("/console/api/session")).await;
    let body = session.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["key_required"], true);
    assert_eq!(v["signed_in"], false);
    assert_eq!(v["warning"], serde_json::Value::Null);
    for path in [
        "/console/api/describe",
        "/console/api/events",
        "/console/api/metrics-snapshot",
    ] {
        assert_eq!(
            send(&app, get_req(path)).await.status(),
            StatusCode::UNAUTHORIZED,
            "{path}"
        );
    }
    let origin = Some("http://127.0.0.1:8080");
    assert_eq!(
        send(&app, login(KEY, None, "application/json"))
            .await
            .status(),
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        send(
            &app,
            login(KEY, Some("http://evil.example"), "application/json")
        )
        .await
        .status(),
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        send(&app, login(KEY, origin, "text/plain")).await.status(),
        StatusCode::UNSUPPORTED_MEDIA_TYPE
    );
    let ok = send(&app, login(KEY, origin, "application/json")).await;
    assert_eq!(ok.status(), StatusCode::NO_CONTENT);
    let cookie = ok.headers()["set-cookie"].to_str().unwrap().to_string();
    assert!(
        cookie.contains("HttpOnly")
            && cookie.contains("SameSite=Strict")
            && cookie.contains("Path=/console")
    );
    assert!(!cookie.contains("Secure"), "plain HTTP here");
    let pair = cookie.split(';').next().unwrap().to_string();
    let with = |path: &str| {
        Request::get(path)
            .header("host", "127.0.0.1:8080")
            .header("cookie", &pair)
            .body(Body::empty())
            .unwrap()
    };
    assert_eq!(
        send(&app, with("/console/api/describe")).await.status(),
        StatusCode::OK
    );
    assert_eq!(
        send(&app, with("/console/api/metrics-snapshot"))
            .await
            .status(),
        StatusCode::OK
    );
    // Logout ends it.
    let out = Request::post("/console/api/logout")
        .header("host", "127.0.0.1:8080")
        .header("origin", "http://127.0.0.1:8080")
        .header("content-type", "application/json")
        .header("cookie", &pair)
        .body(Body::from("{}"))
        .unwrap();
    assert_eq!(send(&app, out).await.status(), StatusCode::NO_CONTENT);
    assert_eq!(
        send(&app, with("/console/api/describe")).await.status(),
        StatusCode::UNAUTHORIZED
    );
    // Five wrong keys from one peer.
    for _ in 0..5 {
        assert_eq!(
            send(
                &app,
                login("wrong-key-wrong-key", origin, "application/json")
            )
            .await
            .status(),
            StatusCode::UNAUTHORIZED
        );
    }
    // The sixth wrong key from that peer makes it wait; while it waits even the right key is
    // refused unevaluated (429); another peer is not affected; once the wait passes, the right
    // key is admitted (a delay, never a lockout).
    let limited = send(
        &app,
        login("wrong-key-wrong-key", origin, "application/json"),
    )
    .await;
    assert_eq!(limited.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(limited.headers().contains_key("retry-after"));
    let right = send(&app, login(KEY, origin, "application/json")).await;
    assert_eq!(
        right.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "not evaluated while waiting"
    );
    assert!(right.headers().contains_key("retry-after"));
    let elsewhere = login_from(KEY, origin, "application/json", "198.51.100.4");
    assert_eq!(send(&app, elsewhere).await.status(), StatusCode::NO_CONTENT);
    *now.lock().unwrap() += std::time::Duration::from_secs(2);
    let right = send(&app, login(KEY, origin, "application/json")).await;
    assert_eq!(
        right.status(),
        StatusCode::NO_CONTENT,
        "admitted once the wait passed"
    );
    let other = login_from(
        "wrong-key-wrong-key",
        origin,
        "application/json",
        "198.51.100.3",
    );
    assert_eq!(send(&app, other).await.status(), StatusCode::UNAUTHORIZED);
}

#[test]
fn warning_only_without_key_off_loopback() {
    use torclm_console::warning;
    let lo = "127.0.0.1".parse().unwrap();
    let none: [String; 0] = [];
    assert!(warning(lo, &none, false).is_none());
    assert!(warning("::1".parse().unwrap(), &none, false).is_none());
    assert!(warning(lo, &["localhost".into(), "[::1]".into()], false).is_none());
    assert!(warning("0.0.0.0".parse().unwrap(), &none, true).is_none());
    let open = warning("0.0.0.0".parse().unwrap(), &none, false).unwrap();
    assert!(open.contains("--console-key-file"));
    // Loopback behind a reverse proxy that names the machine: exposed, so warned.
    let proxied = warning(lo, &["console.example".into()], false).unwrap();
    assert!(proxied.contains("console.example"));
    assert!(warning(lo, &["console.example".into()], true).is_none());
}

#[test]
fn short_key_file_is_refused() {
    let dir = std::env::temp_dir().join(format!("torclm-console-key-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let short = dir.join("short");
    std::fs::write(&short, "tooshort\n").unwrap();
    assert!(torclm_console::read_key_file(&short).is_err());
    let good = dir.join("good");
    std::fs::write(&good, format!("{KEY}\n")).unwrap();
    assert_eq!(
        torclm_console::read_key_file(&good).unwrap(),
        ConsoleKey::new(KEY)
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Anything that looks like a URL to another host in the embedded files, outside the XML
/// namespace names the DOM needs (they are names, never fetched).
fn external_urls(text: &str) -> Vec<String> {
    const NAMESPACES: [&str; 4] = [
        "http://www.w3.org/2000/svg",
        "http://www.w3.org/1999/xhtml",
        "http://www.w3.org/1998/Math/MathML",
        "http://www.w3.org/1999/xlink",
    ];
    let mut found = Vec::new();
    for scheme in ["http://", "https://", "//fonts.", "//cdn"] {
        let mut from = 0;
        while let Some(i) = text[from..].find(scheme) {
            let start = from + i;
            let end = text[start..]
                .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ')' | '`' | '<'))
                .map_or(text.len(), |e| start + e);
            let url = &text[start..end];
            if !NAMESPACES.iter().any(|n| url.starts_with(n))
                && !(scheme.starts_with("//") && text[..start].ends_with(':'))
            {
                found.push(url.to_string());
            }
            from = end.max(start + 1);
        }
    }
    found
}

#[test]
fn embedded_files_request_nothing_from_another_origin() {
    let mut count = 0;
    for path in assets::paths() {
        if path.ends_with(".woff2") {
            continue;
        }
        let bytes = assets::bytes(&path).unwrap();
        let text = String::from_utf8(bytes).unwrap_or_else(|_| panic!("{path} is text"));
        assert!(
            external_urls(&text).is_empty(),
            "{path}: {:?}",
            external_urls(&text)
        );
        count += 1;
    }
    assert!(
        count >= 8,
        "the page, its modules and the vendored files are embedded"
    );
    // The scan finds what it is for (planted).
    assert_eq!(
        external_urls("import x from 'https://cdn.example/x.js'"),
        vec!["https://cdn.example/x.js"]
    );
    assert_eq!(external_urls("url(//fonts.example/a.woff2)").len(), 1);
}

#[test]
fn every_embedded_file_is_served_with_a_type() {
    for path in assets::paths() {
        assert!(
            assets::media_type(&path).is_some(),
            "{path} has no media type"
        );
    }
}

#[tokio::test]
async fn signing_out_ends_the_event_stream() {
    let app = router(config(Some(KEY)), backend());
    let ok = send(
        &app,
        login(KEY, Some("http://127.0.0.1:8080"), "application/json"),
    )
    .await;
    let pair = ok.headers()["set-cookie"]
        .to_str()
        .unwrap()
        .split(';')
        .next()
        .unwrap()
        .to_string();
    let events = Request::get("/console/api/events")
        .header("host", "127.0.0.1:8080")
        .header("cookie", &pair)
        .body(Body::empty())
        .unwrap();
    let mut body = send(&app, events).await.into_body();
    let first = body.frame().await.unwrap().unwrap();
    assert!(first.data_ref().is_some());
    // Still open while the session lives.
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(200), body.frame())
            .await
            .is_err()
    );
    let out = Request::post("/console/api/logout")
        .header("host", "127.0.0.1:8080")
        .header("origin", "http://127.0.0.1:8080")
        .header("content-type", "application/json")
        .header("cookie", &pair)
        .body(Body::from("{}"))
        .unwrap();
    assert_eq!(send(&app, out).await.status(), StatusCode::NO_CONTENT);
    let end = tokio::time::timeout(std::time::Duration::from_secs(2), body.frame()).await;
    assert!(matches!(end, Ok(None)), "the stream ends with the session");
}

#[tokio::test]
async fn sign_in_through_a_tls_proxy_gets_a_secure_cookie() {
    let app = router(
        ConsoleConfig::new(
            "127.0.0.1".parse().unwrap(),
            &["console.example".into()],
            Some(ConsoleKey::new(KEY)),
        ),
        backend(),
    );
    let via_proxy = |origin: &str| {
        Request::post("/console/api/login")
            .header("host", "console.example")
            .header("origin", origin)
            .header("content-type", "application/json")
            .body(Body::from(json!({"key": KEY}).to_string()))
            .unwrap()
    };
    let ok = send(&app, via_proxy("https://console.example")).await;
    assert_eq!(ok.status(), StatusCode::NO_CONTENT);
    let cookie = ok.headers()["set-cookie"].to_str().unwrap();
    assert!(cookie.contains("; Secure"), "{cookie}");
    // The default port is the same origin.
    assert_eq!(
        send(&app, via_proxy("https://console.example:443"))
            .await
            .status(),
        StatusCode::NO_CONTENT
    );
    // Foreign origins stay refused, whatever the scheme.
    for bad in [
        "https://evil.example",
        "http://console.example.evil",
        "https://console.example:8443",
        "null",
    ] {
        assert_eq!(
            send(&app, via_proxy(bad)).await.status(),
            StatusCode::FORBIDDEN,
            "{bad}"
        );
    }
    // Plain http on loopback: no Secure flag, so the browser keeps the cookie.
    let plain = send(
        &app,
        login(KEY, Some("http://127.0.0.1:8080"), "application/json"),
    )
    .await;
    assert_eq!(plain.status(), StatusCode::NO_CONTENT);
    assert!(
        !plain.headers()["set-cookie"]
            .to_str()
            .unwrap()
            .contains("Secure")
    );
}
