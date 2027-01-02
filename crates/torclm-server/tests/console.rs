//! The embedded console over the server (0.9.0 W19): off unless asked for; under `/console/` on
//! the API listener, or alone on its own port with the API listener unchanged; its event stream
//! does not make the public one serve; its key is a session, never the API key.

mod common;

use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::Value;
use torclm_engine::{EngineConfig, EngineHandle, spawn};
use torclm_server::{ConsoleKey, ConsoleSettings, router};
use tower::ServiceExt;

use common::{call, call_json, fake, get, state};

fn tapped_engine() -> EngineHandle {
    let config = EngineConfig {
        events: Some(256),
        ..common::config(64)
    };
    let model = fake(256);
    spawn(config, move |inbox| inbox.run(model)).expect("the engine starts")
}

fn console_on(port: Option<u16>, key: Option<&str>) -> ConsoleSettings {
    ConsoleSettings {
        port,
        key: key.map(ConsoleKey::new),
    }
}

#[tokio::test]
async fn console_off_unless_flag() {
    let app = router(state(tapped_engine(), |_| {}));
    for path in [
        "/console",
        "/console/",
        "/console/app.js",
        "/console/api/session",
        "/console/api/describe",
        "/console/api/events",
        "/console/api/metrics-snapshot",
    ] {
        let (status, _, _) = call(&app, get(path)).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{path}");
    }
}

#[tokio::test]
async fn console_mounted_serves_page_and_headers_and_keeps_events_private() {
    let app = router(state(tapped_engine(), |c| {
        c.console = Some(console_on(None, None));
        c.api_key = Some("api-key-text".to_string());
    }));
    let (status, headers, body) = call(&app, get("/console/")).await;
    assert_eq!(status, StatusCode::OK);
    assert!(String::from_utf8_lossy(&body).contains("app.js"));
    let csp = headers["content-security-policy"].to_str().unwrap();
    assert_eq!(csp, torclm_console::CSP);
    // With an API key and no console key file, the console is not open: it signs in with the
    // API key (never weaker than the API).
    let (status, _, _) = call(&app, get("/console/api/metrics-snapshot")).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let (status, _, _) = call(&app, get("/console/api/events")).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    // The public stream stays off without --events, and the API still wants its key.
    let (status, _, _) = call(&app, get("/v1/engine/events")).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let open = router(state(tapped_engine(), |c| {
        c.console = Some(console_on(None, None))
    }));
    let (status, _, _) = call(&open, get("/v1/engine/events")).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    // The console's own stream answers with a hello.
    let response = open
        .clone()
        .oneshot(get("/console/api/events"))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body();
    let first = tokio::time::timeout(Duration::from_secs(5), body.frame())
        .await
        .expect("a frame")
        .expect("a frame")
        .unwrap();
    let text = String::from_utf8_lossy(first.data_ref().unwrap()).to_string();
    assert!(text.contains("event: hello"), "{text}");
    // The snapshot says so.
    let (_, snap) = call_json(&open, get("/console/api/metrics-snapshot")).await;
    assert_eq!(snap["events"]["public"], Value::Bool(false));
    assert_eq!(snap["health"], "ok");
}

#[tokio::test]
async fn console_separate_port_keeps_api_listener() {
    let st = state(tapped_engine(), |c| {
        c.console = Some(console_on(Some(1), Some("a-console-key-of-16+")));
    });
    let api = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let con = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let (api_addr, con_addr) = (api.local_addr().unwrap(), con.local_addr().unwrap());
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(torclm_server::serve_with_console(
        api,
        Some(con),
        st,
        async move {
            let _ = stopped.await;
        },
    ));
    let fetch = |addr: std::net::SocketAddr, path: &'static str| async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut out = String::new();
        stream.read_to_string(&mut out).await.unwrap();
        out
    };
    // The API listener: its routes as before, and no console there.
    assert!(fetch(api_addr, "/health").await.starts_with("HTTP/1.1 200"));
    assert!(
        fetch(api_addr, "/v1/models")
            .await
            .starts_with("HTTP/1.1 200")
    );
    assert!(
        fetch(api_addr, "/console/")
            .await
            .starts_with("HTTP/1.1 404")
    );
    // The console listener: the page, `/` sends there, the API is not served, data needs the key.
    assert!(
        fetch(con_addr, "/console/")
            .await
            .starts_with("HTTP/1.1 200")
    );
    assert!(fetch(con_addr, "/").await.contains("location: /console/"));
    let no_api = fetch(con_addr, "/v1/models").await;
    assert!(no_api.starts_with("HTTP/1.1 404"));
    assert!(no_api.contains("content-security-policy"));
    assert!(
        fetch(con_addr, "/console/api/describe")
            .await
            .starts_with("HTTP/1.1 401")
    );
    let _ = stop.send(());
    tokio::time::timeout(Duration::from_secs(15), server)
        .await
        .expect("the server stops")
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn console_key_is_a_session_not_the_api_key() {
    let app = router(state(tapped_engine(), |c| {
        c.console = Some(console_on(None, Some("a-console-key-of-16+")));
        c.api_key = Some("api-key-text".to_string());
    }));
    let login = |key: &str, origin: &str| {
        Request::post("/console/api/login")
            .header("host", "127.0.0.1:8000")
            .header("origin", origin)
            .header("content-type", "application/json")
            .body(Body::from(format!("{{\"key\":\"{key}\"}}")))
            .unwrap()
    };
    let (status, _, _) = call(&app, login("api-key-text", "http://127.0.0.1:8000")).await;
    assert_eq!(
        status,
        StatusCode::UNAUTHORIZED,
        "the API key is not the console key"
    );
    let (status, _, _) = call(&app, login("a-console-key-of-16+", "http://evil.example")).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "foreign origin");
    let (status, headers, _) =
        call(&app, login("a-console-key-of-16+", "http://127.0.0.1:8000")).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let cookie = headers["set-cookie"].to_str().unwrap();
    assert!(cookie.contains("HttpOnly") && cookie.contains("SameSite=Strict"));
    assert!(cookie.contains("Path=/console"));
    let pair = cookie.split(';').next().unwrap().to_string();
    let with = Request::get("/console/api/describe")
        .header("host", "127.0.0.1:8000")
        .header("cookie", &pair)
        .body(Body::empty())
        .unwrap();
    let (status, _, _) = call(&app, with).await;
    // No description in the test state: 404 from the backend, past the session check.
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _, _) = call(&app, get("/console/api/describe")).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

fn login_req(key: &str) -> Request<Body> {
    Request::post("/console/api/login")
        .header("host", "127.0.0.1:8000")
        .header("origin", "http://127.0.0.1:8000")
        .header("content-type", "application/json")
        .body(Body::from(format!("{{\"key\":\"{key}\"}}")))
        .unwrap()
}

#[tokio::test]
async fn console_without_key_file_signs_in_with_the_api_key() {
    let app = router(state(tapped_engine(), |c| {
        c.console = Some(console_on(None, None));
        c.api_key = Some("api-key-text".to_string());
    }));
    let (_, session) = call_json(&app, get("/console/api/session")).await;
    assert_eq!(session["key_required"], true);
    assert_eq!(session["warning"], Value::Null);
    let (status, _, _) = call(&app, login_req("wrong-key-text")).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let (status, headers, _) = call(&app, login_req("api-key-text")).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let pair = headers["set-cookie"]
        .to_str()
        .unwrap()
        .split(';')
        .next()
        .unwrap()
        .to_string();
    let with = Request::get("/console/api/metrics-snapshot")
        .header("host", "127.0.0.1:8000")
        .header("cookie", &pair)
        .body(Body::empty())
        .unwrap();
    let (status, _, _) = call(&app, with).await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn console_readers_have_their_own_cap() {
    let app = router(state(tapped_engine(), |c| {
        c.console = Some(console_on(None, None));
        c.events_max_readers = Some(1);
    }));
    // The one public place taken: the console still streams, and the reverse.
    let public = app.clone().oneshot(get("/v1/engine/events")).await.unwrap();
    assert_eq!(public.status(), StatusCode::OK);
    let (status, _, _) = call(&app, get("/v1/engine/events")).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let mut held = Vec::new();
    for _ in 0..torclm_console::CONSOLE_READERS {
        let r = app
            .clone()
            .oneshot(get("/console/api/events"))
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        held.push(r);
    }
    let (status, _, _) = call(&app, get("/console/api/events")).await;
    assert_eq!(
        status,
        StatusCode::SERVICE_UNAVAILABLE,
        "the console's own cap"
    );
    drop((public, held));
}
