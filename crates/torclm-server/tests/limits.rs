//! The bounds on what a client can make the server hold before the engine sees a request: the
//! body limit, the prompt workers (parse, render, tokenize), and the cap on open connections.

mod common;

use std::io::{Read, Write};
use std::net::{Ipv4Addr, TcpStream};
use std::time::Duration;

use axum::http::StatusCode;
use common::*;
use serde_json::json;
use torclm_server::{router, serve};

/// A server on a real socket at 127.0.0.1; its address.
async fn listen(state: torclm_server::AppState) -> std::net::SocketAddr {
    let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(serve(listener, state, std::future::pending()));
    addr
}

#[tokio::test]
async fn an_8_mib_body_is_413_at_the_default_limit() {
    let app = app(engine(fake(256), 64));
    let body = json!({"messages": [user(&"a ".repeat(4 << 20))]});
    let (status, reply) = call_json(&app, post(&body)).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(reply["error"]["code"], "request_too_large");
    let limit = (2usize << 20).to_string();
    assert!(
        reply["error"]["message"].as_str().unwrap().contains(&limit),
        "{reply}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn requests_beyond_the_prompt_workers_wait_their_turn_and_all_answer() {
    // One prompt worker, 12 requests at once: they are prepared one after another, none refused.
    let app = router(state(engine(fake(256), 64), |c| c.prompt_workers = 1));
    let calls: Vec<_> = (0..12)
        .map(|i| {
            let app = app.clone();
            tokio::spawn(async move {
                let body = json!({"messages": [user(&format!("hello {i}"))], "max_tokens": 2,
                    "temperature": 0});
                call_json(&app, post(&body)).await
            })
        })
        .collect();
    for call in calls {
        let (status, reply) = call.await.unwrap();
        assert_eq!(status, StatusCode::OK, "{reply}");
        assert_eq!(reply["usage"]["completion_tokens"], 2);
    }
}

/// Opens a connection and sends the start of a request, never its end (a slow client).
fn half_open(addr: std::net::SocketAddr) -> TcpStream {
    let mut socket = TcpStream::connect(addr).unwrap();
    socket
        .write_all(b"GET /health HTTP/1.1\r\nhost: loc")
        .unwrap();
    socket
}

/// `GET /health` on a new connection; the reply's first line, or `None` if none came in `wait`.
fn health_line(addr: std::net::SocketAddr, wait: Duration) -> Option<String> {
    let mut socket = TcpStream::connect(addr).unwrap();
    socket.set_read_timeout(Some(wait)).unwrap();
    socket
        .write_all(b"GET /health HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\n\r\n")
        .unwrap();
    let mut seen = Vec::new();
    let mut buf = [0u8; 1024];
    while !seen.contains(&b'\n') {
        match socket.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => seen.extend_from_slice(&buf[..n]),
        }
    }
    let text = String::from_utf8_lossy(&seen);
    text.lines().next().map(str::to_string)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn connections_beyond_the_cap_wait_until_one_closes() {
    let addr = listen(state(engine(fake(256), 64), |c| c.max_connections = 2)).await;
    tokio::task::spawn_blocking(move || {
        let ok = Some("HTTP/1.1 200 OK".to_string());
        assert_eq!(
            health_line(addr, Duration::from_secs(5)),
            ok,
            "below the cap"
        );
        // Two slow clients hold both connections.
        let first = half_open(addr);
        let _second = half_open(addr);
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(
            health_line(addr, Duration::from_millis(500)),
            None,
            "a third connection is not served while two are open"
        );
        // One slow client leaves: the next connection is served.
        drop(first);
        assert_eq!(
            health_line(addr, Duration::from_secs(5)),
            ok,
            "served once one closed"
        );
    })
    .await
    .unwrap();
}
