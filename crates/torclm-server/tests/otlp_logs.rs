//! OTLP headers (`OTEL_EXPORTER_OTLP_HEADERS`: often a collector's key) reach the collector and
//! never a log line, at any level, on any thread (its own test binary: the subscriber is global).

mod common;

use std::io;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::collector::Collector;
use common::*;
use serde_json::json;
use torclm_server::{OtlpFacts, OtlpOptions, OtlpSettings, Tuning, router};
use tracing_subscriber::fmt::MakeWriter;

#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl io::Write for Captured {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for Captured {
    type Writer = Captured;
    fn make_writer(&'a self) -> Captured {
        self.clone()
    }
}

const SECRET: &str = "SECRETHEADERVALUE";

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn otlp_headers_never_logged() {
    let captured = Captured::default();
    tracing::subscriber::set_global_default(
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::TRACE)
            .with_ansi(false)
            .with_writer(captured.clone())
            .finish(),
    )
    .unwrap();
    let (collector, addr) = Collector::start().await;
    let options = OtlpOptions {
        endpoint: Some(format!("http://{addr}")),
        content: false,
    };
    let settings = OtlpSettings::resolve(&options, |name| {
        (name == "OTEL_EXPORTER_OTLP_HEADERS").then(|| format!("authorization=Bearer {SECRET}"))
    })
    .unwrap()
    .unwrap();
    tracing::info!("{}", settings.line());
    tracing::debug!("{settings:?}");
    let tuning = Tuning {
        delay: Duration::from_millis(50),
        timeout: Duration::from_millis(500),
        ..Tuning::default()
    };
    let (state, otlp) = state(engine(fake(256), 64), |_| {})
        .with_otlp(&settings, tuning, OtlpFacts::default())
        .unwrap();
    tracing::debug!("{otlp:?}");
    let app = router(state);
    let body = json!({"model": SERVED, "messages": [user("hi")], "max_tokens": 3});
    let (status, _, _) = call(&app, post(&body)).await;
    assert_eq!(status, 200);
    let flushing = otlp.clone();
    tokio::task::spawn_blocking(move || flushing.flush_blocking())
        .await
        .unwrap();
    // The collector got the header; the logs never saw it.
    let got = collector.received.lock().unwrap().headers.clone();
    assert!(!got.is_empty());
    assert!(
        got.iter()
            .all(|h| h["authorization"] == format!("Bearer {SECRET}").as_str())
    );
    // A failing export is logged by the SDK: make one, the header must not be in it either.
    collector
        .stall
        .store(true, std::sync::atomic::Ordering::SeqCst);
    let (status, _, _) = call(&app, post(&body)).await;
    assert_eq!(status, 200);
    tokio::task::spawn_blocking(move || otlp.shutdown_blocking())
        .await
        .unwrap();
    let text = String::from_utf8(captured.0.lock().unwrap().clone()).unwrap();
    assert!(text.contains("OTLP: traces http://127.0.0.1"), "{text}");
    assert!(!text.contains(SECRET), "{text}");
}
