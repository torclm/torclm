//! An in-process OTLP/HTTP collector for the tests: it decodes the protobuf bodies posted to
//! `/v1/traces` and `/v1/metrics` and keeps them, with the headers they came with; set to stall,
//! it never answers.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::routing::post;
use opentelemetry_proto::tonic::collector::metrics::v1::ExportMetricsServiceRequest;
use opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceRequest;
use opentelemetry_proto::tonic::common::v1::{AnyValue, KeyValue, any_value};
use opentelemetry_proto::tonic::metrics::v1::{Metric, metric, number_data_point};
use opentelemetry_proto::tonic::trace::v1::Span;
use prost::Message;

#[derive(Default)]
pub struct Received {
    pub traces: Vec<ExportTraceServiceRequest>,
    pub metrics: Vec<ExportMetricsServiceRequest>,
    /// Every body, raw, to search for text.
    pub raw: Vec<Vec<u8>>,
    pub headers: Vec<HeaderMap>,
}

#[derive(Clone, Default)]
pub struct Collector {
    pub received: Arc<Mutex<Received>>,
    pub stall: Arc<AtomicBool>,
    /// Answer every export with a body this long, streamed (0: empty).
    pub huge: Arc<std::sync::atomic::AtomicUsize>,
}

/// A response: empty, or `huge` bytes streamed in 64 KiB chunks.
fn answer(c: &Collector) -> axum::response::Response {
    use axum::response::IntoResponse;
    let n = c.huge.load(Ordering::SeqCst);
    if n == 0 {
        return Vec::<u8>::new().into_response();
    }
    let chunks =
        (0..n.div_ceil(65536)).map(|_| Ok::<_, std::io::Error>(Bytes::from(vec![0u8; 65536])));
    axum::body::Body::from_stream(futures_util_stream(chunks)).into_response()
}

fn futures_util_stream<I: Iterator + Send + Unpin + 'static>(
    iter: I,
) -> impl futures_core::Stream<Item = I::Item> + Send {
    struct It<I>(I);
    impl<I: Iterator + Unpin> futures_core::Stream for It<I> {
        type Item = I::Item;
        fn poll_next(
            mut self: std::pin::Pin<&mut Self>,
            _: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<I::Item>> {
            std::task::Poll::Ready(self.0.next())
        }
    }
    It(iter)
}

async fn traces(
    State(c): State<Collector>,
    headers: HeaderMap,
    body: Bytes,
) -> axum::response::Response {
    if c.stall.load(Ordering::SeqCst) {
        tokio::time::sleep(Duration::from_secs(3600)).await;
    }
    let request = ExportTraceServiceRequest::decode(body.as_ref()).expect("OTLP trace protobuf");
    let mut r = c.received.lock().unwrap();
    r.traces.push(request);
    r.raw.push(body.to_vec());
    r.headers.push(headers);
    drop(r);
    answer(&c)
}

async fn metrics(
    State(c): State<Collector>,
    headers: HeaderMap,
    body: Bytes,
) -> axum::response::Response {
    if c.stall.load(Ordering::SeqCst) {
        tokio::time::sleep(Duration::from_secs(3600)).await;
    }
    let request =
        ExportMetricsServiceRequest::decode(body.as_ref()).expect("OTLP metrics protobuf");
    let mut r = c.received.lock().unwrap();
    r.metrics.push(request);
    r.raw.push(body.to_vec());
    r.headers.push(headers);
    drop(r);
    answer(&c)
}

impl Collector {
    /// A collector listening on a free loopback port.
    pub async fn start() -> (Collector, SocketAddr) {
        let collector = Collector::default();
        let app = Router::new()
            .route("/v1/traces", post(traces))
            .route("/v1/metrics", post(metrics))
            .with_state(collector.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (collector, addr)
    }

    /// A collector over TLS on a free loopback port, with a certificate for `127.0.0.1` and
    /// `localhost` signed by a fresh CA; the CA's PEM is returned to be trusted.
    pub async fn start_tls() -> (Collector, SocketAddr, String) {
        use rcgen::{BasicConstraints, CertificateParams, CertifiedIssuer, IsCa, KeyPair};
        let mut ca_params = CertificateParams::new(Vec::<String>::new()).unwrap();
        ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        let ca = CertifiedIssuer::self_signed(ca_params, KeyPair::generate().unwrap()).unwrap();
        let leaf_key = KeyPair::generate().unwrap();
        let leaf = CertificateParams::new(vec!["127.0.0.1".to_string(), "localhost".to_string()])
            .unwrap()
            .signed_by(&leaf_key, &ca)
            .unwrap();
        let config = tokio_rustls::rustls::ServerConfig::builder_with_provider(Arc::new(
            #[allow(deprecated)]
            tokio_rustls::rustls::crypto::ring::default_provider(),
        ))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(
            vec![leaf.der().clone()],
            rustls_pki_types::PrivateKeyDer::try_from(leaf_key.serialize_der()).unwrap(),
        )
        .unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(config));
        let collector = Collector::default();
        let app = Router::new()
            .route("/v1/traces", post(traces))
            .route("/v1/metrics", post(metrics))
            .with_state(collector.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((tcp, _)) = listener.accept().await else {
                    return;
                };
                let (acceptor, app) = (acceptor.clone(), app.clone());
                tokio::spawn(async move {
                    let Ok(tls) = acceptor.accept(tcp).await else {
                        return;
                    };
                    let service = hyper_util::service::TowerToHyperService::new(app);
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(hyper_util::rt::TokioIo::new(tls), service)
                        .await;
                });
            }
        });
        (collector, addr, ca.pem())
    }

    /// Every span received, in order.
    pub fn spans(&self) -> Vec<Span> {
        let r = self.received.lock().unwrap();
        r.traces
            .iter()
            .flat_map(|t| &t.resource_spans)
            .flat_map(|rs| &rs.scope_spans)
            .flat_map(|ss| ss.spans.clone())
            .collect()
    }

    /// The metrics of the latest metrics export.
    pub fn latest_metrics(&self) -> Vec<Metric> {
        let r = self.received.lock().unwrap();
        r.metrics
            .last()
            .map(|m| {
                m.resource_metrics
                    .iter()
                    .flat_map(|rm| &rm.scope_metrics)
                    .flat_map(|sm| sm.metrics.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Whether any body received holds `needle`.
    pub fn any_body_contains(&self, needle: &str) -> bool {
        let r = self.received.lock().unwrap();
        r.raw
            .iter()
            .any(|b| b.windows(needle.len()).any(|w| w == needle.as_bytes()))
    }
}

/// A span's attribute.
pub fn attr<'a>(attributes: &'a [KeyValue], key: &str) -> Option<&'a any_value::Value> {
    attributes
        .iter()
        .find(|kv| kv.key == key)
        .and_then(|kv| kv.value.as_ref())
        .and_then(|v: &AnyValue| v.value.as_ref())
}

pub fn attr_str(attributes: &[KeyValue], key: &str) -> Option<String> {
    match attr(attributes, key)? {
        any_value::Value::StringValue(s) => Some(s.clone()),
        _ => None,
    }
}

pub fn attr_int(attributes: &[KeyValue], key: &str) -> Option<i64> {
    match attr(attributes, key)? {
        any_value::Value::IntValue(i) => Some(*i),
        _ => None,
    }
}

/// A histogram's total count over its data points whose attributes hold `filter`.
pub fn histogram_count(metrics: &[Metric], name: &str) -> u64 {
    metrics
        .iter()
        .filter(|m| m.name == name)
        .map(|m| match &m.data {
            Some(metric::Data::Histogram(h)) => h.data_points.iter().map(|p| p.count).sum(),
            _ => 0,
        })
        .sum()
}

/// A sum's value over its data points with `key` = `value`.
pub fn sum_with(metrics: &[Metric], name: &str, key: &str, value: &str) -> i64 {
    metrics
        .iter()
        .filter(|m| m.name == name)
        .map(|m| match &m.data {
            Some(metric::Data::Sum(s)) => s
                .data_points
                .iter()
                .filter(|p| attr_str(&p.attributes, key).as_deref() == Some(value))
                .map(|p| match p.value {
                    Some(number_data_point::Value::AsInt(i)) => i,
                    Some(number_data_point::Value::AsDouble(d)) => d as i64,
                    None => 0,
                })
                .sum(),
            _ => 0,
        })
        .sum()
}
