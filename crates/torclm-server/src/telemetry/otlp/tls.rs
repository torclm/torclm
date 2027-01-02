//! The exporter's HTTP client: hyper with rustls (ring, no OpenSSL), so an endpoint may be
//! `https://`. Server certificates are checked against the file `OTEL_EXPORTER_OTLP_CERTIFICATE`
//! (or its per-signal form) names when set, else the platform's roots (`rustls-native-certs`),
//! else, only when those cannot be loaded, the Mozilla roots (`webpki-roots`).
//!
//! The client is ours (a few lines over hyper-util's pool) rather than `opentelemetry-http`'s
//! `HyperClient`, to read a collector's answer through a 64 KiB limit: an OTLP response is a
//! small partial-success message, and a larger body is an export error, not memory.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use axum::http::Uri;
use http_body_util::{BodyExt, Full, Limited};
use hyper_rustls::{HttpsConnector, HttpsConnectorBuilder};
use hyper_util::client::legacy::Client as Pool;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::TokioExecutor;
use opentelemetry_http::{Bytes, HttpClient, HttpError, Request, Response};
use rustls::RootCertStore;
use rustls_pki_types::CertificateDer;
use rustls_pki_types::pem::PemObject;

use super::OtlpError;

/// A client for `uri`, with `ca` (a PEM file) as its only roots when given.
pub(crate) fn client(uri: &Uri, ca: Option<&Path>, timeout: Duration) -> Result<Client, OtlpError> {
    let roots = if uri.scheme_str() != Some("https") {
        RootCertStore::empty()
    } else if let Some(ca) = ca {
        let mut roots = RootCertStore::empty();
        let bad = |e: &dyn std::fmt::Display| {
            OtlpError(format!("the OTLP certificate file cannot be read: {e}"))
        };
        for cert in CertificateDer::pem_file_iter(ca).map_err(|e| bad(&e))? {
            roots.add(cert.map_err(|e| bad(&e))?).map_err(|e| bad(&e))?;
        }
        if roots.is_empty() {
            return Err(OtlpError(
                "the OTLP certificate file holds no certificate".into(),
            ));
        }
        roots
    } else {
        let mut roots = RootCertStore::empty();
        let (added, _) =
            roots.add_parsable_certificates(rustls_native_certs::load_native_certs().certs);
        if added == 0 {
            roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        }
        roots
    };
    // `ring`, as ruled for the hub client: rustls 0.23.48 deprecates it for lacking
    // post-quantum key exchange; the alternative, `aws-lc-rs`, is a C library built from source.
    #[allow(deprecated)]
    let provider = rustls::crypto::ring::default_provider();
    let config = rustls::ClientConfig::builder_with_provider(Arc::new(provider))
        .with_safe_default_protocol_versions()
        .map_err(|e| OtlpError(format!("TLS set-up: {e}")))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    let connector = HttpsConnectorBuilder::new()
        .with_tls_config(config)
        .https_or_http()
        .enable_http1()
        .build();
    Ok(Client {
        pool: Pool::builder(TokioExecutor::new()).build(connector),
        timeout,
    })
}

/// The most of a collector's response body read; more is an export error.
pub(crate) const MAX_RESPONSE_BYTES: usize = 64 * 1024;

/// The exporter's HTTP client: each request bounded by the export timeout, each response body
/// by [`MAX_RESPONSE_BYTES`].
#[derive(Debug, Clone)]
pub(crate) struct Client {
    pool: Pool<HttpsConnector<HttpConnector>, Full<Bytes>>,
    timeout: Duration,
}

impl HttpClient for Client {
    // `opentelemetry-http` declares the trait with `async_trait`; this is its expansion.
    fn send_bytes<'life0, 'async_trait>(
        &'life0 self,
        request: Request<Bytes>,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<Output = Result<Response<Bytes>, HttpError>>
                + Send
                + 'async_trait,
        >,
    >
    where
        'life0: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            let (parts, body) = request.into_parts();
            let request = Request::from_parts(parts, Full::new(body));
            tokio::time::timeout(self.timeout, async {
                let response = self.pool.request(request).await?;
                let (parts, body) = response.into_parts();
                let body = Limited::new(body, MAX_RESPONSE_BYTES)
                    .collect()
                    .await?
                    .to_bytes();
                Ok::<_, HttpError>(Response::from_parts(parts, body))
            })
            .await?
        })
    }
}
