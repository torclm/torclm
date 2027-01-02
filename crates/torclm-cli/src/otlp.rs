//! `torclm serve`'s OTLP export: the facts its spans carry, and the exporter's start and stop on
//! the server's runtime.

use std::sync::Arc;

use torclm_server::{AppState, Otlp, OtlpFacts, OtlpSettings, ServerConfig, Tuning};

/// The export `serve` runs, if any: its settings and what its spans say about the server.
pub type Plan = Option<(OtlpSettings, OtlpFacts)>;

/// The export of `options` (`None`: off), with the server's model, address, precision and
/// speculation.
pub fn plan(options: &crate::serve::Options, server: &ServerConfig, precision: &str) -> Plan {
    let settings = options.otlp.clone()?;
    let facts = OtlpFacts {
        model: server.served_model_name.clone(),
        address: server.host.to_string(),
        port: server.port,
        precision: precision.to_string(),
        spec: options.spec.as_ref().map(|s| (s.method(), s.k())),
    };
    Some((settings, facts))
}

/// `state`, exporting when `otlp` is set. Call inside the serving runtime: the exporters' batches
/// are sent from its threads.
pub fn start(state: AppState, otlp: Plan) -> std::io::Result<(AppState, Option<Arc<Otlp>>)> {
    match otlp {
        Some((settings, facts)) => {
            let (state, exporter) = state
                .with_otlp(&settings, Tuning::default(), facts)
                .map_err(std::io::Error::other)?;
            Ok((state, Some(exporter)))
        }
        None => Ok((state, None)),
    }
}

/// How long the exporters get at exit to send what is left: a stalled collector never holds up
/// the engine's shutdown longer (what is still held then is counted as dropped).
pub const STOP_DEADLINE: std::time::Duration = std::time::Duration::from_secs(5);

/// Sends what is left, within [`STOP_DEADLINE`], then stops the exporters.
pub async fn stop(exporter: Option<Arc<Otlp>>) {
    if let Some(exporter) = exporter {
        exporter.shutdown(STOP_DEADLINE).await;
    }
}
