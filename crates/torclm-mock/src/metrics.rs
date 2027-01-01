//! `GET /metrics` of the mock: a few of the engine's Prometheus families (the names of
//! `torclm serve`'s `/metrics`, vLLM's with the `torclm_` prefix), from the simulated counts.

use std::fmt::Write;

use torclm_events::sse::Readers;

use crate::sim::Sim;

/// The Prometheus text format (0.0.4) of the mock's counts.
pub(crate) fn render(sim: &Sim, readers: &Readers) -> String {
    let (running, waiting, usage) = sim.gauges();
    let c = sim.counters();
    let t = sim.totals;
    let mut out = String::new();
    let mut family = |name: &str, kind: &str, help: &str, lines: &[(String, String)]| {
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
        for (labels, value) in lines {
            let _ = writeln!(out, "{name}{labels} {value}");
        }
    };
    let one = |v: String| [(String::new(), v)];
    family(
        "torclm_num_requests_running",
        "gauge",
        "Requests running.",
        &one(running.to_string()),
    );
    family(
        "torclm_num_requests_waiting",
        "gauge",
        "Requests waiting.",
        &one(waiting.to_string()),
    );
    family(
        "torclm_kv_cache_usage_perc",
        "gauge",
        "Share of the KV pool held.",
        &one(format!("{usage:.6}")),
    );
    family(
        "torclm_prompt_tokens_total",
        "counter",
        "Prompt tokens admitted.",
        &one(t.prompt_tokens.to_string()),
    );
    family(
        "torclm_generation_tokens_total",
        "counter",
        "Tokens generated.",
        &one(c.output_tokens.to_string()),
    );
    family(
        "torclm_num_preemptions_total",
        "counter",
        "Preemptions.",
        &one(c.preemptions.to_string()),
    );
    family(
        "torclm_request_success_total",
        "counter",
        "Requests finished, by reason.",
        &[
            (
                "{finished_reason=\"stop\"}".to_string(),
                t.finished[0].to_string(),
            ),
            (
                "{finished_reason=\"length\"}".to_string(),
                t.finished[1].to_string(),
            ),
        ],
    );
    family(
        "torclm_events_readers",
        "gauge",
        "Readers of the event stream.",
        &one(readers.open().to_string()),
    );
    family(
        "torclm_events_dropped_total",
        "counter",
        "Engine events lagging readers missed.",
        &one(readers.dropped().to_string()),
    );
    out
}
