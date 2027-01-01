//! A scenario: the fixture a mock engine plays (`scenarios/*.json`), and its engine
//! description.

use serde::Deserialize;
use serde_json::{Value, json};

/// A scenario, as its JSON file says.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    /// Its name.
    pub name: String,
    /// One line on what it shows.
    pub summary: String,
    /// The description it serves: `dense`, `dense-eagle3` or `moe`.
    pub describe: String,
    /// The engine's limits and speed.
    pub engine: EngineShape,
    /// The traffic.
    pub arrivals: Arrivals,
    /// Speculative decoding, for every request.
    #[serde(default)]
    pub spec: Option<Spec>,
    /// The random draws' seed.
    pub seed: u64,
}

/// The mock engine's limits and speed.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineShape {
    /// Requests running at once.
    pub max_running: usize,
    /// Rows one step computes at most.
    pub step_rows: u32,
    /// Rows of a prompt chunk while others run.
    pub prefill_cap: u32,
    /// Blocks of the KV pool (16 tokens each).
    pub kv_blocks: u32,
    /// Events the ring holds.
    pub ring: usize,
    /// A decode step's time, microseconds.
    pub decode_step_us: u64,
    /// A prompt row's time, microseconds.
    pub prefill_row_us: u64,
}

/// The traffic: one request every `every_ms`, sizes drawn uniformly in the ranges.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Arrivals {
    /// Milliseconds between two requests.
    pub every_ms: u64,
    /// Prompt tokens, `[min, max]`.
    pub prompt_tokens: [u32; 2],
    /// Output tokens, `[min, max]`.
    pub output_tokens: [u32; 2],
}

/// Speculative decoding.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    /// `ngram` or `eagle3`.
    pub kind: String,
    /// Tokens drafted a step.
    pub k: u32,
    /// The chance each draft is accepted (after an accepted one).
    pub accept: f64,
}

const SCENARIOS: [(&str, &str); 5] = [
    ("quiet", include_str!("../scenarios/quiet.json")),
    ("busy", include_str!("../scenarios/busy.json")),
    ("eagle3", include_str!("../scenarios/eagle3.json")),
    ("moe", include_str!("../scenarios/moe.json")),
    ("slow-reader", include_str!("../scenarios/slow-reader.json")),
];

const DENSE: &str = include_str!("../fixtures/dense.describe.json");
const MOE: &str = include_str!("../../../docs/spec/describe/examples/moe.json");

impl Scenario {
    /// The built-in scenarios' names.
    pub fn names() -> impl Iterator<Item = &'static str> {
        SCENARIOS.iter().map(|(n, _)| *n)
    }

    /// A built-in scenario by name, or a scenario file by path.
    pub fn load(name_or_path: &str) -> Result<Scenario, String> {
        let text = match SCENARIOS.iter().find(|(n, _)| *n == name_or_path) {
            Some((_, text)) => (*text).to_string(),
            None => std::fs::read_to_string(name_or_path).map_err(|e| {
                format!(
                    "{name_or_path}: not a scenario ({}) nor a readable file: {e}",
                    Scenario::names().collect::<Vec<_>>().join(", ")
                )
            })?,
        };
        serde_json::from_str(&text).map_err(|e| format!("{name_or_path}: {e}"))
    }

    /// The engine description the scenario serves.
    pub fn description(&self) -> Result<Value, String> {
        let parse = |t: &str| serde_json::from_str::<Value>(t).map_err(|e| e.to_string());
        match self.describe.as_str() {
            "dense" => parse(DENSE),
            "moe" => parse(MOE),
            "dense-eagle3" => {
                let mut doc = parse(DENSE)?;
                if let Some(modules) = doc["modules"].as_array_mut() {
                    modules.push(json!({"role": "drafter", "kind": "eagle3", "k": 3,
                                        "weights": "fp8", "bytes": 1_900_000_000u64}));
                }
                Ok(doc)
            }
            other => Err(format!("unknown description {other:?}")),
        }
    }
}
