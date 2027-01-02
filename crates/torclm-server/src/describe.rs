//! `GET /v1/engine/describe` (0.9.0 W16): the engine's description of what it runs, document
//! type `torclm.engine.describe`, `schema_version` `1.0`, JSON Schema in the repository's
//! `docs/spec/describe/v1.schema.json`.
//!
//! The document is built once, at start-up, from what the engine resolved then ([`DescribeFacts`]:
//! the checkpoint's shape and weight format, the precision configuration and the linear route,
//! the launch mode, the memory plan, the limits, the drafter), with each projection's kernels
//! read from the function the steps launch by (`torclm_model::plan::part_plans`). No new
//! measurement. It is served as fixed bytes with a strong `ETag` (a digest of the bytes, so it
//! changes only when a restart changes the description), behind the API key like every `/v1/`
//! route, and answers `If-None-Match` with 304.
//!
//! Readers must ignore unknown fields and unknown `role` and `kind` values: adding one is a minor
//! version of the schema, removing one or changing a meaning a major one.

use axum::body::Bytes;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use sha2::{Digest, Sha256};
use torclm_engine::SpecConfig;
use torclm_engine::launch::LaunchMode;
use torclm_model::blocks::route_label;
use torclm_model::plan::{PartPlan, attention_kernels, head_plan, part_plans};
use torclm_model::{LinearRoute, ModelShape, PrecisionConfig, WeightFormat, Yarn};

/// The document type.
pub const DOCUMENT_TYPE: &str = "torclm.engine.describe";

/// The schema version this server writes.
pub const SCHEMA_VERSION: &str = "1.0";

/// The device, as the engine thread found it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceFacts {
    /// The name the driver gives the device.
    pub name: String,
    /// `(major, minor)`: `(12, 1)` on a GB10.
    pub compute_capability: (u32, u32),
    /// The machine's memory (unified on the GB10), bytes.
    pub memory_bytes: u64,
}

/// The memory plan the session was admitted with, bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MemoryFacts {
    /// The weights (the drafter's included when there is one).
    pub weights: u64,
    /// The KV pool.
    pub kv_pool: u64,
    /// The steps' workspace.
    pub workspace: u64,
    /// The captured decode graphs' reserve.
    pub graphs: u64,
    /// The drafter's weights and buffers, as the pool was sized with (`None`: no drafter).
    pub drafter: Option<u64>,
    /// `MemAvailable` when the plan was made.
    pub available: u64,
    /// Kept for the system.
    pub reserve: u64,
    /// Usable by the session.
    pub usable: u64,
}

/// What the engine resolved at start-up, from which the description is built.
#[derive(Debug, Clone)]
pub struct DescribeFacts {
    /// The server's release (`CARGO_PKG_VERSION` of the binary).
    pub version: String,
    /// The commit the binary was built from, when known.
    pub commit: Option<String>,
    /// The device, when known.
    pub device: Option<DeviceFacts>,
    /// The served model's name (`--served-model-name`, the hub id or the folder's name).
    pub model_id: String,
    /// `config.json`'s `model_type`, when it has one.
    pub architecture: Option<String>,
    /// The model's numbers.
    pub shape: ModelShape,
    /// The tokens one request holds at most (`--max-model-len`).
    pub context_max: usize,
    /// How the checkpoint stores its projections.
    pub weights: WeightFormat,
    /// The session's precision configuration.
    pub precision: PrecisionConfig,
    /// The reproducible mode.
    pub reproducible: bool,
    /// The linear route the session runs (`PrecisionConfig::route`).
    pub route: LinearRoute,
    /// YaRN's settings, when on.
    pub yarn: Option<Yarn>,
    /// How decode steps launch.
    pub launch: LaunchMode,
    /// The memory plan.
    pub memory: MemoryFacts,
    /// Token slots of the KV pool.
    pub kv_tokens: usize,
    /// Tokens a KV block holds.
    pub kv_block_tokens: usize,
    /// Rows one step computes at most.
    pub step_rows: usize,
    /// Rows of the prompt chunk of a request alone (0.9.0 W2); `None` when not known.
    pub prompt_rows_alone: Option<usize>,
    /// Rows of a prompt chunk while another request runs.
    pub prefill_cap: usize,
    /// Requests running at once.
    pub max_running: usize,
    /// The prefix cache is on.
    pub prefix_cache: bool,
    /// Speculative decoding (`None`: off).
    pub spec: Option<SpecConfig>,
    /// Weight bytes one decode step reads (projections with their scales, and the head).
    pub weight_bytes_read: Option<u64>,
}

/// The description (design §2 of the 0.9.0 observability addendum).
#[derive(Debug, Clone, Serialize)]
pub struct EngineDescription {
    /// [`DOCUMENT_TYPE`].
    #[serde(rename = "type")]
    doc_type: &'static str,
    /// [`SCHEMA_VERSION`].
    schema_version: &'static str,
    /// The server.
    server: ServerView,
    /// The device.
    #[serde(skip_serializing_if = "Option::is_none")]
    device: Option<DeviceView>,
    /// The model.
    model: ModelView,
    /// The modules, each with its role.
    modules: Vec<Module>,
    /// The precision configuration.
    precision: PrecisionView,
    /// How a decode step runs.
    decode_step: DecodeStepView,
    /// The memory plan.
    memory_plan: MemoryPlanView,
    /// The scheduler's limits.
    scheduler: SchedulerView,
    /// The observability routes ([`EngineDescription::with_observability`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    observability: Option<serde_json::Value>,
}

/// What the server exposes to observers, for the description's `observability` section.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ObservabilityFacts {
    /// `GET /v1/engine/events` is served on the API listener (`--events`).
    pub events_public: bool,
    /// The console is served (`--console`).
    pub console: bool,
    /// OTLP export is on (`--otlp-endpoint`).
    pub otlp: bool,
}

/// `server`.
#[derive(Debug, Clone, Serialize)]
struct ServerView {
    name: &'static str,
    version: String,
    commit: Option<String>,
}

/// `device`.
#[derive(Debug, Clone, Serialize)]
struct DeviceView {
    name: String,
    sm: String,
    memory_bytes: u64,
}

/// `model`.
#[derive(Debug, Clone, Serialize)]
struct ModelView {
    id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    architecture: Option<String>,
    kind: &'static str,
    context_max: usize,
    vocab: usize,
    tasks: Vec<&'static str>,
}

/// A module: its role and the fields of that role.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "role", rename_all = "lowercase")]
enum Module {
    /// The embedding table.
    Embedding {
        shape: [usize; 2],
        format: &'static str,
    },
    /// The decoder layers.
    Backbone {
        layers: usize,
        layer_groups: Vec<LayerGroup>,
    },
    /// The logits.
    Head {
        format: &'static str,
        shape: [usize; 2],
        prompt_kernel: &'static str,
        decode_kernel: &'static str,
        decode_rows_kernel: &'static str,
    },
    /// The speculative drafter.
    Drafter {
        kind: &'static str,
        k: usize,
        #[serde(skip_serializing_if = "Option::is_none")]
        weights: Option<&'static str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        bytes: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        ngram: Option<[usize; 2]>,
    },
}

/// Layers that share one attention and MLP arrangement.
#[derive(Debug, Clone, Serialize)]
struct LayerGroup {
    /// First and last layer, inclusive.
    layers: [usize; 2],
    attention: AttentionView,
    mlp: MlpView,
    parts: Vec<PartView>,
}

/// A group's attention.
#[derive(Debug, Clone, Serialize)]
struct AttentionView {
    kind: &'static str,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rope: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    rope_factor: Option<f64>,
    kv_format: &'static str,
    prompt_kernel: &'static str,
    decode_kernel: &'static str,
}

/// A group's MLP.
#[derive(Debug, Clone, Serialize)]
struct MlpView {
    kind: &'static str,
    intermediate: usize,
}

/// A projection.
#[derive(Debug, Clone, Serialize)]
struct PartView {
    name: &'static str,
    weights: &'static str,
    activations: &'static str,
    decode_activations: &'static str,
    prompt_kernel: &'static str,
    decode_kernel: &'static str,
    decode_rows_kernel: &'static str,
}

impl From<PartPlan> for PartView {
    fn from(p: PartPlan) -> PartView {
        PartView {
            name: p.name,
            weights: p.weights,
            activations: p.prompt_activations,
            decode_activations: p.decode_activations,
            prompt_kernel: p.prompt_kernel,
            decode_kernel: p.decode_kernel,
            decode_rows_kernel: p.decode_rows_kernel,
        }
    }
}

/// `precision`.
#[derive(Debug, Clone, Serialize)]
struct PrecisionView {
    exact: bool,
    reproducible: bool,
    default_for_weights: bool,
    prompt_attention: &'static str,
    kv: &'static str,
    gemm_a: &'static str,
}

/// `decode_step`.
#[derive(Debug, Clone, Serialize)]
struct DecodeStepView {
    /// The linear route's name for this checkpoint, as the start-up line spells it.
    route: String,
    graphs: bool,
    pdl: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    weight_bytes_read: Option<u64>,
}

/// `memory_plan`.
#[derive(Debug, Clone, Serialize)]
struct MemoryPlanView {
    weights_bytes: u64,
    kv_pool_bytes: u64,
    workspace_bytes: u64,
    graphs_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    drafter_bytes: Option<u64>,
    kv_tokens: usize,
    kv_block_tokens: usize,
    available_bytes: u64,
    reserve_bytes: u64,
    usable_bytes: u64,
    source: &'static str,
}

/// `scheduler`.
#[derive(Debug, Clone, Serialize)]
struct SchedulerView {
    step_rows: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_rows_alone: Option<usize>,
    prefill_cap: usize,
    max_running: usize,
    prefix_cache: bool,
}

impl EngineDescription {
    /// The description of what `facts` resolved.
    pub fn from_facts(facts: &DescribeFacts) -> EngineDescription {
        let shape = &facts.shape;
        let p = &facts.precision;
        let (prompt_attention, decode_attention) = attention_kernels(p);
        let parts = part_plans(shape, facts.weights, p, facts.route)
            .into_iter()
            .map(PartView::from)
            .collect();
        let head = head_plan(shape, facts.route);
        let group = LayerGroup {
            layers: [0, shape.layers.saturating_sub(1)],
            attention: AttentionView {
                kind: match shape.kv_heads {
                    1 => "mqa",
                    n if n == shape.heads => "mha",
                    _ => "gqa",
                },
                q_heads: shape.heads,
                kv_heads: shape.kv_heads,
                head_dim: shape.head_dim,
                rope: if facts.yarn.is_some() { "yarn" } else { "rope" },
                rope_factor: facts.yarn.map(|y| y.factor),
                kv_format: p.kv.as_str(),
                prompt_kernel: prompt_attention,
                decode_kernel: decode_attention,
            },
            mlp: MlpView {
                kind: "swiglu",
                intermediate: shape.intermediate,
            },
            parts,
        };
        let mut modules = vec![
            Module::Embedding {
                shape: [shape.vocab, shape.hidden],
                format: "bf16",
            },
            Module::Backbone {
                layers: shape.layers,
                layer_groups: vec![group],
            },
            Module::Head {
                format: head.weights,
                shape: [shape.vocab, shape.hidden],
                prompt_kernel: head.prompt_kernel,
                decode_kernel: head.decode_kernel,
                decode_rows_kernel: head.decode_rows_kernel,
            },
        ];
        if let Some(spec) = &facts.spec {
            modules.push(drafter(spec, facts.memory.drafter));
        }
        let m = &facts.memory;
        EngineDescription {
            doc_type: DOCUMENT_TYPE,
            schema_version: SCHEMA_VERSION,
            server: ServerView {
                name: "torclm",
                version: facts.version.clone(),
                commit: facts.commit.clone(),
            },
            device: facts.device.as_ref().map(|d| DeviceView {
                name: d.name.clone(),
                sm: format!("sm_{}{}", d.compute_capability.0, d.compute_capability.1),
                memory_bytes: d.memory_bytes,
            }),
            model: ModelView {
                id: facts.model_id.clone(),
                architecture: facts.architecture.clone(),
                kind: "dense-decoder",
                context_max: facts.context_max,
                vocab: shape.vocab,
                tasks: vec!["chat"],
            },
            modules,
            precision: PrecisionView {
                exact: p.is_exact(),
                reproducible: facts.reproducible,
                default_for_weights: p.is_default_for(facts.weights),
                prompt_attention: p.attention_p.as_str(),
                kv: p.kv.as_str(),
                gemm_a: p.gemm_a.as_str(),
            },
            decode_step: DecodeStepView {
                route: route_label(facts.route, facts.weights.linear_format()),
                graphs: facts.launch.graphs,
                pdl: facts.launch.pdl,
                weight_bytes_read: facts.weight_bytes_read,
            },
            memory_plan: MemoryPlanView {
                weights_bytes: m.weights,
                kv_pool_bytes: m.kv_pool,
                workspace_bytes: m.workspace,
                graphs_bytes: m.graphs,
                drafter_bytes: m.drafter,
                kv_tokens: facts.kv_tokens,
                kv_block_tokens: facts.kv_block_tokens,
                available_bytes: m.available,
                reserve_bytes: m.reserve,
                usable_bytes: m.usable,
                source: "MemAvailable",
            },
            scheduler: SchedulerView {
                step_rows: facts.step_rows,
                prompt_rows_alone: facts.prompt_rows_alone,
                prefill_cap: facts.prefill_cap,
                max_running: facts.max_running,
                prefix_cache: facts.prefix_cache,
            },
            observability: None,
        }
    }

    /// The description with its `observability` section: the metrics path, the event stream
    /// (its path, whether it is public, the spec majors), OTLP and the console on or off.
    pub fn with_observability(mut self, o: ObservabilityFacts) -> EngineDescription {
        let majors: Vec<String> = torclm_events::SPEC_MAJORS
            .iter()
            .map(|m| format!("{m}.{}", torclm_events::SPEC_MINOR))
            .collect();
        self.observability = Some(serde_json::json!({
            "metrics": {"path": "/metrics"},
            "events": {"path": "/v1/engine/events", "enabled": o.events_public, "spec": majors},
            "otlp": {"enabled": o.otlp},
            "console": {"enabled": o.console, "path": "/console/"},
        }));
        self
    }
}

/// The drafter module of `spec`.
fn drafter(spec: &SpecConfig, bytes: Option<u64>) -> Module {
    match spec {
        SpecConfig::Ngram { k, min, max } => Module::Drafter {
            kind: "ngram",
            k: *k,
            weights: None,
            bytes: None,
            ngram: Some([*min, *max]),
        },
        SpecConfig::Eagle3 {
            k, draft_weights, ..
        } => Module::Drafter {
            kind: "eagle3",
            k: *k,
            weights: Some(draft_weights.name()),
            bytes,
            ngram: None,
        },
    }
}

/// The description as served: its bytes and their strong `ETag`.
#[derive(Debug, Clone)]
pub(crate) struct Described {
    body: Bytes,
    etag: HeaderValue,
    /// What the event stream's `hello` and `step.decode` repeat of it.
    pub(crate) server: (String, Option<String>),
    pub(crate) weight_bytes_read: Option<u64>,
}

impl Described {
    pub(crate) fn new(description: &EngineDescription) -> Described {
        let body = serde_json::to_vec(description).expect("the description serializes");
        let digest = Sha256::digest(&body);
        let hex: String = digest[..16].iter().map(|b| format!("{b:02x}")).collect();
        let etag = HeaderValue::from_str(&format!("\"{hex}\"")).expect("hex is a header value");
        Described {
            body: Bytes::from(body),
            etag,
            server: (
                description.server.version.clone(),
                description.server.commit.clone(),
            ),
            weight_bytes_read: description.decode_step.weight_bytes_read,
        }
    }

    /// The `ETag`, quoted.
    pub(crate) fn etag(&self) -> String {
        self.etag.to_str().unwrap_or_default().to_string()
    }

    /// 200 with the JSON and its `ETag`, or 304 when `If-None-Match` names it (or is `*`).
    pub(crate) fn respond(&self, headers: &HeaderMap) -> Response {
        // RFC 9110 §13.1.2: If-None-Match uses the weak comparison (a `W/` prefix on either side
        // is ignored), over a comma-separated list, or `*`.
        let weak = |tag: &str| tag.strip_prefix("W/").unwrap_or(tag).to_string();
        let ours = weak(self.etag.to_str().unwrap_or_default());
        let matches = headers
            .get_all(header::IF_NONE_MATCH)
            .iter()
            .filter_map(|v| v.to_str().ok())
            .flat_map(|v| v.split(','))
            .map(str::trim)
            .any(|tag| tag == "*" || weak(tag) == ours);
        let etag = (header::ETAG, self.etag.clone());
        if matches {
            return (StatusCode::NOT_MODIFIED, [etag]).into_response();
        }
        (
            StatusCode::OK,
            [
                etag,
                (
                    header::CONTENT_TYPE,
                    HeaderValue::from_static("application/json"),
                ),
            ],
            self.body.clone(),
        )
            .into_response()
    }
}
