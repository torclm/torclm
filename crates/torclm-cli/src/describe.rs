//! The facts `GET /v1/engine/describe` is built from (0.9.0 W16): what `torclm serve` resolved
//! before the load and what the engine thread reported once the session was open.

use std::path::Path;

use torclm_cache::BLOCK_SIZE;
use torclm_engine::Session;
use torclm_engine::bench::Costs;
use torclm_engine::launch::LaunchMode;
use torclm_gpu::Gpu;
use torclm_gpu::mem_total_bytes;
use torclm_model::{LinearRoute, PrecisionConfig, WeightFormat, Yarn};
use torclm_server::{DescribeFacts, DeviceFacts, EngineDescription, MemoryFacts};

use crate::serve::{Options, Started};

/// What the engine thread reports of the open session.
pub struct SessionFacts {
    /// The linear route the session runs.
    pub route: LinearRoute,
    /// How the session launches its decode steps.
    pub launch: LaunchMode,
    /// The device's name and compute capability.
    pub device: (String, (u32, u32)),
}

impl SessionFacts {
    /// The facts of `session` on `gpu`.
    pub fn of(gpu: &Gpu, session: &Session) -> SessionFacts {
        SessionFacts {
            route: session.linear_route(),
            launch: session.launch_mode(),
            device: (gpu.info().name.clone(), gpu.info().compute_capability),
        }
    }
}

/// What `serve` resolved before the load.
pub struct Resolved<'a> {
    /// The model folder.
    pub dir: &'a Path,
    /// The served model's name.
    pub name: String,
    /// The context a request holds at most.
    pub context: usize,
    /// How the checkpoint stores its projections.
    pub weights: WeightFormat,
    /// The session's precision configuration.
    pub precision: PrecisionConfig,
    /// YaRN's settings, when on.
    pub yarn: Option<Yarn>,
    /// The drafter's weights and buffers as the pool was sized with, if any.
    pub drafter_bytes: Option<u64>,
}

impl Resolved<'_> {
    /// The description of the server `started` with `options`.
    pub fn describe(self, started: &Started, options: &Options) -> EngineDescription {
        EngineDescription::from_facts(&facts(started, options, self))
    }
}

/// The description's facts.
fn facts(started: &Started, options: &Options, r: Resolved<'_>) -> DescribeFacts {
    let request = &started.plan.request;
    let s = &started.resolved;
    // The weight bytes a decode step reads (the KV cache's bytes do not enter this figure).
    let weight_bytes = Costs::of(&started.shape, 0, r.weights).weight_bytes();
    DescribeFacts {
        version: env!("CARGO_PKG_VERSION").to_string(),
        commit: crate::config::BUILD_COMMIT.map(str::to_string),
        device: Some(DeviceFacts {
            name: s.device.0.clone(),
            compute_capability: s.device.1,
            memory_bytes: mem_total_bytes().unwrap_or(0),
        }),
        model_id: r.name,
        architecture: model_type(r.dir),
        shape: started.shape,
        context_max: r.context,
        weights: r.weights,
        precision: r.precision,
        reproducible: options.reproducible,
        route: s.route,
        yarn: r.yarn,
        launch: s.launch,
        memory: MemoryFacts {
            weights: request.weights,
            kv_pool: request.state,
            workspace: request.workspace,
            graphs: request.graphs,
            drafter: r.drafter_bytes,
            available: started.plan.available,
            reserve: started.plan.reserve,
            usable: started.plan.usable,
        },
        kv_tokens: started.geometry.0,
        kv_block_tokens: BLOCK_SIZE,
        step_rows: options.max_num_batched_tokens,
        // The session's step holds the chunk of a request alone (EngineConfig::model_rows).
        prompt_rows_alone: Some(started.geometry.1),
        prefill_cap: options.long_prefill_token_threshold,
        max_running: options.max_num_seqs,
        prefix_cache: options.prefix_caching,
        spec: options.spec.clone(),
        weight_bytes_read: Some(weight_bytes as u64),
    }
}

/// `config.json`'s `model_type` in `dir` (`None` when it has none or cannot be read).
fn model_type(dir: &Path) -> Option<String> {
    let text = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let json: serde_json::Value = serde_json::from_str(&text).ok()?;
    json.get("model_type")?.as_str().map(str::to_string)
}
