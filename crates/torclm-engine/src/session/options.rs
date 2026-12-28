//! How a session is sized ([`SessionOptions`]).

use torclm_cache::{BLOCK_SIZE, blocks_for};
use torclm_model::{PrecisionConfig, StepGeometry};

use crate::EngineError;
use crate::launch::LaunchOptions;

/// How a session is sized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionOptions {
    /// The most positions one request may use (its context cap).
    pub context: usize,
    /// Token slots of the KV pool, shared by every request: a multiple of 16 (whole blocks), at
    /// least `context`.
    pub kv_tokens: usize,
    /// The most rows one step may hold (the workspace's rows); a longer prompt is prefilled in
    /// chunks of this many rows.
    pub step_rows: usize,
    /// The most requests one step may hold: the engine's `max_running`, which an engine over the
    /// session may not exceed. The step inputs hold this many block tables.
    pub max_running: usize,
    /// Bytes of `MemAvailable` left to the system.
    pub reserve: u64,
    /// Every projection on the tensor-core GEMM (`LinearRoute::MmaAlways`), so a row's result
    /// never depends on the rows beside it.
    pub reproducible: bool,
    /// The lossy choices the model is served with (design §5.8): the default, or
    /// [`PrecisionConfig::EXACT`] for `--exact`.
    pub precision: PrecisionConfig,
    /// What the steps launch with ([`LaunchOptions`]: PDL on unless `--no-pdl`). It changes no
    /// computed bit.
    pub launch: LaunchOptions,
}

impl SessionOptions {
    /// M2's geometry, for one request at a time: a context cap of `context`, a pool of the same
    /// tokens rounded up to whole blocks, the whole prompt in one step, the default route.
    pub fn single_request(context: usize, reserve: u64) -> SessionOptions {
        SessionOptions {
            context,
            kv_tokens: blocks_for(context).saturating_mul(BLOCK_SIZE),
            step_rows: context,
            max_running: 1,
            reserve,
            reproducible: false,
            precision: PrecisionConfig::default(),
            launch: LaunchOptions::default(),
        }
    }

    /// Refuses options that cannot describe a run: a pool that is not whole blocks or smaller
    /// than one request's context, or a step of no rows or no requests. (The context itself is
    /// judged against the model when the session opens, and FP8 activations against its
    /// weights.)
    pub fn check(&self) -> Result<(), EngineError> {
        let SessionOptions {
            context,
            kv_tokens,
            step_rows,
            max_running,
            ..
        } = *self;
        if !kv_tokens.is_multiple_of(BLOCK_SIZE) || kv_tokens < context {
            return Err(EngineError::Options(format!(
                "a KV pool of {kv_tokens} tokens; it must be a multiple of {BLOCK_SIZE} and at \
                 least the context of {context}"
            )));
        }
        if step_rows == 0 {
            return Err(EngineError::Options(
                "a step of 0 rows; it must hold at least 1".to_string(),
            ));
        }
        if max_running == 0 {
            return Err(EngineError::Options(
                "a step of 0 requests; it must hold at least 1".to_string(),
            ));
        }
        Ok(())
    }

    /// What the session's step inputs are sized for: `step_rows` rows of up to `max_running`
    /// requests, each below the context cap.
    pub fn step_geometry(&self) -> StepGeometry {
        StepGeometry {
            rows: self.step_rows,
            sequences: self.max_running,
            max_model_len: self.context,
        }
    }
}
