//! A model loaded for one request: weights, KV cache and workspace on the device, behind
//! [`Step`].

use std::ops::Range;
use std::path::Path;

use torclm_gpu::{Arena, Gpu, MemoryPlan, mem_available_bytes, plan};
use torclm_kernels::registry::Kernels;
use torclm_model::plan::{check_context, run_request};
use torclm_model::{
    Checkpoint, Family, Forward, KvCache, LoadStats, ModelShape, Run, StepBatch, Workspace, load,
};

use crate::{EngineError, Step};

/// How a session is sized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionOptions {
    /// Positions of context (the KV cache and the largest prefill).
    pub context: usize,
    /// Bytes of `MemAvailable` left to the system.
    pub reserve: u64,
}

/// A checkpoint loaded on `gpu` for one request of up to `context` tokens. The core names no
/// model: the family, chosen by the caller (the registry), writes the forward pass.
pub struct Session<'g> {
    gpu: &'g Gpu,
    family: Box<dyn Family>,
    arena: Arena,
    model: Box<dyn Forward>,
    kernels: Kernels,
    kv: KvCache,
    ws: Workspace,
    plan: MemoryPlan,
    load: LoadStats,
}

impl<'g> Session<'g> {
    /// Opens the checkpoint in `dir` as `family`: checks its tensors against the family's
    /// configuration and plans weights, KV cache and workspace for `options.context` tokens
    /// against `MemAvailable` minus `options.reserve`, refusing (with the numbers) before any
    /// allocation; then loads the weights, binds the forward pass, and allocates the cache and
    /// the workspace.
    pub fn open(
        gpu: &'g Gpu,
        dir: &Path,
        family: Box<dyn Family>,
        options: &SessionOptions,
    ) -> Result<Session<'g>, EngineError> {
        check_context(family.shape(), options.context)?;
        let ckpt = Checkpoint::open(dir).map_err(torclm_model::ModelError::from)?;
        family.check_weights(&ckpt)?;
        let spec = family.state_spec();
        let request = run_request(ckpt.device_bytes(), &spec, family.shape(), options.context);
        let plan = plan(mem_available_bytes()?, options.reserve, request)?;

        let mut arena = Arena::new(gpu, ckpt.device_bytes())?;
        let (weights, load) =
            load(&ckpt, gpu, &mut arena).map_err(torclm_model::ModelError::from)?;
        let model = family.bind(gpu, &weights)?;
        let kernels = Kernels::load(gpu.context())?;
        let kv = KvCache::new(gpu, &spec, options.context)?;
        let ws = Workspace::new(gpu, family.shape(), options.context)?;
        Ok(Session {
            gpu,
            family,
            arena,
            model,
            kernels,
            kv,
            ws,
            plan,
            load,
        })
    }

    /// The memory plan the session was admitted with.
    pub fn plan(&self) -> &MemoryPlan {
        &self.plan
    }

    /// How the weights were loaded (bytes, seconds).
    pub fn load_stats(&self) -> &LoadStats {
        &self.load
    }

    /// The model's numbers.
    pub fn shape(&self) -> &ModelShape {
        self.family.shape()
    }

    /// Runs part of a step, for the layer and hidden-state checks: when `layers` starts at 0,
    /// uploads `batch` and embeds its tokens first; then runs the decoder layers in `layers` over
    /// the residual stream (writing their keys and values into the cache). No head, no logits.
    pub fn forward_layers(
        &mut self,
        batch: &StepBatch,
        layers: Range<usize>,
    ) -> Result<(), EngineError> {
        let mut run = Run {
            gpu: self.gpu,
            kernels: &self.kernels,
            arena: &self.arena,
            kv: &mut self.kv,
            ws: &mut self.ws,
        };
        if layers.start == 0 {
            run.ws.upload_batch(self.gpu, batch, run.kv.capacity())?;
            self.model.embed(&mut run, batch)?;
        }
        self.model.layers(&mut run, batch, layers)?;
        Ok(())
    }

    /// The first `rows` rows of the residual stream, as `f64`.
    pub fn hidden_to_host(&self, rows: usize) -> Result<Vec<f64>, EngineError> {
        Ok(self.ws.hidden_to_host(self.gpu, rows)?)
    }
}

impl Step for Session<'_> {
    fn step(&mut self, batch: &StepBatch) -> Result<Vec<Vec<f32>>, EngineError> {
        let mut run = Run {
            gpu: self.gpu,
            kernels: &self.kernels,
            arena: &self.arena,
            kv: &mut self.kv,
            ws: &mut self.ws,
        };
        let layers = self.family.shape().layers;
        torclm_model::forward(self.model.as_ref(), &mut run, batch, layers)?;
        Ok(self.ws.logits_to_host(self.gpu, batch.logit_rows().len())?)
    }

    fn capacity(&self) -> usize {
        self.kv.capacity()
    }

    fn vocab(&self) -> usize {
        self.family.shape().vocab
    }
}
