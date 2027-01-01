//! A loaded model: weights, the KV pool and the workspace on the device, behind [`Step`].

use std::ops::Range;
use std::path::Path;
use std::time::Instant;

use torclm_gpu::{
    Arena, Gpu, MemoryPlan, mem_available_bytes, plan, plan_with_device, probe_allocatable,
};
use torclm_kernels::registry::{Kernels, LinearRoute};
use torclm_model::draft::DraftHead;
use torclm_model::eagle3::Eagle3Checkpoint;
use torclm_model::plan::{check_context, count_drafter, serve_request};
use torclm_model::{
    Checkpoint, Family, Forward, GemmInput, KvCache, LoadStats, ModelShape, PrecisionConfig, Run,
    StepBatch, WeightMap, Workspace, load_with_progress,
};

use crate::launch::LaunchMode;
use crate::{EngineError, Step, StepChoices, StepPhases};

mod drafter;
mod graphs;
mod options;

use drafter::Drafter;
use graphs::Graphs;
pub use options::SessionOptions;

/// The chunk the memory probe allocates at a time: 1 GiB.
pub const PROBE_CHUNK_BYTES: u64 = 1 << 30;

/// What [`Session::open_with`] reports as it goes, for a caller that shows the start-up. The
/// session names no logging crate: the caller decides what to do with each stage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OpenEvent {
    /// The memory plan was accepted (after the device probe).
    Planned(MemoryPlan),
    /// A chunk of the weights reached the device: bytes copied so far, and the total.
    Weights {
        /// Bytes copied so far.
        done: u64,
        /// Bytes to copy.
        total: u64,
    },
    /// The weights are on the device.
    WeightsLoaded(LoadStats),
    /// A step that takes measurable time ended.
    Stage {
        /// A fixed phrase naming the step.
        name: &'static str,
        /// Wall-clock seconds it took.
        seconds: f64,
    },
}

/// Refuses FP8 activations (`gemm_a=fp8`) for a family whose projections are not FP8, and FP4
/// activations (`gemm_a=fp4`) for one whose projections are not NVFP4: W8A8 multiplies FP8
/// weights, W4A4 NVFP4 ones (the precision configuration refuses the pairs first, from the
/// command line).
fn check_gemm_a(family: &dyn Family, precision: &PrecisionConfig) -> Result<(), EngineError> {
    let weights = family.weight_format();
    if precision.gemm_a == GemmInput::Fp4 && !weights.is_nvfp4() {
        return Err(EngineError::Options(format!(
            "FP4 activations (gemm_a=fp4) need NVFP4 weights; this model's are {}",
            weights.name()
        )));
    }
    if matches!(precision.gemm_a, GemmInput::Fp8 { .. }) && !weights.is_fp8() {
        return Err(EngineError::Options(format!(
            "FP8 activations (gemm_a={}) need FP8 weights; this model's are {}",
            precision.gemm_a.as_str(),
            family.weight_format().name()
        )));
    }
    Ok(())
}

/// The bytes of the activation scratch a session of `options` allocates for `family`: the
/// workspace's [`Workspace::a8_bytes`] under `gemm_a=fp8`, [`Workspace::a4_bytes`] under
/// `gemm_a=fp4`, none otherwise.
fn a8_bytes(family: &dyn Family, options: &SessionOptions) -> u64 {
    match options.precision.gemm_a {
        GemmInput::Bf16 => 0,
        GemmInput::Fp8 { .. } => Workspace::a8_bytes(family.shape(), options.step_rows),
        GemmInput::Fp4 => Workspace::a4_bytes(family.shape(), options.step_rows),
    }
}

/// A checkpoint loaded on `gpu`: requests of up to `context` tokens over a KV pool of `kv_tokens`
/// slots, in steps of up to `step_rows` rows. The core names no model: the family, chosen by the
/// caller (the registry), writes the forward pass.
pub struct Session<'g> {
    /// The decode steps' CUDA graphs. Declared first, so dropped first: before the weights, the
    /// pool, the workspace and the kernels whose addresses and functions they bake in.
    graphs: Graphs,
    gpu: &'g Gpu,
    family: Box<dyn Family>,
    arena: Arena,
    model: Box<dyn Forward>,
    kernels: Kernels,
    kv: KvCache,
    ws: Workspace,
    context: usize,
    step_rows: usize,
    max_running: usize,
    plan: MemoryPlan,
    load: LoadStats,
    /// Whether each step records its phases (the bench asks); whether the last one replayed a
    /// graph (the event stream's `step.decode`).
    phase_timing: bool,
    last_phases: Option<StepPhases>,
    last_replayed: Option<bool>,
    /// The EAGLE-3 draft head, when one was opened with the model (0.7.0 V11).
    drafter: Option<Drafter>,
    /// For checks: the token ids of every step's rows (a verify step's drafts among them).
    token_log: Option<Vec<Vec<u32>>>,
}

impl<'g> Session<'g> {
    /// Opens the checkpoint in `dir` as `family`: checks the options (FP8 activations are refused
    /// on BF16 weights) and the checkpoint's tensors against the family's configuration, plans
    /// weights, KV pool and workspace (with the W8A8 scratch under `gemm_a=fp8`) against
    /// `MemAvailable` minus `options.reserve`, then asks the CUDA driver for those bytes (a probe,
    /// in chunks of [`PROBE_CHUNK_BYTES`], all freed) and plans again with the smaller of the two
    /// figures; a refusal names every figure, before anything is loaded. Then loads the weights,
    /// binds the forward pass, and allocates the pool and the workspace.
    pub fn open(
        gpu: &'g Gpu,
        dir: &Path,
        family: Box<dyn Family>,
        options: &SessionOptions,
    ) -> Result<Session<'g>, EngineError> {
        Session::open_with(gpu, dir, family, options, &mut |_| {})
    }

    /// [`Session::open`], telling `observe` about the plan, the weight load's progress and each
    /// stage that takes time ([`OpenEvent`]).
    pub fn open_with(
        gpu: &'g Gpu,
        dir: &Path,
        family: Box<dyn Family>,
        options: &SessionOptions,
        observe: &mut dyn FnMut(OpenEvent),
    ) -> Result<Session<'g>, EngineError> {
        Session::open_with_drafter(gpu, dir, family, options, None, observe)
    }

    /// [`Session::open_with`] with an EAGLE-3 drafter beside the model (0.7.0 V11), checked
    /// against it first ([`Eagle3Checkpoint::open`]): the memory plan counts its weights, its
    /// KV pool (one BF16 layer set of the target pool's slots), the target's aux rows and its
    /// pass buffers ([`DraftHead::workspace_bytes`]); the workspace captures the aux rows from
    /// the first step, graphs included.
    pub fn open_with_drafter(
        gpu: &'g Gpu,
        dir: &Path,
        family: Box<dyn Family>,
        options: &SessionOptions,
        drafter: Option<&Eagle3Checkpoint>,
        observe: &mut dyn FnMut(OpenEvent),
    ) -> Result<Session<'g>, EngineError> {
        check_context(family.shape(), options.context)?;
        options.check()?;
        check_gemm_a(family.as_ref(), &options.precision)?;
        let ckpt = Checkpoint::open(dir).map_err(torclm_model::ModelError::from)?;
        let ckpt = family.loadable(&ckpt)?;
        let spec = family.state_spec().with_kv(options.precision.kv);
        // The weights: the arena, and what the family allocates at bind (FP8 scale grids).
        let (weights, spec) = match drafter {
            Some(d) => count_drafter(family.planned_weight_bytes(&ckpt), &spec, d),
            None => (family.planned_weight_bytes(&ckpt), spec),
        };
        let mut request = serve_request(
            weights,
            &spec,
            family.shape(),
            options.kv_tokens,
            options.step_geometry(),
            a8_bytes(family.as_ref(), options),
        );
        if let Some(d) = drafter {
            request.workspace = request.workspace.saturating_add(DraftHead::workspace_bytes(
                &d.layout,
                family.shape(),
                options.step_rows,
                options.max_running,
                options.launch.draft_chain_graphs,
            ));
        }
        request.graphs = Graphs::planned(
            options,
            family.shape(),
            family.weight_format(),
            drafter.map(|d| d.weights),
        )
        .reserved();
        let available = mem_available_bytes()?;
        // The host's figure first: a run it refuses is not worth a probe.
        plan(available, options.reserve, request)?;
        let probing = Instant::now();
        let device = probe_allocatable(gpu, request.total(), PROBE_CHUNK_BYTES)?;
        let plan = plan_with_device(available, options.reserve, device, request)?;
        observe(OpenEvent::Stage {
            name: "device memory probed",
            seconds: probing.elapsed().as_secs_f64(),
        });
        observe(OpenEvent::Planned(plan));

        let mut arena = Arena::new(gpu, ckpt.device_bytes())?;
        let (weights, load) = load_with_progress(&ckpt, gpu, &mut arena, &mut |done, total| {
            observe(OpenEvent::Weights { done, total });
        })
        .map_err(torclm_model::ModelError::from)?;
        observe(OpenEvent::WeightsLoaded(load));
        Session::bind(
            gpu, family, arena, &weights, load, plan, options, drafter, observe,
        )
    }

    /// For checks only, outside the serving interface: a session over weights already in
    /// `arena` (`weights` says where), such as a check's dequantized copy of an FP8 checkpoint.
    /// The options are checked and the pool, the workspace and the family's bound bytes planned
    /// against `MemAvailable` minus `options.reserve` (the arena is allocated already, so it is
    /// out of `MemAvailable`), then the family binds as in [`Session::open`].
    ///
    /// It trusts `weights`: nothing here checks them against the family (no `loadable`, no
    /// `check_weights`), so the caller must have loaded them from a checked checkpoint, or built
    /// them from one (the dequantized copy keeps the checked checkpoint's names and shapes).
    #[doc(hidden)]
    pub fn from_weights(
        gpu: &'g Gpu,
        family: Box<dyn Family>,
        arena: Arena,
        weights: &WeightMap,
        options: &SessionOptions,
    ) -> Result<Session<'g>, EngineError> {
        check_context(family.shape(), options.context)?;
        options.check()?;
        check_gemm_a(family.as_ref(), &options.precision)?;
        let mut request = serve_request(
            family.bound_bytes(),
            &family.state_spec().with_kv(options.precision.kv),
            family.shape(),
            options.kv_tokens,
            options.step_geometry(),
            a8_bytes(family.as_ref(), options),
        );
        request.graphs =
            Graphs::planned(options, family.shape(), family.weight_format(), None).reserved();
        let plan = plan(mem_available_bytes()?, options.reserve, request)?;
        let load = LoadStats {
            bytes: 0,
            seconds: 0.0,
            read_seconds: 0.0,
            copy_seconds: 0.0,
        };
        Session::bind(
            gpu,
            family,
            arena,
            weights,
            load,
            plan,
            options,
            None,
            &mut |_| {},
        )
    }

    /// For checks only: the arena back, the forward pass, the pool and the workspace dropped (a
    /// check that binds the same weights again, differently).
    #[doc(hidden)]
    pub fn into_arena(self) -> Arena {
        self.arena
    }

    /// The end of [`Session::open_with`] and [`Session::from_weights`]: binds the forward pass
    /// over the loaded `weights`, loads the kernels for the options' route and precision, and
    /// allocates the pool and the workspace (and its W8A8 scratch under `gemm_a=fp8`).
    #[allow(clippy::too_many_arguments)]
    fn bind(
        gpu: &'g Gpu,
        family: Box<dyn Family>,
        arena: Arena,
        weights: &WeightMap,
        load: LoadStats,
        plan: MemoryPlan,
        options: &SessionOptions,
        drafter: Option<&Eagle3Checkpoint>,
        observe: &mut dyn FnMut(OpenEvent),
    ) -> Result<Session<'g>, EngineError> {
        let model = family.bind(gpu, weights)?;
        let loading = Instant::now();
        let mut kernels = Kernels::load(gpu.context())?;
        kernels.linear_route = options
            .precision
            .route(options.reproducible, family.weight_format());
        options.precision.apply(&mut kernels);
        kernels.set_pdl(options.launch.pdl);
        observe(OpenEvent::Stage {
            name: "kernel modules loaded",
            seconds: loading.elapsed().as_secs_f64(),
        });
        let allocating = Instant::now();
        let spec = family.state_spec().with_kv(options.precision.kv);
        let kv = KvCache::new(gpu, &spec, options.kv_tokens)?;
        let mut ws = Workspace::with_geometry(gpu, family.shape(), options.step_geometry())?;
        match options.precision.gemm_a {
            GemmInput::Bf16 => {}
            GemmInput::Fp8 { .. } => ws.enable_a8(gpu, Workspace::a8_width(family.shape()))?,
            GemmInput::Fp4 => ws.enable_a4(gpu, Workspace::a8_width(family.shape()))?,
        }
        observe(OpenEvent::Stage {
            name: "KV pool and workspace allocated",
            seconds: allocating.elapsed().as_secs_f64(),
        });
        let drafter = match drafter {
            Some(d) => Some(Drafter::bind(
                gpu,
                family.as_ref(),
                weights,
                &mut ws,
                d,
                options,
                observe,
            )?),
            None => None,
        };
        let mut session = Session {
            graphs: Graphs::planned(
                options,
                family.shape(),
                family.weight_format(),
                drafter.as_ref().map(|d| d.head.weights()),
            ),
            gpu,
            family,
            arena,
            model,
            kernels,
            kv,
            ws,
            context: options.context,
            step_rows: options.step_rows,
            max_running: options.max_running,
            plan,
            load,
            phase_timing: false,
            last_phases: None,
            last_replayed: None,
            drafter,
            token_log: None,
        };
        session.capture_graphs(observe);
        Ok(session)
    }

    /// Turns the reproducible mode on or off ([`SessionOptions::reproducible`]) between steps:
    /// on, every projection goes to the tensor-core GEMM (`LinearRoute::MmaAlways`); off, steps
    /// of up to 16 rows go back to the route of the session's precision
    /// ([`PrecisionConfig::route`]: the tensor-core decode kernel where the format has one, the
    /// GEMV kernels under `--exact`). Only the route changes, so one load
    /// serves both modes (the engine's equality checks run both on one session).
    ///
    /// The mode changes a prompt row's K and V bits, so it is part of the prefix cache's chain
    /// root ([`prefix_root`](crate::prefix_root)): never switch it under a live
    /// [`EngineCore`](crate::EngineCore) with the cache on.
    ///
    /// The route is part of the kernel choice the graphs were captured for: a change drops them
    /// and captures them again for the new route (when graphs are on).
    pub fn set_reproducible(&mut self, on: bool) {
        let route = self.route_for(on);
        if route != self.kernels.linear_route {
            self.kernels.linear_route = route;
            self.recapture();
        }
    }

    /// The route the session's precision gives its checkpoint's weights
    /// ([`PrecisionConfig::route`]), in the reproducible mode or not.
    pub fn route_for(&self, reproducible: bool) -> LinearRoute {
        self.precision()
            .route(reproducible, self.family.weight_format())
    }

    /// How the checkpoint stores its projections (the family's `weight_format`).
    pub fn weight_format(&self) -> torclm_model::WeightFormat {
        self.family.weight_format()
    }

    /// Launches the decode path's kernels with programmatic dependent launch from now on when
    /// `on`, plainly when off ([`SessionOptions::launch`]), between steps. For the checks, which
    /// compare both on one load: PDL changes when a kernel may start, no computed bit. A change
    /// drops the graphs and captures them again with the new launches (when graphs are on).
    #[doc(hidden)]
    pub fn set_pdl(&mut self, on: bool) {
        if on != self.kernels.pdl() {
            self.kernels.set_pdl(on);
            self.recapture();
        }
    }

    /// The linear route the session runs ([`PrecisionConfig::route`], or the reproducible mode's).
    pub fn linear_route(&self) -> LinearRoute {
        self.kernels.linear_route
    }

    /// True when the session's decode rows take the tensor-core decode kernel: the route sends
    /// the checkpoint's weight format there (`blocks::decode_rows_on_tc`).
    pub fn decode_rows_on_tc(&self) -> bool {
        torclm_model::blocks::decode_rows_on_tc(
            self.kernels.linear_route,
            self.family.weight_format().linear_format(),
        )
    }

    /// Whether the reproducible mode is on ([`set_reproducible`](Session::set_reproducible)).
    pub fn reproducible(&self) -> bool {
        self.kernels.linear_route == LinearRoute::MmaAlways
    }

    /// The precision configuration the session runs, fixed when it opens
    /// ([`SessionOptions::precision`]).
    pub fn precision(&self) -> PrecisionConfig {
        PrecisionConfig::of(&self.kernels, self.kv.dtype())
    }

    /// How the session launches its steps: decode steps replay their graphs when they were
    /// captured (else every kernel is launched from the host), the decode path's kernels with
    /// programmatic dependent launch unless the options turned it off ([`SessionOptions::launch`]).
    pub fn launch_mode(&self) -> LaunchMode {
        LaunchMode {
            graphs: self.graphs.on(),
            pdl: self.kernels.pdl(),
            ..LaunchMode::PLAIN
        }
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

    /// `(kv_tokens, step_rows)`: the token slots of the KV pool and the most rows of a step.
    pub fn geometry(&self) -> (usize, usize) {
        (self.kv.capacity(), self.step_rows)
    }

    /// Runs part of a step, for the layer and hidden-state checks: when `layers` starts at 0,
    /// uploads `batch` and embeds its tokens first; then runs the decoder layers in `layers` over
    /// the residual stream (writing their keys and values into the pool). No head, no logits.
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
            run.ws.upload_batch(self.gpu, batch, run.kv.slots())?;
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
        if !self.phase_timing {
            self.last_replayed = Some(self.launch_step(batch, &mut || {}, &mut || {})?);
            return Ok(self.ws.logits_to_host(self.gpu, batch.logit_rows().len())?);
        }
        // The same body (`launch_step`), a clock reading at each mark.
        let started = Instant::now();
        let (mut staged, mut launched) = (started, started);
        let replayed = self.launch_step(batch, &mut || staged = Instant::now(), &mut || {
            launched = Instant::now()
        })?;
        self.last_replayed = Some(replayed);
        let logits = self.ws.logits_to_host(self.gpu, batch.logit_rows().len())?;
        self.last_phases = Some(StepPhases {
            stage: staged - started,
            launch: launched - staged,
            wait: launched.elapsed(),
            replayed,
        });
        Ok(logits)
    }

    fn step_choices(&mut self, batch: &StepBatch) -> Result<StepChoices, EngineError> {
        // Every step ends with the greedy choice on the device (`torclm_model::greedy_choice`,
        // eager or in the replayed graph): only its words cross, and the logits when asked.
        let rows = batch.logit_rows().len();
        if let Some(log) = &mut self.token_log {
            log.push(batch.rows().iter().map(|r| r.token).collect());
        }
        let started = Instant::now();
        let (mut staged, mut launched) = (started, started);
        let replayed = if self.phase_timing {
            self.launch_step(batch, &mut || staged = Instant::now(), &mut || {
                launched = Instant::now()
            })?
        } else {
            self.launch_step(batch, &mut || {}, &mut || {})?
        };
        self.last_replayed = Some(replayed);
        let words = self.ws.ids_to_host(self.gpu, rows)?;
        let logits = if batch.wants_logits() {
            Some(self.ws.logits_to_host(self.gpu, rows)?)
        } else {
            None
        };
        if self.phase_timing {
            self.last_phases = Some(StepPhases {
                stage: staged - started,
                launch: launched - staged,
                wait: launched.elapsed(),
                replayed,
            });
        }
        let choices = words
            .into_iter()
            .map(|word| torclm_kernels::argmax::decode(word).map_err(|index| index as usize))
            .collect();
        Ok(StepChoices { choices, logits })
    }

    fn set_phase_timing(&mut self, on: bool) {
        self.phase_timing = on;
        self.last_phases = None;
    }

    fn last_phases(&self) -> Option<StepPhases> {
        self.last_phases
    }

    fn last_replayed(&self) -> Option<bool> {
        self.last_replayed
    }

    fn draft_head(&self) -> Option<crate::spec::DraftLimits> {
        self.draft_limits()
    }

    fn draft(&mut self, pass: &crate::spec::DraftPass) -> Result<Vec<Option<u32>>, EngineError> {
        self.draft_pass(pass)
    }

    fn draft_chain(
        &mut self,
        rows: &[torclm_model::draft::ChainRow],
    ) -> Result<Option<Vec<Vec<Option<u32>>>>, EngineError> {
        self.draft_chain_graphed(rows)
    }

    fn draft_chain_on(&self) -> bool {
        self.graphs.chain.is_some() && !self.graphs.chain_off
    }

    fn capacity(&self) -> usize {
        self.context
    }

    fn max_rows(&self) -> usize {
        self.step_rows
    }

    fn max_sequences(&self) -> usize {
        self.max_running
    }

    fn pool_blocks(&self) -> usize {
        self.kv.blocks()
    }

    fn vocab(&self) -> usize {
        self.family.shape().vocab
    }
}
