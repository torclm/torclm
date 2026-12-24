//! CUDA graphs of decode steps (design 0.5.0 §3.2): one graph a shape, captured once, replayed
//! for every decode step of that shape.
//!
//! **The shapes.** A decode step's launches depend on two numbers only: its rows, filled to a
//! row bucket by padding rows ([`row_bucket`], [`pad_decode_batch`](crate::pad_decode_batch)),
//! and the decode attention's grid, the split bucket of its longest context
//! ([`split_bucket`]). The verify steps of speculative decoding (0.7.0: rows of one request at
//! consecutive positions, every row a logit row) are decode steps too: their rows up to 16 take
//! the same buckets, captured even when `max_running` is below 16 ([`step_buckets`]). Everything else a launch takes is fixed for the session's life: the step
//! inputs' addresses and table stride, the pool's bound, the weights. A [`GraphKey`] names one
//! (rows, splits) pair and the weights' format (a graph of BF16 GEMVs is not one of NVFP4 GEMVs); [`DecodeGraphs::keys`] lists them all (32 at the default `max_running`
//! of 8 and 40,960 positions, 36 with YaRN at 131,072).
//!
//! **The kernel choice.** The kernels a step launches also follow the linear route (the
//! reproducible mode), the precision configuration and PDL ([`KernelChoice`]). A set of graphs
//! is captured for one choice and refuses to replay under another: a mode change drops the set
//! and captures a new one (the session does).
//!
//! **Capture.** For each key, an all-padding batch of the key's rows is staged with the key's
//! grid forced ([`stage`]), launched once eagerly (a warm-up), then [`launch`] is recorded
//! ([`torclm_gpu::capture_baked`]): the same body an eager step runs, so a replay launches what
//! an eager step of that shape launches, with the same arguments.
//!
//! **Replay.** The step's padded batch is checked ([`check_replay`]: the launchers' pure checks,
//! since a replay runs no launcher) and staged into the fixed inputs, then the graph is launched
//! over the run's [`fingerprint`]: refused, with nothing launched, when any allocation the graph
//! baked in has moved.

mod replay_checks;

use std::collections::BTreeMap;

use torclm_gpu::{BakedGraph, Fingerprint, capture_baked};
use torclm_kernels::attention_decode::{SPLIT, split_bucket};
use torclm_kernels::registry::{Kernels, LinearRoute};

use crate::{
    Forward, KvDtype, ModelError, PADDING_REQUEST, PaddingBlocks, PrecisionConfig, Row, RowKind,
    Run, SeqBlocks, StepBatch, WeightFormat, launch, stage, step_bucket, step_buckets,
};

pub use replay_checks::{ReplayLimits, check_replay};

/// The shape of a captured decode step: its rows (a row bucket) and its decode attention's grid
/// (a split bucket), and the format of the weights its projections read (which GEMV kernels it
/// launches).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct GraphKey {
    /// Rows, padding rows included.
    pub rows: usize,
    /// Splits of the decode attention's grid.
    pub splits: usize,
    /// How the checkpoint stores its projections.
    pub weights: WeightFormat,
}

/// What decides which kernels a step launches besides its shape: the linear route, the
/// precision configuration and PDL. A graph set serves one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct KernelChoice {
    /// The linear route (the reproducible mode sends every projection to the GEMM).
    pub route: LinearRoute,
    /// The precision configuration (the KV cache's type, the GEMM's activations, the prompt
    /// attention's weights).
    pub precision: PrecisionConfig,
    /// Whether the decode path's kernels launch with programmatic dependent launch.
    pub pdl: bool,
}

impl KernelChoice {
    /// The choice `kernels` launch with over a KV pool of `kv`.
    pub fn of(kernels: &Kernels, kv: KvDtype) -> KernelChoice {
        KernelChoice {
            route: kernels.linear_route,
            precision: PrecisionConfig::of(kernels, kv),
            pdl: kernels.pdl(),
        }
    }
}

/// Every allocation a decode step's launches read or write that the run holds: the weights'
/// arena, the KV pool (padding blocks included), and the workspace (activations, step inputs,
/// decode scratch, W8A8 scratch). What a captured graph bakes in, and what a replay must find
/// again. Not listed, because the session never changes them while its graphs live: the
/// model's own buffers (the RoPE table, FP8 scale grids: bound once, reached only through
/// `&dyn Forward`) and the kernel modules.
pub fn fingerprint<'a>(run: &'a Run<'_>) -> Fingerprint<'a> {
    let mut fp = Fingerprint::new();
    fp.arena(run.arena);
    run.kv.fingerprint(&mut fp);
    run.ws.fingerprint(&mut fp);
    fp
}

/// The captured decode graphs of a session, for one [`KernelChoice`].
pub struct DecodeGraphs {
    choice: KernelChoice,
    graphs: BTreeMap<GraphKey, BakedGraph>,
}

impl DecodeGraphs {
    /// The split buckets of a scratch of `max_splits` splits a row: the powers of two below it,
    /// then `max_splits` itself (1, 2, 4, ..., 64, 80 at 40,960 positions).
    pub fn split_buckets(max_splits: usize) -> Vec<usize> {
        let mut buckets: Vec<usize> = (0..usize::BITS)
            .map(|i| 1usize << i)
            .take_while(|&b| b < max_splits)
            .collect();
        if max_splits > 0 {
            buckets.push(max_splits);
        }
        buckets
    }

    /// Every key a session of `max_running` requests, steps of `step_rows` rows and a decode
    /// scratch of `max_splits` splits a row can need over weights stored as `weights`: each step
    /// bucket ([`step_buckets`]: the row buckets, and the verify steps' up to 16 rows, 0.7.0)
    /// with each split bucket ([`split_buckets`](Self::split_buckets)).
    pub fn keys(
        max_running: usize,
        step_rows: usize,
        max_splits: usize,
        weights: WeightFormat,
    ) -> Vec<GraphKey> {
        let splits = Self::split_buckets(max_splits);
        step_buckets(max_running, step_rows)
            .into_iter()
            .flat_map(|rows| {
                splits.iter().map(move |&splits| GraphKey {
                    rows,
                    splits,
                    weights,
                })
            })
            .collect()
    }

    /// The key `batch` replays under in a session of `max_running` requests and steps of
    /// `step_rows` rows over weights stored as `weights`, or `None` when it runs eager: a row that
    /// is not a decode row, no step bucket for its rows and requests ([`step_bucket`]), or a
    /// context longer than the scratch holds.
    pub fn key_of(
        batch: &StepBatch,
        max_running: usize,
        step_rows: usize,
        max_splits: usize,
        weights: WeightFormat,
    ) -> Option<GraphKey> {
        if batch.rows().iter().any(|r| r.kind != RowKind::Decode) {
            return None;
        }
        let requests = 1 + batch
            .rows()
            .windows(2)
            .filter(|w| w[0].request != w[1].request)
            .count();
        let rows = step_bucket(batch.rows().len(), requests, max_running, step_rows)?;
        let end = batch.rows().iter().map(|r| r.position as usize + 1).max()?;
        let needed = end.div_ceil(SPLIT);
        (needed <= max_splits).then(|| GraphKey {
            rows,
            splits: split_bucket(needed, max_splits),
            weights,
        })
    }

    /// Captures a graph of the first `layers` layers' step for each of `keys`, for the kernel
    /// choice of `run`: per key, an all-padding batch of the key's rows on the padding blocks is
    /// staged with the key's grid, launched once eagerly, then its launches are recorded. Stops
    /// at the first error (a capture or an instantiation the driver refuses), dropping what it
    /// captured.
    pub fn capture(
        model: &dyn Forward,
        run: &mut Run<'_>,
        keys: &[GraphKey],
        layers: usize,
    ) -> Result<DecodeGraphs, ModelError> {
        let choice = KernelChoice::of(run.kernels, run.kv.dtype());
        let mut graphs = BTreeMap::new();
        for &key in keys {
            let batch = padding_batch(run.kv.padding(), key.rows)?;
            stage(run, &batch, Some(key.splits))?;
            launch(model, run, &batch, layers)?;
            let baked = fingerprint(run).into_baked();
            let gpu = run.gpu;
            let graph = capture_baked(gpu.stream(), baked, |_| launch(model, run, &batch, layers))?;
            graphs.insert(
                key,
                graph.named(format!(
                    "decode rows {} splits {} weights {}",
                    key.rows,
                    key.splits,
                    key.weights.name()
                )),
            );
        }
        Ok(DecodeGraphs { choice, graphs })
    }

    /// Replays the graph of `key` over `run`, whose step inputs hold the step's checked batch
    /// (staged with [`stage`] after [`check_replay`]). Refused, with nothing launched, when no
    /// graph has that key, when `run`'s kernels launch another [`KernelChoice`], or when an
    /// allocation the graph baked in has moved ([`fingerprint`]).
    pub fn replay(&self, run: &Run<'_>, key: GraphKey) -> Result<(), ModelError> {
        let refused = |detail: String| ModelError::Shape {
            block: "graph replay",
            detail,
        };
        let graph = self
            .graphs
            .get(&key)
            .ok_or_else(|| refused(format!("no graph was captured for {key:?}")))?;
        let now = KernelChoice::of(run.kernels, run.kv.dtype());
        if now != self.choice {
            return Err(refused(format!(
                "the graphs were captured for {:?}; the kernels now launch {now:?}",
                self.choice
            )));
        }
        graph.launch(run.gpu.stream(), &fingerprint(run))?;
        Ok(())
    }

    /// The kernel choice the graphs were captured for.
    pub fn choice(&self) -> KernelChoice {
        self.choice
    }

    /// The captured keys, in order.
    pub fn captured(&self) -> impl Iterator<Item = GraphKey> + '_ {
        self.graphs.keys().copied()
    }

    /// Graphs captured.
    pub fn len(&self) -> usize {
        self.graphs.len()
    }

    /// Whether none was captured.
    pub fn is_empty(&self) -> bool {
        self.graphs.is_empty()
    }

    /// The graph of `key`, for the checks (its edges, its kernel nodes).
    pub fn graph(&self, key: GraphKey) -> Option<&BakedGraph> {
        self.graphs.get(&key)
    }
}

/// A step of `rows` padding rows: positions `0..rows` of the padding request on the padding
/// blocks `padding`, every row's logits asked for. What a capture stages (and a first replay
/// runs over): it reads and writes nothing of the planned pool.
pub fn padding_batch(padding: PaddingBlocks, rows: usize) -> Result<StepBatch, ModelError> {
    let all = (0..rows as u32)
        .map(|position| Row {
            request: PADDING_REQUEST,
            position,
            token: 0,
            kind: RowKind::Decode,
        })
        .collect();
    let table = SeqBlocks {
        request: PADDING_REQUEST,
        blocks: padding.table(),
    };
    Ok(StepBatch::with_tables(
        all,
        (0..rows).collect(),
        vec![table],
    )?)
}

#[cfg(test)]
mod tests;
