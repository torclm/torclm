//! The session's CUDA graphs (design 0.5.0 §3.2): captured when it opens, replayed by its decode
//! steps, captured again when the kernel choice changes.
//!
//! **When.** At open, after the load and the memory plan, one graph a key
//! ([`DecodeGraphs::keys`]: each row bucket up to `max_running`, and the verify steps' buckets up
//! to 16 rows (0.7.0), with each split bucket of the decode scratch), each replayed once over its padding batch (which uploads it), then the
//! memory they took is measured (`MemAvailable` before and after). A capture or instantiation
//! error, or more memory than the plan reserved (`plan::GRAPH_BYTES_EACH` a graph), turns graphs off
//! for the session: every step runs eager, with 0.4.0's bits, and the start-up line says why.
//! The pool is never shrunk after the fact.
//!
//! **Which steps.** A step replays when every row is a decode row and their count fits a row
//! bucket (a resume step of up to the top bucket included): it is filled to its bucket with
//! padding rows, checked as its launchers would check it ([`check_replay`]), staged, and the
//! graph of its key replayed; only the real rows' logits come back. Any other step runs eager,
//! unpadded.
//!
//! **Lifetimes.** The graphs bake in the addresses of the session's weights, pool and workspace,
//! and the function handles of its kernels. The session declares them first, so they are dropped
//! before any of that; it never replaces a buffer they bake in, and every replay shows them the
//! run's present [`fingerprint`](torclm_model::graphs::fingerprint), so a buffer replaced anyway
//! makes the replay refuse instead of touching freed memory.

use std::time::Instant;

use torclm_gpu::mem_available_bytes;
use torclm_kernels::attention_decode::{max_splits, scratch_len};
use torclm_model::draft::{ChainGraphs, ChainKey};
use torclm_model::eagle3::DraftWeights;
use torclm_model::graphs::{DecodeGraphs, GraphKey, ReplayLimits, check_replay, padding_batch};
use torclm_model::plan::graph_bytes;
use torclm_model::{
    BatchLayout, KvHost, ModelShape, Run, StepBatch, Tables, WeightFormat, forward_marked,
    pad_decode_batch, stage,
};

use super::{OpenEvent, Session, SessionOptions};
use crate::EngineError;
use crate::launch::GraphsNote;

/// A session's graphs: what it was asked for, what it holds, and why they are off when they are.
pub(super) struct Graphs {
    /// The captured graphs (`None`: every step eager).
    set: Option<DecodeGraphs>,
    /// Whether the options asked for graphs (`--enforce-eager` did not turn them off).
    wanted: bool,
    /// The check hook: the capture fails.
    fail_for_test: bool,
    /// The check hook: the measured memory is not held to the reserve.
    unchecked_memory: bool,
    /// Why graphs are off, when they were asked for.
    off: Option<String>,
    /// Every key the session can need.
    keys: Vec<GraphKey>,
    /// Splits the decode scratch holds a row.
    max_splits: usize,
    /// How the checkpoint stores its projections (part of every key).
    weights: WeightFormat,
    /// Bytes the memory plan reserved for them.
    reserved: u64,
    /// Bytes they took, measured at the last capture.
    bytes: u64,
    /// Steps that replayed a graph.
    replays: u64,
    /// The EAGLE-3 chain's pass graphs (0.8.0 W5), captured with the decode graphs when a
    /// drafter is open; `None` with them off, without a drafter, or turned off by a check.
    pub(super) chain: Option<ChainGraphs>,
    /// Every chain key the session can need (none without a drafter).
    chain_keys: Vec<ChainKey>,
    /// The check hook: the chain runs eager although its graphs are captured.
    pub(super) chain_off: bool,
    /// Chains that replayed their graphs.
    pub(super) chain_replays: u64,
    /// Of those, chains whose requests drafted different counts (padding rows inside a pass).
    pub(super) chain_uneven: u64,
}

impl Graphs {
    /// What a session of `options` over a model of `shape` plans: the keys (the draft chain's
    /// too when a `drafter` is open, 0.8.0 W5), and the memory to reserve for them (none when
    /// graphs are off).
    pub(super) fn planned(
        options: &SessionOptions,
        shape: &ModelShape,
        weights: WeightFormat,
        drafter: Option<DraftWeights>,
    ) -> Graphs {
        let scratch = scratch_len(shape.heads, shape.head_dim, shape.max_positions).unwrap_or(0);
        let max_splits = max_splits(shape.heads, scratch);
        let keys = DecodeGraphs::keys(options.max_running, options.step_rows, max_splits, weights);
        let chain_keys = match drafter {
            Some(weights) if options.launch.draft_chain_graphs => {
                ChainKey::keys(options.max_running, weights)
            }
            _ => Vec::new(),
        };
        let wanted = options.launch.graphs;
        Graphs {
            set: None,
            wanted,
            fail_for_test: options.launch.fail_capture_for_test,
            unchecked_memory: options.launch.unchecked_graph_memory_for_test,
            off: None,
            reserved: if wanted {
                graph_bytes(keys.len() + chain_keys.len())
            } else {
                0
            },
            keys,
            max_splits,
            weights,
            bytes: 0,
            replays: 0,
            chain: None,
            chain_keys,
            chain_off: false,
            chain_replays: 0,
            chain_uneven: 0,
        }
    }

    /// The bytes the memory plan reserves for the graphs.
    pub(super) fn reserved(&self) -> u64 {
        self.reserved
    }

    /// Asks for graphs (`on`) or not, from now on. Turned on in a session planned without them
    /// (a check's `set_graphs` on an `--enforce-eager` session), they are judged against the
    /// reserve their keys would have had: the plan did not count it, but the check does not
    /// expect 0 bytes either.
    pub(super) fn want(&mut self, on: bool) {
        self.wanted = on;
        if on && self.reserved == 0 {
            self.reserved = graph_bytes(self.keys.len() + self.chain_keys.len());
        }
    }

    /// Whether the graphs are captured (steps replay them).
    pub(super) fn on(&self) -> bool {
        self.set.is_some()
    }

    /// What the start-up line says of them.
    pub(super) fn note(&self) -> GraphsNote {
        match (&self.set, &self.off) {
            (Some(_), _) => GraphsNote::On {
                rows: span(self.keys.iter().map(|k| k.rows)),
                splits: span(self.keys.iter().map(|k| k.splits)),
                bytes: self.bytes,
            },
            (None, Some(why)) => GraphsNote::Off(why.clone()),
            (None, None) => GraphsNote::NotAsked,
        }
    }
}

/// The smallest and the largest of `values` (`(0, 0)` for none).
fn span(values: impl Iterator<Item = usize> + Clone) -> (usize, usize) {
    (values.clone().min().unwrap_or(0), values.max().unwrap_or(0))
}

/// How far the measured memory may pass the reserve before graphs are turned off: the noise of
/// the measurement. It is `MemAvailable` before and after, a figure of the whole machine, which
/// moves by hundreds of MiB in a few seconds with nothing of the session's allocating: run 3 of
/// 0.5.0 T5 read 0.0 MiB (it rose) for 32 graphs, 108.6 for 32 and 214.9 for 8, against a few
/// MiB a graph. Judged strictly against the reserve, a start-up could fall back to eager by
/// chance; the check is there to catch a blow-up of gigabytes, which the slack still does.
pub(super) const MEASUREMENT_SLACK: u64 = 512 << 20;

/// Refuses graphs that took more than the plan reserved plus [`MEASUREMENT_SLACK`], naming the
/// figures.
pub(super) fn check_graph_memory(measured: u64, reserved: u64) -> Result<(), String> {
    let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
    if measured > reserved.saturating_add(MEASUREMENT_SLACK) {
        return Err(format!(
            "they took {:.1} MiB, more than the {:.1} MiB the memory plan reserved (and the \
             {:.0} MiB the measurement may stray)",
            mib(measured),
            mib(reserved),
            mib(MEASUREMENT_SLACK)
        ));
    }
    Ok(())
}

impl Session<'_> {
    /// Captures the session's graphs for its present kernel choice, when they are asked for
    /// (dropping any captured before), then measures them; on an error or too much memory, turns
    /// them off and records why. Never fails the session: graphs off is 0.4.0's eager loop.
    pub(super) fn capture_graphs(&mut self, observe: &mut dyn FnMut(OpenEvent)) {
        self.graphs.set = None;
        self.graphs.chain = None;
        self.graphs.off = None;
        if !self.graphs.wanted {
            return;
        }
        let started = Instant::now();
        match self.try_capture() {
            Ok(()) => observe(OpenEvent::Stage {
                name: "decode graphs captured",
                seconds: started.elapsed().as_secs_f64(),
            }),
            Err(why) => {
                self.graphs.set = None;
                self.graphs.chain = None;
                self.graphs.off = Some(why);
            }
        }
    }

    fn try_capture(&mut self) -> Result<(), String> {
        if self.graphs.fail_for_test {
            return Err("the capture failed (check hook)".to_string());
        }
        let before = mem_available_bytes().map_err(|e| e.to_string())?;
        let layers = self.family.shape().layers;
        let mut run = Run {
            gpu: self.gpu,
            kernels: &self.kernels,
            arena: &self.arena,
            kv: &mut self.kv,
            ws: &mut self.ws,
        };
        let model = self.model.as_ref();
        let captured = DecodeGraphs::capture(model, &mut run, &self.graphs.keys, layers)
            .map_err(|e| format!("the capture failed: {e}"))?;
        // One replay of each over its padding batch: the first launch uploads a graph, and what
        // it takes then counts too.
        for key in captured.captured() {
            let batch = padding_batch(run.kv.padding(), key.rows).map_err(|e| e.to_string())?;
            stage(&mut run, &batch, Some(key.splits)).map_err(|e| e.to_string())?;
            captured
                .replay(&run, key)
                .map_err(|e| format!("the first replay failed: {e}"))?;
        }
        // The draft chain's passes (0.8.0 W5): captured with their own warm-up launch, which
        // also uploads each graph's first copy.
        let chain = match self.drafter.as_mut() {
            Some(d) if !self.graphs.chain_keys.is_empty() => {
                let embed = match &d.shared_embed {
                    Some(region) => Some(
                        self.arena
                            .view_as::<torclm_kernels::Bf16>(self.gpu, region)
                            .map_err(|e| e.to_string())?,
                    ),
                    None => None,
                };
                Some(
                    d.head
                        .capture_chain(
                            self.gpu,
                            &self.kernels,
                            embed.as_deref(),
                            &self.graphs.chain_keys,
                        )
                        .map_err(|e| format!("the draft chain's capture failed: {e}"))?,
                )
            }
            _ => None,
        };
        self.gpu
            .stream()
            .synchronize()
            .map_err(|e| format!("the first replays failed: {e}"))?;
        let after = mem_available_bytes().map_err(|e| e.to_string())?;
        let bytes = before.saturating_sub(after);
        if !self.graphs.unchecked_memory {
            check_graph_memory(bytes, self.graphs.reserved)?;
        }
        self.graphs.bytes = bytes;
        self.graphs.set = Some(captured);
        self.graphs.chain = chain;
        Ok(())
    }

    /// One step's launches: the replay of its key's graph when it has one (filled to its row
    /// bucket, checked, staged), else the eager forward pass over `batch` itself. `staged` and
    /// `launched` mark the phases for the bench. Returns whether it replayed.
    pub(super) fn launch_step(
        &mut self,
        batch: &StepBatch,
        staged: &mut dyn FnMut(),
        launched: &mut dyn FnMut(),
    ) -> Result<bool, EngineError> {
        let mut run = Run {
            gpu: self.gpu,
            kernels: &self.kernels,
            arena: &self.arena,
            kv: &mut self.kv,
            ws: &mut self.ws,
        };
        let graphs = &mut self.graphs;
        let key = graphs.set.as_ref().and_then(|set| {
            DecodeGraphs::key_of(
                batch,
                self.max_running,
                self.step_rows,
                graphs.max_splits,
                graphs.weights,
            )
            .filter(|k| {
                // An identity table (one request over the whole pool) has no room for padding
                // rows; a key not captured (none is missing when the capture succeeded) runs eager.
                set.graph(*k).is_some()
                    && (!matches!(batch.tables(), Tables::Identity) || batch.rows().len() == k.rows)
            })
        });
        let (Some(set), Some(key)) = (&graphs.set, key) else {
            let layers = self.family.shape().layers;
            forward_marked(
                self.model.as_ref(),
                &mut run,
                batch,
                layers,
                staged,
                launched,
            )?;
            return Ok(false);
        };
        let padded = pad_decode_batch(batch, key.rows, run.kv.padding())?;
        let layout = BatchLayout::of(&padded, run.kv.capacity(), run.ws.batch.inputs().stride())?;
        let limits = ReplayLimits {
            max_model_len: self.context,
            kernel_capacity: run.kv.kernel_capacity(),
            max_splits: graphs.max_splits,
            vocab: self.family.shape().vocab,
            step_rows: self.step_rows,
        };
        check_replay(&layout, padded.logit_rows(), key, &limits)?;
        stage(&mut run, &padded, Some(key.splits))?;
        staged();
        set.replay(&run, key)?;
        launched();
        graphs.replays += 1;
        Ok(true)
    }

    /// Drops the graphs and captures them again for the kernel choice now in force (a mode
    /// change: the reproducible route, PDL), when graphs were asked for.
    pub(super) fn recapture(&mut self) {
        if self.graphs.wanted {
            self.capture_graphs(&mut |_| {});
        }
    }

    /// The start-up line naming the launch mode, with the graphs' shapes and memory, or why they
    /// are off: `launch: graphs (rows 1-16 x splits 1-80, 320.0 MiB), pdl`.
    pub fn launch_line(&self) -> String {
        self.launch_mode().line_with(&self.graphs.note())
    }

    /// For checks only: drops the graphs (`on` false: every step eager, as `--enforce-eager`)
    /// or captures them for the present kernel choice (`on` true), between steps.
    #[doc(hidden)]
    pub fn set_graphs(&mut self, on: bool) {
        self.graphs.want(on);
        self.capture_graphs(&mut |_| {});
    }

    /// For checks only: runs the EAGLE-3 chain eager (`off`) although its graphs are captured,
    /// or replays them again (the eager-versus-graphed identity check), between steps.
    #[doc(hidden)]
    pub fn set_chain_graphs_off(&mut self, off: bool) {
        self.graphs.chain_off = off;
    }

    /// For checks only: the chains that replayed their graphs so far, and the chain graphs
    /// captured.
    #[doc(hidden)]
    pub fn chain_replays(&self) -> (u64, usize) {
        (
            self.graphs.chain_replays,
            self.graphs.chain.as_ref().map_or(0, |c| c.len()),
        )
    }

    /// For checks only: the replayed chains whose requests drafted different counts.
    #[doc(hidden)]
    pub fn chain_uneven(&self) -> u64 {
        self.graphs.chain_uneven
    }

    /// For checks only: the steps that replayed a graph so far.
    #[doc(hidden)]
    pub fn replays(&self) -> u64 {
        self.graphs.replays
    }

    /// For checks only: the captured graphs, if any.
    #[doc(hidden)]
    pub fn decode_graphs(&self) -> Option<&DecodeGraphs> {
        self.graphs.set.as_ref()
    }

    /// For checks only: layer `i` of the KV pool on the host, padding blocks included (waits for
    /// the work queued before it).
    #[doc(hidden)]
    pub fn kv_layer_to_host(&self, i: usize) -> Result<KvHost, EngineError> {
        Ok(self.kv.layer_to_host(self.gpu, i)?)
    }

    /// For checks only: every KV layer's pool set to `byte` repeated
    /// ([`KvCache::fill_for_checks`](torclm_model::KvCache::fill_for_checks)).
    #[doc(hidden)]
    pub fn kv_fill_for_checks(&mut self, byte: u8) -> Result<(), EngineError> {
        Ok(self.kv.fill_for_checks(self.gpu, byte)?)
    }

    /// For checks only: the first padding block (the planned pool's block count).
    #[doc(hidden)]
    pub fn padding_first_block(&self) -> u32 {
        self.kv.padding().first_block
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::launch::LaunchOptions;
    use torclm_model::plan::GRAPH_BYTES_EACH;

    const MIB: u64 = 1 << 20;

    #[test]
    fn graph_memory_over_the_reserve_turns_graphs_off() {
        // The 8B at 40,960 positions, 8 requests: 40 graphs reserved, none with --enforce-eager.
        let shape = ModelShape {
            hidden: 4096,
            layers: 36,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            intermediate: 12_288,
            vocab: 151_936,
            max_positions: 40_960,
        };
        let mut options = SessionOptions::single_request(4096, 0);
        options.max_running = 8;
        let planned = Graphs::planned(&options, &shape, WeightFormat::Bf16, None);
        // The row buckets 1-8 and the verify bucket 16 (0.7.0), 8 split buckets each.
        assert_eq!(planned.keys.len(), 40);
        let reserved = planned.reserved();
        assert_eq!(reserved, 40 * GRAPH_BYTES_EACH);
        options.launch = LaunchOptions {
            graphs: false,
            ..options.launch
        };
        assert_eq!(
            Graphs::planned(&options, &shape, WeightFormat::Bf16, None).reserved(),
            0
        );
        assert!(check_graph_memory(reserved, reserved).is_ok());
        assert!(check_graph_memory(0, reserved).is_ok());
        // The measurement is a machine-wide difference that moves by hundreds of MiB on its own
        // (run 3: 0.0 to 214.9 MiB for sets of 8 to 48 graphs): within the slack it is noise.
        assert!(check_graph_memory(reserved + 215 * MIB, reserved).is_ok());
        assert!(check_graph_memory(reserved + MEASUREMENT_SLACK, reserved).is_ok());
        let over = check_graph_memory(reserved + MEASUREMENT_SLACK + 1, reserved).unwrap_err();
        assert!(over.contains("more than the"), "{over}");
        // A blow-up of gigabytes (the sanitizer's 2,342 MiB for two tiny graphs) is caught.
        assert!(check_graph_memory(2342 * MIB, 2 * GRAPH_BYTES_EACH).is_err());
    }

    #[test]
    fn graphs_turned_on_later_are_held_to_their_own_reserve() {
        // A session opened with --enforce-eager reserves nothing; a check that turns graphs on
        // (set_graphs) judges them against the reserve their keys would have had, not 0.
        let shape = ModelShape {
            hidden: 4096,
            layers: 36,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            intermediate: 12_288,
            vocab: 151_936,
            max_positions: 40_960,
        };
        let mut options = SessionOptions::single_request(4096, 0);
        options.launch.graphs = false;
        let mut graphs = Graphs::planned(&options, &shape, WeightFormat::Bf16, None);
        assert_eq!(graphs.reserved(), 0);
        graphs.want(true);
        assert_eq!(graphs.reserved(), 8 * GRAPH_BYTES_EACH);
        graphs.want(false);
        assert_eq!(graphs.reserved(), 8 * GRAPH_BYTES_EACH);
    }

    #[test]
    fn memory_plan_counts_chain_graphs() {
        // 0.8.0 W5: with a drafter open and the chain's graphs asked for, its pass graphs (each
        // row bucket: 1, 2, 4, 8 at 8 running, both ids, the widest grid) are reserved beside
        // the 40 decode graphs; not asked for (the default), none.
        let shape = ModelShape {
            hidden: 4096,
            layers: 36,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            intermediate: 12_288,
            vocab: 151_936,
            max_positions: 40_960,
        };
        let mut options = SessionOptions::single_request(4096, 0);
        options.max_running = 8;
        assert_eq!(
            Graphs::planned(
                &options,
                &shape,
                WeightFormat::Bf16,
                Some(DraftWeights::Bf16)
            )
            .reserved(),
            40 * GRAPH_BYTES_EACH
        );
        options.launch.draft_chain_graphs = true;
        let plain = Graphs::planned(&options, &shape, WeightFormat::Bf16, None);
        let drafting = Graphs::planned(
            &options,
            &shape,
            WeightFormat::Bf16,
            Some(DraftWeights::Bf16),
        );
        assert_eq!(drafting.chain_keys.len(), 8);
        assert_eq!(drafting.reserved(), (40 + 8) * GRAPH_BYTES_EACH);
        assert_eq!(plain.reserved(), 40 * GRAPH_BYTES_EACH);
        // Turned on later (a check), they are held to the same reserve.
        options.launch.graphs = false;
        let mut later = Graphs::planned(
            &options,
            &shape,
            WeightFormat::Bf16,
            Some(DraftWeights::Bf16),
        );
        assert_eq!(later.reserved(), 0);
        later.want(true);
        assert_eq!(later.reserved(), (40 + 8) * GRAPH_BYTES_EACH);
    }
}
