//! Speculative decoding in the engine core (0.7.0 V6, batched in V7, EAGLE-3 in V11): which
//! requests take drafts, the drafts clamped before the plan, what a verify entry's rows give,
//! and the EAGLE-3 drafter's passes ([`crate::spec::eagle3`]).

use torclm_cache::BlockAllocator;
use torclm_model::{MAX_REQUEST_LOGIT_ROWS, RequestId, Row};

use super::next::{Choice, next_id};
use super::{Ending, EngineCore, Request, publish};
use crate::greedy::argmax_lowest_id;
use crate::request::Seq;
use crate::sample::{Probs, probabilities};
use crate::spec::driver::verify_rows;
use crate::spec::eagle3::{CatchUp, StepRows, catch_up_passes, chain_pass, kept};
use crate::spec::{Draft, Draws, accept_each, covers, spec_budget};
use crate::spec::{DraftLimits, Drafter, NgramDrafter, SpecConfig, SpecStats};
use crate::{EngineError, Step};

mod draws;

/// How a request drafts.
pub(super) enum Source {
    /// On the host ([`NgramDrafter`]).
    Host(Box<dyn Drafter + Send>),
    /// With the model's EAGLE-3 head: its slot once it has one, and its frontier (the position
    /// of the last row the head caught up, and that row's draft: the head's argmax as a
    /// [`Draft::OneHot`] for a request greedy on the device, else drawn from the head's
    /// distribution as a [`Draft::Dist`]), when it has one.
    Eagle3 {
        slot: Option<usize>,
        frontier: Option<(usize, Draft)>,
    },
}

/// A speculating request's drafter, its k and its counts.
pub(super) struct Speculation {
    source: Source,
    k: usize,
    /// The share of the drafts its last verify step kept (1 before any): the budget shrinks k
    /// first for the lowest.
    last_acceptance: f32,
    /// The EAGLE-3 drafts of a sampled request this step, with the `q` each was drawn from
    /// (0.8.0 W4), aligned with `Seq::drafts` as far as they go: a draft without one (a
    /// placeholder after a draft that was not drawn) is tested as a point mass.
    dists: Vec<Draft>,
    pub(super) stats: SpecStats,
}

impl Speculation {
    /// The speculation of a new request under `config`: only for a request whose settings the
    /// rejection sampler covers ([`covers`]), with no forced id, log-probabilities or captured
    /// logits (each wants its own row's view per id); the others run without drafts.
    pub(super) fn for_request(config: Option<&SpecConfig>, request: &Request) -> Option<Self> {
        let o = &request.options;
        let covered =
            covers(&o.sampling) && o.forced.is_empty() && o.top_logprobs == 0 && !o.capture_logits;
        let (source, k) = match config {
            Some(&SpecConfig::Ngram { k, min, max }) if covered => {
                (Source::Host(Box::new(NgramDrafter::new(min, max))), k)
            }
            Some(&SpecConfig::Eagle3 { k, .. }) if covered => (
                Source::Eagle3 {
                    slot: None,
                    frontier: None,
                },
                k,
            ),
            _ => return None,
        };
        Some(Speculation {
            source,
            k,
            last_acceptance: 1.0,
            dists: Vec::new(),
            stats: SpecStats::default(),
        })
    }

    /// The EAGLE-3 slot it holds, if any.
    pub(super) fn slot(&self) -> Option<usize> {
        match self.source {
            Source::Eagle3 { slot, .. } => slot,
            Source::Host(_) => None,
        }
    }

    /// Forgets the EAGLE-3 frontier and gives the slot back (a preempted request recomputes its
    /// rows, the catch-up with them): the slot freed, if any.
    pub(super) fn reset(&mut self) -> Option<usize> {
        match &mut self.source {
            Source::Eagle3 { slot, frontier } => {
                *frontier = None;
                slot.take()
            }
            Source::Host(_) => None,
        }
    }
}

/// The EAGLE-3 state of an engine: the head's limits, the free slots and the rows the last step
/// computed for speculating requests.
pub(super) struct Eagle3State {
    pub(super) limits: DraftLimits,
    pub(super) free: Vec<usize>,
    pub(super) last: Vec<StepRows>,
    /// The head's `d2t` and the target's vocabulary, for a sampled request's drafts.
    pub(super) d2t: Vec<i64>,
    pub(super) vocab: usize,
}

impl Eagle3State {
    /// The state an engine under `config` keeps over a model whose draft head is `head`:
    /// none unless `config` speculates with EAGLE-3, which needs a head with a slot for each
    /// running request.
    pub(super) fn for_config(
        config: &crate::EngineConfig,
        model: &impl Step,
    ) -> Result<Option<Eagle3State>, EngineError> {
        if !matches!(config.spec, Some(SpecConfig::Eagle3 { .. })) {
            return Ok(None);
        }
        let limits = model.draft_head().ok_or_else(|| {
            EngineError::Options(
                "speculative method eagle3 needs its drafter loaded with the model".to_string(),
            )
        })?;
        if limits.slots < config.max_running || limits.rows == 0 {
            return Err(EngineError::Options(format!(
                "the draft head holds {} slots of {} rows; the engine runs {} requests",
                limits.slots, limits.rows, config.max_running
            )));
        }
        Ok(Some(Eagle3State {
            limits,
            free: (0..limits.slots).rev().collect(),
            last: Vec::new(),
            d2t: model.draft_d2t().unwrap_or_default(),
            vocab: model.vocab(),
        }))
    }
}

impl<S: Step> EngineCore<S> {
    /// Drafts for every speculating request that decodes this step: up to the k [`spec_budget`] gives it, so that the step's decode rows stay
    /// within 16 (the row-invariant decode route; the decoding requests that do not speculate
    /// take one row each), and fewer so that the rows stay below `bound - 1` (plain decoding never
    /// writes the position of the bound's last id), no id is emitted past `max_tokens`, and the
    /// rows fit a step. A request's drafts do not depend on whether another drafted. The
    /// scheduler verifies them in a step without prompt chunks, or ignores them in a chunk step
    /// (where the speculating decoders do not run).
    pub(super) fn draft(&mut self) {
        let Some(config) = &self.config.spec else {
            return;
        };
        let asked = config.k();
        let bound = self.limits.bound();
        let step_rows = self.config.step_rows;
        let mut plain = 0;
        let mut speculating = Vec::new();
        for seq in &mut self.queue.running {
            seq.drafts.clear();
            if !(seq.computed >= seq.prompt_len && seq.remaining() == 1) {
                continue;
            }
            match self.requests.get(&seq.id).and_then(|r| r.spec.as_ref()) {
                Some(spec) => speculating.push((seq.id, spec.last_acceptance)),
                None => plain += 1,
            }
        }
        let cap = MAX_REQUEST_LOGIT_ROWS.saturating_sub(plain);
        let budget = spec_budget(&speculating, asked, cap);
        for ((id, _), k) in speculating.into_iter().zip(budget) {
            let Some(seq) = self.queue.running.iter_mut().find(|s| s.id == id) else {
                continue;
            };
            let Some(request) = self.requests.get_mut(&id) else {
                continue;
            };
            let Some(spec) = &mut request.spec else {
                continue;
            };
            let by_bound = bound.saturating_sub(seq.tokens.len() + 1);
            let by_max = request
                .options
                .max_tokens
                .map_or(usize::MAX, |m| m.saturating_sub(request.generated + 1));
            let k = k
                .min(spec.k)
                .min(by_bound)
                .min(by_max)
                .min(step_rows.saturating_sub(1));
            spec.dists.clear();
            if k == 0 {
                continue;
            }
            match &mut spec.source {
                Source::Host(drafter) => {
                    let mut drafts = drafter.draft(&seq.tokens, k);
                    drafts.truncate(k);
                    seq.drafts = drafts;
                }
                // The frontier's draft first; the others are placeholders the chain replaces
                // once the step is planned ([`EngineCore::chain`]).
                Source::Eagle3 {
                    frontier: Some((at, first)),
                    ..
                } if *at + 2 == seq.tokens.len() => {
                    seq.drafts = vec![first.id(); k];
                    spec.dists = vec![first.clone()];
                }
                Source::Eagle3 { .. } => {}
            }
        }
    }

    /// The EAGLE-3 catch-up (at the start of a step, [`crate::spec::eagle3`]): the rows the last
    /// step kept of each speculating request through the draft head, each request's last row's
    /// output kept in its slot (one given first if it has none) as its frontier.
    pub(super) fn catch_up(&mut self) -> Result<(), EngineError> {
        let Some(eagle) = &mut self.eagle else {
            return Ok(());
        };
        let mut rows = Vec::new();
        for r in std::mem::take(&mut eagle.last) {
            let Some(seq) = self.queue.running.iter().find(|s| s.id == r.id) else {
                continue;
            };
            let Some(spec) = self.requests.get_mut(&r.id).and_then(|q| q.spec.as_mut()) else {
                continue;
            };
            let Source::Eagle3 { slot, frontier } = &mut spec.source else {
                continue;
            };
            let n = kept(&r, seq.computed, seq.tokens.len());
            if n == 0 {
                continue;
            }
            let slot = match *slot {
                Some(s) => s,
                None => {
                    let Some(free) = eagle.free.pop() else {
                        continue;
                    };
                    *slot = Some(free);
                    free
                }
            };
            *frontier = None;
            for j in 0..n {
                let position = r.start + j;
                rows.push(CatchUp {
                    row: Row {
                        request: r.id,
                        position: u32::try_from(position).unwrap_or(u32::MAX),
                        token: seq.tokens[position + 1],
                        kind: seq.kind(position),
                    },
                    aux_row: u32::try_from(r.first_row + j).unwrap_or(u32::MAX),
                    slot,
                });
            }
        }
        if rows.is_empty() {
            return Ok(());
        }
        let queue = &self.queue;
        let table = |id: RequestId| {
            queue
                .running
                .iter()
                .find(|s| s.id == id)
                .map_or_else(Vec::new, |s| s.table.blocks().to_vec())
        };
        let passes = catch_up_passes(&rows, eagle.limits.rows, &table)?;
        for pass in passes {
            let ids = self.model.draft(&pass)?;
            let rows: Vec<Row> = pass
                .outs
                .iter()
                .map(|&(row, _)| pass.batch.rows()[row])
                .collect();
            // Each row's draft is for the position after the id it carries.
            let positions: Vec<usize> = rows.iter().map(|r| r.position as usize + 2).collect();
            let requests: Vec<RequestId> = rows.iter().map(|r| r.request).collect();
            let drafts = self.drafts_of_pass(
                &requests,
                &positions,
                ids,
                &vec![Vec::new(); requests.len()],
            )?;
            for (r, draft) in rows.iter().zip(drafts) {
                if let Some(Source::Eagle3 { frontier, .. }) = self
                    .requests
                    .get_mut(&r.request)
                    .and_then(|q| q.spec.as_mut())
                    .map(|s| &mut s.source)
                {
                    *frontier = draft.map(|d| (r.position as usize, d));
                }
            }
        }
        Ok(())
    }

    /// The EAGLE-3 chain (once the step is planned, before its batch is built): drafts 2 to k of
    /// each verify entry of the plan, one pass a draft for every request that still drafts, each
    /// row at the position after the last and with its id. A draft that is not finite leaves
    /// the placeholders after it (the frontier's draft), which verification rejects or keeps
    /// as any draft: the reply is never at stake, only the acceptance.
    pub(super) fn chain(&mut self, plan: &crate::scheduler::Plan) -> Result<(), EngineError> {
        if self.eagle.is_none() {
            return Ok(());
        }
        // (request, slot, start, drafts)
        let mut chains: Vec<(RequestId, usize, usize, usize)> = Vec::new();
        for e in plan.entries.iter().filter(|e| e.drafts > 1) {
            if let Some(slot) = self
                .requests
                .get(&e.id)
                .and_then(|q| q.spec.as_ref())
                .and_then(|s| match s.source {
                    Source::Eagle3 { slot, .. } => slot,
                    Source::Host(_) => None,
                })
            {
                chains.push((e.id, slot, e.start, e.drafts));
            }
        }
        let longest = chains.iter().map(|c| c.3).max().unwrap_or(0);
        let mut stopped: Vec<RequestId> = Vec::new();
        for j in 1..longest {
            let rows: Vec<(RequestId, usize, usize, u32)> = chains
                .iter()
                .filter(|c| c.3 > j && !stopped.contains(&c.0))
                .filter_map(|&(id, slot, start, _)| {
                    let seq = self.queue.running.iter().find(|s| s.id == id)?;
                    Some((id, slot, start + j - 1, *seq.drafts.get(j - 1)?))
                })
                .collect();
            if rows.is_empty() {
                break;
            }
            let queue = &self.queue;
            let table = |id: RequestId| {
                queue
                    .running
                    .iter()
                    .find(|s| s.id == id)
                    .map_or_else(Vec::new, |s| s.table.blocks().to_vec())
            };
            let pass = chain_pass(&rows, &table)?;
            let ids = self.model.draft(&pass)?;
            let requests: Vec<RequestId> = rows.iter().map(|r| r.0).collect();
            // Draft j is for the position j after the request's next id.
            let positions: Vec<usize> = requests
                .iter()
                .map(|id| {
                    self.queue
                        .running
                        .iter()
                        .find(|s| s.id == *id)
                        .map_or(0, |s| s.tokens.len() + j)
                })
                .collect();
            let before: Vec<Vec<u32>> = requests
                .iter()
                .map(|id| {
                    self.queue
                        .running
                        .iter()
                        .find(|s| s.id == *id)
                        .map_or_else(Vec::new, |s| s.drafts[..j].to_vec())
                })
                .collect();
            let drafts = self.drafts_of_pass(&requests, &positions, ids, &before)?;
            for (&id, draft) in requests.iter().zip(drafts) {
                let Some(seq) = self.queue.running.iter_mut().find(|s| s.id == id) else {
                    continue;
                };
                match draft {
                    Some(d) => {
                        for later in &mut seq.drafts[j..] {
                            *later = d.id();
                        }
                        if let Some(spec) = self.requests.get_mut(&id).and_then(|q| q.spec.as_mut())
                            && matches!(d, Draft::Dist(..))
                            && spec.dists.len() == j
                        {
                            spec.dists.push(d);
                        }
                    }
                    None => stopped.push(id),
                }
            }
        }
        Ok(())
    }

    /// A preempted request recomputes its rows: its frontier and slot go.
    pub(super) fn release_preempted(&mut self, preempted: &[RequestId]) {
        for id in preempted {
            if let (Some(eagle), Some(slot)) = (
                &mut self.eagle,
                self.requests
                    .get_mut(id)
                    .and_then(|r| r.spec.as_mut())
                    .and_then(Speculation::reset),
            ) {
                eagle.free.push(slot);
            }
        }
    }

    /// Records the rows `batch` gives each speculating EAGLE-3 request of `plan`, for the next
    /// step's catch-up.
    pub(super) fn record_rows(&mut self, plan: &crate::scheduler::Plan) {
        let Some(eagle) = &mut self.eagle else {
            return;
        };
        eagle.last.clear();
        let mut first_row = 0;
        for e in &plan.entries {
            let eagle3 = self
                .requests
                .get(&e.id)
                .and_then(|q| q.spec.as_ref())
                .is_some_and(|s| matches!(s.source, Source::Eagle3 { .. }));
            if eagle3 {
                eagle.last.push(StepRows {
                    id: e.id,
                    first_row,
                    start: e.start,
                    rows: e.rows,
                });
            }
            first_row += e.rows;
        }
    }
}

/// A verify entry's outcome for `seq`, whose step computed its last token at `start` and its
/// drafts after it, `choices` their rows: the request keeps the K and V of its last token and
/// its kept drafts (`computed` past them; a rejected draft's slots are overwritten later, and a
/// decode row is never published), emits the kept drafts and the model's next id through
/// [`next_id`] (so the stops are the plain decoder's, checked id by id), and returns how it
/// ends, if it does. A greedy request on the device's choice keeps the drafts equal to its
/// greedy ids; any other goes through the rejection sampler ([`rejection`]).
pub(super) fn verify(
    seq: &mut Seq,
    request: Option<&mut Request>,
    start: usize,
    choices: Vec<Choice>,
    bound: usize,
    alloc: &mut BlockAllocator,
) -> Option<Ending> {
    let drafts = std::mem::take(&mut seq.drafts);
    let sampled = request.as_deref().is_some_and(|r| !r.greedy_on_device());
    let (ids, tail) = if choices.len() != drafts.len() + 1 {
        // The step checked the shape; never reached.
        (Vec::new(), Some(Choice::NotFinite(0)))
    } else if sampled {
        let request = request.as_deref().expect("a sampled request");
        rejection(seq, request, &drafts, choices)
    } else {
        greedy(&drafts, choices)
    };
    let accepted = match tail {
        Some(_) => ids.len(),
        None => ids.len().saturating_sub(1),
    };
    seq.computed = start + 1 + accepted;
    // `computed` now runs past `tokens` until the ids below are pushed: safe only because
    // `Seq::publish` names whole prompt blocks alone (`computed.min(prompt_len)`), never a decode
    // row. Keep it so, or push the ids first.
    publish(seq, alloc);
    let request = request?;
    if let Some(spec) = &mut request.spec {
        spec.stats.record_step(drafts.len(), accepted);
        spec.last_acceptance = if drafts.is_empty() {
            1.0
        } else {
            accepted as f32 / drafts.len() as f32
        };
        if let Source::Host(drafter) = &mut spec.source {
            drafter.accepted(drafts.len(), accepted);
        }
    }
    for id in ids {
        if let Some(ending) = next_id(seq, request, Choice::Id(id), bound) {
            return Some(ending);
        }
    }
    // The row the plain decoder would fail on: through `next_id`, so the failure is its own.
    tail.and_then(|row| next_id(seq, request, row, bound))
}

/// The greedy verify: each row's greedy id (the device's, or the host's argmax), the ids to emit
/// and, when the rows the plain decoder reads reach a non-finite one, that row.
fn greedy(drafts: &[u32], choices: Vec<Choice>) -> (Vec<u32>, Option<Choice>) {
    let rows: Vec<Result<u32, usize>> = choices
        .into_iter()
        .map(|c| match c {
            Choice::Id(id) => Ok(id),
            Choice::NotFinite(at) => Err(at),
            Choice::Logits(row) => argmax_lowest_id(&row).map_err(|e| match e {
                EngineError::NonFinite { index, .. } => index,
                _ => 0,
            }),
        })
        .collect();
    let (ids, non_finite) = verify_rows(drafts, &rows);
    (ids, non_finite.map(Choice::NotFinite))
}

/// The sampled verify (0.7.0 V8): the rejection sampler over the n-gram's point-mass drafts,
/// row `j`'s distribution the plain sampler's ([`probabilities`]) with the reply's counts as
/// they are after the drafts before it, the draws keyed by the request's seed and each id's
/// position. Only the rows the plain decoder would compute are read: the ids to emit, and the
/// row it would fail on (not finite), if the test reaches one.
pub(super) fn rejection(
    seq: &Seq,
    request: &Request,
    drafts: &[u32],
    choices: Vec<Choice>,
) -> (Vec<u32>, Option<Choice>) {
    let s = &request.options.sampling;
    let dists = request.spec.as_ref().map_or(&[][..], |sp| &sp.dists[..]);
    let q: Vec<Draft> = drafts
        .iter()
        .enumerate()
        .map(|(j, &d)| match dists.get(j) {
            Some(dist @ Draft::Dist(_, id)) if *id == d => dist.clone(),
            _ => Draft::OneHot(d),
        })
        .collect();
    let rng = Draws {
        seed: s.seed,
        position: u32::try_from(seq.tokens.len()).unwrap_or(u32::MAX),
    };
    // `emit` keeps the counts only while a penalty is on; so does this copy.
    let mut counts = request.counts.clone();
    let outcome = accept_each(&q, &rng, |j| {
        if j > 0 && s.penalized() {
            *counts.entry(drafts[j - 1]).or_insert(0) += 1;
        }
        match &choices[j] {
            Choice::Logits(row) => probabilities(row, s, &counts).map_err(|_| j),
            // A step gives ids only when every request is greedy on the device; kept for shape.
            Choice::Id(id) => Ok(Probs::point(*id)),
            Choice::NotFinite(_) => Err(j),
        }
    });
    match outcome {
        Ok((kept, next)) => {
            let mut ids = drafts[..kept].to_vec();
            ids.push(next);
            (ids, None)
        }
        Err(j) => (drafts[..j].to_vec(), choices.into_iter().nth(j)),
    }
}
