//! Speculative decoding in the engine core (0.7.0 V6): which request takes drafts, the drafts
//! clamped before the plan, and what a verify entry's rows give.

use torclm_cache::BlockAllocator;

use super::next::{Choice, next_id};
use super::{Ending, EngineCore, Request, publish};
use crate::greedy::argmax_lowest_id;
use crate::request::Seq;
use crate::spec::driver::verify_rows;
use crate::spec::{Drafter, NgramDrafter, SpecConfig, SpecStats};
use crate::{EngineError, Step};

/// A speculating request's drafter, its k and its counts.
pub(super) struct Speculation {
    drafter: Box<dyn Drafter + Send>,
    k: usize,
    pub(super) stats: SpecStats,
}

impl Speculation {
    /// The speculation of a new request under `config`: only for a request whose every id is
    /// the device's greedy choice (no forced ids: the verify step reads one id a row).
    pub(super) fn for_request(config: Option<&SpecConfig>, request: &Request) -> Option<Self> {
        match config {
            Some(&SpecConfig::Ngram { k, min, max })
                if request.greedy_on_device() && request.options.forced.is_empty() =>
            {
                Some(Speculation {
                    drafter: Box::new(NgramDrafter::new(min, max)),
                    k,
                    stats: SpecStats::default(),
                })
            }
            _ => None,
        }
    }
}

impl<S: Step> EngineCore<S> {
    /// Drafts for the request that speculates this step: with speculation on, a decoding
    /// request running alone with nobody waiting (one request at a time in 0.7.0 V6), whose
    /// next id is the device's greedy choice. Up to k drafts, fewer so that the rows stay below
    /// `bound - 1` (plain decoding never writes the position of the bound's last id), no id is
    /// emitted past `max_tokens`, and the rows fit a step.
    pub(super) fn draft(&mut self) {
        if self.config.spec.is_none() {
            return;
        }
        let alone = self.queue.running.len() == 1 && self.queue.waiting.is_empty();
        let bound = self.limits.bound();
        let step_rows = self.config.step_rows;
        for seq in &mut self.queue.running {
            seq.drafts.clear();
            let Some(request) = self.requests.get_mut(&seq.id) else {
                continue;
            };
            let Some(spec) = &mut request.spec else {
                continue;
            };
            if !alone || seq.computed < seq.prompt_len || seq.remaining() != 1 {
                continue;
            }
            let by_bound = bound.saturating_sub(seq.tokens.len() + 1);
            let by_max = request
                .options
                .max_tokens
                .map_or(usize::MAX, |m| m.saturating_sub(request.generated + 1));
            let k = spec
                .k
                .min(by_bound)
                .min(by_max)
                .min(step_rows.saturating_sub(1));
            if k == 0 {
                continue;
            }
            let mut drafts = spec.drafter.draft(&seq.tokens, k);
            drafts.truncate(k);
            seq.drafts = drafts;
        }
    }
}

/// A verify entry's outcome for `seq`, whose step computed its last token at `start` and its
/// drafts after it, `choices` their rows: the request keeps the K and V of its last token and
/// its kept drafts (`computed` past them; a rejected draft's slots are overwritten later, and a
/// decode row is never published), emits the kept drafts and the model's next id through
/// [`next_id`] (so the stops are the plain decoder's, checked id by id), and returns how it
/// ends, if it does.
pub(super) fn verify(
    seq: &mut Seq,
    request: Option<&mut Request>,
    start: usize,
    choices: Vec<Choice>,
    bound: usize,
    alloc: &mut BlockAllocator,
) -> Option<Ending> {
    let drafts = std::mem::take(&mut seq.drafts);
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
    let (ids, non_finite) = if rows.len() == drafts.len() + 1 {
        verify_rows(&drafts, &rows)
    } else {
        // The step checked the shape; never reached.
        (Vec::new(), Some(0))
    };
    let accepted = match non_finite {
        Some(_) => ids.len(),
        None => ids.len().saturating_sub(1),
    };
    seq.computed = start + 1 + accepted;
    publish(seq, alloc);
    let request = request?;
    if let Some(spec) = &mut request.spec {
        spec.stats.drafted += drafts.len();
        spec.stats.accepted += accepted;
        spec.stats.steps += 1;
        spec.drafter.accepted(drafts.len(), accepted);
    }
    for id in ids {
        if let Some(ending) = next_id(seq, request, Choice::Id(id), bound) {
            return Some(ending);
        }
    }
    non_finite.and_then(|at| next_id(seq, request, Choice::NotFinite(at), bound))
}
