//! The drafts of a sampled EAGLE-3 request (0.8.0 W4): drawn from the head's distribution.

use torclm_model::RequestId;

use crate::core::EngineCore;
use crate::spec::Draft;
use crate::spec::dist::draft_from;
use crate::{EngineError, Step};

impl<S: Step> EngineCore<S> {
    /// The drafts of one pass's outputs, the head's ids `ids` in their order: for a request
    /// greedy on the device, its id as a [`Draft::OneHot`]; for any other, a [`Draft::Dist`]
    /// drawn from its row of the head's logits ([`draft_from`], read back for those rows only)
    /// for the id at `positions[i]`, the reply's counts with the drafts before it this step
    /// (`before[i]`) added when a penalty is on. `None`: no draft (not finite, or no mass in
    /// the vocabulary).
    pub(super) fn drafts_of_pass(
        &mut self,
        requests: &[RequestId],
        positions: &[usize],
        ids: Vec<Option<u32>>,
        before: &[Vec<u32>],
    ) -> Result<Vec<Option<Draft>>, EngineError> {
        let sampled: Vec<usize> = requests
            .iter()
            .enumerate()
            .filter(|(_, id)| self.requests.get(id).is_some_and(|r| !r.greedy_on_device()))
            .map(|(at, _)| at)
            .collect();
        let mut out: Vec<Option<Draft>> = ids.into_iter().map(|d| d.map(Draft::OneHot)).collect();
        if sampled.is_empty() {
            return Ok(out);
        }
        let Some(eagle) = &self.eagle else {
            return Ok(out);
        };
        let rows = self.model.draft_logits(&sampled)?;
        for (&at, row) in sampled.iter().zip(rows) {
            let Some(request) = self.requests.get(&requests[at]) else {
                continue;
            };
            let s = &request.options.sampling;
            let mut counts = request.counts.clone();
            if s.penalized() {
                for &d in &before[at] {
                    *counts.entry(d).or_insert(0) += 1;
                }
            }
            let position = u32::try_from(positions[at]).unwrap_or(u32::MAX);
            out[at] = draft_from(&row, &eagle.d2t, s, &counts, eagle.vocab, position);
        }
        Ok(out)
    }
}
