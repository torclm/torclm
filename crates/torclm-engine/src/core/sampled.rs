//! What a step's logit rows give: the device's greedy choice (0.7.0), the device sampler's
//! (0.9.0 W7: which rows it takes, and their parameters), or the logits.

use torclm_model::StepBatch;

use super::next::Choice;
use super::{EngineCore, Request};
use crate::sample::{Sampling, device_params, takes_device_path};
use crate::{EngineError, Sampled, Step};

impl<S: Step> EngineCore<S> {
    /// Switches the device sampler on (the default) or off: off, every step with a sampled row
    /// copies the logits and samples on the host, as 0.8.0 did. The same ids either way.
    pub fn set_device_sampler(&mut self, on: bool) {
        self.device_sampler = on;
    }

    /// The device sampler's parameters for every logit row of `plan` (in the rows' order), when
    /// the device sampler is on and at least one row takes the device path
    /// ([`takes_device_path`]); `None` otherwise (the host samples every row). Row `j` of an
    /// entry draws at the request's next position plus `j`, as the plain decoder and the
    /// rejection sampler key it.
    pub(super) fn sampler_rows(
        &self,
        plan: &crate::scheduler::Plan,
    ) -> Option<Vec<torclm_kernels::sample::select::Params>> {
        if !self.device_sampler {
            return None;
        }
        let mut params = Vec::new();
        let mut any = false;
        for e in plan.entries.iter().filter(|e| e.wants_logits) {
            let seq = self.queue.running.iter().find(|s| s.id == e.id)?;
            let request = self.requests.get(&e.id);
            let position = u32::try_from(seq.tokens.len()).unwrap_or(u32::MAX);
            let (sampling, device) = match request {
                Some(r) => {
                    let o = &r.options;
                    let needs_row = o.top_logprobs > 0 || o.capture_logits || !o.forced.is_empty();
                    (o.sampling, takes_device_path(&o.sampling, needs_row))
                }
                // A request gone since the plan: its rows are read by nobody.
                None => (Sampling::resolve(&Default::default(), None, 0).ok()?, false),
            };
            any |= device;
            for j in 0..=e.drafts {
                let at = position.saturating_add(u32::try_from(j).unwrap_or(u32::MAX));
                params.push(device_params(&sampling, at, !device));
            }
        }
        any.then_some(params)
    }

    /// Runs the model over `batch` for `plan`: a step whose every logit row is a greedy choice
    /// the host would make from the raw logits (no sampling, penalty, log-probabilities or
    /// captured logits) takes the device's choice and copies one id a row (0.7.0); a step with a
    /// row the device sampler takes samples on the device ([`Step::step_sampled`]); any other
    /// copies the logits.
    pub(super) fn run_model(
        &mut self,
        plan: &crate::scheduler::Plan,
        batch: &StepBatch,
    ) -> Result<Vec<Choice>, EngineError> {
        let on_device = plan.entries.iter().filter(|e| e.wants_logits).all(|e| {
            self.requests
                .get(&e.id)
                .is_some_and(Request::greedy_on_device)
        });
        if on_device {
            // A non-finite row fails only the request that owns it, as on the host path.
            return Ok(self
                .model
                .step_choices(batch)?
                .choices
                .into_iter()
                .map(|c| c.map_or_else(Choice::NotFinite, Choice::Id))
                .collect());
        }
        // The parameters must match the batch's logit rows one for one; if a plan entry ever
        // gives another count, the step samples on the host rather than fail.
        let params = self
            .sampler_rows(plan)
            .filter(|p| p.len() == batch.logit_rows().len());
        let Some(params) = params else {
            return Ok(self
                .model
                .step(batch)?
                .into_iter()
                .map(Choice::Logits)
                .collect());
        };
        Ok(self
            .model
            .step_sampled(batch, &params)?
            .into_iter()
            .map(|r| match r {
                Sampled::Id(id) => Choice::Id(id),
                Sampled::Logits(row) => Choice::Logits(row),
            })
            .collect())
    }
}
