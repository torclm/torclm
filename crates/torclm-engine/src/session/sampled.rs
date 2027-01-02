//! A step sampled on the device (0.9.0 W7): the step as `step_choices` runs it (captured or
//! not), then the sampler kernel over its logits on the same stream; and the step's launch with
//! its phase clock, which both share.

use std::time::Instant;

use torclm_model::StepBatch;

use super::Session;
use crate::{EngineError, Sampled, StepPhases};

/// A step's clock readings, from [`Session::launch_timed`] to [`Session::finish_timed`].
pub(super) struct Timed {
    started: Instant,
    staged: Instant,
    launched: Instant,
    replayed: bool,
}

impl Session<'_> {
    /// Logs the step's tokens (when asked), launches it (captured or not), reading the clock at
    /// each mark when phase timing is on.
    pub(super) fn launch_timed(&mut self, batch: &StepBatch) -> Result<Timed, EngineError> {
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
        Ok(Timed {
            started,
            staged,
            launched,
            replayed,
        })
    }

    /// Records the step's phases (phase timing on) once its results crossed.
    pub(super) fn finish_timed(&mut self, t: Timed) {
        if self.phase_timing {
            self.last_phases = Some(StepPhases {
                stage: t.staged - t.started,
                launch: t.launched - t.staged,
                wait: t.launched.elapsed(),
                replayed: t.replayed,
            });
        }
    }

    pub(super) fn sampled_step(
        &mut self,
        batch: &StepBatch,
        rows: &[torclm_kernels::sample::select::Params],
    ) -> Result<Vec<Sampled>, EngineError> {
        // The sampler writes its words where the step's greedy words were.
        let n = batch.logit_rows().len();
        if rows.len() != n {
            return Err(EngineError::Shape(format!(
                "{} sampler rows for {n} logit rows",
                rows.len()
            )));
        }
        let words: Vec<u32> = rows.iter().flat_map(|p| p.words()).collect();
        self.ws.upload_sample_params(self.gpu, &words)?;
        let timed = self.launch_timed(batch)?;
        let vocab = self.family.shape().vocab;
        self.kernels.sample.sample_rows(
            self.gpu.stream(),
            &self.ws.logits,
            n,
            vocab,
            &self.ws.sample_params,
            crate::sample::DEVICE_CANDIDATE_LIMIT,
            &mut self.ws.ids,
        )?;
        let words = self.ws.ids_to_host(self.gpu, n)?;
        // The rows left to the host: the logits up to the last of them cross.
        let host = words
            .iter()
            .rposition(|&w| torclm_kernels::sample::decode(w).is_err())
            .map(|last| self.ws.logits_to_host(self.gpu, last + 1))
            .transpose()?;
        self.finish_timed(timed);
        let mut host = host.map(Vec::into_iter);
        Ok(words
            .into_iter()
            .map(|w| {
                let row = host.as_mut().and_then(Iterator::next);
                match (torclm_kernels::sample::decode(w), row) {
                    (Ok(id), _) => Sampled::Id(id),
                    (Err(_), Some(row)) => Sampled::Logits(row),
                    // `rposition` found the last fallback, so its row and every earlier one
                    // crossed.
                    (Err(_), None) => Sampled::Logits(Vec::new()),
                }
            })
            .collect())
    }
}
