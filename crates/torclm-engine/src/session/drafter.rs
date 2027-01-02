//! The EAGLE-3 draft head of a session (0.7.0 V11): bound beside the model when it opens, its
//! passes run on the session's device, kernels and workspace.

use std::time::Instant;

use torclm_gpu::{Gpu, Region};
use torclm_model::draft::{ChainRow, DraftHead};
use torclm_model::eagle3::{Eagle3Checkpoint, Embedding};
use torclm_model::{Family, WeightMap, Workspace};

use super::{OpenEvent, Session, SessionOptions};
use crate::EngineError;

/// An EAGLE-3 draft head bound beside the model, and the target's embedding table's region when
/// it reads that one.
pub(super) struct Drafter {
    /// Passes run and their wall-clock seconds (each pass that returns drafts waits for them).
    pub(super) time: (u64, f64),
    pub(super) head: DraftHead,
    pub(super) shared_embed: Option<Region>,
}

impl Drafter {
    /// Loads and binds `d` beside the target: the workspace captures the aux rows from now on,
    /// and a shared embedding table is found among the target's `weights`.
    pub(super) fn bind(
        gpu: &Gpu,
        family: &dyn Family,
        weights: &WeightMap,
        ws: &mut Workspace,
        d: &Eagle3Checkpoint,
        options: &SessionOptions,
        observe: &mut dyn FnMut(OpenEvent),
    ) -> Result<Drafter, EngineError> {
        let binding = Instant::now();
        ws.enable_aux(gpu, d.layout.aux_layers)?;
        let head = DraftHead::bind(
            gpu,
            d,
            family.shape(),
            options.kv_tokens,
            options.step_rows,
            options.max_running,
            options.launch.draft_chain_graphs,
        )?;
        let shared_embed = match head.embedding() {
            Embedding::Own => None,
            Embedding::Shared => {
                let name = family.embedding_tensor().ok_or_else(|| {
                    EngineError::Options(
                        "the drafter shares an embedding table this model does not name"
                            .to_string(),
                    )
                })?;
                let (region, _) = weights.entries.get(name).ok_or_else(|| {
                    EngineError::Options(format!("the model has no `{name}` to share"))
                })?;
                Some(*region)
            }
        };
        if head.weights() == torclm_model::eagle3::DraftWeights::Fp8 {
            observe(OpenEvent::Stage {
                name: "eagle3 drafter projections quantized to fp8",
                seconds: head.quantize_seconds(),
            });
        }
        observe(OpenEvent::Stage {
            name: "eagle3 drafter loaded",
            seconds: binding.elapsed().as_secs_f64(),
        });
        Ok(Drafter {
            time: (0, 0.0),
            head,
            shared_embed,
        })
    }
}

impl Session<'_> {
    /// The draft head's limits, when there is one ([`crate::Step::draft_head`]).
    pub(super) fn draft_limits(&self) -> Option<crate::spec::DraftLimits> {
        self.drafter.as_ref().map(|d| crate::spec::DraftLimits {
            rows: d.head.rows(),
            slots: d.head.slots(),
        })
    }

    /// The first `rows` rows of the last step's aux rows (`[plane][row][hidden]`, as `f64`), when
    /// the session captures them (an EAGLE-3 drafter is open).
    pub fn aux_to_host(&self, rows: usize) -> Result<Option<Vec<f64>>, EngineError> {
        Ok(self.ws.aux_to_host(self.gpu, rows)?)
    }

    /// The EAGLE-3 draft head, when one is open: for the checks and the start-up lines.
    pub fn draft_head_ref(&self) -> Option<&DraftHead> {
        self.drafter.as_ref().map(|d| &d.head)
    }

    /// Rows `ids` of the target's embedding table on the host as `f64` (`ids.len() x hidden`),
    /// for the draft head's CPU reference in the checks: `None` when the drafter reads its own.
    pub fn shared_embedding_rows(&self, ids: &[u32]) -> Result<Option<Vec<f64>>, EngineError> {
        let Some(region) = self.drafter.as_ref().and_then(|d| d.shared_embed) else {
            return Ok(None);
        };
        let bytes = torclm_gpu::copy_to_host(self.gpu, &self.arena, &region)?;
        let hidden = self.family.shape().hidden;
        let (words, _) = bytes.as_chunks::<2>();
        let mut out = Vec::with_capacity(ids.len() * hidden);
        for &id in ids {
            let row = words
                .get(id as usize * hidden..(id as usize + 1) * hidden)
                .ok_or_else(|| {
                    EngineError::Shape(format!("embedding row {id} is past the table"))
                })?;
            out.extend(row.iter().map(|b| {
                f64::from(torclm_kernels::Bf16::from_bits(u16::from_le_bytes(*b)).to_f32())
            }));
        }
        Ok(Some(out))
    }

    /// One draft pass on the session's draft head (`Step::draft`).
    pub(super) fn draft_pass(
        &mut self,
        pass: &crate::spec::DraftPass,
    ) -> Result<Vec<Option<u32>>, EngineError> {
        let started = Instant::now();
        let d = self
            .drafter
            .as_mut()
            .ok_or_else(|| EngineError::Options("no EAGLE-3 drafter is open".to_string()))?;
        let embed = match &d.shared_embed {
            Some(region) => Some(
                self.arena
                    .view_as::<torclm_kernels::Bf16>(self.gpu, region)
                    .map_err(torclm_model::ModelError::from)?,
            ),
            None => None,
        };
        let drafts = d.head.pass(
            self.gpu,
            &self.kernels,
            &mut self.ws,
            embed.as_deref(),
            &pass.batch,
            &pass.source,
            &pass.outs,
        )?;
        d.time.0 += 1;
        d.time.1 += started.elapsed().as_secs_f64();
        Ok(drafts)
    }

    /// The step's chain on the draft head's captured pass graphs (0.8.0 W5, `Step::draft_chain`):
    /// `None` when they are not captured (graphs off, no drafter), turned off by a check, or have
    /// no bucket for the chain.
    pub(super) fn draft_chain_graphed(
        &mut self,
        rows: &[ChainRow],
    ) -> Result<Option<Vec<Vec<Option<u32>>>>, EngineError> {
        let (Some(d), Some(graphs)) = (self.drafter.as_mut(), self.graphs.chain.as_ref()) else {
            return Ok(None);
        };
        if self.graphs.chain_off {
            return Ok(None);
        }
        let started = Instant::now();
        let embed = match &d.shared_embed {
            Some(region) => Some(
                self.arena
                    .view_as::<torclm_kernels::Bf16>(self.gpu, region)
                    .map_err(torclm_model::ModelError::from)?,
            ),
            None => None,
        };
        let out = d
            .head
            .chain(self.gpu, &self.kernels, graphs, embed.as_deref(), rows)?;
        if out.is_some() {
            let passes = rows.iter().map(|r| r.drafts).max().unwrap_or(1) - 1;
            d.time.0 += passes as u64;
            d.time.1 += started.elapsed().as_secs_f64();
            self.graphs.chain_replays += 1;
            if rows.iter().any(|r| r.drafts != rows[0].drafts) {
                self.graphs.chain_uneven += 1;
            }
        }
        Ok(out)
    }

    /// For checks only: records the token ids of every step's rows from now on (`on`), or stops
    /// (and forgets them).
    #[doc(hidden)]
    pub fn set_token_log(&mut self, on: bool) {
        self.token_log = on.then(Vec::new);
    }

    /// For checks only: the token ids recorded so far, one list a step (emptied).
    #[doc(hidden)]
    pub fn take_token_log(&mut self) -> Vec<Vec<u32>> {
        self.token_log
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    /// The draft passes run since the drafter opened and their wall-clock seconds (`(0, 0.0)`
    /// without a drafter): for the checks and the bench, which divide by the steps.
    pub fn draft_time(&self) -> (u64, f64) {
        self.drafter.as_ref().map_or((0, 0.0), |d| d.time)
    }
}
