//! Running one workload on a loaded session.

use std::collections::BTreeMap;

use torclm_cache::{BLOCK_SIZE, BlockHash};
use torclm_model::generation::SamplingDefaults;

use super::lab::{Borrowed, Window, decode_window, first_token, mixed_first_token, replies};
use super::report::{Line, Measured};
use super::stats::{Summary, repeat};
use super::workloads::{DECODE_STEPS, MIXED_DECODERS, PromptSize, REPLY_TOKENS, Workload};
use super::yardstick::Costs;
use crate::{
    EngineConfig, EngineCore, PhaseTimes, RequestOptions, Sampling, SamplingRequest, Session,
    SpecConfig, Step,
};

/// The prompts' token ids, by size; the caller renders them (the engine has no text side).
pub type Prompts = BTreeMap<PromptSize, Vec<u32>>;

/// The context and the pool slots `workload` needs over a prompt of `prompt` tokens: the prompt
/// and the ids a request generates (a first-token run, its one id; a decode window, the first id
/// and the window's steps), and in the pool a block of slack a request.
pub fn needs(workload: Workload, prompt: usize) -> (usize, usize) {
    let ids = match workload {
        Workload::Decode { .. } => DECODE_STEPS + 1,
        Workload::Ttft { .. } => 1,
        Workload::Reply { .. } => REPLY_TOKENS,
        Workload::Mixed => 1,
    };
    if workload == Workload::Mixed {
        // The long prompt, and the decoders' short prompts with the ids they get meanwhile (a
        // 512-row chunk a step: about 63 steps for 32K).
        let decoders = MIXED_DECODERS * (MIXED_DECODER_SLOTS + BLOCK_SIZE);
        return (prompt + ids, prompt + ids + BLOCK_SIZE + decoders);
    }
    (prompt + ids, workload.batch() * (prompt + ids + BLOCK_SIZE))
}

/// Slots a `mixed-load` decoder may hold: its short prompt and the ids it decodes while the 32K
/// prompt prefills.
const MIXED_DECODER_SLOTS: usize = 512;

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len().max(1) as f64
}

/// What a workload gave.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// Its result.
    Measured(Line),
    /// Not run, and why (a pool or a context too small for it).
    Skipped(String),
}

/// A loaded session and what the workloads share. The engine's limits are
/// [`EngineConfig::default`]'s (`torclm serve`'s defaults) when the session's step holds
/// [`EngineConfig::model_rows`] rows; otherwise one budget of the session's step rows.
pub struct Bench<'s, 'g> {
    /// The model.
    pub session: &'s mut Session<'g>,
    /// Its costs, for the shares.
    pub costs: Costs,
    /// The checkpoint's sampling defaults (`None`: greedy). Each request adds its seed; no stop
    /// id, so a reply never ends inside a run.
    pub sampling: Option<SamplingDefaults>,
    /// The prefix cache's root for the warm runs (it names the checkpoint, the RoPE settings
    /// and the session's mode).
    pub prefix_root: BlockHash,
    /// `--speculative-config`, for the reply workloads only (the decode and prompt workloads
    /// run without it: their requests are sampled, or end at their first id).
    pub spec: Option<SpecConfig>,
    /// The checkpoint's end-of-sequence ids, where a reply workload ends.
    pub eos: Vec<u32>,
}

/// A 64-bit FNV-1a digest of `ids`, so replies of separate runs can be compared from their lines.
pub fn ids_digest(ids: &[u32]) -> u64 {
    ids.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &id| {
        id.to_le_bytes().iter().fold(h, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    })
}

/// A request with the checkpoint's sampling (`defaults`) and `seed`, no stop id, no limit but
/// the context.
fn options(defaults: Option<&SamplingDefaults>, seed: u64) -> Result<RequestOptions, String> {
    let request = SamplingRequest {
        seed: Some(seed),
        ..SamplingRequest::default()
    };
    Ok(RequestOptions {
        sampling: Sampling::resolve(&request, defaults, 0).map_err(|e| e.to_string())?,
        ..RequestOptions::default()
    })
}

impl Bench<'_, '_> {
    fn config(&self, prefix_cache: Option<BlockHash>) -> EngineConfig {
        // `torclm serve`'s limits; the session's step holds `EngineConfig::model_rows` (a session
        // of other rows keeps one budget for every step).
        let rows = self.session.max_rows();
        let default = EngineConfig::default();
        let (step_rows, prompt_rows_alone) = if rows == default.model_rows() {
            (default.step_rows, default.prompt_rows_alone)
        } else {
            (rows, rows)
        };
        EngineConfig {
            step_rows,
            prompt_rows_alone,
            prefix_cache,
            ..default
        }
    }

    /// Runs `workload` on `prompts`' prompt of its size.
    pub fn run(&mut self, workload: Workload, prompts: &Prompts) -> Result<Outcome, String> {
        let prompt = prompts
            .get(&workload.prompt())
            .ok_or_else(|| format!("no {} prompt was made", workload.prompt().label()))?;
        let (pool, _) = self.session.geometry();
        let context = self.session.capacity();
        let n = workload.batch();
        let (need_context, need_pool) = needs(workload, prompt.len());
        let ids = need_context - prompt.len();
        if need_context > context {
            return Ok(Outcome::Skipped(format!(
                "a prompt of {} tokens and {ids} id(s) need a context of {need_context}; it is \
                 {context} (--max-model-len)",
                prompt.len()
            )));
        }
        if need_pool > pool {
            return Ok(Outcome::Skipped(format!(
                "{n} request(s) of {} tokens need {need_pool} slots; the pool has {pool} \
                 (--kv-cache-memory-bytes)",
                prompt.len()
            )));
        }
        let repeats = workload.repeats();
        let measured = match workload {
            Workload::Decode { batch, .. } => {
                let config = self.config(None);
                let sampling = self.sampling;
                let request = move |seed| options(sampling.as_ref(), seed);
                let runs = {
                    let mut core = EngineCore::new(Borrowed::new(&mut *self.session), config)
                        .map_err(|e| e.to_string())?;
                    repeat(repeats, || {
                        decode_window(&mut core, &request, batch, prompt, DECODE_STEPS)
                    })?
                };
                let pick = |f: fn(&Window) -> f64| runs.iter().map(f).collect::<Vec<_>>();
                Measured::Decode {
                    tokens_per_s: Summary::of(&pick(|w| w.tokens_per_s))?,
                    ms_per_step: Summary::of(&pick(|w| w.ms_per_step))?,
                    bytes_per_step: self.costs.decode_bytes_per_step(
                        batch,
                        mean(&pick(|w| w.held_at_start)),
                        DECODE_STEPS,
                    ),
                    launches_per_step: mean(&pick(|w| w.launches_per_step)),
                    replays_per_step: mean(&pick(|w| w.replays_per_step)),
                    phases: PhaseTimes::mean(&runs.iter().map(|w| w.phases).collect::<Vec<_>>()),
                }
            }
            Workload::Ttft { warm, .. } => {
                let config = self.config(warm.then_some(self.prefix_root));
                let request = options(self.sampling.as_ref(), 0)?;
                let runs = {
                    let mut core = EngineCore::new(Borrowed::new(&mut *self.session), config)
                        .map_err(|e| e.to_string())?;
                    repeat(repeats, || first_token(&mut core, request.clone(), prompt))?
                };
                let cached = runs.first().map_or(0, |r| r.cached);
                if runs.iter().any(|r| r.cached != cached) || warm != (cached > 0) {
                    return Err(format!(
                        "the prefix cache gave {} tokens over the runs; a warm run needs the same \
                         hit every time, a cold one none",
                        runs.iter()
                            .map(|r| r.cached.to_string())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ));
                }
                let seconds: Vec<f64> = runs.iter().map(|r| r.seconds).collect();
                Measured::Ttft {
                    seconds: Summary::of(&seconds)?,
                    cached,
                    flop: self.costs.prompt_flop(cached, prompt.len()),
                }
            }
            Workload::Mixed => {
                let short = prompts
                    .get(&PromptSize::Short)
                    .ok_or("no short prompt was made")?;
                let config = self.config(None);
                let sampling = self.sampling;
                let request = move |seed| options(sampling.as_ref(), seed);
                let runs = {
                    let mut core = EngineCore::new(Borrowed::new(&mut *self.session), config)
                        .map_err(|e| e.to_string())?;
                    repeat(repeats, || {
                        mixed_first_token(&mut core, &request, short, prompt, MIXED_DECODERS)
                    })?
                };
                Measured::Ttft {
                    seconds: Summary::of(&runs)?,
                    cached: 0,
                    flop: self.costs.prompt_flop(0, prompt.len()),
                }
            }
            Workload::Reply { batch, sampled, .. } => {
                let config = EngineConfig {
                    spec: self.spec.clone(),
                    ..self.config(None)
                };
                let sampling = if let Some(seed) = sampled {
                    let defaults = self
                        .sampling
                        .as_ref()
                        .ok_or("the checkpoint gives no sampling defaults to sample with")?;
                    options(Some(defaults), seed)?.sampling
                } else {
                    RequestOptions::default().sampling
                };
                let request = RequestOptions {
                    max_tokens: Some(REPLY_TOKENS),
                    stop_ids: self.eos.clone(),
                    sampling,
                    ..RequestOptions::default()
                };
                let runs = {
                    let mut core = EngineCore::new(Borrowed::new(&mut *self.session), config)
                        .map_err(|e| e.to_string())?;
                    repeat(repeats, || {
                        replies(&mut core, request.clone(), prompt, batch)
                    })?
                };
                let first = runs.first().ok_or("no run")?;
                if runs
                    .iter()
                    .any(|r| r.ids != first.ids || r.spec != first.spec)
                {
                    return Err(
                        "a reply differed between runs (greedy, or sampled with one seed)"
                            .to_string(),
                    );
                }
                let rates: Vec<f64> = runs.iter().map(|r| r.tokens_per_s).collect();
                Measured::Reply {
                    tokens_per_s: Summary::of(&rates)?,
                    ids: first.ids.len(),
                    digest: ids_digest(&first.ids),
                    spec: first.spec.clone(),
                    method: self.spec.as_ref().map(SpecConfig::method),
                    k: self.spec.as_ref().map_or(0, SpecConfig::k),
                    sampled: sampled.is_some(),
                }
            }
        };
        Ok(Outcome::Measured(Line {
            workload,
            prompt_tokens: prompt.len(),
            measured,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_first_token_needs_the_prompt_and_one_position() {
        let long = Workload::Ttft {
            prompt: PromptSize::K120,
            warm: false,
        };
        let longest = PromptSize::K120.tokens().map_or(0, |r| *r.end());
        assert_eq!(needs(long, longest), (120_051, 120_067));
        let decode = Workload::Decode {
            batch: 4,
            prompt: PromptSize::K1,
        };
        assert_eq!(needs(decode, 1000), (1129, 4 * 1145));
        let reply = Workload::Reply {
            batch: 1,
            prompt: PromptSize::CodeEdit,
            sampled: None,
        };
        assert_eq!(needs(reply, 500), (1012, 1028));
    }

    #[test]
    fn the_ids_digest_tells_replies_apart() {
        assert_eq!(ids_digest(&[]), 0xcbf2_9ce4_8422_2325);
        assert_ne!(ids_digest(&[1, 2]), ids_digest(&[2, 1]));
        assert_eq!(ids_digest(&[7, 9]), ids_digest(&[7, 9]));
    }
}
