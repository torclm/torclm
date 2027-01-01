//! Measurements on an [`EngineCore`] driven step by step on the caller's thread, so one load
//! serves every mode and limit: decode windows, times to first token, the gaps of a decoding
//! request while a long prompt prefills, the upload's share of a decode step. Wall time on the
//! host: a step ends when its logits are on the host, so a step's time is the device's work plus
//! what the host does around it.

use std::time::Instant;

use tokio::sync::mpsc::error::TryRecvError;
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};
use torclm_model::{RequestId, RowKind, StepBatch};

use crate::{
    EngineCore, EngineError, Event, PhaseTimes, RequestOptions, Session, SpecStats, Step,
    StepChoices, StepPhases, StepReport,
};

/// A run still busy after this many steps is a livelock.
pub const MAX_STEPS: usize = 20_000;

/// A session lent to a core in the mode it has when lent; a step refuses to run if the mode
/// changed under the core (the prefix cache's root names the mode).
pub struct Borrowed<'s, 'g> {
    session: &'s mut Session<'g>,
    reproducible: bool,
}

impl<'s, 'g> Borrowed<'s, 'g> {
    /// `session`, in the mode it has now.
    pub fn new(session: &'s mut Session<'g>) -> Borrowed<'s, 'g> {
        let reproducible = session.reproducible();
        Borrowed {
            session,
            reproducible,
        }
    }
}

impl Borrowed<'_, '_> {
    /// Refuses a step once the session's mode changed under the core.
    fn check_mode(&self) -> Result<(), EngineError> {
        if self.session.reproducible() != self.reproducible {
            return Err(EngineError::Options(
                "the session's mode changed under a live core (the prefix cache's root names \
                 the mode): make a new core instead"
                    .to_string(),
            ));
        }
        Ok(())
    }
}

impl Step for Borrowed<'_, '_> {
    fn step(&mut self, batch: &StepBatch) -> Result<Vec<Vec<f32>>, EngineError> {
        self.check_mode()?;
        self.session.step(batch)
    }

    fn step_choices(&mut self, batch: &StepBatch) -> Result<StepChoices, EngineError> {
        self.check_mode()?;
        self.session.step_choices(batch)
    }

    fn draft_head(&self) -> Option<crate::spec::DraftLimits> {
        self.session.draft_head()
    }

    fn draft(&mut self, pass: &crate::spec::DraftPass) -> Result<Vec<Option<u32>>, EngineError> {
        self.session.draft(pass)
    }

    fn draft_chain(
        &mut self,
        rows: &[torclm_model::draft::ChainRow],
    ) -> Result<Option<Vec<Vec<Option<u32>>>>, EngineError> {
        self.session.draft_chain(rows)
    }

    fn draft_chain_on(&self) -> bool {
        self.session.draft_chain_on()
    }

    fn capacity(&self) -> usize {
        self.session.capacity()
    }

    fn max_rows(&self) -> usize {
        self.session.max_rows()
    }

    fn pool_blocks(&self) -> usize {
        self.session.pool_blocks()
    }

    fn vocab(&self) -> usize {
        self.session.vocab()
    }

    fn set_phase_timing(&mut self, on: bool) {
        self.session.set_phase_timing(on);
    }

    fn last_phases(&self) -> Option<StepPhases> {
        self.session.last_phases()
    }
}

/// A request in a run on the core: its receiver and the ids it received.
pub struct Live {
    /// Its id.
    pub id: RequestId,
    rx: UnboundedReceiver<Event>,
    /// Ids received so far.
    pub tokens: usize,
    /// When its last id was read.
    pub last: Option<Instant>,
}

impl Live {
    /// The next event the request holds now, if any.
    pub fn try_event(&mut self) -> Option<Event> {
        self.rx.try_recv().ok()
    }
}

/// Submits `prompt` as request `id`.
pub fn submit<S: Step>(
    core: &mut EngineCore<S>,
    id: u64,
    prompt: &[u32],
    options: RequestOptions,
) -> Result<Live, String> {
    let (tx, rx) = unbounded_channel();
    core.submit(RequestId(id), prompt.to_vec(), options, tx)
        .map_err(|e| format!("request {id} refused: {e}"))?;
    Ok(Live {
        id: RequestId(id),
        rx,
        tokens: 0,
        last: None,
    })
}

/// One step, then every event read; an end or an error is a failed measurement (nothing should
/// end inside a run). The step's report.
pub fn step<S: Step>(core: &mut EngineCore<S>, live: &mut [Live]) -> Result<StepReport, String> {
    let report = core.step().map_err(|e| format!("a step failed: {e}"))?;
    let now = Instant::now();
    for l in live.iter_mut() {
        loop {
            match l.rx.try_recv() {
                Ok(Event::Token { .. }) => {
                    l.tokens += 1;
                    l.last = Some(now);
                }
                Ok(Event::Finished { reason, .. }) => {
                    return Err(format!("request {} ended early: {reason:?}", l.id.0));
                }
                Ok(Event::Error(e)) => return Err(format!("request {}: {e}", l.id.0)),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    return Err(format!("request {}: its events stopped", l.id.0));
                }
            }
        }
    }
    Ok(report)
}

/// Steps until `done` holds, at most [`MAX_STEPS`] steps; the steps run.
pub fn step_until<S: Step>(
    core: &mut EngineCore<S>,
    live: &mut [Live],
    done: impl Fn(&[Live]) -> bool,
) -> Result<usize, String> {
    let mut steps = 0;
    while !done(live) {
        if steps == MAX_STEPS {
            return Err(format!("still busy after {MAX_STEPS} steps"));
        }
        step(core, live)?;
        steps += 1;
    }
    Ok(steps)
}

/// Cancels every request of the run; the core must then be idle with every block free, or
/// cached when the prefix cache is on.
pub fn end<S: Step>(core: &mut EngineCore<S>, live: &[Live]) -> Result<(), String> {
    for l in live {
        core.cancel(l.id);
    }
    if !core.is_idle()
        || core.referenced_blocks() != 0
        || core.free_blocks() + core.cached_blocks() != core.total_blocks()
    {
        return Err(format!(
            "after the run: idle {}, {} blocks held, {} free + {} cached of {}",
            core.is_idle(),
            core.referenced_blocks(),
            core.free_blocks(),
            core.cached_blocks(),
            core.total_blocks()
        ));
    }
    Ok(())
}

/// One decode window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Window {
    /// Ids generated in the window, all requests together, per second.
    pub tokens_per_s: f64,
    /// Wall time per step of the window, in milliseconds.
    pub ms_per_step: f64,
    /// Tokens a request held when the window started (its prompt and the ids it had), the mean
    /// over the requests: the first requests of a batch keep decoding while the others prefill,
    /// so they start the window with more than one id.
    pub held_at_start: f64,
    /// Kernel launches a step of the window (`torclm_kernels::launches`), the mean over its steps.
    pub launches_per_step: f64,
    /// The share of the window's steps that replayed a captured graph (0 to 1).
    pub replays_per_step: f64,
    /// The host's time by phase, the mean over the window's steps ([`PhaseTimes::per_step`]).
    pub phases: PhaseTimes,
}

/// The options of request `seed` (the requests of a run differ by their seed).
pub type OptionsFor<'a> = &'a dyn Fn(u64) -> Result<RequestOptions, String>;

/// Submits `n` copies of `prompt` (seeds 0 to n-1), steps until each has its first id, then
/// times `steps` decode steps (until every request has `steps` more ids).
pub fn decode_window<S: Step>(
    core: &mut EngineCore<S>,
    options: OptionsFor<'_>,
    n: usize,
    prompt: &[u32],
    steps: usize,
) -> Result<Window, String> {
    let mut live = (0..n as u64)
        .map(|i| submit(core, i, prompt, options(i)?))
        .collect::<Result<Vec<_>, _>>()?;
    step_until(core, &mut live, |live| live.iter().all(|l| l.tokens > 0))?;
    let start: Vec<usize> = live.iter().map(|l| l.tokens).collect();
    let launched = torclm_kernels::launches::count();
    core.set_phase_timing(true);
    let started = Instant::now();
    let ran = step_until(core, &mut live, |live| {
        live.iter().zip(&start).all(|(l, s)| l.tokens - s >= steps)
    });
    let phases = core.phase_times().unwrap_or_default().per_step();
    // Off before an error leaves: the next window on this session starts clean.
    core.set_phase_timing(false);
    let ran = ran?;
    let seconds = started.elapsed().as_secs_f64();
    let launches = torclm_kernels::launches::count() - launched;
    let tokens: usize = live.iter().zip(&start).map(|(l, s)| l.tokens - s).sum();
    end(core, &live)?;
    let ids_at_start = start.iter().sum::<usize>() as f64 / start.len().max(1) as f64;
    Ok(Window {
        tokens_per_s: tokens as f64 / seconds,
        ms_per_step: seconds * 1000.0 / ran as f64,
        held_at_start: prompt.len() as f64 + ids_at_start,
        launches_per_step: launches as f64 / ran.max(1) as f64,
        replays_per_step: phases.replays as f64 / ran.max(1) as f64,
        phases,
    })
}

/// One time to first token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FirstToken {
    /// Submit to the first id on the host, in seconds.
    pub seconds: f64,
    /// Prompt tokens the prefix cache gave the request (0 when it is off or missed).
    pub cached: usize,
}

/// `prompt` alone on an idle core, submit to its first id; then cancelled.
pub fn first_token<S: Step>(
    core: &mut EngineCore<S>,
    options: RequestOptions,
    prompt: &[u32],
) -> Result<FirstToken, String> {
    let started = Instant::now();
    let mut live = [submit(core, 0, prompt, options)?];
    let mut cached = 0;
    let mut steps = 0;
    while live[0].tokens == 0 {
        if steps == MAX_STEPS {
            return Err(format!("still busy after {MAX_STEPS} steps"));
        }
        let report = step(core, &mut live)?;
        cached += report.cached.iter().map(|(_, n)| n).sum::<usize>();
        steps += 1;
    }
    let seconds = live[0]
        .last
        .map_or(0.0, |t| t.duration_since(started).as_secs_f64());
    end(core, &live)?;
    Ok(FirstToken { seconds, cached })
}

/// `mixed-load` (0.9.0 W2): `n` requests of `short` (seeds 0 to n-1) step until each has its
/// first id, then `long` arrives (seed `n`): seconds from its submit to its first id, the others
/// decoding all along; then every request is cancelled.
pub fn mixed_first_token<S: Step>(
    core: &mut EngineCore<S>,
    options: OptionsFor<'_>,
    short: &[u32],
    long: &[u32],
    n: usize,
) -> Result<f64, String> {
    let mut live = (0..n as u64)
        .map(|i| submit(core, i, short, options(i)?))
        .collect::<Result<Vec<_>, _>>()?;
    step_until(core, &mut live, |live| live.iter().all(|l| l.tokens > 0))?;
    let arrived = Instant::now();
    live.push(submit(core, n as u64, long, options(n as u64)?)?);
    step_until(core, &mut live, |live| live[n].tokens > 0)?;
    let seconds = live[n]
        .last
        .map_or(0.0, |t| t.duration_since(arrived).as_secs_f64());
    end(core, &live)?;
    Ok(seconds)
}

/// One greedy reply, alone, or `n` replies of the same prompt together.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplyRun {
    /// The ids after each reply's first, per second from the first id to the last.
    pub tokens_per_s: f64,
    /// The (first) reply's ids.
    pub ids: Vec<u32>,
    /// The (first) reply's speculation counts, when it speculated.
    pub spec: Option<SpecStats>,
}

/// `prompt` alone on an idle core with `options`, to its end (an end-of-sequence id or its
/// `max_tokens`): the ids after the first, per second from the first id on the host to the last.
pub fn reply<S: Step>(
    core: &mut EngineCore<S>,
    options: RequestOptions,
    prompt: &[u32],
) -> Result<ReplyRun, String> {
    replies(core, options, prompt, 1)
}

/// `n` requests of `prompt` submitted together on an idle core, each to its end: the ids after
/// each one's first, per second from the first id of any to the last of any. Greedy replies of
/// the same prompt are the same: one that differs from the first is an error.
pub fn replies<S: Step>(
    core: &mut EngineCore<S>,
    options: RequestOptions,
    prompt: &[u32],
    n: usize,
) -> Result<ReplyRun, String> {
    let mut live = (0..n.max(1))
        .map(|i| submit(core, i as u64, prompt, options.clone()))
        .collect::<Result<Vec<_>, _>>()?;
    let mut ids: Vec<Vec<u32>> = vec![Vec::new(); live.len()];
    let mut specs: Vec<Option<SpecStats>> = vec![None; live.len()];
    let mut done = vec![false; live.len()];
    let mut first = None;
    let mut last = None;
    let mut steps = 0;
    while done.iter().any(|d| !d) {
        if steps == MAX_STEPS {
            return Err(format!("still busy after {MAX_STEPS} steps"));
        }
        core.step().map_err(|e| format!("a step failed: {e}"))?;
        steps += 1;
        let now = Instant::now();
        for (i, l) in live.iter_mut().enumerate() {
            loop {
                match l.rx.try_recv() {
                    Ok(Event::Token { id, .. }) => {
                        ids[i].push(id);
                        first.get_or_insert(now);
                        last = Some(now);
                    }
                    Ok(Event::Finished {
                        reason: crate::FinishReason::Eos | crate::FinishReason::MaxTokens,
                        spec: stats,
                        ..
                    }) => {
                        specs[i] = stats;
                        done[i] = true;
                        break;
                    }
                    Ok(Event::Finished { reason, .. }) => {
                        return Err(format!("reply {i} ended early: {reason:?}"));
                    }
                    Ok(Event::Error(e)) => return Err(format!("reply {i} failed: {e}")),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        return Err(format!("reply {i}'s events stopped"));
                    }
                }
            }
        }
    }
    for (l, i) in live.iter_mut().zip(&ids) {
        l.tokens = i.len();
    }
    end(core, &live)?;
    if let Some(i) = ids.iter().position(|i| *i != ids[0]) {
        return Err(format!("greedy reply {i} differs from reply 0"));
    }
    let seconds = match (first, last) {
        (Some(a), Some(b)) => b.duration_since(a).as_secs_f64(),
        _ => 0.0,
    };
    let after_first: usize = ids.iter().map(|i| i.len().saturating_sub(1)).sum();
    if ids[0].len() < 2 || seconds <= 0.0 {
        return Err(format!(
            "a reply of {} id(s) gives no decode rate; it needs at least 2",
            ids[0].len()
        ));
    }
    Ok(ReplyRun {
        tokens_per_s: after_first as f64 / seconds,
        ids: ids.swap_remove(0),
        spec: specs.swap_remove(0),
    })
}

/// One run of a decoding request's gaps while a long prompt prefills.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Chunked {
    /// The mean gap between the decoding request's ids, in milliseconds.
    pub mean_gap_ms: f64,
    /// The longest gap.
    pub max_gap_ms: f64,
    /// The long prompt's first id after its submit, in seconds.
    pub ttft_s: f64,
    /// Gaps measured.
    pub gaps: usize,
}

/// A request decodes alone (`lead` ids), then `long` arrives: the gaps between the decoding
/// request's ids until the long prompt's first id, and that first id's time.
pub fn chunk_run<S: Step>(
    core: &mut EngineCore<S>,
    options: OptionsFor<'_>,
    short: &[u32],
    long: &[u32],
    lead: usize,
) -> Result<Chunked, String> {
    let mut live = vec![submit(core, 0, short, options(0)?)?];
    step_until(core, &mut live, |live| live[0].tokens >= lead)?;
    let mut times: Vec<Instant> = live[0].last.into_iter().collect();
    live.push(submit(core, 1, long, options(1)?)?);
    let arrived = Instant::now();
    let mut steps = 0;
    while live[1].tokens == 0 {
        if steps == MAX_STEPS {
            return Err(format!("still busy after {MAX_STEPS} steps"));
        }
        let before = live[0].tokens;
        step(core, &mut live)?;
        steps += 1;
        if live[0].tokens > before {
            times.extend(live[0].last);
        }
    }
    let ttft_s = live[1]
        .last
        .map_or(0.0, |t| t.duration_since(arrived).as_secs_f64());
    end(core, &live)?;
    let gaps: Vec<f64> = times
        .windows(2)
        .map(|w| w[1].duration_since(w[0]).as_secs_f64() * 1000.0)
        .collect();
    if gaps.is_empty() {
        return Err("the decoding request got no id while the prompt prefilled".to_string());
    }
    Ok(Chunked {
        mean_gap_ms: gaps.iter().sum::<f64>() / gaps.len() as f64,
        max_gap_ms: gaps.iter().copied().fold(0.0, f64::max),
        ttft_s,
        gaps: gaps.len(),
    })
}

/// The session behind [`Step`], timing each decode step once `on` and, before it, the same
/// batch's upload (`Session::forward_layers` over no layer: `upload_batch`, then the
/// embedding's launch). The step then uploads the batch again itself; its time is the whole
/// step.
pub struct Timed<'s, 'g> {
    /// The session.
    pub session: &'s mut Session<'g>,
    /// Whether decode steps are timed.
    pub on: bool,
    /// Each timed upload, in microseconds.
    pub uploads_us: Vec<f64>,
    /// Each timed step, in milliseconds.
    pub steps_ms: Vec<f64>,
}

impl Step for &mut Timed<'_, '_> {
    fn step(&mut self, batch: &StepBatch) -> Result<Vec<Vec<f32>>, EngineError> {
        if !self.on || batch.rows().iter().any(|r| r.kind != RowKind::Decode) {
            return self.session.step(batch);
        }
        let started = Instant::now();
        self.session.forward_layers(batch, 0..0)?;
        self.uploads_us.push(started.elapsed().as_secs_f64() * 1e6);
        let started = Instant::now();
        let logits = self.session.step(batch)?;
        self.steps_ms.push(started.elapsed().as_secs_f64() * 1e3);
        Ok(logits)
    }

    fn step_choices(&mut self, batch: &StepBatch) -> Result<StepChoices, EngineError> {
        if !self.on || batch.rows().iter().any(|r| r.kind != RowKind::Decode) {
            return self.session.step_choices(batch);
        }
        let started = Instant::now();
        self.session.forward_layers(batch, 0..0)?;
        self.uploads_us.push(started.elapsed().as_secs_f64() * 1e6);
        let started = Instant::now();
        let out = self.session.step_choices(batch)?;
        self.steps_ms.push(started.elapsed().as_secs_f64() * 1e3);
        Ok(out)
    }

    fn draft_head(&self) -> Option<crate::spec::DraftLimits> {
        self.session.draft_head()
    }

    fn draft(&mut self, pass: &crate::spec::DraftPass) -> Result<Vec<Option<u32>>, EngineError> {
        self.session.draft(pass)
    }

    fn draft_chain(
        &mut self,
        rows: &[torclm_model::draft::ChainRow],
    ) -> Result<Option<Vec<Vec<Option<u32>>>>, EngineError> {
        self.session.draft_chain(rows)
    }

    fn draft_chain_on(&self) -> bool {
        self.session.draft_chain_on()
    }

    fn capacity(&self) -> usize {
        self.session.capacity()
    }

    fn max_rows(&self) -> usize {
        self.session.max_rows()
    }

    fn pool_blocks(&self) -> usize {
        self.session.pool_blocks()
    }

    fn vocab(&self) -> usize {
        self.session.vocab()
    }

    fn set_phase_timing(&mut self, on: bool) {
        self.session.set_phase_timing(on);
    }

    fn last_phases(&self) -> Option<StepPhases> {
        self.session.last_phases()
    }
}
