//! The engine thread, the sole owner of the GPU, and the handle the async side holds (design
//! §3.1, §3.6).
//!
//! [`spawn`] starts an OS thread that runs the caller's body: it opens the device and the model
//! there, so nothing CUDA crosses a thread, and hands the model to [`EngineInbox::run`]. The loop
//! takes messages between steps (`try_recv`) and blocks on the control channel only when no
//! request waits or runs, so it never spins.
//!
//! Two channels reach it: the bounded control channel ([`EngineConfig::control_capacity`]), whose
//! senders wait when it is full (a burst waits, never refused), and an unbounded one that a
//! cancel or a shutdown falls back to when the control channel is full. Before it blocks, the
//! thread reads the fallback again and checks the shutdown flag, which [`EngineHandle::shutdown`]
//! sets before it sends anything: a shutdown is never lost, whichever channel carried it. Each
//! request's events go out on its own unbounded channel: a send never blocks a step.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering, fence};
use std::sync::{Arc, Mutex, PoisonError, mpsc as std_mpsc};
use std::thread::JoinHandle;

use tokio::sync::mpsc::error::{TryRecvError, TrySendError};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::sync::oneshot;
use torclm_model::RequestId;

use crate::core::{EngineCore, StepReport};
use crate::events::{EngineStats, Event, Health, Limits, RequestOptions, SubmitError};
use crate::tap::Subscription;
use crate::{EngineConfig, EngineError, Step};

/// The engine's health, shared by the thread and the handles.
#[derive(Debug, Default)]
pub(crate) struct HealthCell(AtomicU8);

impl HealthCell {
    pub(crate) fn set(&self, health: Health) {
        let value = match health {
            Health::Ready => 0,
            Health::Failed => 1,
        };
        self.0.store(value, Ordering::SeqCst);
    }

    pub(crate) fn get(&self) -> Health {
        match self.0.load(Ordering::SeqCst) {
            0 => Health::Ready,
            _ => Health::Failed,
        }
    }
}

/// A message to the engine thread.
enum Control {
    Submit {
        id: RequestId,
        prompt: Vec<u32>,
        options: RequestOptions,
        events: UnboundedSender<Event>,
        reply: oneshot::Sender<Result<(), SubmitError>>,
        /// When the caller submitted it: the wait in this channel is queue time too.
        submitted: std::time::Instant,
    },
    Cancel(RequestId),
    /// A new event stream reader (`None` back when the engine runs without events).
    Subscribe(oneshot::Sender<Option<Subscription>>),
    Shutdown,
}

/// What the handles and the thread share.
struct Shared {
    control: mpsc::Sender<Control>,
    fallback: UnboundedSender<Control>,
    health: Arc<HealthCell>,
    stats: Arc<Mutex<EngineStats>>,
    closing: Arc<AtomicBool>,
    /// Submissions that found the control channel full and waited.
    control_waits: AtomicU64,
    /// Cancels and shutdowns sent on the fallback (the control channel was full).
    fallbacks: AtomicU64,
    next_id: AtomicU64,
    limits: Limits,
    /// Whether the engine keeps an event tap ([`EngineConfig::events`]).
    events: bool,
    thread: Mutex<Option<JoinHandle<Result<(), EngineError>>>>,
    #[cfg(feature = "testing")]
    after_full: Option<Box<dyn Fn() + Send + Sync>>,
}

/// Points where a test pauses the engine to force an interleaving (feature `testing`; empty
/// otherwise). Reached through `testing::spawn_with_hooks`.
#[derive(Default)]
#[doc(hidden)]
pub struct Hooks {
    /// Called in `cancel` or `shutdown` after the control channel refused the message as full,
    /// before it is sent on the fallback.
    #[cfg(feature = "testing")]
    pub after_full: Option<Box<dyn Fn() + Send + Sync>>,
    /// Called by the engine loop after each drain of the control channel.
    #[cfg(feature = "testing")]
    pub after_drain: Option<Box<dyn FnMut() + Send>>,
}

/// The engine as the async side sees it: submit, cancel, shut down, ask its health.
#[derive(Clone)]
pub struct EngineHandle {
    shared: Arc<Shared>,
}

/// The engine thread's end of the channels, given to the body of [`spawn`], which runs it with
/// the model it creates.
pub struct EngineInbox {
    config: EngineConfig,
    control: mpsc::Receiver<Control>,
    fallback: UnboundedReceiver<Control>,
    ready: std_mpsc::SyncSender<Limits>,
    health: Arc<HealthCell>,
    stats: Arc<Mutex<EngineStats>>,
    closing: Arc<AtomicBool>,
    #[cfg(feature = "testing")]
    after_drain: Option<Box<dyn FnMut() + Send>>,
}

/// Starts the engine thread with `config`. `body` runs on it: it opens the device and the model
/// and calls [`EngineInbox::run`]. Returns once the engine is ready (the handle carries its
/// [`Limits`]), or the error that stopped the body before.
pub fn spawn<F>(config: EngineConfig, body: F) -> Result<EngineHandle, EngineError>
where
    F: FnOnce(EngineInbox) -> Result<(), EngineError> + Send + 'static,
{
    spawn_with_hooks(config, Hooks::default(), body)
}

/// [`spawn`] with test hook points (see [`Hooks`]).
#[doc(hidden)]
pub fn spawn_with_hooks<F>(
    config: EngineConfig,
    hooks: Hooks,
    body: F,
) -> Result<EngineHandle, EngineError>
where
    F: FnOnce(EngineInbox) -> Result<(), EngineError> + Send + 'static,
{
    #[cfg(not(feature = "testing"))]
    let Hooks {} = hooks;
    config.check()?;
    let events = config.events.is_some();
    let (control_tx, control_rx) = mpsc::channel(config.control_capacity);
    let (fallback_tx, fallback_rx) = mpsc::unbounded_channel();
    let (ready_tx, ready_rx) = std_mpsc::sync_channel(1);
    let health = Arc::new(HealthCell::default());
    let stats = Arc::new(Mutex::new(EngineStats::default()));
    let closing = Arc::new(AtomicBool::new(false));
    let inbox = EngineInbox {
        config,
        control: control_rx,
        fallback: fallback_rx,
        ready: ready_tx,
        health: Arc::clone(&health),
        stats: Arc::clone(&stats),
        closing: Arc::clone(&closing),
        #[cfg(feature = "testing")]
        after_drain: hooks.after_drain,
    };
    let thread = std::thread::Builder::new()
        .name("torclm-engine".to_string())
        .spawn(move || body(inbox))
        .map_err(|e| EngineError::Stopped(format!("starting the engine thread: {e}")))?;
    let limits = match ready_rx.recv() {
        Ok(limits) => limits,
        // The body ended (or `run` refused) before the engine was ready.
        Err(_) => {
            return Err(match join(thread) {
                Ok(()) => EngineError::Stopped(
                    "the engine body returned without running the engine".to_string(),
                ),
                Err(e) => e,
            });
        }
    };
    Ok(EngineHandle {
        shared: Arc::new(Shared {
            control: control_tx,
            fallback: fallback_tx,
            health,
            stats,
            closing,
            control_waits: AtomicU64::new(0),
            fallbacks: AtomicU64::new(0),
            next_id: AtomicU64::new(0),
            limits,
            events,
            thread: Mutex::new(Some(thread)),
            #[cfg(feature = "testing")]
            after_full: hooks.after_full,
        }),
    })
}

/// The thread's result; a panic is an error naming it.
fn join(thread: JoinHandle<Result<(), EngineError>>) -> Result<(), EngineError> {
    thread.join().unwrap_or_else(|panic| {
        let what = panic
            .downcast_ref::<&str>()
            .map(|s| (*s).to_string())
            .or_else(|| panic.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "a panic".to_string());
        Err(EngineError::Stopped(format!(
            "the engine thread panicked: {what}"
        )))
    })
}

impl EngineHandle {
    /// Submits a request; its events arrive on the returned receiver. Waits while the control
    /// channel is full (a burst waits, never refused), then until the engine accepted or refused
    /// it (at most one step). The prompt is checked against [`limits`](EngineHandle::limits)
    /// first; the engine checks it again with the vocabulary and the sampling settings. Dropping
    /// the receiver cancels the request.
    pub async fn submit(
        &self,
        prompt: Vec<u32>,
        options: RequestOptions,
    ) -> Result<(RequestId, UnboundedReceiver<Event>), SubmitError> {
        self.submit_with(prompt, options, |_| {}).await
    }

    /// [`submit`](EngineHandle::submit), calling `named` with the request's id before the engine
    /// can see it: a caller that names its requests in the event stream registers the name
    /// there, so no event of the request comes before its name.
    pub async fn submit_with(
        &self,
        prompt: Vec<u32>,
        options: RequestOptions,
        named: impl FnOnce(RequestId),
    ) -> Result<(RequestId, UnboundedReceiver<Event>), SubmitError> {
        let (id, control, reply, events) = self.prepare(prompt, options)?;
        named(id);
        match self.shared.control.try_send(control) {
            Ok(()) => {}
            Err(TrySendError::Full(control)) => {
                self.shared.control_waits.fetch_add(1, Ordering::Relaxed);
                self.shared
                    .control
                    .send(control)
                    .await
                    .map_err(|_| self.closed())?;
            }
            Err(TrySendError::Closed(_)) => return Err(self.closed()),
        }
        reply.await.map_err(|_| self.closed())??;
        Ok((id, events))
    }

    /// [`submit`](EngineHandle::submit) for a caller outside an async runtime (a check, a CLI):
    /// blocks the calling thread instead. Never call it from inside a runtime.
    pub fn blocking_submit(
        &self,
        prompt: Vec<u32>,
        options: RequestOptions,
    ) -> Result<(RequestId, UnboundedReceiver<Event>), SubmitError> {
        let (id, control, reply, events) = self.prepare(prompt, options)?;
        match self.shared.control.try_send(control) {
            Ok(()) => {}
            Err(TrySendError::Full(control)) => {
                self.shared.control_waits.fetch_add(1, Ordering::Relaxed);
                self.shared
                    .control
                    .blocking_send(control)
                    .map_err(|_| self.closed())?;
            }
            Err(TrySendError::Closed(_)) => return Err(self.closed()),
        }
        reply.blocking_recv().map_err(|_| self.closed())??;
        Ok((id, events))
    }

    /// The checks before sending, a fresh id, and the channels of one submission.
    #[allow(clippy::type_complexity)]
    fn prepare(
        &self,
        prompt: Vec<u32>,
        options: RequestOptions,
    ) -> Result<
        (
            RequestId,
            Control,
            oneshot::Receiver<Result<(), SubmitError>>,
            UnboundedReceiver<Event>,
        ),
        SubmitError,
    > {
        if self.health() == Health::Failed {
            return Err(SubmitError::Failed);
        }
        if self.shared.closing.load(Ordering::SeqCst) {
            return Err(SubmitError::ShuttingDown);
        }
        self.shared.limits.check_prompt(prompt.len())?;
        let id = RequestId(self.shared.next_id.fetch_add(1, Ordering::Relaxed));
        let (events_tx, events_rx) = mpsc::unbounded_channel();
        let (reply_tx, reply_rx) = oneshot::channel();
        let control = Control::Submit {
            id,
            prompt,
            options,
            events: events_tx,
            reply: reply_tx,
            submitted: std::time::Instant::now(),
        };
        Ok((id, control, reply_rx, events_rx))
    }

    /// Why a submission found the engine gone.
    fn closed(&self) -> SubmitError {
        match self.health() {
            Health::Failed => SubmitError::Failed,
            Health::Ready => SubmitError::ShuttingDown,
        }
    }

    /// A reader of the live event stream ([`crate::tap`]): the engine's state now and every event
    /// after it, taken between two steps (waits at most one step). `None` when the engine runs
    /// without events, or is gone.
    pub async fn subscribe_events(&self) -> Option<Subscription> {
        if !self.shared.events {
            return None;
        }
        let (reply, answer) = oneshot::channel();
        self.shared
            .control
            .send(Control::Subscribe(reply))
            .await
            .ok()?;
        answer.await.ok().flatten()
    }

    /// Whether the engine keeps an event tap ([`EngineConfig::events`]).
    pub fn events_on(&self) -> bool {
        self.shared.events
    }

    /// Cancels request `id` at the next step boundary; never waits.
    pub fn cancel(&self, id: RequestId) {
        self.urgent(Control::Cancel(id));
    }

    /// Stops the engine: no new request; every open request gets `Error("shutting down")` at the
    /// next step boundary, and the thread ends. Never waits.
    pub fn shutdown(&self) {
        self.shared.closing.store(true, Ordering::SeqCst);
        // The flag store must be ordered before the channel operations in `urgent`, as the
        // thread's channel reads are ordered before its flag load (the fence in `run`): with a
        // SeqCst fence on each side, either the thread sees the flag, or this side sees the
        // channels as the thread left them. Without them the store could sit in a store buffer
        // while both sides read stale state (the store-buffering, Dekker, pattern).
        fence(Ordering::SeqCst);
        self.urgent(Control::Shutdown);
    }

    /// Sends `message` on the control channel, or on the fallback when it is full.
    fn urgent(&self, message: Control) {
        if let Err(TrySendError::Full(message)) = self.shared.control.try_send(message) {
            #[cfg(feature = "testing")]
            if let Some(hook) = &self.shared.after_full {
                hook();
            }
            // The thread reads the fallback at every turn of its loop and before it blocks.
            self.shared.fallbacks.fetch_add(1, Ordering::Relaxed);
            let _ = self.shared.fallback.send(message);
        }
    }

    /// Whether the engine can take requests.
    pub fn health(&self) -> Health {
        self.shared.health.get()
    }

    /// The engine's limits.
    pub fn limits(&self) -> Limits {
        self.shared.limits
    }

    /// The engine thread's counts, as of its last step, and the handles' (control waits,
    /// fallbacks).
    pub fn stats(&self) -> EngineStats {
        let mut stats = *self
            .shared
            .stats
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        stats.control_waits = self.shared.control_waits.load(Ordering::Relaxed);
        stats.fallbacks = self.shared.fallbacks.load(Ordering::Relaxed);
        stats
    }

    /// Waits for the engine thread to end and returns what [`EngineInbox::run`] returned (an
    /// error after a device failure, `Ok` after a shutdown). Blocks; only the first call gets the
    /// result, later ones an error.
    pub fn join(&self) -> Result<(), EngineError> {
        let thread = self
            .shared
            .thread
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        match thread {
            Some(thread) => join(thread),
            None => Err(EngineError::Stopped(
                "the engine thread was already joined".to_string(),
            )),
        }
    }
}

/// Health Failed if the thread unwinds (a panic) before `run` returns.
struct PanicGuard<'a>(&'a HealthCell);

impl Drop for PanicGuard<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.set(Health::Failed);
        }
    }
}

impl EngineInbox {
    /// Runs the engine over `model` until a shutdown (`Ok`), every handle dropped with nothing
    /// left to run (`Ok`), or a device failure (every request told, health Failed, the error
    /// returned). Reports ready to [`spawn`] once [`EngineCore::new`] accepted the model.
    pub fn run<S: Step>(mut self, model: S) -> Result<(), EngineError> {
        let _guard = PanicGuard(&self.health);
        let mut core = EngineCore::new(model, self.config.clone())?;
        core.health = Some(Arc::clone(&self.health));
        self.publish(&core, None);
        // `spawn` waits for this; if it is gone, nobody holds a handle and nothing will come.
        if self.ready.send(core.limits()).is_err() {
            return Ok(());
        }
        let mut open = true;
        loop {
            while let Ok(message) = self.fallback.try_recv() {
                if apply(&mut core, message) {
                    return Ok(());
                }
            }
            while open {
                match self.control.try_recv() {
                    Ok(message) => {
                        if apply(&mut core, message) {
                            return Ok(());
                        }
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => open = false,
                }
            }
            #[cfg(feature = "testing")]
            if let Some(hook) = self.after_drain.as_mut() {
                hook();
            }
            if core.is_idle() {
                if !open {
                    return Ok(());
                }
                // A cancel or a shutdown may have gone to the fallback while the control channel
                // was being drained. `shutdown` sets the flag before it sends: either the flag is
                // seen here, or its message reaches the control channel (it had room) or the
                // control channel holds messages, and `blocking_recv` returns at once.
                while let Ok(message) = self.fallback.try_recv() {
                    if apply(&mut core, message) {
                        return Ok(());
                    }
                }
                // Pairs with the fence in `EngineHandle::shutdown` (see there).
                fence(Ordering::SeqCst);
                if self.closing.load(Ordering::SeqCst) {
                    core.shutdown();
                    return Ok(());
                }
                if !core.is_idle() {
                    continue;
                }
                // A cancel applied since the last step freed blocks without a step: the counts
                // say so before the thread waits.
                self.publish(&core, None);
                match self.control.blocking_recv() {
                    Some(message) => {
                        if apply(&mut core, message) {
                            return Ok(());
                        }
                    }
                    None => open = false,
                }
                continue;
            }
            let report = core.step()?;
            self.publish(&core, Some(&report));
        }
    }

    /// Updates the shared counts after a step (`None`: at start-up, or before the thread waits).
    fn publish<S: Step>(&self, core: &EngineCore<S>, report: Option<&StepReport>) {
        let mut stats = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(report) = report {
            stats.steps += 1;
            stats.rows += report.rows as u64;
            stats.peak_rows = stats.peak_rows.max(report.rows);
            stats.count_step_rows(report.rows);
            stats.preemptions += report.preempted.len() as u64;
            stats.cached_tokens += report.cached.iter().map(|&(_, n)| n as u64).sum::<u64>();
        }
        stats.free_blocks = core.free_blocks();
        stats.cached_blocks = core.cached_blocks();
        stats.referenced_blocks = core.referenced_blocks();
        stats.evictions = core.evictions();
        stats.total_blocks = core.total_blocks();
        stats.running = core.running();
        stats.waiting = core.waiting();
    }
}

/// Applies one message; `true` when it was a shutdown (every request told).
fn apply<S: Step>(core: &mut EngineCore<S>, message: Control) -> bool {
    match message {
        Control::Submit {
            id,
            prompt,
            options,
            events,
            reply,
            submitted,
        } => {
            let _ = reply.send(core.submit_at(id, prompt, options, events, submitted));
            false
        }
        Control::Cancel(id) => {
            core.cancel(id);
            false
        }
        Control::Subscribe(reply) => {
            let _ = reply.send(core.subscribe_events());
            false
        }
        Control::Shutdown => {
            core.shutdown();
            true
        }
    }
}
