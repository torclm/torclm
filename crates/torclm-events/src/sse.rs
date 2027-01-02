//! The transport: one reader's Server-Sent Events, fed from the producer's bounded ring.
//!
//! The producer sends each event once into a `tokio::sync::broadcast` ring and never waits. A
//! reader is a task on the server's runtime: it turns each event into its envelope and pushes
//! the frame into a bounded buffer ([`SSE_BUFFER`] frames) the HTTP response drains. A reader
//! that falls behind blocks only itself: the ring moves on, the reader's next receive reports
//! how many events it lost (`Lagged(n)`), and the reader sends a `stream.gap` with that exact
//! count before going on from the oldest event still held. Above its granted rate a reader
//! thins the per-step families (`step.*`, `draft.*`) and says so with a `stream.gap` (reason
//! `rate`) before its next frame.

use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::task::{Context, Poll};
use std::time::Instant;

use axum::http::{HeaderValue, StatusCode, header};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_core::Stream;
use serde_json::json;
use tokio::sync::broadcast::{self, error::RecvError};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};

use crate::data::{EventData, Resumed, StreamGap};
use crate::envelope::{Frame, frame};
use crate::handshake::{Grant, Refusal};
use crate::{KEEPALIVE, RATE_GAP_AFTER, SSE_BUFFER, THINNED};

/// The readers of one producer: at most `max` at once, and the counts a metrics page shows.
#[derive(Debug, Clone)]
pub struct Readers {
    slots: Arc<Semaphore>,
    open: Arc<AtomicUsize>,
    dropped: Arc<AtomicU64>,
}

/// One reader's place; freed when the reader's task ends.
#[derive(Debug)]
pub struct ReaderSlot {
    _permit: OwnedSemaphorePermit,
    open: Arc<AtomicUsize>,
}

impl Drop for ReaderSlot {
    fn drop(&mut self) {
        self.open.fetch_sub(1, Ordering::Relaxed);
    }
}

impl Readers {
    /// Room for `max` readers at once.
    pub fn new(max: usize) -> Readers {
        Readers {
            slots: Arc::new(Semaphore::new(max)),
            open: Arc::new(AtomicUsize::new(0)),
            dropped: Arc::new(AtomicU64::new(0)),
        }
    }

    /// A place for one more reader, or `None` when all are taken.
    pub fn admit(&self) -> Option<ReaderSlot> {
        let permit = Arc::clone(&self.slots).try_acquire_owned().ok()?;
        self.open.fetch_add(1, Ordering::Relaxed);
        Some(ReaderSlot {
            _permit: permit,
            open: Arc::clone(&self.open),
        })
    }

    /// Readers connected now.
    pub fn open(&self) -> usize {
        self.open.load(Ordering::Relaxed)
    }

    /// Events lagging readers lost, all readers together, since start.
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

/// `503` when every reader place is taken.
pub fn too_many_readers(max: usize) -> Response {
    let body = json!({"error": {
        "message": format!("the event stream serves at most {max} readers at once"),
        "type": "server_error"}});
    let mut response = json_response(StatusCode::SERVICE_UNAVAILABLE, &body);
    response
        .headers_mut()
        .insert(header::RETRY_AFTER, HeaderValue::from_static("5"));
    response
}

/// A refused handshake as a response.
pub fn refused(refusal: Refusal) -> Response {
    json_response(refusal.status, &refusal.body)
}

fn json_response(status: StatusCode, body: &serde_json::Value) -> Response {
    (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        body.to_string(),
    )
        .into_response()
}

/// One connection, once admitted and subscribed.
pub struct Connection {
    /// What it was granted.
    pub grant: Grant,
    /// The CloudEvents `source` of the producer.
    pub source: Arc<str>,
    /// A random id for this connection (the CloudEvents ids of its `hello` and `stream.gap`).
    pub id: String,
    /// `hello`, whose `seq` is the last engine event the snapshot includes.
    pub hello: EventData,
    /// When the snapshot was taken, Unix microseconds.
    pub hello_us: u64,
    /// Its reader place.
    pub slot: ReaderSlot,
}

/// The SSE response of `connection`, fed from `ring`; `convert` gives each ring item's data and
/// Unix microseconds. The counts of lost events go to `readers`.
pub fn respond<T, F>(
    connection: Connection,
    ring: broadcast::Receiver<T>,
    convert: F,
    readers: &Readers,
) -> Response
where
    T: Clone + Send + 'static,
    F: Fn(&T) -> (EventData, u64) + Send + 'static,
{
    let (tx, rx) = mpsc::channel(SSE_BUFFER);
    let dropped = Arc::clone(&readers.dropped);
    tokio::spawn(feed(connection, ring, convert, tx, dropped));
    Sse::new(Frames(rx))
        .keep_alive(KeepAlive::new().interval(KEEPALIVE).text("keepalive"))
        .into_response()
}

/// The reader's task: `hello`, a resume gap, then the ring until the client or the ring goes.
async fn feed<T, F>(
    c: Connection,
    mut ring: broadcast::Receiver<T>,
    convert: F,
    tx: mpsc::Sender<SseEvent>,
    dropped: Arc<AtomicU64>,
) where
    T: Clone + Send + 'static,
    F: Fn(&T) -> (EventData, u64),
{
    let _slot = c.slot;
    let instance = c.source.rsplit('/').next().unwrap_or_default().to_string();
    let mut out = Out {
        tx,
        instance,
        source: c.source,
        conn: c.id,
        n: 0,
    };
    let mut hello = c.hello;
    let last = hello.seq();
    // `Last-Event-ID` is `<instance>:<seq>`; one from another instance (a restarted producer)
    // or not of that form resumes nothing: `hello`'s snapshot is the state. Events sent between
    // the two are said in `hello.resumed` (no separate frame, so ids strictly increase).
    let seen = c.grant.last_event_id.as_deref().and_then(|id| {
        let (instance, seq) = id.rsplit_once(':')?;
        (instance == out.instance)
            .then(|| seq.parse::<u64>().ok())
            .flatten()
    });
    if let (Some(seen), EventData::Hello(h)) = (seen.filter(|&seen| seen < last), &mut hello) {
        h.resumed = Some(Resumed {
            missed: last - seen,
            from_seq: seen + 1,
            to_seq: last,
        });
    }
    let mut last = last;
    if !out.send(&hello, c.hello_us, None).await {
        return;
    }
    let mut bucket = Bucket::new(c.grant.max_rate);
    let mut thinned: Option<(u64, u64, u64)> = None;
    loop {
        // A reader whose filter matches nothing still leaves when its client does: the ring
        // is raced against the client's going, so its place is freed at once.
        // A pending rate gap is also sent when the stream goes quiet, so a thinned reader is
        // never left believing it is current.
        let received = tokio::select! {
            () = out.tx.closed() => return,
            r = ring.recv() => Some(r),
            () = tokio::time::sleep(RATE_GAP_AFTER), if thinned.is_some() => None,
        };
        let Some(received) = received else {
            if !out.rate_gap(thinned.take(), now_us()).await {
                return;
            }
            continue;
        };
        let item = match received {
            Ok(item) => item,
            Err(RecvError::Lagged(n)) => {
                dropped.fetch_add(n, Ordering::Relaxed);
                // The pending rate gap first: gaps, as every frame, go in `seq` order.
                if !out.rate_gap(thinned.take(), now_us()).await {
                    return;
                }
                let lost = gap(last + 1, last + n, "lagged");
                last += n;
                if !out.send(&lost, now_us(), None).await {
                    return;
                }
                continue;
            }
            Err(RecvError::Closed) => return,
        };
        let (data, at) = convert(&item);
        last = data.seq();
        let kind = data.kind();
        if !c.grant.wants(kind) {
            continue;
        }
        let family = kind.split('.').next().unwrap_or(kind);
        if !bucket.take(THINNED.contains(&family)) {
            let t = thinned.get_or_insert((0, last, last));
            t.0 += 1;
            t.2 = last;
            continue;
        }
        if !out.rate_gap(thinned.take(), at).await {
            return;
        }
        if !out.send(&data, at, Some(last)).await {
            return;
        }
    }
}

fn gap(from: u64, to: u64, reason: &'static str) -> EventData {
    EventData::StreamGap(StreamGap {
        seq: to,
        missed: to + 1 - from,
        from_seq: from,
        to_seq: to,
        reason,
    })
}

/// The reader's end of its buffer.
struct Out {
    tx: mpsc::Sender<SseEvent>,
    source: Arc<str>,
    /// The instance id: `source` after its last `/`.
    instance: String,
    conn: String,
    n: u64,
}

impl Out {
    /// Sends a pending rate gap (`(missed, from, to)`), if any; `false` once the client is gone.
    async fn rate_gap(&mut self, pending: Option<(u64, u64, u64)>, at_us: u64) -> bool {
        let Some((missed, from, to)) = pending else {
            return true;
        };
        let mut g = gap(from, to, "rate");
        if let EventData::StreamGap(s) = &mut g {
            s.missed = missed;
        }
        self.send(&g, at_us, None).await
    }

    /// Sends one frame; `false` once the client is gone. `engine_seq` is the CloudEvents id of
    /// an engine event; a connection event (`None`) gets a connection-scoped one.
    async fn send(&mut self, data: &EventData, at_us: u64, engine_seq: Option<u64>) -> bool {
        let ce_id = match engine_seq {
            Some(seq) => seq.to_string(),
            None => {
                self.n += 1;
                format!("{}/{}", self.conn, self.n)
            }
        };
        let Frame { event, id, data } = frame(data, &ce_id, &self.source, at_us);
        // The SSE id names the producer instance, so a resume id from another process (a
        // restart) is told apart from this one's numbers.
        let id = format!("{}:{id}", self.instance);
        let event = SseEvent::default().event(event).id(id).data(data);
        self.tx.send(event).await.is_ok()
    }
}

/// A token bucket of `rate` events a second, one second deep.
struct Bucket {
    rate: f64,
    tokens: f64,
    at: Instant,
}

impl Bucket {
    fn new(rate: u32) -> Bucket {
        Bucket {
            rate: f64::from(rate),
            tokens: f64::from(rate),
            at: Instant::now(),
        }
    }

    /// Takes one token; `false` when there is none and the event may be thinned. An event that
    /// is never thinned is delivered and takes its token even below zero.
    fn take(&mut self, thinnable: bool) -> bool {
        let now = Instant::now();
        let refill = now.duration_since(self.at).as_secs_f64() * self.rate;
        self.tokens = (self.tokens + refill).min(self.rate);
        self.at = now;
        if self.tokens < 1.0 && thinnable {
            return false;
        }
        // Never below one second's worth of debt, so a burst of never-thinned events cannot
        // starve the thinned families for long.
        self.tokens = (self.tokens - 1.0).max(-self.rate);
        true
    }
}

/// The frames of one reader, as axum's SSE body reads them.
struct Frames(mpsc::Receiver<SseEvent>);

impl Stream for Frames {
    type Item = Result<SseEvent, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_recv(cx).map(|e| e.map(Ok))
    }
}

/// Now, in Unix microseconds.
pub fn now_us() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_micros()).unwrap_or(u64::MAX))
}

/// A random connection or instance id: 16 hex digits from the standard library's randomly keyed
/// hasher (no dependency; ids, not secrets).
pub fn random_id() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::BuildHasher;
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{:016x}", RandomState::new().hash_one((n, now_us())))
}
