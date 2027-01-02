//! Who may use the console (design §6.3): the console key, given once at the login, becomes a
//! session; the session id lives in an `HttpOnly; SameSite=Strict` cookie, never in the page.
//!
//! - The key comes from a file (`--console-key-file`), never the command line (`ps` shows
//!   arguments). It is compared through SHA-256 digests, in constant time ([`digest_eq`]).
//! - A session id is 256 random bits from the operating system; the server keeps only its
//!   SHA-256 digest, with the time it was last used. A session unused for [`IDLE`] is gone, and
//!   so is every session on restart (nothing is stored). At most [`MAX_SESSIONS`] live at once:
//!   a new one pushes out the least recently used.
//! - The key is checked first: a correct key is always admitted. Wrong keys are counted per
//!   peer address (five a minute) and in all (a hundred a minute); beyond, a wrong key gets 429
//!   ([`LoginLimiter`]).

use std::collections::{HashMap, VecDeque};
use std::net::IpAddr;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use tokio::sync::watch;

/// A session unused this long is gone (12 hours).
pub const IDLE: Duration = Duration::from_secs(12 * 60 * 60);

/// The most sessions at once.
pub const MAX_SESSIONS: usize = 256;

/// Failed logins allowed in [`LOGIN_WINDOW`] before the login answers 429.
pub const LOGIN_FAILURES: usize = 5;

/// Failed sign-ins allowed in [`LOGIN_WINDOW`] from all peers together.
pub const LOGIN_FAILURES_ALL: usize = 100;

/// Peer addresses whose failures are remembered at once.
pub const LOGIN_PEERS: usize = 1024;

/// The window of [`LOGIN_FAILURES`].
pub const LOGIN_WINDOW: Duration = Duration::from_secs(60);

/// The session cookie's name.
pub const COOKIE: &str = "torclm_console";

/// What tells the time: the monotonic clock, or a test's.
pub type Clock = Arc<dyn Fn() -> Instant + Send + Sync>;

/// The monotonic clock.
pub fn system_clock() -> Clock {
    Arc::new(Instant::now)
}

/// Whether two SHA-256 digests are equal, looking at every byte whatever the first difference
/// (no short-circuit; `black_box` keeps the compiler from turning the fold into an early exit).
pub fn digest_eq(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let diff = a
        .iter()
        .zip(b)
        .fold(0u8, |acc, (x, y)| acc | std::hint::black_box(x ^ y));
    std::hint::black_box(diff) == 0
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// The console key, as its digest.
#[derive(Clone)]
pub struct ConsoleKey([u8; 32]);

impl ConsoleKey {
    /// The key `text` (the key file's content without its trailing line break).
    pub fn new(text: &str) -> ConsoleKey {
        ConsoleKey(sha256(text.as_bytes()))
    }

    /// Whether `sent` is the key.
    pub fn admits(&self, sent: &str) -> bool {
        digest_eq(&sha256(sent.as_bytes()), &self.0)
    }
}

/// Two keys are the same when their digests are (compared in constant time).
impl PartialEq for ConsoleKey {
    fn eq(&self, other: &ConsoleKey) -> bool {
        digest_eq(&self.0, &other.0)
    }
}

impl Eq for ConsoleKey {}

impl std::fmt::Debug for ConsoleKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ConsoleKey(<set>)")
    }
}

/// One live session: when it was last used, and the signal its event streams end on.
struct Session {
    last: Instant,
    ended: watch::Sender<bool>,
}

impl Drop for Session {
    /// However a session goes (sign-out, idle, pushed out by a newer one), its streams end.
    fn drop(&mut self) {
        let _ = self.ended.send(true);
    }
}

/// The live sessions, by the digest of their id.
pub struct Sessions {
    clock: Clock,
    idle: Duration,
    live: Mutex<HashMap<[u8; 32], Session>>,
}

impl Sessions {
    /// No session yet; sessions end after `idle` unused, by `clock`.
    pub fn new(idle: Duration, clock: Clock) -> Sessions {
        Sessions {
            clock,
            idle,
            live: Mutex::new(HashMap::new()),
        }
    }

    /// A new session: its id (64 hex digits), to give the browser once.
    pub fn open(&self) -> Result<String, getrandom::Error> {
        let mut id = [0u8; 32];
        getrandom::fill(&mut id)?;
        let hex: String = id.iter().map(|b| format!("{b:02x}")).collect();
        let now = (self.clock)();
        let mut live = self.live.lock().unwrap_or_else(PoisonError::into_inner);
        live.retain(|_, s| now.saturating_duration_since(s.last) < self.idle);
        if live.len() >= MAX_SESSIONS
            && let Some(oldest) = live.iter().min_by_key(|(_, s)| s.last).map(|(k, _)| *k)
        {
            live.remove(&oldest);
        }
        let (ended, _) = watch::channel(false);
        live.insert(sha256(hex.as_bytes()), Session { last: now, ended });
        Ok(hex)
    }

    /// Whether `id` names a live session; if so, it was used now.
    pub fn touch(&self, id: &str) -> bool {
        let key = sha256(id.as_bytes());
        let now = (self.clock)();
        let mut live = self.live.lock().unwrap_or_else(PoisonError::into_inner);
        match live.get_mut(&key) {
            Some(s) if now.saturating_duration_since(s.last) < self.idle => {
                s.last = now;
                true
            }
            Some(_) => {
                live.remove(&key);
                false
            }
            None => false,
        }
    }

    /// Whether `id` names a live session, without counting this as a use (an expired one is
    /// removed, which ends its streams).
    pub fn is_live(&self, id: &str) -> bool {
        let key = sha256(id.as_bytes());
        let now = (self.clock)();
        let mut live = self.live.lock().unwrap_or_else(PoisonError::into_inner);
        match live.get(&key) {
            Some(s) if now.saturating_duration_since(s.last) < self.idle => true,
            Some(_) => {
                live.remove(&key);
                false
            }
            None => false,
        }
    }

    /// The signal the session `id`'s streams end on (`true` once it is gone); `None` when it
    /// is not live.
    pub fn ended(&self, id: &str) -> Option<watch::Receiver<bool>> {
        let key = sha256(id.as_bytes());
        let live = self.live.lock().unwrap_or_else(PoisonError::into_inner);
        live.get(&key).map(|s| s.ended.subscribe())
    }

    /// Ends the session `id`, if it lives.
    pub fn close(&self, id: &str) {
        let key = sha256(id.as_bytes());
        self.live
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&key);
    }

    /// Sessions held (expired ones included until the next login sweeps them).
    pub fn len(&self) -> usize {
        self.live
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    /// Whether no session is held.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Failed sign-ins, over the last [`LOGIN_WINDOW`]: per peer address (at most
/// [`LOGIN_FAILURES`] each, the map bounded to [`LOGIN_PEERS`] addresses), and in all (at most
/// [`LOGIN_FAILURES_ALL`]). Only wrong keys are counted and only wrong keys are refused with
/// 429: the key is checked first, so a correct key is always admitted and nobody can lock the
/// owner out by failing on purpose.
pub struct LoginLimiter {
    clock: Clock,
    state: Mutex<Failures>,
}

#[derive(Default)]
struct Failures {
    by_peer: HashMap<IpAddr, VecDeque<Instant>>,
    all: VecDeque<Instant>,
}

fn prune(times: &mut VecDeque<Instant>, now: Instant) {
    while times
        .front()
        .is_some_and(|t| now.saturating_duration_since(*t) >= LOGIN_WINDOW)
    {
        times.pop_front();
    }
}

impl LoginLimiter {
    /// No failure yet.
    pub fn new(clock: Clock) -> LoginLimiter {
        LoginLimiter {
            clock,
            state: Mutex::new(Failures::default()),
        }
    }

    /// A wrong key from `peer` now: `None` to answer 401, or how long to wait (429) when this
    /// peer, or everyone together, has failed too often in the window.
    pub fn failed(&self, peer: Option<IpAddr>) -> Option<Duration> {
        let now = (self.clock)();
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        prune(&mut st.all, now);
        st.all.push_back(now);
        let wait = |t: &VecDeque<Instant>, n: usize| {
            (t.len() > n).then(|| {
                let oldest = t.front().copied().unwrap_or(now);
                LOGIN_WINDOW
                    .saturating_sub(now.saturating_duration_since(oldest))
                    .max(Duration::from_secs(1))
            })
        };
        let global = wait(&st.all, LOGIN_FAILURES_ALL);
        let peer = peer.unwrap_or(IpAddr::from([0, 0, 0, 0]));
        if !st.by_peer.contains_key(&peer) && st.by_peer.len() >= LOGIN_PEERS {
            st.by_peer.retain(|_, t| {
                prune(t, now);
                !t.is_empty()
            });
            if st.by_peer.len() >= LOGIN_PEERS
                && let Some(oldest) = st
                    .by_peer
                    .iter()
                    .min_by_key(|(_, t)| t.back().copied())
                    .map(|(k, _)| *k)
            {
                st.by_peer.remove(&oldest);
            }
        }
        let times = st.by_peer.entry(peer).or_default();
        prune(times, now);
        times.push_back(now);
        wait(times, LOGIN_FAILURES).or(global)
    }
}

/// The session id in a `Cookie` header value, if any.
pub fn session_cookie(cookie_header: &str) -> Option<&str> {
    cookie_header.split(';').find_map(|pair| {
        let (name, value) = pair.trim().split_once('=')?;
        (name == COOKIE && value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit()))
            .then_some(value)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A clock the test moves by hand.
    fn manual() -> (Clock, Arc<Mutex<Instant>>) {
        let now = Arc::new(Mutex::new(Instant::now()));
        let read = Arc::clone(&now);
        (Arc::new(move || *read.lock().unwrap()), now)
    }

    #[test]
    fn console_session_expires_idle() {
        let (clock, now) = manual();
        let sessions = Sessions::new(IDLE, clock);
        let id = sessions.open().unwrap();
        assert_eq!(id.len(), 64);
        // Used just before the idle limit: still live, and the use restarts the clock.
        *now.lock().unwrap() += IDLE - Duration::from_secs(1);
        assert!(sessions.touch(&id));
        *now.lock().unwrap() += IDLE - Duration::from_secs(1);
        assert!(sessions.touch(&id));
        // Unused for the whole idle time: gone, and stays gone.
        *now.lock().unwrap() += IDLE;
        assert!(!sessions.touch(&id));
        assert!(!sessions.touch(&id));
        assert!(sessions.is_empty());
    }

    #[test]
    fn sessions_are_random_closable_and_bounded() {
        let sessions = Sessions::new(IDLE, system_clock());
        let a = sessions.open().unwrap();
        let b = sessions.open().unwrap();
        assert_ne!(a, b);
        assert!(!sessions.touch(&"0".repeat(64)));
        sessions.close(&a);
        assert!(!sessions.touch(&a));
        assert!(sessions.touch(&b));
        for _ in 0..MAX_SESSIONS + 10 {
            sessions.open().unwrap();
        }
        assert!(sessions.len() <= MAX_SESSIONS);
    }

    #[test]
    fn failures_throttled_per_peer_and_in_all() {
        let (clock, now) = manual();
        let limiter = LoginLimiter::new(clock);
        let a: IpAddr = "192.0.2.1".parse().unwrap();
        let b: IpAddr = "192.0.2.2".parse().unwrap();
        for _ in 0..LOGIN_FAILURES {
            assert_eq!(limiter.failed(Some(a)), None);
        }
        assert!(
            limiter.failed(Some(a)).is_some(),
            "the sixth from a is throttled"
        );
        assert_eq!(limiter.failed(Some(b)), None, "another peer is not");
        *now.lock().unwrap() += LOGIN_WINDOW;
        assert_eq!(limiter.failed(Some(a)), None, "a minute later");
        // The global ceiling.
        for i in 0..LOGIN_FAILURES_ALL {
            let p = IpAddr::from([10, 0, (i / 250) as u8, (i % 250) as u8]);
            let _ = limiter.failed(Some(p));
        }
        assert!(
            limiter
                .failed(Some("198.51.100.9".parse().unwrap()))
                .is_some()
        );
    }

    #[test]
    fn closing_or_evicting_ends_the_streams() {
        let sessions = Sessions::new(IDLE, system_clock());
        let id = sessions.open().unwrap();
        let rx = sessions.ended(&id).unwrap();
        assert!(!*rx.borrow());
        sessions.close(&id);
        assert!(*rx.borrow());
        let first = sessions.open().unwrap();
        let rx = sessions.ended(&first).unwrap();
        for _ in 0..MAX_SESSIONS {
            sessions.open().unwrap();
        }
        assert!(*rx.borrow(), "pushed out by newer sessions");
    }

    #[test]
    fn key_and_cookie_parsing() {
        let key = ConsoleKey::new("s3cret");
        assert!(key.admits("s3cret"));
        assert!(!key.admits("s3cret "));
        assert!(!key.admits("S3cret"));
        assert!(!format!("{key:?}").contains("s3cret"));
        let id = "ab".repeat(32);
        let header = format!("other=1; {COOKIE}={id}; x=y");
        assert_eq!(session_cookie(&header), Some(id.as_str()));
        assert_eq!(session_cookie(&format!("{COOKIE}=short")), None);
        assert_eq!(
            session_cookie(&format!("{COOKIE}={}", "zz".repeat(32))),
            None
        );
    }

    #[test]
    fn digests_compare_on_every_byte() {
        let a = [7u8; 32];
        let mut b = a;
        assert!(digest_eq(&a, &b));
        b[31] ^= 1;
        assert!(!digest_eq(&a, &b));
        b = a;
        b[0] ^= 0x80;
        assert!(!digest_eq(&a, &b));
    }
}
