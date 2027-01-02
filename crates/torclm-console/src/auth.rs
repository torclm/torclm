//! Who may use the console (design §6.3): the console key, given once at the login, becomes a
//! session; the session id lives in an `HttpOnly; SameSite=Strict` cookie, never in the page.
//!
//! - The key comes from a file (`--console-key-file`), never the command line (`ps` shows
//!   arguments). It is compared through SHA-256 digests, in constant time ([`digest_eq`]).
//! - A session id is 256 random bits from the operating system; the server keeps only its
//!   SHA-256 digest, with the time it was last used. A session unused for [`IDLE`] is gone, and
//!   so is every session on restart (nothing is stored). At most [`MAX_SESSIONS`] live at once:
//!   a new one pushes out the least recently used.
//! - Sign-in is rate-limited per peer address before the key is compared: five wrong keys,
//!   then a doubling wait (2 s … 5 min) during which that peer's tries get 429 unevaluated; a
//!   delay, never a lockout ([`LoginLimiter`]).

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

/// Wrong keys a peer may send in [`LOGIN_WINDOW`] before each further one makes it wait.
pub const LOGIN_FAILURES: usize = 5;

/// The longest a peer waits between tries (the delay doubles up to it).
pub const LOGIN_MAX_DELAY: Duration = Duration::from_secs(300);

/// Failed sign-ins allowed in [`LOGIN_WINDOW`] from all peers together.
pub const LOGIN_FAILURES_ALL: usize = 100;

/// Peer addresses whose failures are remembered at once.
pub const LOGIN_PEERS: usize = 1024;

/// How long a peer's wrong keys are remembered (15 minutes).
pub const LOGIN_WINDOW: Duration = Duration::from_secs(15 * 60);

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

/// Failed sign-ins per peer address (the map bounded to [`LOGIN_PEERS`]) and in all.
///
/// A peer's first [`LOGIN_FAILURES`] wrong keys cost nothing (the count is forgotten after
/// [`LOGIN_WINDOW`] without a failure); each one
/// after that makes the peer wait before its next try, 2 s, 4 s, 8 s … up to [`LOGIN_MAX_DELAY`].
/// The wait is checked **before** the key is compared ([`LoginLimiter::wait`]): a waiting peer
/// gets 429 and its guess is not evaluated, so guesses are rate-limited, not merely answered
/// differently. It is a delay, never a lockout: an owner behind the same proxy address as an
/// attacker is slowed, then let in with the right key. Wrong keys from everyone together beyond
/// [`LOGIN_FAILURES_ALL`] in the window get 429 too (after the comparison: a global wait would
/// let anyone lock the owner out).
pub struct LoginLimiter {
    clock: Clock,
    state: Mutex<Failures>,
}

#[derive(Default)]
struct Failures {
    by_peer: HashMap<IpAddr, PeerFailures>,
    all: VecDeque<Instant>,
}

#[derive(Default)]
struct PeerFailures {
    times: VecDeque<Instant>,
    until: Option<Instant>,
}

fn prune(times: &mut VecDeque<Instant>, now: Instant) {
    while times
        .front()
        .is_some_and(|t| now.saturating_duration_since(*t) >= LOGIN_WINDOW)
    {
        times.pop_front();
    }
}

const NO_PEER: IpAddr = IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED);

impl LoginLimiter {
    /// No failure yet.
    pub fn new(clock: Clock) -> LoginLimiter {
        LoginLimiter {
            clock,
            state: Mutex::new(Failures::default()),
        }
    }

    /// Before the key is compared: `Some(wait)` when `peer` must wait (answer 429, do not
    /// evaluate the guess), `None` when it may try now.
    pub fn wait(&self, peer: Option<IpAddr>) -> Option<Duration> {
        let now = (self.clock)();
        let st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let until = st.by_peer.get(&peer.unwrap_or(NO_PEER))?.until?;
        let left = until.saturating_duration_since(now);
        (!left.is_zero()).then(|| left.max(Duration::from_secs(1)))
    }

    /// A wrong key from `peer` (one allowed to try, see [`LoginLimiter::wait`]): records it and
    /// returns `Some(wait)` when the answer is 429 (this peer now waits, or everyone together
    /// failed too often), `None` for a plain 401.
    pub fn failed(&self, peer: Option<IpAddr>) -> Option<Duration> {
        let now = (self.clock)();
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        prune(&mut st.all, now);
        st.all.push_back(now);
        let global = (st.all.len() > LOGIN_FAILURES_ALL).then(|| {
            let oldest = st.all.front().copied().unwrap_or(now);
            LOGIN_WINDOW
                .saturating_sub(now.saturating_duration_since(oldest))
                .max(Duration::from_secs(1))
        });
        let peer = peer.unwrap_or(NO_PEER);
        if !st.by_peer.contains_key(&peer) && st.by_peer.len() >= LOGIN_PEERS {
            st.by_peer.retain(|_, f| {
                f.times
                    .back()
                    .is_some_and(|t| now.saturating_duration_since(*t) < LOGIN_WINDOW)
                    || f.until.is_some_and(|u| u > now)
            });
            if st.by_peer.len() >= LOGIN_PEERS
                && let Some(oldest) = st
                    .by_peer
                    .iter()
                    .min_by_key(|(_, f)| f.times.back().copied())
                    .map(|(k, _)| *k)
            {
                st.by_peer.remove(&oldest);
            }
        }
        let f = st.by_peer.entry(peer).or_default();
        // A peer's count lasts until it has been quiet for the window, so waits keep growing
        // across a slow, patient series of guesses.
        if f.times
            .back()
            .is_some_and(|t| now.saturating_duration_since(*t) >= LOGIN_WINDOW)
        {
            f.times.clear();
        }
        // A waiting peer is refused before it gets here; never append past its limit's wait.
        if f.until.is_some_and(|u| u > now) {
            return f.until.map(|u| u.saturating_duration_since(now));
        }
        f.times.push_back(now);
        if f.times.len() > LOGIN_FAILURES + 32 {
            f.times.pop_front(); // the count is capped; the delay already is
        }
        let over = f.times.len().saturating_sub(LOGIN_FAILURES);
        let mine = (over > 0).then(|| {
            let shift = u32::try_from(over.min(16)).unwrap_or(16);
            let delay = Duration::from_secs(1u64 << shift).min(LOGIN_MAX_DELAY);
            f.until = Some(now + delay);
            delay
        });
        mine.or(global)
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
    fn failures_make_a_peer_wait_longer_and_longer() {
        let (clock, now) = manual();
        let limiter = LoginLimiter::new(clock);
        let a: IpAddr = "192.0.2.1".parse().unwrap();
        let b: IpAddr = "192.0.2.2".parse().unwrap();
        for _ in 0..LOGIN_FAILURES {
            assert_eq!(limiter.wait(Some(a)), None);
            assert_eq!(limiter.failed(Some(a)), None);
        }
        assert_eq!(limiter.wait(Some(a)), None, "the sixth may still try");
        assert_eq!(limiter.failed(Some(a)), Some(Duration::from_secs(2)));
        assert!(limiter.wait(Some(a)).is_some(), "now it waits");
        assert_eq!(limiter.wait(Some(b)), None, "another peer does not");
        *now.lock().unwrap() += Duration::from_secs(2);
        assert_eq!(limiter.wait(Some(a)), None, "the wait passed");
        assert_eq!(
            limiter.failed(Some(a)),
            Some(Duration::from_secs(4)),
            "doubled"
        );
        // Capped, never a lockout: after each wait, one more try.
        let mut d = Duration::from_secs(4);
        for _ in 0..12 {
            *now.lock().unwrap() += d;
            assert_eq!(limiter.wait(Some(a)), None);
            d = limiter.failed(Some(a)).unwrap();
            assert!(d <= LOGIN_MAX_DELAY);
        }
        assert_eq!(d, LOGIN_MAX_DELAY);
        *now.lock().unwrap() += d;
        assert_eq!(limiter.wait(Some(a)), None);
    }

    #[test]
    fn global_ceiling_answers_wrong_keys_with_429() {
        let limiter = LoginLimiter::new(system_clock());
        for i in 0..LOGIN_FAILURES_ALL {
            let p = IpAddr::from([10, 0, (i / 250) as u8, (i % 250) as u8]);
            let _ = limiter.failed(Some(p));
        }
        let fresh: IpAddr = "198.51.100.9".parse().unwrap();
        assert_eq!(
            limiter.wait(Some(fresh)),
            None,
            "no global wait before the compare"
        );
        assert!(limiter.failed(Some(fresh)).is_some());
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
