//! Who may use the console (design §6.3): the console key, given once at the login, becomes a
//! session; the session id lives in an `HttpOnly; SameSite=Strict` cookie, never in the page.
//!
//! - The key comes from a file (`--console-key-file`), never the command line (`ps` shows
//!   arguments). It is compared through SHA-256 digests, in constant time ([`digest_eq`]).
//! - A session id is 256 random bits from the operating system; the server keeps only its
//!   SHA-256 digest, with the time it was last used. A session unused for [`IDLE`] is gone, and
//!   so is every session on restart (nothing is stored). At most [`MAX_SESSIONS`] live at once:
//!   a new one pushes out the least recently used.
//! - Sign-in attempts are paced per peer address by a token bucket taken before the key is
//!   compared (five at once, one a second), plus a ceiling on wrong keys from everyone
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

/// Failed sign-ins allowed in [`LOGIN_WINDOW`] from all peers together.
pub const LOGIN_FAILURES_ALL: usize = 100;

/// Peer addresses whose buckets are kept at once.
pub const LOGIN_PEERS: usize = 1024;

/// The window of [`LOGIN_FAILURES_ALL`] (15 minutes).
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

/// Sign-in attempts, paced per peer address by a token bucket, and wrong keys counted in all.
///
/// Each peer (see [`peer_key`]) has a bucket of [`PEER_BURST`] evaluated attempts refilled at
/// [`PEER_RATE`] a second. An attempt takes a token **before** the key is compared, in one step
/// under one lock ([`LoginLimiter::wait`]); with the bucket empty the answer is 429 with
/// `Retry-After` until the next token (about a second) and the guess is not evaluated. So
/// guessing from one address stays at about one key a second (hopeless against a key of 16
/// random characters or more). The right key gets in within about a second, unless another
/// client behind the same address (a proxy) is failing at the same time: their attempts then
/// compete for one token a second. Rate limiting per client at the proxy covers that case (this
/// side does not read `X-Forwarded-For`). A success refills its peer's bucket. Wrong keys from
/// everyone together beyond [`LOGIN_FAILURES_ALL`] in [`LOGIN_WINDOW`] get 429 as well, after
/// the comparison (so never a right key). A rate limit at the proxy, if there is one, adds to
/// this.
pub struct LoginLimiter {
    clock: Clock,
    state: Mutex<Limits>,
}

struct Limits {
    buckets: HashMap<IpAddr, Bucket>,
    all: VecDeque<Instant>,
}

/// A peer's evaluated attempts.
struct Bucket {
    tokens: f64,
    at: Instant,
}

impl Bucket {
    fn refill(&mut self, now: Instant) {
        let elapsed = now.saturating_duration_since(self.at).as_secs_f64();
        self.tokens = (self.tokens + elapsed * PEER_RATE).min(PEER_BURST);
        self.at = now;
    }
}

/// Attempts a peer may make at once …
pub const PEER_BURST: f64 = 5.0;
/// … refilled at this many a second.
pub const PEER_RATE: f64 = 1.0;

const NO_PEER: IpAddr = IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED);

/// The key a peer is counted under: an IPv4-mapped IPv6 address as its IPv4 address, any other
/// IPv6 address as its /64 (one host usually holds a whole /64), IPv4 as is.
pub fn peer_key(ip: Option<IpAddr>) -> IpAddr {
    match ip {
        None => NO_PEER,
        Some(IpAddr::V6(v6)) => match v6.to_ipv4_mapped() {
            Some(v4) => IpAddr::V4(v4),
            None => {
                let s = v6.segments();
                IpAddr::V6(std::net::Ipv6Addr::new(s[0], s[1], s[2], s[3], 0, 0, 0, 0))
            }
        },
        Some(v4) => v4,
    }
}

impl LoginLimiter {
    /// No attempt yet.
    pub fn new(clock: Clock) -> LoginLimiter {
        LoginLimiter {
            clock,
            state: Mutex::new(Limits {
                buckets: HashMap::new(),
                all: VecDeque::new(),
            }),
        }
    }

    /// Before the key is compared, checked and debited at once: `None` when `peer` may try now
    /// (a token is taken), `Some(wait)` when its bucket is empty (answer 429; do not evaluate).
    pub fn wait(&self, peer: Option<IpAddr>) -> Option<Duration> {
        let now = (self.clock)();
        let key = peer_key(peer);
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if !st.buckets.contains_key(&key) && st.buckets.len() >= LOGIN_PEERS {
            // Room: forget buckets that are full again (idle peers), else the least recent.
            st.buckets.retain(|_, b| {
                b.refill(now);
                b.tokens < PEER_BURST
            });
            if st.buckets.len() >= LOGIN_PEERS
                && let Some(oldest) = st.buckets.iter().min_by_key(|(_, b)| b.at).map(|(k, _)| *k)
            {
                st.buckets.remove(&oldest);
            }
        }
        let b = st.buckets.entry(key).or_insert(Bucket {
            tokens: PEER_BURST,
            at: now,
        });
        b.refill(now);
        if b.tokens >= 1.0 {
            b.tokens -= 1.0;
            return None;
        }
        let secs = ((1.0 - b.tokens) / PEER_RATE).ceil().max(1.0);
        Some(Duration::from_secs_f64(secs))
    }

    /// A correct key from `peer`: its bucket is full again.
    pub fn succeeded(&self, peer: Option<IpAddr>) {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .buckets
            .remove(&peer_key(peer));
    }

    /// A wrong key (after the comparison): `Some(wait)` when everyone together has sent more
    /// than [`LOGIN_FAILURES_ALL`] wrong keys in the window (answer 429), else `None` (401).
    pub fn failed(&self) -> Option<Duration> {
        let now = (self.clock)();
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while st
            .all
            .front()
            .is_some_and(|t| now.saturating_duration_since(*t) >= LOGIN_WINDOW)
        {
            st.all.pop_front();
        }
        st.all.push_back(now);
        // A hard cap: the count never holds more than the ceiling needs.
        while st.all.len() > LOGIN_FAILURES_ALL + 1 {
            st.all.pop_front();
        }
        (st.all.len() > LOGIN_FAILURES_ALL).then(|| {
            let oldest = st.all.front().copied().unwrap_or(now);
            LOGIN_WINDOW
                .saturating_sub(now.saturating_duration_since(oldest))
                .max(Duration::from_secs(1))
        })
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
    fn each_peer_gets_five_tries_then_one_a_second() {
        let (clock, now) = manual();
        let limiter = LoginLimiter::new(clock);
        let a = Some("192.0.2.1".parse().unwrap());
        let b = Some("192.0.2.2".parse().unwrap());
        for _ in 0..(PEER_BURST as usize) {
            assert_eq!(limiter.wait(a), None);
        }
        let w = limiter.wait(a).expect("empty");
        assert_eq!(w, Duration::from_secs(1), "the next token");
        assert_eq!(limiter.wait(b), None, "another peer has its own bucket");
        *now.lock().unwrap() += Duration::from_secs(1);
        assert_eq!(limiter.wait(a), None, "a token a second: never locked out");
        assert!(limiter.wait(a).is_some());
        limiter.succeeded(a);
        assert_eq!(limiter.wait(a), None, "a success refills");
    }

    #[test]
    fn peers_are_keyed_by_ipv4_or_ipv6_64() {
        let mapped: IpAddr = "::ffff:192.0.2.1".parse().unwrap();
        assert_eq!(
            peer_key(Some(mapped)),
            "192.0.2.1".parse::<IpAddr>().unwrap()
        );
        let x: IpAddr = "2001:db8:1:2::1".parse().unwrap();
        let y: IpAddr = "2001:db8:1:2:ffff::9".parse().unwrap();
        assert_eq!(peer_key(Some(x)), peer_key(Some(y)));
        assert_ne!(
            peer_key(Some(x)),
            peer_key(Some("2001:db8:1:3::1".parse().unwrap()))
        );
        let (clock, _) = manual();
        let limiter = LoginLimiter::new(clock);
        for i in 0..(PEER_BURST as usize) {
            let ip: IpAddr = format!("2001:db8:1:2::{}", i + 1).parse().unwrap();
            assert_eq!(limiter.wait(Some(ip)), None);
        }
        assert!(
            limiter
                .wait(Some("2001:db8:1:2::abcd".parse().unwrap()))
                .is_some(),
            "one /64"
        );
        assert_eq!(limiter.wait(Some("192.0.2.1".parse().unwrap())), None);
        assert_eq!(
            limiter.wait(Some(mapped)),
            None,
            "mapped and plain IPv4 share a bucket"
        );
    }

    #[test]
    fn the_map_stays_bounded_and_keeps_busy_buckets() {
        let (clock, _) = manual();
        let limiter = LoginLimiter::new(clock);
        let busy = Some("192.0.2.1".parse().unwrap());
        for _ in 0..(PEER_BURST as usize) {
            let _ = limiter.wait(busy);
        }
        for i in 0..(LOGIN_PEERS * 2) {
            let p = IpAddr::from([10, (i >> 16) as u8, (i >> 8) as u8, i as u8]);
            let _ = limiter.wait(Some(p));
        }
        assert!(limiter.state.lock().unwrap().buckets.len() <= LOGIN_PEERS);
    }

    #[test]
    fn global_ceiling_counts_wrong_keys_with_a_hard_cap() {
        let limiter = LoginLimiter::new(system_clock());
        for _ in 0..LOGIN_FAILURES_ALL {
            assert_eq!(limiter.failed(), None);
        }
        for _ in 0..50 {
            assert!(limiter.failed().is_some());
        }
        assert!(limiter.state.lock().unwrap().all.len() <= LOGIN_FAILURES_ALL + 1);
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
