//! Who may use the console (design §6.3): the console key, given once at the login, becomes a
//! session; the session id lives in an `HttpOnly; SameSite=Strict` cookie, never in the page.
//!
//! - The key comes from a file (`--console-key-file`), never the command line (`ps` shows
//!   arguments). It is compared through SHA-256 digests, in constant time ([`digest_eq`]).
//! - A session id is 256 random bits from the operating system; the server keeps only its
//!   SHA-256 digest, with the time it was last used. A session unused for [`IDLE`] is gone, and
//!   so is every session on restart (nothing is stored). At most [`MAX_SESSIONS`] live at once:
//!   a new one pushes out the least recently used.
//! - Five failed logins in a minute on a listener, and the login answers 429 until the oldest
//!   of them is a minute old ([`LoginLimiter`]).

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

/// A session unused this long is gone (12 hours).
pub const IDLE: Duration = Duration::from_secs(12 * 60 * 60);

/// The most sessions at once.
pub const MAX_SESSIONS: usize = 256;

/// Failed logins allowed in [`LOGIN_WINDOW`] before the login answers 429.
pub const LOGIN_FAILURES: usize = 5;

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

/// The live sessions, by the digest of their id.
pub struct Sessions {
    clock: Clock,
    idle: Duration,
    live: Mutex<HashMap<[u8; 32], Instant>>,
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
        live.retain(|_, last| now.saturating_duration_since(*last) < self.idle);
        if live.len() >= MAX_SESSIONS
            && let Some(oldest) = live.iter().min_by_key(|(_, last)| **last).map(|(k, _)| *k)
        {
            live.remove(&oldest);
        }
        live.insert(sha256(hex.as_bytes()), now);
        Ok(hex)
    }

    /// Whether `id` names a live session; if so, it was used now.
    pub fn touch(&self, id: &str) -> bool {
        let key = sha256(id.as_bytes());
        let now = (self.clock)();
        let mut live = self.live.lock().unwrap_or_else(PoisonError::into_inner);
        match live.get_mut(&key) {
            Some(last) if now.saturating_duration_since(*last) < self.idle => {
                *last = now;
                true
            }
            Some(_) => {
                live.remove(&key);
                false
            }
            None => false,
        }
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

/// Failed logins on one listener, over the last [`LOGIN_WINDOW`].
pub struct LoginLimiter {
    clock: Clock,
    failures: Mutex<VecDeque<Instant>>,
}

impl LoginLimiter {
    /// No failure yet.
    pub fn new(clock: Clock) -> LoginLimiter {
        LoginLimiter {
            clock,
            failures: Mutex::new(VecDeque::new()),
        }
    }

    /// `None` when a login may be tried now; else how long until one may.
    pub fn wait(&self) -> Option<Duration> {
        let now = (self.clock)();
        let mut failures = self.failures.lock().unwrap_or_else(PoisonError::into_inner);
        while failures
            .front()
            .is_some_and(|t| now.saturating_duration_since(*t) >= LOGIN_WINDOW)
        {
            failures.pop_front();
        }
        (failures.len() >= LOGIN_FAILURES).then(|| {
            let oldest = failures.front().copied().unwrap_or(now);
            LOGIN_WINDOW.saturating_sub(now.saturating_duration_since(oldest))
        })
    }

    /// A login failed now.
    pub fn failed(&self) {
        let now = (self.clock)();
        self.failures
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push_back(now);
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
    fn five_failures_a_minute_then_wait() {
        let (clock, now) = manual();
        let limiter = LoginLimiter::new(clock);
        for _ in 0..LOGIN_FAILURES {
            assert_eq!(limiter.wait(), None);
            limiter.failed();
        }
        let wait = limiter.wait().expect("limited");
        assert!(wait <= LOGIN_WINDOW && wait > Duration::ZERO);
        *now.lock().unwrap() += LOGIN_WINDOW;
        assert_eq!(limiter.wait(), None);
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
