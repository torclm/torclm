//! A count of the kernel launches this process has made, for `torclm bench` (launches a decode
//! step) and the checks.
//!
//! Every launcher of this crate records its launch just before it calls the driver, so the count
//! is the number of launches queued (a launch the driver then refuses is counted too, and returns
//! an error). One relaxed atomic add a launch: nothing next to a launch's own host cost.

use std::sync::atomic::{AtomicU64, Ordering};

static LAUNCHES: AtomicU64 = AtomicU64::new(0);

/// The kernel launches made so far by this process, every device and thread together. The
/// launches of a span of work are the difference of two readings taken around it, on a thread
/// that is the only one launching meanwhile.
pub fn count() -> u64 {
    LAUNCHES.load(Ordering::Relaxed)
}

/// Records one launch.
pub(crate) fn record() {
    LAUNCHES.fetch_add(1, Ordering::Relaxed);
}
