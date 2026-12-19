//! A count of the kernel launches this process has made, for `torclm bench` (launches a decode
//! step) and the checks.
//!
//! Every launcher of this crate records its launch just before it calls the driver, so the count
//! is the number of launches queued (a launch the driver then refuses is counted too, and returns
//! an error). One relaxed atomic add a launch: nothing next to a launch's own host cost.

use std::sync::atomic::{AtomicU64, Ordering};

static LAUNCHES: AtomicU64 = AtomicU64::new(0);

/// The launches of a PDL entry among them (`pdl::launch_entry!` with PDL on).
static PDL_LAUNCHES: AtomicU64 = AtomicU64::new(0);

/// The kernel launches made so far by this process, every device and thread together. The
/// launches of a span of work are the difference of two readings taken around it, on a thread
/// that is the only one launching meanwhile.
pub fn count() -> u64 {
    LAUNCHES.load(Ordering::Relaxed)
}

/// The launches of a PDL entry made so far (a subset of [`count`]): what a captured graph's
/// programmatic edges are checked against, read as [`count`] is.
pub fn pdl_count() -> u64 {
    PDL_LAUNCHES.load(Ordering::Relaxed)
}

/// Records one launch.
pub(crate) fn record() {
    LAUNCHES.fetch_add(1, Ordering::Relaxed);
}

/// Records one launch of a PDL entry (after [`record`]).
pub(crate) fn record_pdl() {
    PDL_LAUNCHES.fetch_add(1, Ordering::Relaxed);
}
