//! TorcLM engine events, spec version 1 (`docs/spec/events/README.md`): a live, typed,
//! versioned stream of what an inference engine does, one way, engine to reader.
//!
//! - [`data`]: each event type's `data`, as the JSON Schemas in `docs/spec/events/v1/` close it.
//! - [`envelope`]: the CloudEvents 1.0 JSON envelope and the SSE frame's `event:` and `id:`.
//! - [`handshake`]: the version, the types, the rate and the resume point a reader asks for.
//! - [`sse`]: the transport, from a producer's bounded ring to one reader's SSE response, with
//!   the reader cap, `stream.gap` for lost or thinned events, and the keepalive.
//!
//! No engine and no GPU here: the TorcLM server and the CPU-only mock engine (`torclm-mock`)
//! both produce through this crate, so the mock is the spec's reference emitter.

use std::time::Duration;

#[cfg(feature = "conformance")]
pub mod conformance;
pub mod data;
pub mod envelope;
pub mod handshake;
pub mod sse;

/// The spec's minor version this crate writes (within each major it serves).
pub const SPEC_MINOR: u32 = 0;

/// The spec majors this crate serves, oldest first.
pub const SPEC_MAJORS: [u32; 1] = [1];

/// The spec version, `MAJOR.MINOR`.
pub const SPEC_VERSION: &str = "1.0";

/// The CloudEvents `type` of an event is this prefix and its short type; it carries no version
/// (the `dataschema` does).
pub const TYPE_PREFIX: &str = "dev.torclm.engine.";

/// Where each type's schema is published (`<type>.schema.json` after it).
pub const DATASCHEMA_BASE: &str = "https://torclm.dev/spec/events/v1/";

/// Events the producer's ring holds: seconds of history at decode rates.
pub const RING_CAPACITY: usize = 4096;

/// Frames one reader's buffer holds before the reader stops taking from the ring.
pub const SSE_BUFFER: usize = 256;

/// Readers at once, by default.
pub const DEFAULT_MAX_READERS: usize = 8;

/// A reader's rate cap, by default and at most: events a second.
pub const DEFAULT_MAX_RATE: u32 = 2000;

/// A reader's pending rate gap is sent after this long without another event to carry it.
pub const RATE_GAP_AFTER: Duration = Duration::from_millis(500);

/// A comment line while nothing else is sent, so idle proxies keep the connection.
pub const KEEPALIVE: Duration = Duration::from_secs(15);

/// The families thinned above a reader's rate (one event a step, or more); the others
/// (`hello`, `request.*`, `kv.*`, `stream.*`) are always delivered.
pub const THINNED: [&str; 2] = ["step", "draft"];

/// The CloudEvents `source` of a TorcLM process: a random instance id, never a host name.
pub fn instance_source() -> String {
    format!("torclm/{}", sse::random_id())
}
