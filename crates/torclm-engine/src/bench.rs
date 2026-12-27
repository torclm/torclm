//! Speed measurements on the engine core, without HTTP: what `torclm bench` runs and what the
//! GPU checks' speed receipts are built on.
//!
//! - [`workloads`]: the fixed workloads (decode at batch 1, 4 and 8 after prompts of a line, 1K
//!   and 4K tokens; time to first token at 4K and 32K, cold and with a warm prefix, and at 120K
//!   with YaRN) and the `--workloads` list.
//! - [`lab`]: the measurements on an [`EngineCore`](crate::EngineCore) driven step by step on
//!   the caller's thread (decode windows, times to first token, chunked-prefill gaps, the
//!   upload's share).
//! - [`stats`]: repeated runs, medians and ranges.
//! - [`yardstick`]: the two yardsticks (the memory ceiling for decode, the tensor-core peak for
//!   prompts), measured on the device, and the bytes and FLOP a step does, with their formulas.
//! - [`run`] and [`report`]: one workload on a loaded session, and its line and CSV row.

pub mod lab;
pub mod report;
pub mod run;
pub mod stats;
pub mod workloads;
pub mod yardstick;

pub use lab::Borrowed;
pub use report::{CSV_HEADER, GpuState, Line, Measured, RunInfo};
pub use run::{Bench, Outcome, Prompts, ids_digest, needs};
pub use stats::{Repeats, Summary, median, repeat};
pub use workloads::{ALL, DECODE_STEPS, PromptSize, REPLY_TOKENS, Workload, parse_workloads};
pub use yardstick::{Costs, Yardstick, memory_share, peak_share};
