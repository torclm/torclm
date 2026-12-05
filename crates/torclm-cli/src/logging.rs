//! Logs: where they go, how they look, and the start-up lines of a model load.
//!
//! Logs are `tracing` events written to standard error, one line each: an RFC 3339 UTC
//! timestamp (milliseconds), the level, the message, then `key=value` fields. `--log-level` sets
//! the level; `RUST_LOG` (the standard filter syntax), when set, wins over it. This is the one
//! place besides [`crate::config`] that reads the environment, and it does so through
//! `tracing-subscriber`'s own `RUST_LOG` filter.

use std::io::IsTerminal;

use clap::ValueEnum;
use time::macros::format_description;
use torclm_engine::OpenEvent;
use torclm_gpu::{MemoryPlan, gb_per_s};
use tracing::info;
use tracing::level_filters::LevelFilter;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::fmt::time::UtcTime;

/// A `--log-level` value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum LogLevel {
    /// Failures only.
    Error,
    /// Failures and warnings.
    Warn,
    /// Start-up progress and one line a request (the default).
    Info,
    /// More detail (`/health` requests).
    Debug,
    /// Everything.
    Trace,
}

impl LogLevel {
    fn filter(self) -> LevelFilter {
        match self {
            LogLevel::Error => LevelFilter::ERROR,
            LogLevel::Warn => LevelFilter::WARN,
            LogLevel::Info => LevelFilter::INFO,
            LogLevel::Debug => LevelFilter::DEBUG,
            LogLevel::Trace => LevelFilter::TRACE,
        }
    }
}

/// Starts the logs. A `RUST_LOG` that does not parse is reported (once the logs are up) and
/// the level of `--log-level` is used instead.
pub fn init(level: LogLevel) {
    let builder = || EnvFilter::builder().with_default_directive(level.filter().into());
    let (filter, bad_env) = match builder().from_env() {
        Ok(filter) => (filter, false),
        Err(_) => (builder().parse_lossy(""), true),
    };
    let subscriber = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_ansi(std::io::stderr().is_terminal())
        .with_target(false)
        .with_timer(UtcTime::new(format_description!(
            "[year]-[month]-[day]T[hour]:[minute]:[second].[subsecond digits:3]Z"
        )))
        .finish();
    if tracing::subscriber::set_global_default(subscriber).is_ok() && bad_env {
        tracing::warn!("RUST_LOG is not a valid filter; using --log-level");
    }
}

/// Which tenth of a load has been reported: a line each time another tenth is passed.
#[derive(Debug, Default)]
pub struct Tenths {
    reported: u64,
}

impl Tenths {
    /// The percentage (10, 20, ... 100) to report now, if `done` of `total` bytes passed a new
    /// tenth since the last report; at most one report a call.
    pub fn advance(&mut self, done: u64, total: u64) -> Option<u64> {
        if total == 0 {
            return None;
        }
        let tenth = (u128::from(done.min(total)) * 10 / u128::from(total)) as u64;
        if tenth > self.reported {
            self.reported = tenth;
            Some(tenth * 10)
        } else {
            None
        }
    }
}

/// The text of a progress line: `loading weights 30% (4.9 / 16.4 GB)`.
pub fn progress_line(percent: u64, done: u64, total: u64) -> String {
    format!(
        "loading weights {percent}% ({:.1} / {:.1} GB)",
        done as f64 / 1e9,
        total as f64 / 1e9
    )
}

/// GiB with two decimals and no unit or space, for a `key=value` field.
fn gib(bytes: u64) -> String {
    format!("{:.2}", bytes as f64 / (1u64 << 30) as f64)
}

/// The memory plan, one line.
pub fn log_plan(plan: &MemoryPlan) {
    let r = plan.request;
    info!(
        weights_gib = %gib(r.weights),
        kv_pool_gib = %gib(r.state),
        workspace_gib = %gib(r.workspace),
        reserve_gib = %gib(plan.reserve),
        usable_gib = %gib(plan.usable),
        "memory plan"
    );
}

/// A callback for [`torclm_engine::Session::open_with`] that logs what start-up does.
pub fn log_open() -> impl FnMut(OpenEvent) {
    let mut tenths = Tenths::default();
    move |event| match event {
        OpenEvent::Planned(plan) => log_plan(&plan),
        OpenEvent::Weights { done, total } => {
            if let Some(percent) = tenths.advance(done, total) {
                info!("{}", progress_line(percent, done, total));
            }
        }
        OpenEvent::WeightsLoaded(stats) => info!(
            "weights loaded in {:.1} s ({:.1} GB/s)",
            stats.seconds,
            gb_per_s(stats.bytes, stats.seconds)
        ),
        OpenEvent::Stage { name, seconds } => {
            if seconds >= 0.1 {
                info!("{name} in {seconds:.1} s");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_figures_are_bare_numbers() {
        assert_eq!(gib(16 << 30), "16.00");
        assert_eq!(gib(3 << 29), "1.50");
    }

    #[test]
    fn a_line_is_reported_at_each_tenth_passed_once() {
        let mut tenths = Tenths::default();
        let total = 1000;
        let mut seen = Vec::new();
        for done in (0..total).step_by(7).chain([total]) {
            if let Some(p) = tenths.advance(done, total) {
                seen.push(p);
            }
        }
        assert_eq!(seen, [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]);
    }

    #[test]
    fn big_chunks_skip_to_the_tenth_reached_and_an_empty_load_reports_nothing() {
        let mut tenths = Tenths::default();
        assert_eq!(tenths.advance(300, 1000), Some(30));
        assert_eq!(tenths.advance(399, 1000), None);
        assert_eq!(tenths.advance(5000, 1000), Some(100));
        assert_eq!(Tenths::default().advance(0, 0), None);
    }

    #[test]
    fn the_progress_line_names_percent_and_gigabytes() {
        assert_eq!(
            progress_line(30, 4_900_000_000, 16_400_000_000),
            "loading weights 30% (4.9 / 16.4 GB)"
        );
    }
}
