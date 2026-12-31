//! How a step reaches the GPU: the launch mode a session runs in, named on every bench line and
//! CSV row so two runs are never compared without it.

use std::fmt;

/// The mechanisms a session launches its steps with. All off is the plain loop of 0.4.0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct LaunchMode {
    /// Decode steps replay a captured CUDA graph.
    pub graphs: bool,
    /// Kernels launch with programmatic dependent launch.
    pub pdl: bool,
    /// The host schedules the next step while the GPU runs this one.
    pub overlap: bool,
}

impl LaunchMode {
    /// Everything off: the plain loop.
    pub const PLAIN: LaunchMode = LaunchMode {
        graphs: false,
        pdl: false,
        overlap: false,
    };
}

/// What a session is asked to launch its steps with (`SessionOptions::launch`): each mechanism
/// on unless its switch turns it off (`--enforce-eager`, `--no-pdl`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchOptions {
    /// Decode steps replay captured CUDA graphs (`--enforce-eager` turns them off): captured
    /// when the session opens, one a decode shape; a capture that fails, or takes more memory
    /// than the plan reserved, turns them off for the session and the start-up line says why.
    pub graphs: bool,
    /// The decode path's kernels launch with programmatic dependent launch (`--no-pdl` turns it
    /// off): `torclm_kernels::pdl`.
    pub pdl: bool,
    /// For checks only: the session's graph capture fails, as a driver refusal would, so the
    /// check sees graphs turned off and every step eager.
    #[doc(hidden)]
    pub fail_capture_for_test: bool,
    /// For checks only: the memory the graphs take is measured and printed but not held to the
    /// plan's reserve. For runs under compute-sanitizer, whose own allocations during the first
    /// replays land in the measurement (2,342 MiB for the tiny model's two graphs, against about
    /// 3 MiB a graph of the 8B outside it).
    #[doc(hidden)]
    pub unchecked_graph_memory_for_test: bool,
    /// The EAGLE-3 chain's passes replay captured graphs (0.8.0 W5). Off by default: measured,
    /// the graphed chain of two passes was not faster than the eager one (2 to 5 % slower on one
    /// FP8 checkpoint, level on NVFP4), so serving runs the chain pass by pass and reserves
    /// nothing for its graphs. On for the checks, which keep the graphed path equal to the eager
    /// one, bit for bit.
    #[doc(hidden)]
    pub draft_chain_graphs: bool,
}

impl Default for LaunchOptions {
    /// Every mechanism on.
    fn default() -> Self {
        LaunchOptions {
            graphs: true,
            pdl: true,
            fail_capture_for_test: false,
            unchecked_graph_memory_for_test: false,
            draft_chain_graphs: false,
        }
    }
}

impl LaunchOptions {
    /// Everything off: the plain loop of 0.4.0.
    pub const PLAIN: LaunchOptions = LaunchOptions {
        graphs: false,
        pdl: false,
        fail_capture_for_test: false,
        unchecked_graph_memory_for_test: false,
        draft_chain_graphs: false,
    };
}

/// What the start-up line says of a session's graphs.
#[derive(Clone, Debug, PartialEq)]
pub enum GraphsNote {
    /// Not asked for (`--enforce-eager`).
    NotAsked,
    /// Captured: the row buckets' and the split buckets' ranges, and the memory they took.
    On {
        /// The smallest and largest row bucket.
        rows: (usize, usize),
        /// The smallest and largest split bucket.
        splits: (usize, usize),
        /// Bytes measured at capture.
        bytes: u64,
    },
    /// Asked for but off, and why.
    Off(String),
}

impl LaunchMode {
    /// The start-up line naming the mode: `launch: eager`, `launch: eager, pdl`,
    /// `launch: graphs, pdl`.
    pub fn line(&self) -> String {
        self.compose(
            if self.graphs { "graphs" } else { "eager" }.to_string(),
            None,
        )
    }

    /// The start-up line with what the session's graphs are: `launch: graphs (rows 1-8 x splits
    /// 1-80, 54.0 MiB), pdl`, or `launch: eager, pdl (graphs off: <why>)`.
    pub fn line_with(&self, graphs: &GraphsNote) -> String {
        match graphs {
            GraphsNote::On {
                rows,
                splits,
                bytes,
            } if self.graphs => self.compose(
                format!(
                    "graphs (rows {}-{} x splits {}-{}, {:.1} MiB)",
                    rows.0,
                    rows.1,
                    splits.0,
                    splits.1,
                    *bytes as f64 / (1u64 << 20) as f64
                ),
                None,
            ),
            GraphsNote::Off(why) => self.compose("eager".to_string(), Some(why)),
            _ => self.line(),
        }
    }

    fn compose(&self, first: String, off: Option<&str>) -> String {
        let mut parts = vec![first];
        if self.pdl {
            parts.push("pdl".to_string());
        }
        if self.overlap {
            parts.push("async scheduling".to_string());
        }
        let line = format!("launch: {}", parts.join(", "));
        match off {
            Some(why) => format!("{line} (graphs off: {why})"),
            None => line,
        }
    }
}

impl fmt::Display for LaunchMode {
    /// `eager` or `graphs`, then `+pdl`, then `+async`: `eager`, `eager+pdl`, `graphs`,
    /// `graphs+pdl`, `graphs+pdl+async`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(if self.graphs { "graphs" } else { "eager" })?;
        if self.pdl {
            f.write_str("+pdl")?;
        }
        if self.overlap {
            f.write_str("+async")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_mode_display() {
        let mode = |graphs, pdl, overlap| LaunchMode {
            graphs,
            pdl,
            overlap,
        };
        assert_eq!(LaunchMode::PLAIN.to_string(), "eager");
        assert_eq!(LaunchMode::default(), LaunchMode::PLAIN);
        assert_eq!(mode(false, true, false).to_string(), "eager+pdl");
        assert_eq!(mode(true, false, false).to_string(), "graphs");
        assert_eq!(mode(true, true, false).to_string(), "graphs+pdl");
        assert_eq!(mode(true, true, true).to_string(), "graphs+pdl+async");
    }

    #[test]
    fn launch_line_names_pdl() {
        let pdl = LaunchMode {
            pdl: true,
            ..LaunchMode::PLAIN
        };
        assert_eq!(pdl.line(), "launch: eager, pdl");
        assert_eq!(LaunchMode::PLAIN.line(), "launch: eager");
    }

    #[test]
    fn launch_line_names_the_graphs() {
        let both = LaunchMode {
            graphs: true,
            pdl: true,
            overlap: false,
        };
        let on = GraphsNote::On {
            rows: (1, 8),
            splits: (1, 80),
            bytes: 54 << 20,
        };
        assert_eq!(
            both.line_with(&on),
            "launch: graphs (rows 1-8 x splits 1-80, 54.0 MiB), pdl"
        );
        assert_eq!(both.line(), "launch: graphs, pdl");
        let eager = LaunchMode {
            graphs: false,
            ..both
        };
        assert_eq!(
            eager.line_with(&GraphsNote::Off("a capture failed".into())),
            "launch: eager, pdl (graphs off: a capture failed)"
        );
        assert_eq!(eager.line_with(&GraphsNote::NotAsked), "launch: eager, pdl");
    }

    #[test]
    fn launch_options_default_on() {
        let on = LaunchOptions::default();
        assert!(on.pdl && on.graphs);
        let plain = LaunchOptions {
            graphs: false,
            pdl: false,
            fail_capture_for_test: false,
            unchecked_graph_memory_for_test: false,
            draft_chain_graphs: false,
        };
        assert_eq!(LaunchOptions::PLAIN, plain);
    }
}
