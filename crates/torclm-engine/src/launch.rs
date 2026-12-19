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
/// on unless its switch turns it off (`--no-pdl`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchOptions {
    /// Decode steps replay captured CUDA graphs (`--enforce-eager` turns them off). Not used yet:
    /// every step is launched eagerly until graphs land, whatever this says.
    pub graphs: bool,
    /// The decode path's kernels launch with programmatic dependent launch (`--no-pdl` turns it
    /// off): `torclm_kernels::pdl`.
    pub pdl: bool,
}

impl Default for LaunchOptions {
    /// Every mechanism on.
    fn default() -> Self {
        LaunchOptions {
            graphs: true,
            pdl: true,
        }
    }
}

impl LaunchOptions {
    /// Everything off: the plain loop of 0.4.0.
    pub const PLAIN: LaunchOptions = LaunchOptions {
        graphs: false,
        pdl: false,
    };
}

impl LaunchMode {
    /// The start-up line naming the mode: `launch: eager`, `launch: eager, pdl`.
    pub fn line(&self) -> String {
        let mut parts = vec![if self.graphs { "graphs" } else { "eager" }];
        if self.pdl {
            parts.push("pdl");
        }
        if self.overlap {
            parts.push("async scheduling");
        }
        format!("launch: {}", parts.join(", "))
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
    fn launch_options_default_on() {
        let on = LaunchOptions::default();
        assert!(on.pdl && on.graphs);
        let plain = LaunchOptions {
            graphs: false,
            pdl: false,
        };
        assert_eq!(LaunchOptions::PLAIN, plain);
    }
}
