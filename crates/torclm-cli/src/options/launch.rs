//! How the steps are launched: the switches of `serve`, `chat`, `bench` and `inspect`, each
//! mechanism on unless turned off.

use clap::Args;
use torclm_engine::launch::{LaunchMode, LaunchOptions};

/// The launch switches (`torclm_engine::launch::LaunchOptions`).
#[derive(Args, Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LaunchArgs {
    /// Launch every decode step's kernels one by one from the host instead of replaying a
    /// captured CUDA graph of the step (vLLM's option). The answers are the same either way.
    #[arg(long)]
    enforce_eager: bool,
    /// Launch every kernel without programmatic dependent launch: each decode kernel then starts
    /// only once the one before it has finished, as in 0.4.0. The answers are the same either way.
    #[arg(long)]
    no_pdl: bool,
}

impl LaunchArgs {
    /// The options the session opens with.
    pub fn options(&self) -> LaunchOptions {
        LaunchOptions {
            graphs: !self.enforce_eager,
            pdl: !self.no_pdl,
            ..LaunchOptions::default()
        }
    }

    /// The start-up line for these options, before a session reports its own mode (`inspect`
    /// opens none, so captures none): `launch: graphs, pdl` by default.
    pub fn line(&self) -> String {
        let options = self.options();
        LaunchMode {
            graphs: options.graphs,
            pdl: options.pdl,
            ..LaunchMode::PLAIN
        }
        .line()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        launch: LaunchArgs,
    }

    #[test]
    fn no_pdl_is_parsed() {
        let on = Cli::try_parse_from(["torclm"]).unwrap().launch;
        assert!(on.options().pdl);
        assert_eq!(on.line(), "launch: graphs, pdl");
        let off = Cli::try_parse_from(["torclm", "--no-pdl"]).unwrap().launch;
        assert!(!off.options().pdl);
        assert_eq!(off.line(), "launch: graphs");
        assert!(Cli::try_parse_from(["torclm", "--no-pdl=yes"]).is_err());
    }

    #[test]
    fn enforce_eager_is_parsed_and_no_longer_vllm_only() {
        let on = Cli::try_parse_from(["torclm"]).unwrap().launch;
        assert!(on.options().graphs);
        let eager = Cli::try_parse_from(["torclm", "--enforce-eager"])
            .unwrap()
            .launch;
        assert!(!eager.options().graphs && eager.options().pdl);
        assert_eq!(eager.line(), "launch: eager, pdl");
        let plain = Cli::try_parse_from(["torclm", "--enforce-eager", "--no-pdl"])
            .unwrap()
            .launch;
        assert_eq!(plain.options(), LaunchOptions::PLAIN);
        assert_eq!(plain.line(), "launch: eager");
        // vLLM's accepted-but-inert options no longer list it: it does something now.
        assert!(
            !crate::options::VllmOnly::default()
                .given()
                .iter()
                .any(|o| o == "--enforce-eager")
        );
    }
}
