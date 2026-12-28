//! How the steps are launched: the switches of `serve`, `chat`, `bench` and `inspect`, each
//! mechanism on unless turned off; and speculative decoding (`--speculative-config`), off unless
//! given.

use clap::Args;
use torclm_engine::SpecConfig;
use torclm_engine::launch::{LaunchMode, LaunchOptions};

use crate::error::CliError;

/// `--speculative-config` (`serve`, `chat`, `bench`; `load` for an `eagle3` drafter).
#[derive(Args, Debug, Clone, Default, PartialEq, Eq)]
pub struct SpecArgs {
    /// Speculative decoding as a JSON object, as in vLLM: `{"method": "ngram",
    /// "num_speculative_tokens": 8}` (1 to 15 drafts a step; `prompt_lookup_min` and
    /// `prompt_lookup_max`, default 2 and 4, are the n-gram sizes looked up in the prompt and the
    /// reply). Greedy requests only; a reply is the same with it or without. Off when not given;
    /// nothing is downloaded. Any other key is refused. `{"method": "eagle3", "model": "<folder
    /// or hub id>", "num_speculative_tokens": 3}` is loaded and checked by `torclm load` only in
    /// this version.
    #[arg(long, value_name = "JSON", value_parser = spec_arg)]
    speculative_config: Option<SpecConfig>,
}

fn spec_arg(text: &str) -> Result<SpecConfig, String> {
    SpecConfig::parse_json(text).map_err(|e| e.to_string())
}

impl SpecArgs {
    /// The configuration, refused before any load when this version cannot run it (`eagle3`
    /// is loaded by `torclm load` only, and runs later).
    pub fn config(&self) -> Result<Option<SpecConfig>, CliError> {
        match &self.speculative_config {
            Some(SpecConfig::Eagle3 { .. }) => Err(CliError::Usage(
                "--speculative-config: method `eagle3` does not run in this version (`torclm \
                 load` loads and checks its drafter); use `ngram`"
                    .to_string(),
            )),
            other => Ok(other.clone()),
        }
    }

    /// For `torclm load`: the `model` of an `eagle3` configuration (`None` without one); an
    /// `ngram` one is refused, having no drafter to load.
    pub fn drafter_model(&self) -> Result<Option<&str>, CliError> {
        match &self.speculative_config {
            None => Ok(None),
            Some(SpecConfig::Eagle3 { model, .. }) => Ok(Some(model)),
            Some(other) => Err(CliError::Usage(format!(
                "--speculative-config: method `{}` has no drafter to load; `torclm load` takes \
                 `eagle3`",
                other.method()
            ))),
        }
    }
}

/// The start-up line: `speculative: ngram k=8 (2-4)`, or `speculative: off`.
pub fn spec_line(spec: Option<&SpecConfig>) -> String {
    spec.map_or_else(|| "speculative: off".to_string(), SpecConfig::line)
}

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
        #[command(flatten)]
        spec: SpecArgs,
    }

    #[test]
    fn speculative_config_is_parsed_and_off_by_default() {
        let off = Cli::try_parse_from(["torclm"]).unwrap().spec;
        assert_eq!(off.config().unwrap(), None);
        assert_eq!(spec_line(None), "speculative: off");
        let on = Cli::try_parse_from([
            "torclm",
            "--speculative-config",
            r#"{"method":"ngram","num_speculative_tokens":8}"#,
        ])
        .unwrap()
        .spec
        .config()
        .unwrap();
        assert_eq!(spec_line(on.as_ref()), "speculative: ngram k=8 (2-4)");
        let refused = Cli::try_parse_from([
            "torclm",
            "--speculative-config",
            r#"{"method":"ngram","num_speculative_tokens":16}"#,
        ]);
        let text = refused.err().unwrap().to_string();
        assert!(text.contains("num_speculative_tokens"), "{text}");
        let eagle = Cli::try_parse_from([
            "torclm",
            "--speculative-config",
            r#"{"method":"eagle3","model":"a/b","num_speculative_tokens":3}"#,
        ])
        .unwrap()
        .spec;
        assert!(matches!(eagle.config(), Err(CliError::Usage(m)) if m.contains("eagle3")));
        // `torclm load` takes the drafter's model, and refuses n-gram (nothing to load).
        assert_eq!(eagle.drafter_model().unwrap(), Some("a/b"));
        assert_eq!(off.drafter_model().unwrap(), None);
        let ngram = Cli::try_parse_from([
            "torclm",
            "--speculative-config",
            r#"{"method":"ngram","num_speculative_tokens":8}"#,
        ])
        .unwrap()
        .spec;
        assert!(matches!(ngram.drafter_model(), Err(CliError::Usage(m)) if m.contains("ngram")));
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
