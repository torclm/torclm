//! vLLM options people paste, accepted without effect: TorcLM already does the thing, or the
//! value is the neutral one; any other value is refused by name.

use clap::Args;

/// vLLM options people paste, accepted without effect (TorcLM already does the thing, or the
/// value is the neutral one), each at the values listed and refused at any other.
#[derive(Args, Debug, Clone, Default, PartialEq, Eq)]
#[command(next_help_heading = "vLLM options accepted without effect")]
pub struct VllmOnly {
    /// TorcLM always parses the model's tool calls.
    #[arg(long)]
    enable_auto_tool_choice: bool,
    /// Only `hermes`: TorcLM always parses the model's tool calls.
    #[arg(long, value_name = "NAME", value_parser = tool_call_parser_arg)]
    tool_call_parser: Option<String>,
    /// Only the family's own name (see the docs): TorcLM always parses the model's reasoning.
    #[arg(long, value_name = "NAME", value_parser = reasoning_parser_arg)]
    reasoning_parser: Option<String>,
    /// TorcLM never runs code from a checkpoint.
    #[arg(long)]
    trust_remote_code: bool,
    /// Only `auto` or `bfloat16`: the weights are BF16.
    #[arg(long, value_name = "TYPE", value_parser = dtype_arg)]
    dtype: Option<String>,
    /// Only 1: one GPU.
    #[arg(long, value_name = "N", value_parser = tensor_parallel_arg)]
    tensor_parallel_size: Option<String>,
    /// Only 16: the size of a KV block.
    #[arg(long, value_name = "TOKENS", value_parser = block_size_arg)]
    block_size: Option<String>,
    /// Always on: a long prompt is prefilled in chunks.
    #[arg(long)]
    enable_chunked_prefill: bool,
    /// No effect: there is no overlapped loop in this build; the host plans each step after the
    /// previous one ends.
    #[arg(long)]
    async_scheduling: bool,
    /// Always so: the host plans each step after the previous one ends.
    #[arg(long)]
    no_async_scheduling: bool,
}

impl VllmOnly {
    /// The options given, as they were written (`--tool-call-parser hermes`), in a fixed order.
    pub fn given(&self) -> Vec<String> {
        let mut given = Vec::new();
        let mut flag = |on: bool, name: &str| {
            if on {
                given.push(name.to_string());
            }
        };
        flag(self.enable_auto_tool_choice, "--enable-auto-tool-choice");
        flag(self.trust_remote_code, "--trust-remote-code");
        flag(self.enable_chunked_prefill, "--enable-chunked-prefill");
        flag(self.no_async_scheduling, "--no-async-scheduling");
        for (name, value) in [
            ("--tool-call-parser", &self.tool_call_parser),
            ("--reasoning-parser", &self.reasoning_parser),
            ("--dtype", &self.dtype),
            ("--tensor-parallel-size", &self.tensor_parallel_size),
            ("--block-size", &self.block_size),
        ] {
            if let Some(value) = value {
                given.push(format!("{name} {value}"));
            }
        }
        given
    }

    /// The start-up line naming the options given as having no effect (`None`: none given).
    /// `--async-scheduling` is named apart: TorcLM does not do it, so it has no effect for
    /// another reason.
    pub fn note(&self) -> Option<String> {
        let given = self.given();
        let mut parts = Vec::new();
        if !given.is_empty() {
            parts.push(format!(
                "vLLM options accepted, no effect (TorcLM already does this): {}",
                given.join(", ")
            ));
        }
        if self.async_scheduling {
            parts.push(
                "--async-scheduling accepted, no effect (there is no overlapped loop in this \
                 build)"
                    .to_string(),
            );
        }
        (!parts.is_empty()).then(|| parts.join("; "))
    }
}

/// What a vLLM-only option may be, and the message when it is not.
fn only(name: &str, accepted: &[&str]) -> impl Fn(&str) -> Result<String, String> + Clone {
    let name = name.to_string();
    let accepted: Vec<String> = accepted.iter().map(ToString::to_string).collect();
    move |text: &str| {
        if accepted.iter().any(|a| a == text) {
            Ok(text.to_string())
        } else {
            Err(format!(
                "TorcLM does {} only; `{text}` is not supported (`{name}` is accepted for \
                 compatibility with vLLM at the value TorcLM already uses)",
                accepted
                    .iter()
                    .map(|a| format!("`{a}`"))
                    .collect::<Vec<_>>()
                    .join(" or ")
            ))
        }
    }
}

fn dtype_arg(text: &str) -> Result<String, String> {
    only("--dtype", &["auto", "bfloat16"])(text)
}

fn tool_call_parser_arg(text: &str) -> Result<String, String> {
    only("--tool-call-parser", &["hermes"])(text)
}

fn reasoning_parser_arg(text: &str) -> Result<String, String> {
    only(
        "--reasoning-parser",
        &[torclm_families::VLLM_REASONING_PARSER],
    )(text)
}

fn tensor_parallel_arg(text: &str) -> Result<String, String> {
    only("--tensor-parallel-size", &["1"])(text)
}

fn block_size_arg(text: &str) -> Result<String, String> {
    only("--block-size", &["16"])(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        vllm: VllmOnly,
    }

    fn parse(args: &[&str]) -> VllmOnly {
        Cli::try_parse_from(std::iter::once("torclm").chain(args.iter().copied()))
            .unwrap()
            .vllm
    }

    #[test]
    fn neutral_values_only() {
        assert!(dtype_arg("auto").is_ok() && dtype_arg("bfloat16").is_ok());
        assert!(
            dtype_arg("float16")
                .unwrap_err()
                .contains("`auto` or `bfloat16`")
        );
        assert!(tool_call_parser_arg("hermes").is_ok() && tool_call_parser_arg("other").is_err());
        assert!(
            reasoning_parser_arg(torclm_families::VLLM_REASONING_PARSER).is_ok()
                && reasoning_parser_arg("other").is_err()
        );
        assert!(tensor_parallel_arg("1").is_ok() && tensor_parallel_arg("2").is_err());
        assert!(block_size_arg("16").is_ok() && block_size_arg("32").is_err());
    }

    #[test]
    fn the_note_names_what_was_given() {
        assert_eq!(VllmOnly::default().note(), None);
        let given = VllmOnly {
            enable_auto_tool_choice: true,
            tool_call_parser: Some("hermes".to_string()),
            enable_chunked_prefill: true,
            ..VllmOnly::default()
        };
        assert_eq!(
            given.note().as_deref(),
            Some(
                "vLLM options accepted, no effect (TorcLM already does this): \
                 --enable-auto-tool-choice, --enable-chunked-prefill, --tool-call-parser hermes"
            )
        );
    }

    #[test]
    fn async_scheduling_is_accepted_without_effect() {
        assert_eq!(
            parse(&["--no-async-scheduling"]).note().as_deref(),
            Some(
                "vLLM options accepted, no effect (TorcLM already does this): --no-async-scheduling"
            )
        );
        assert_eq!(
            parse(&["--async-scheduling"]).note().as_deref(),
            Some(
                "--async-scheduling accepted, no effect (there is no overlapped loop in this build)"
            )
        );
        assert_eq!(
            parse(&["--async-scheduling", "--dtype", "auto"])
                .note()
                .as_deref(),
            Some(
                "vLLM options accepted, no effect (TorcLM already does this): --dtype auto; \
                 --async-scheduling accepted, no effect (there is no overlapped loop in this build)"
            )
        );
        assert!(Cli::try_parse_from(["torclm", "--async-scheduling=yes"]).is_err());
    }
}
