//! Command-line option values: vLLM's number forms, the model argument, the precision options,
//! and the vLLM-only options accepted for compatibility.
//!
//! TorcLM's option names follow vLLM's where the meaning is the same (`--max-model-len`,
//! `--kv-cache-memory-bytes`, `--max-num-seqs`, ...), so a command pasted from a vLLM recipe
//! works or is refused by name. A vLLM-only option is accepted only when TorcLM already does the
//! thing or the value is the neutral one ([`VllmOnly`]); anything else is an unknown option.

use clap::Args;
use torclm_model::generation::GenerationOverride;
use torclm_model::{
    Family, GemmInputChoice, HfOverrides, KvCacheChoice, PrecisionConfig, PrecisionRequest,
};

use crate::error::CliError;

mod launch;

pub use launch::LaunchArgs;

/// vLLM's human-readable integers (`vllm/utils/argparse_utils.py`, `human_readable_int`): a
/// plain number, or a number with a suffix. A lowercase `k`, `m`, `g`, `t` is decimal (`1k` is
/// 1,000; a decimal fraction is allowed: `25.6k`), an uppercase `K`, `M`, `G`, `T` is binary
/// (`1K` is 1,024; whole numbers only). The suffixes `Ki`, `Mi`, `Gi`, `Ti` are binary too, as in
/// Kubernetes and in `docker`, and `18Gi` reads as `18G`.
pub fn human_int(text: &str) -> Result<u64, String> {
    let text = text.trim();
    let (number, multiplier, decimal) = split_suffix(text);
    let bad = || {
        format!(
            "`{text}` is not a whole number; give digits, optionally with a suffix: k, m, g (decimal) \
             or K, M, G, Ki, Mi, Gi (binary), such as 128k or 18Gi"
        )
    };
    if number.is_empty() {
        return Err(bad());
    }
    match number.split_once('.') {
        None => {
            if !number.bytes().all(|b| b.is_ascii_digit()) {
                return Err(bad());
            }
            let n: u64 = number
                .parse()
                .map_err(|_| format!("`{text}` is too large"))?;
            n.checked_mul(multiplier)
                .ok_or_else(|| format!("`{text}` is too large"))
        }
        Some((whole, fraction)) => {
            if !decimal {
                let hint = if text.ends_with('i') {
                    String::new()
                } else {
                    format!("; did you mean `{}`?", text.to_lowercase())
                };
                return Err(format!(
                    "`{text}`: a fraction is not allowed with a binary suffix{hint}"
                ));
            }
            if whole.is_empty()
                || fraction.is_empty()
                || !whole
                    .bytes()
                    .chain(fraction.bytes())
                    .all(|b| b.is_ascii_digit())
            {
                return Err(bad());
            }
            // Exact: whole * m + fraction * m / 10^digits, which must be a whole number.
            let digits = u32::try_from(fraction.len()).map_err(|_| bad())?;
            let scale = 10u128
                .checked_pow(digits)
                .ok_or_else(|| format!("`{text}` has too many decimals"))?;
            let whole: u128 = whole.parse().map_err(|_| bad())?;
            let fraction: u128 = fraction.parse().map_err(|_| bad())?;
            let too_large = || format!("`{text}` is too large");
            let total = whole
                .checked_mul(scale)
                .and_then(|v| v.checked_add(fraction))
                .and_then(|v| v.checked_mul(u128::from(multiplier)))
                .ok_or_else(too_large)?;
            if !total.is_multiple_of(scale) {
                return Err(format!("`{text}` is not a whole number of units"));
            }
            u64::try_from(total / scale).map_err(|_| too_large())
        }
    }
}

/// `text` without its suffix, the suffix's multiplier, and whether it is decimal (a plain
/// number counts as decimal).
fn split_suffix(text: &str) -> (&str, u64, bool) {
    const BINARY: [(&str, u64); 4] = [
        ("Ki", 1 << 10),
        ("Mi", 1 << 20),
        ("Gi", 1 << 30),
        ("Ti", 1 << 40),
    ];
    for (suffix, multiplier) in BINARY {
        if let Some(number) = text.strip_suffix(suffix) {
            return (number, multiplier, false);
        }
    }
    let Some(last) = text.chars().last() else {
        return (text, 1, true);
    };
    let (multiplier, decimal) = match last {
        'k' => (1_000, true),
        'm' => (1_000_000, true),
        'g' => (1_000_000_000, true),
        't' => (1_000_000_000_000, true),
        'K' => (1 << 10, false),
        'M' => (1 << 20, false),
        'G' => (1 << 30, false),
        'T' => (1 << 40, false),
        _ => return (text, 1, true),
    };
    (&text[..text.len() - 1], multiplier, decimal)
}

/// What `--max-model-len auto` and `-1` parse to: the default (the model's served positions
/// for `serve`; 4,096 for `chat` and `inspect`). A literal `0` is refused.
pub const AUTO_LEN: usize = 0;

/// A `--max-model-len` value: a number of tokens (vLLM's forms: `40960`, `128k`, `128K`), at
/// least 1, or `auto` / `-1` for the default, as in vLLM ([`AUTO_LEN`]). The model's own limit
/// is checked once the model is known.
pub fn max_model_len_arg(text: &str) -> Result<usize, String> {
    if text.trim() == "auto" || text.trim() == "-1" {
        return Ok(AUTO_LEN);
    }
    match usize::try_from(human_int(text)?) {
        Ok(0) => Err("a context holds at least 1 token".to_string()),
        Ok(n) => Ok(n),
        Err(_) => Err(format!("`{text}` is too large")),
    }
}

/// A `--kv-cache-memory-bytes` value: bytes of KV pool (`19327352832`, `18G`, `18Gi`), at least 1.
pub fn kv_bytes_arg(text: &str) -> Result<u64, String> {
    match human_int(text)? {
        0 => Err("the KV pool holds at least 1 byte".to_string()),
        n => Ok(n),
    }
}

/// A count that must be at least 1, with vLLM's number forms (`2048`, `4k`).
pub fn positive_arg(text: &str) -> Result<usize, String> {
    match usize::try_from(human_int(text)?) {
        Ok(0) => Err("it must be at least 1".to_string()),
        Ok(n) => Ok(n),
        Err(_) => Err(format!("`{text}` is too large")),
    }
}

/// The model of `serve` and `chat`: positional, as `vllm serve <model>`, or `--model`.
#[derive(Args, Debug, Clone)]
#[group(required = true, multiple = false)]
pub struct ModelArg {
    /// The model: a folder, or a Hugging Face hub id (`owner/name`) looked up in the Hugging
    /// Face cache and downloaded when missing. An existing folder is a folder; a value starting
    /// with `/`, `./`, `../` or `~` is always one.
    #[arg(value_name = "FOLDER|ID")]
    positional: Option<String>,
    /// The same, as an option.
    #[arg(long = "model", value_name = "FOLDER|ID")]
    option: Option<String>,
}

impl ModelArg {
    /// The folder or hub id given.
    pub fn value(&self) -> &str {
        self.positional
            .as_deref()
            .or(self.option.as_deref())
            .unwrap_or_default()
    }
}

/// The prefix cache's switch, vLLM's two flags (`--enable-prefix-caching`,
/// `--no-enable-prefix-caching`): on unless turned off, the last one given wins.
#[derive(Args, Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixCaching {
    /// Reuse the keys and values a recent request computed for the same start of a prompt (the
    /// default): a conversation's next turn computes only what is new.
    #[arg(long, overrides_with = "no_enable_prefix_caching")]
    enable_prefix_caching: bool,
    /// Compute every prompt from its first token.
    #[arg(long, overrides_with = "enable_prefix_caching")]
    no_enable_prefix_caching: bool,
}

impl PrefixCaching {
    /// Whether the prefix cache is on.
    pub fn on(&self) -> bool {
        !self.no_enable_prefix_caching
    }
}

/// The start-up line saying whether the prefix cache is on (never a hash or a prompt).
pub fn prefix_cache_line(on: bool) -> String {
    if on {
        format!("prefix cache: on, blocks of {}", torclm_cache::BLOCK_SIZE)
    } else {
        "prefix cache: off (--no-enable-prefix-caching)".to_string()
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

/// An `--override-generation-config` value: a JSON object with `max_new_tokens`, `temperature`,
/// `top_p` and `top_k` (vLLM's option); any other key is refused by name.
pub fn generation_override_arg(text: &str) -> Result<GenerationOverride, String> {
    GenerationOverride::parse(text)
}

/// `--hf-overrides`, vLLM's way of changing a model's configuration: here YaRN only.
#[derive(Args, Debug, Clone, Copy, Default, PartialEq)]
pub struct HfOverridesArg {
    /// Changes to the model's configuration, a JSON object as in vLLM; YaRN only: for example
    /// `{"rope_parameters": {"rope_type": "yarn", "factor": 4.0,
    /// "original_max_position_embeddings": 32768}, "max_position_embeddings": 131072}` serves
    /// 131,072 positions. YaRN changes every position, short prompts included, so it is off
    /// unless given here. Any other key is refused.
    #[arg(long, value_name = "JSON", value_parser = hf_overrides_arg)]
    hf_overrides: Option<HfOverrides>,
}

impl HfOverridesArg {
    /// The overrides given (none by default).
    pub fn get(&self) -> HfOverrides {
        self.hf_overrides.unwrap_or_default()
    }
}

/// An `--hf-overrides` value ([`HfOverrides::parse`]): any key but YaRN's is refused by name.
pub fn hf_overrides_arg(text: &str) -> Result<HfOverrides, String> {
    HfOverrides::parse(text)
}

/// The start-up line (standard error) naming the output cap.
pub fn output_cap_line(cap: usize) -> String {
    format!("output cap: {cap} tokens per reply (--override-generation-config max_new_tokens)")
}

/// The precision options of `serve`, `chat`, `bench` and `inspect` (`torclm_model::PrecisionRequest`),
/// resolved once the checkpoint's weight format is known ([`resolve_precision`]).
#[derive(Args, Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrecisionArgs {
    /// Every lossy precision choice off (`precision attention_p=f32 kv=bf16 gemm_a=bf16`):
    /// prompt attention keeps its weights in FP32 on CUDA cores, slower for long prompts. The
    /// default rounds them to BF16 on the tensor cores (`attention_p=bf16`).
    #[arg(long)]
    exact: bool,
    /// The KV cache's type: `auto` follows the weights (FP8 for FP8 checkpoints, BF16 for BF16
    /// checkpoints), `bf16`, or `fp8` (e4m3 with an FP32 scale per position and KV head, an
    /// opt-in on BF16 weights; refused with `--exact`).
    #[arg(long, value_name = "TYPE", default_value = "auto")]
    kv_cache_dtype: KvCacheChoice,
    /// The GEMM's activations for FP8 weights: `auto` (follows the weight format: FP8 for every
    /// projection on block-scaled checkpoints, every projection but `qkv` on per-tensor ones, BF16
    /// for BF16 weights), `bf16`, `fp8` (FP8 weights only; refused with `--exact`), or
    /// `fp8:keep=<qkv|o|gate_up|down>` (FP8 except that projection, which keeps BF16).
    #[arg(long, value_name = "TYPE", default_value = "auto")]
    gemm_a: GemmInputChoice,
}

impl PrecisionArgs {
    /// What was asked, checked against what no weights can serve (`--exact` with `fp8`): a
    /// refusal exits 64 before the model is fetched.
    pub fn request(&self) -> Result<PrecisionRequest, CliError> {
        let request = PrecisionRequest {
            exact: self.exact,
            kv: self.kv_cache_dtype,
            gemm_a: self.gemm_a,
        };
        request.check()?;
        Ok(request)
    }
}

/// A resolved precision and the start-up lines that name it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Precision {
    /// The configuration the model is served with.
    pub config: PrecisionConfig,
    /// `precision …`, the line saying what `auto` chose and why (when it chose), and the KV
    /// cache's type with its bytes a token.
    pub lines: Vec<String>,
}

/// Resolves `request` for the checkpoint `family` opened (its weight format decides `auto`); a
/// refusal exits 64.
pub fn resolve_precision(
    request: PrecisionRequest,
    family: &dyn Family,
) -> Result<Precision, CliError> {
    let weights = family.weight_format();
    let config = PrecisionConfig::resolve(request, weights)?;
    let mut lines = vec![config.line()];
    lines.extend(PrecisionConfig::auto_line(request, weights));
    let bytes = family.state_spec().with_kv(config.kv).bytes_per_token();
    lines.push(config.kv.line(bytes));
    Ok(Precision { config, lines })
}

/// A `--gpu-memory-utilization` value: a fraction in (0, 1] of the machine's memory.
pub fn fraction_arg(text: &str) -> Result<f64, String> {
    match text.trim().parse::<f64>() {
        Ok(f) if f > 0.0 && f <= 1.0 => Ok(f),
        Ok(f) => Err(format!("{f} is outside (0, 1]")),
        Err(e) => Err(format!("`{text}` is not a number: {e}")),
    }
}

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
    /// Always so: there is no graph capture.
    #[arg(long)]
    enforce_eager: bool,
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
        flag(self.enforce_eager, "--enforce-eager");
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
    pub fn note(&self) -> Option<String> {
        let given = self.given();
        (!given.is_empty()).then(|| {
            format!(
                "vLLM options accepted, no effect (TorcLM already does this): {}",
                given.join(", ")
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vllm_number_forms() {
        for (text, expected) in [
            ("40960", 40_960),
            ("128k", 128_000),
            ("128K", 131_072),
            ("1m", 1_000_000),
            ("1M", 1 << 20),
            ("25.6k", 25_600),
            ("1.5k", 1_500),
            ("18G", 18 << 30),
            ("18Gi", 18 << 30),
            ("18g", 18_000_000_000),
            (" 4Ki ", 4096),
            ("2Ti", 2 << 40),
        ] {
            assert_eq!(human_int(text), Ok(expected), "{text}");
        }
    }

    #[test]
    fn bad_number_forms_are_refused() {
        for text in [
            "",
            "k",
            "-1",
            "1.5K",
            "1.5Gi",
            "1.",
            ".5k",
            "1e3",
            "12 k",
            "0x10",
            "1kb",
            "1GiB",
            "auto",
            "1.0001k",
            "99999999999999999999",
        ] {
            assert!(human_int(text).is_err(), "{text}");
        }
        assert!(human_int("20000000000T").is_err());
        for huge in [
            "170141183460469231731687303715884106.0k",
            "18446744073709551616",
            "18446744073709551615k",
            "18446744073709551.616t",
        ] {
            let error = human_int(huge).unwrap_err();
            assert!(error.contains("too large"), "{huge}: {error}");
        }
        assert!(
            human_int("1.5K").unwrap_err().contains("1.5k"),
            "the message suggests the decimal suffix"
        );
    }

    #[test]
    fn counts_are_at_least_one() {
        assert_eq!(max_model_len_arg("128k"), Ok(128_000));
        assert!(max_model_len_arg("0").is_err());
        assert_eq!(max_model_len_arg("auto"), Ok(AUTO_LEN));
        assert_eq!(max_model_len_arg("-1"), Ok(AUTO_LEN));
        assert!(max_model_len_arg("-2").is_err() && max_model_len_arg("Auto").is_err());
        assert_eq!(kv_bytes_arg("18Gi"), Ok(19_327_352_832));
        assert!(kv_bytes_arg("0").is_err());
        assert_eq!(positive_arg("4k"), Ok(4000));
        assert!(positive_arg("0").is_err());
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
        assert_eq!(fraction_arg("0.9"), Ok(0.9));
        assert_eq!(fraction_arg("1"), Ok(1.0));
        assert!(fraction_arg("0").is_err() && fraction_arg("1.1").is_err());
        assert!(fraction_arg("nan").is_err() && fraction_arg("x").is_err());
    }

    #[test]
    fn the_prefix_cache_is_on_unless_turned_off_and_the_last_flag_wins() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            switch: PrefixCaching,
        }
        let on = |args: &[&str]| {
            Cli::try_parse_from(std::iter::once("torclm").chain(args.iter().copied()))
                .unwrap()
                .switch
                .on()
        };
        assert!(on(&[]));
        assert!(on(&["--enable-prefix-caching"]));
        assert!(!on(&["--no-enable-prefix-caching"]));
        assert!(on(&[
            "--no-enable-prefix-caching",
            "--enable-prefix-caching"
        ]));
        assert!(!on(&[
            "--enable-prefix-caching",
            "--no-enable-prefix-caching"
        ]));
        assert_eq!(prefix_cache_line(true), "prefix cache: on, blocks of 16");
        assert!(prefix_cache_line(false).starts_with("prefix cache: off"));
    }

    #[test]
    fn the_note_names_what_was_given() {
        assert_eq!(VllmOnly::default().note(), None);
        let given = VllmOnly {
            enable_auto_tool_choice: true,
            tool_call_parser: Some("hermes".to_string()),
            enforce_eager: true,
            ..VllmOnly::default()
        };
        assert_eq!(
            given.note().as_deref(),
            Some(
                "vLLM options accepted, no effect (TorcLM already does this): \
                 --enable-auto-tool-choice, --enforce-eager, --tool-call-parser hermes"
            )
        );
    }
}
