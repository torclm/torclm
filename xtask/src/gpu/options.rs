//! The command line of `cargo xtask gpu-checks`, parsed and checked.

use super::folders::{check_folder, check_mounted, check_remote_dir, check_repository_folder};

/// The command line, parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Options {
    /// ssh target, for example `user@machine`.
    pub host: String,
    /// Lock files to hold (with `flock`) for the whole run, taken in this order.
    pub locks: Vec<String>,
    /// Directory on the machine that receives the tree, relative to its home.
    pub remote_dir: String,
    /// Folders on the machine to make visible, read-only, at the same path inside the container
    /// (`--mount-ro`, repeatable): for example the folder holding a model.
    pub mounts: Vec<String>,
    /// Checkpoint folder on the machine for the load check (`--model-dir`); it must be inside a
    /// mounted folder. Without it the load check is skipped.
    pub model_dir: Option<String>,
    /// Run only the checks whose name starts with this (`--only`); the device line and the gate
    /// always run.
    pub only: Option<String>,
    /// An oracle folder of the repository for the checks that compare with it (`--oracle-dir`),
    /// relative to the repository root, which is the checks' working folder on the machine.
    pub oracle_dir: Option<String>,
    /// The tolerances file of the oracle comparison (`--tolerances`), relative to the repository
    /// root like `--oracle-dir`. Without it (or the oracle or model folder) the comparison is
    /// skipped.
    pub tolerances: Option<String>,
    /// A hidden-state dump of the transformers reference (`--hidden-reference`), a file on the
    /// machine inside a mounted folder, for the layer-by-layer report.
    pub hidden_reference: Option<String>,
    /// A folder of RoPE tables dumped from the reference implementation (`--rope-reference`), on
    /// the machine inside a mounted folder, for the YaRN table check.
    pub rope_reference: Option<String>,
    /// Open the model with every precision field at its exact value (`--exact`): the checks that
    /// load it (the oracle verdict, the equality checks) run the exact path.
    pub exact: bool,
    /// `--cross-checkpoint-info`: verdicts against another checkpoint's references, as `INFO`.
    pub cross_checkpoint_info: bool,
    /// `--kv-cache-dtype`: the KV cache's type the checks that open the model run with (`auto`,
    /// `bf16`, `fp8`); the checks' own default (`auto`) without it.
    pub kv_cache_dtype: Option<String>,
    /// `--gemm-a`: the GEMM route's activations the checks that open the model run with (`auto`,
    /// `bf16`, `fp8`, `fp8:keep=<projection>`); the checks' own default (`auto`) without it.
    pub gemm_a: Option<String>,
    /// `--cross-precision-info`: verdicts against another precision configuration's references,
    /// as `INFO`.
    pub cross_precision_info: bool,
    /// `--no-pdl`: the checks that open the model launch without programmatic dependent launch
    /// (the commands' switch); with PDL without it.
    pub no_pdl: bool,
    /// `--enforce-eager`: the checks that open the model run every step eagerly, without CUDA
    /// graphs (the commands' switch); with graphs without it.
    pub enforce_eager: bool,
}

const USAGE: &str = "usage: cargo xtask gpu-checks --host <ssh target> [--lock <file>]... [--remote-dir <dir>] \
     [--mount-ro <dir>]... [--model-dir <dir>] [--oracle-dir <repository folder>] [--tolerances <repository file>] \
     [--hidden-reference <file inside a mount>] [--rope-reference <folder inside a mount>] [--only <prefix>] [--exact] [--cross-checkpoint-info] \
     [--kv-cache-dtype auto|bf16|fp8] [--gemm-a auto|bf16|fp8|fp8:keep=<projection>] [--cross-precision-info] [--enforce-eager] [--no-pdl]";

/// The values `--kv-cache-dtype` takes (the checks' own refuse any other first; refused here too,
/// so a typo fails before the copy).
const KV_CACHE_DTYPES: [&str; 3] = ["auto", "bf16", "fp8"];

/// The values `--gemm-a` takes.
const GEMM_A: [&str; 7] = [
    "auto",
    "bf16",
    "fp8",
    "fp8:keep=qkv",
    "fp8:keep=o",
    "fp8:keep=gate_up",
    "fp8:keep=down",
];

/// Parses the arguments after `gpu-checks`.
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut host = None;
    let mut locks = Vec::new();
    let mut remote_dir = "torclm".to_string();
    let mut mounts = Vec::new();
    let mut model_dir = None;
    let mut only = None;
    let mut oracle_dir = None;
    let mut tolerances = None;
    let mut hidden_reference = None;
    let mut rope_reference = None;
    let mut exact = false;
    let mut cross_checkpoint_info = false;
    let mut kv_cache_dtype = None;
    let mut gemm_a = None;
    let mut cross_precision_info = false;
    let mut no_pdl = false;
    let mut enforce_eager = false;
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let mut value = || {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))
        };
        match flag.as_str() {
            "--host" => host = Some(value()?),
            "--lock" => locks.push(value()?),
            "--remote-dir" => remote_dir = value()?,
            "--mount-ro" => mounts.push(value()?),
            "--model-dir" => model_dir = Some(value()?),
            "--only" => only = Some(value()?),
            "--oracle-dir" => oracle_dir = Some(value()?),
            "--tolerances" => tolerances = Some(value()?),
            "--hidden-reference" => hidden_reference = Some(value()?),
            "--rope-reference" => rope_reference = Some(value()?),
            "--exact" => exact = true,
            "--cross-checkpoint-info" => cross_checkpoint_info = true,
            "--kv-cache-dtype" => kv_cache_dtype = Some(one_of(flag, value()?, &KV_CACHE_DTYPES)?),
            "--gemm-a" => gemm_a = Some(one_of(flag, value()?, &GEMM_A)?),
            "--cross-precision-info" => cross_precision_info = true,
            "--no-pdl" => no_pdl = true,
            "--enforce-eager" => enforce_eager = true,
            other => return Err(format!("unknown argument `{other}`\n{USAGE}")),
        }
    }
    let host = host.ok_or_else(|| format!("--host is required\n{USAGE}"))?;
    if host.is_empty() || host.starts_with('-') {
        return Err(format!(
            "--host must be an ssh target, not `{host}`\n{USAGE}"
        ));
    }
    check_remote_dir(&remote_dir)?;
    for mount in &mounts {
        check_folder("--mount-ro", mount)?;
    }
    if let Some(dir) = &model_dir {
        check_mounted("--model-dir", dir, &mounts)?;
    }
    if let Some(file) = &hidden_reference {
        check_mounted("--hidden-reference", file, &mounts)?;
    }
    if let Some(dir) = &rope_reference {
        check_mounted("--rope-reference", dir, &mounts)?;
    }
    if let Some(file) = &tolerances {
        check_repository_folder("--tolerances", file)?;
    }
    if let Some(dir) = &oracle_dir {
        check_repository_folder("--oracle-dir", dir)?;
    }
    if let Some(prefix) = &only
        && (prefix.is_empty()
            || !prefix
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'))
    {
        return Err(format!(
            "--only must be a check-name prefix (lower-case letters, digits, `_`), not `{prefix}`\n{USAGE}"
        ));
    }
    Ok(Options {
        host,
        locks,
        remote_dir,
        mounts,
        model_dir,
        only,
        oracle_dir,
        tolerances,
        hidden_reference,
        rope_reference,
        exact,
        cross_checkpoint_info,
        kv_cache_dtype,
        gemm_a,
        cross_precision_info,
        no_pdl,
        enforce_eager,
    })
}

/// `value` if it is one of `allowed`, else the refusal naming `flag` and the values it takes.
fn one_of(flag: &str, value: String, allowed: &[&str]) -> Result<String, String> {
    if allowed.contains(&value.as_str()) {
        Ok(value)
    } else {
        Err(format!(
            "{flag} takes {}, not `{value}`\n{USAGE}",
            allowed.join(", ")
        ))
    }
}
