//! The registry of model families: which family runs a model folder, chosen by the
//! `architectures` of its `config.json`, and every family's GPU self-checks.
//!
//! The engine's core names no family. It calls [`open`] with a folder and gets a
//! [`Family`] back, or a refusal that says which architectures are supported. Adding a family is
//! a crate under `models/` and one line in [`FAMILIES`] (and its checks in [`self_checks`]).

use std::path::Path;

use serde_json::Value;
use torclm_gpu::Gpu;
use torclm_model::{Family, FamilyEntry, HfOverrides, ModelError, read_config};

/// The name vLLM's `--reasoning-parser` gives to the reasoning format of the supported family.
/// `torclm serve` accepts that option at this value only (it always parses the reasoning), so
/// the family's name stays in this folder.
pub const VLLM_REASONING_PARSER: &str = "qwen3";

/// Every family this engine runs.
pub const FAMILIES: &[&FamilyEntry] = &[&torclm_qwen3::FAMILY];

/// Writes a tiny random checkpoint (`config.json` and `model.safetensors`, two layers, a
/// vocabulary of 1,024, 64 positions) of the first family into `dir`: a real model folder of a
/// few MB, for the GPU checks that drive whole steps through the engine.
pub fn write_tiny_checkpoint(dir: &Path) -> Result<(), String> {
    torclm_qwen3::checks::write_tiny_checkpoint(dir)
}

/// Every architecture some family handles, in registry order.
pub fn supported() -> Vec<String> {
    FAMILIES
        .iter()
        .flat_map(|f| f.architectures.iter().map(|a| a.to_string()))
        .collect()
}

/// Opens the model folder `dir` as the family its `config.json` names in `architectures`
/// (the family then reads the rest of the file, refusing what it does not implement), as its
/// configuration says.
pub fn open(dir: &Path) -> Result<Box<dyn Family>, ModelError> {
    open_with(dir, &HfOverrides::default())
}

/// [`open`] with `--hf-overrides` applied to the configuration (the family refuses what it does
/// not implement, and a `rope_theta` that is not the model's).
pub fn open_with(dir: &Path, overrides: &HfOverrides) -> Result<Box<dyn Family>, ModelError> {
    let found = architectures(&read_config(dir)?)?;
    let entry = FAMILIES
        .iter()
        .find(|f| found.iter().any(|a| f.architectures.contains(&a.as_str())))
        .ok_or_else(|| ModelError::UnsupportedArchitecture {
            found: found.clone(),
            supported: supported(),
        })?;
    (entry.open)(dir, overrides)
}

/// The `architectures` list of a `config.json`: a list of strings, refused otherwise.
fn architectures(json: &str) -> Result<Vec<String>, ModelError> {
    let refuse = |detail: String| ModelError::Config {
        field: "architectures".to_string(),
        detail,
    };
    let value: Value =
        serde_json::from_str(json).map_err(|e| refuse(format!("config.json is not JSON: {e}")))?;
    let list = value
        .get("architectures")
        .ok_or_else(|| refuse("missing".to_string()))?;
    list.as_array()
        .and_then(|items| {
            items
                .iter()
                .map(|a| a.as_str().map(str::to_string))
                .collect::<Option<Vec<_>>>()
        })
        .ok_or_else(|| refuse(format!("{list}, not a list of names")))
}

/// What a family's self-check may read besides the GPU.
pub struct CheckInputs<'a> {
    /// A real checkpoint folder (`--model-dir`), if given.
    pub model_dir: Option<&'a Path>,
    /// An oracle folder of the repository (`--oracle-dir`), if given.
    pub oracle_dir: Option<&'a Path>,
    /// Where a check may write temporary files.
    pub scratch: &'a Path,
    /// A folder of RoPE tables dumped from the reference implementation (`--rope-reference`),
    /// if given.
    pub rope_reference: Option<&'a Path>,
}

/// A self-check's result when it did not fail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckOutcome {
    /// It ran and passed.
    Pass,
    /// It ran and passed; the line says what it counted (printed after `PASS name:`).
    PassWith(String),
    /// It could not run here (an input was not given); the reason is printed.
    Skip(String),
}

/// A family's GPU self-check: its name and the function that runs it (`Err` names the failure).
pub type FamilyCheck = (
    &'static str,
    fn(&Gpu, &CheckInputs) -> Result<CheckOutcome, String>,
);

/// Every family's GPU self-checks, in the order they run.
pub fn self_checks() -> Vec<FamilyCheck> {
    vec![
        ("qwen3_tiny_forward_matches_cpu", qwen3_tiny_forward),
        (
            "qwen3_tiny_forward_tied_matches_cpu",
            qwen3_tiny_forward_tied,
        ),
        ("qwen3_tiny_fp8_forward_matches_cpu", qwen3_tiny_fp8_forward),
        (
            "qwen3_tiny_fp8_forward_tied_matches_cpu",
            qwen3_tiny_fp8_forward_tied,
        ),
        (
            "qwen3_tiny_fp8_per_tensor_forward_matches_cpu",
            qwen3_tiny_fp8_per_tensor_forward,
        ),
        ("qwen3_tiny_a8_forward_matches_cpu", qwen3_tiny_a8_forward),
        (
            "qwen3_tiny_a8_forward_tied_matches_cpu",
            qwen3_tiny_a8_forward_tied,
        ),
        (
            "qwen3_tiny_a8_per_tensor_forward_matches_cpu",
            qwen3_tiny_a8_per_tensor_forward,
        ),
        ("qwen3_tiny_kv8_forward_matches_cpu", qwen3_tiny_kv8_forward),
        ("qwen3_fp8_fused_bands_nvidia", qwen3_fp8_fused_bands),
        ("qwen3_layer_matches_cpu", qwen3_layer),
        ("qwen3_layer_matches_cpu_yarn", qwen3_layer_yarn),
        (
            "qwen3_yarn_rope_table_matches_transformers",
            qwen3_yarn_rope_table,
        ),
    ]
}

/// The layer check with YaRN: the overrides and the prompt of the YaRN references beside the
/// standard folder (`<oracle-dir>-yarn4`), skipped when there are none.
fn qwen3_layer_yarn(gpu: &Gpu, inputs: &CheckInputs) -> Result<CheckOutcome, String> {
    let (Some(model_dir), Some(oracle_dir)) = (inputs.model_dir, inputs.oracle_dir) else {
        return Ok(CheckOutcome::Skip(
            "needs --model-dir and --oracle-dir".to_string(),
        ));
    };
    let mut name = oracle_dir.as_os_str().to_owned();
    name.push("-yarn4");
    let yarn_dir = std::path::PathBuf::from(name);
    if !yarn_dir.is_dir() {
        return Ok(CheckOutcome::Skip(format!("no {}", yarn_dir.display())));
    }
    let (manifest, _) = torclm_oracle::read_dir(&yarn_dir).map_err(|e| e.to_string())?;
    let overrides = manifest
        .hf_overrides
        .ok_or("the YaRN references record no hf_overrides")?;
    let overrides = HfOverrides::parse(&overrides.to_string())?;
    torclm_qwen3::checks::layer_matches_cpu_with(gpu, model_dir, &yarn_dir, &overrides)?;
    Ok(CheckOutcome::Pass)
}

fn qwen3_yarn_rope_table(gpu: &Gpu, inputs: &CheckInputs) -> Result<CheckOutcome, String> {
    let (Some(model_dir), Some(reference)) = (inputs.model_dir, inputs.rope_reference) else {
        return Ok(CheckOutcome::Skip(
            "needs --model-dir and --rope-reference".to_string(),
        ));
    };
    let summary =
        torclm_qwen3::yarn_check::yarn_table_matches_transformers(gpu, model_dir, reference)?;
    Ok(CheckOutcome::PassWith(summary))
}

fn qwen3_tiny_forward(gpu: &Gpu, inputs: &CheckInputs) -> Result<CheckOutcome, String> {
    torclm_qwen3::checks::tiny_forward_matches_cpu(gpu, inputs.scratch)?;
    Ok(CheckOutcome::Pass)
}

fn qwen3_tiny_forward_tied(gpu: &Gpu, inputs: &CheckInputs) -> Result<CheckOutcome, String> {
    torclm_qwen3::checks::tiny_forward_tied_matches_cpu(gpu, inputs.scratch)?;
    Ok(CheckOutcome::Pass)
}

fn qwen3_tiny_fp8_forward(gpu: &Gpu, inputs: &CheckInputs) -> Result<CheckOutcome, String> {
    torclm_qwen3::checks_fp8::tiny_fp8_forward_matches_cpu(gpu, inputs.scratch)?;
    Ok(CheckOutcome::Pass)
}

fn qwen3_tiny_fp8_forward_tied(gpu: &Gpu, inputs: &CheckInputs) -> Result<CheckOutcome, String> {
    torclm_qwen3::checks_fp8::tiny_fp8_forward_tied_matches_cpu(gpu, inputs.scratch)?;
    Ok(CheckOutcome::Pass)
}

fn qwen3_tiny_fp8_per_tensor_forward(
    gpu: &Gpu,
    inputs: &CheckInputs,
) -> Result<CheckOutcome, String> {
    torclm_qwen3::checks_fp8::tiny_fp8_per_tensor_forward_matches_cpu(gpu, inputs.scratch)?;
    Ok(CheckOutcome::Pass)
}

fn qwen3_tiny_a8_forward(gpu: &Gpu, inputs: &CheckInputs) -> Result<CheckOutcome, String> {
    torclm_qwen3::checks_a8::tiny_a8_forward_matches_cpu(gpu, inputs.scratch)?;
    Ok(CheckOutcome::Pass)
}

fn qwen3_tiny_a8_forward_tied(gpu: &Gpu, inputs: &CheckInputs) -> Result<CheckOutcome, String> {
    torclm_qwen3::checks_a8::tiny_a8_forward_tied_matches_cpu(gpu, inputs.scratch)?;
    Ok(CheckOutcome::Pass)
}

fn qwen3_tiny_a8_per_tensor_forward(
    gpu: &Gpu,
    inputs: &CheckInputs,
) -> Result<CheckOutcome, String> {
    torclm_qwen3::checks_a8::tiny_a8_per_tensor_forward_matches_cpu(gpu, inputs.scratch)?;
    Ok(CheckOutcome::Pass)
}

fn qwen3_tiny_kv8_forward(gpu: &Gpu, inputs: &CheckInputs) -> Result<CheckOutcome, String> {
    torclm_qwen3::checks_kv8::tiny_kv8_forward_matches_cpu(gpu, inputs.scratch)?;
    Ok(CheckOutcome::Pass)
}

/// The fused weights' scale bands on a per-tensor FP8 checkpoint (`--model-dir`); skipped for
/// any other.
fn qwen3_fp8_fused_bands(gpu: &Gpu, inputs: &CheckInputs) -> Result<CheckOutcome, String> {
    let Some(model_dir) = inputs.model_dir else {
        return Ok(CheckOutcome::Skip("needs --model-dir".to_string()));
    };
    if let Some(skip) = another_family(model_dir)? {
        return Ok(skip);
    }
    match torclm_qwen3::checks_bands::fused_bands_match(gpu, model_dir)? {
        Some(summary) => Ok(CheckOutcome::PassWith(summary)),
        None => Ok(CheckOutcome::Skip(
            "the checkpoint does not have per-tensor FP8 scales".to_string(),
        )),
    }
}

fn qwen3_layer(gpu: &Gpu, inputs: &CheckInputs) -> Result<CheckOutcome, String> {
    let (Some(model_dir), Some(oracle_dir)) = (inputs.model_dir, inputs.oracle_dir) else {
        return Ok(CheckOutcome::Skip(
            "needs --model-dir and --oracle-dir".to_string(),
        ));
    };
    if let Some(skip) = another_family(model_dir)? {
        return Ok(skip);
    }
    torclm_qwen3::checks::layer_matches_cpu(gpu, model_dir, oracle_dir)?;
    Ok(CheckOutcome::Pass)
}

/// A skip naming the architectures when the model in `model_dir` is not a Qwen3 one.
fn another_family(model_dir: &Path) -> Result<Option<CheckOutcome>, String> {
    let found = architectures(&read_config(model_dir).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    if found
        .iter()
        .any(|a| torclm_qwen3::FAMILY.architectures.contains(&a.as_str()))
    {
        return Ok(None);
    }
    Ok(Some(CheckOutcome::Skip(format!(
        "the model in --model-dir is {found:?}, another family"
    ))))
}
