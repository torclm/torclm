//! `torclm inspect <model-dir>`: what a checkpoint holds and whether it fits in memory, with its
//! KV cache and workspace at a context when the model's family is known.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use torclm_gpu::{ALIGNMENT, MemoryPlan, MemoryRequest, mem_available_bytes, plan};
use torclm_model::plan::{check_context, run_request};
use torclm_model::{
    Checkpoint, Family, HfOverrides, KvDtype, LoadError, ModelError, PrecisionRequest,
};

use crate::config::Config;
use crate::error::CliError;
use crate::fmt::size;
use crate::options::{LaunchArgs, resolve_precision};

/// The context the commands plan for unless `--max-model-len` says otherwise.
pub const DEFAULT_CONTEXT: usize = 4096;

/// What a run of `context` tokens asks of memory: the weights, the KV cache and the workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunSizing {
    /// Tokens of context.
    pub context: usize,
    /// The three parts.
    pub request: MemoryRequest,
}

impl RunSizing {
    /// Sizes a run of `context` tokens of `family` over the checkpoint `ckpt`, with a KV cache of
    /// type `kv`: the context must be one the model supports, and the checkpoint must match the
    /// family's configuration (both refused here, before anything is allocated).
    pub fn of(
        family: &dyn Family,
        ckpt: &Checkpoint,
        context: usize,
        kv: KvDtype,
    ) -> Result<RunSizing, CliError> {
        check_model_len(family, context)?;
        let ckpt = &family.loadable(ckpt)?;
        RunSizing::new(
            family.planned_weight_bytes(ckpt),
            &family.state_spec().with_kv(kv),
            family.shape(),
            context,
        )
    }

    /// The same from the numbers: `weights` bytes on the device, the state the family declares
    /// and its shape.
    pub fn new(
        weights: u64,
        spec: &torclm_model::StateSpec,
        shape: &torclm_model::ModelShape,
        context: usize,
    ) -> Result<RunSizing, CliError> {
        check_context(shape, context).map_err(|_| {
            CliError::Usage(format!(
                "--max-model-len {context}: the model supports 1 to {} tokens",
                shape.max_positions
            ))
        })?;
        Ok(RunSizing {
            context,
            request: run_request(weights, spec, shape, context),
        })
    }

    /// Judges the run against `available` memory minus `reserve`. A run that does not fit is
    /// refused (exit 2) with the needed, usable and reserved bytes, before any allocation.
    pub fn plan(&self, available: u64, reserve: u64) -> Result<MemoryPlan, CliError> {
        plan(available, reserve, self.request).map_err(|e| {
            CliError::DoesNotFit(format!(
                "a context of {} tokens {e}; try a smaller `--max-model-len`",
                self.context
            ))
        })
    }

    /// The request's parts, one fact a line.
    pub fn lines(&self) -> String {
        let r = &self.request;
        format!(
            "weights, each tensor padded to {ALIGNMENT} bytes: {}\nKV cache at {} tokens: {}\nworkspace at {} tokens: {}\n\
             total (weights + KV cache + workspace): {}\n",
            size(r.weights),
            self.context,
            size(r.state),
            self.context,
            size(r.workspace),
            size(r.total())
        )
    }
}

/// Refuses a `--max-model-len` the model does not serve (exit 64), with the `--hf-overrides`
/// that would serve it when there is one (YaRN is never turned on by itself).
pub fn check_model_len(family: &dyn Family, context: usize) -> Result<(), CliError> {
    check_context(family.shape(), context).map_err(|_| {
        let mut message = format!(
            "--max-model-len {context}: the model supports 1 to {} tokens",
            family.shape().max_positions
        );
        if let Some(hint) = family.context_hint(context) {
            message = format!("{message}; {hint}");
        }
        CliError::Usage(message)
    })
}

/// The family of the model in `dir` with `overrides`, or `None` (with the reason) when no
/// family claims it: an architecture nobody implements, or no `config.json` to read it from.
/// Any other refusal of the configuration is an error.
pub fn known_family(
    dir: &Path,
    overrides: &HfOverrides,
) -> Result<Result<Box<dyn Family>, String>, CliError> {
    match torclm_families::open_with(dir, overrides) {
        Ok(family) => Ok(Ok(family)),
        Err(
            e @ (ModelError::UnsupportedArchitecture { .. }
            | ModelError::Load(LoadError::MissingFile { .. })),
        ) => Ok(Err(e.to_string())),
        Err(e) => Err(e.into()),
    }
}

/// The report for `ckpt` given the memory `available` and the `reserve` kept for the system,
/// and whether the run fits: the weights alone, or with the KV cache and workspace when `run`
/// is given. One fact a line.
pub fn report(
    ckpt: &Checkpoint,
    available: u64,
    reserve: u64,
    run: Option<&RunSizing>,
) -> (String, bool) {
    let mut by_dtype: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for tensor in ckpt.tensors.values() {
        let entry = by_dtype.entry(format!("{:?}", tensor.dtype)).or_default();
        entry.0 += 1;
        entry.1 += tensor.bytes;
    }
    let request = run.map_or_else(|| ckpt.memory_request(), |r| r.request);
    let mut text = String::new();
    let mut line = |s: String| {
        text.push_str(&s);
        text.push('\n');
    };
    line(format!("tensors: {}", ckpt.tensors.len()));
    for (dtype, (count, bytes)) in &by_dtype {
        line(format!("dtype {dtype}: {count} tensors, {}", size(*bytes)));
    }
    line(format!("total: {}", size(ckpt.total_bytes())));
    match run {
        // The run's lines start with the weights' device size.
        Some(run) => line(run.lines().trim_end().to_string()),
        None => line(format!(
            "device size, each tensor padded to {ALIGNMENT} bytes: {}",
            size(request.weights)
        )),
    }
    line(format!("MemAvailable: {}", size(available)));
    line(format!("kept for the system: {}", size(reserve)));
    line(format!(
        "usable: {}",
        size(available.saturating_sub(reserve))
    ));
    let fits = match plan(available, reserve, request) {
        Ok(_) => {
            line("plan: fits".to_string());
            true
        }
        Err(e) => {
            let _ = writeln!(text, "plan: does not fit: {e}");
            false
        }
    };
    (text, fits)
}

/// Runs the command: prints the report, with the KV cache in the type `precision` resolves to
/// when the family is known; fails with exit code 2 if the run does not fit.
pub fn run(
    dir: &Path,
    context: usize,
    overrides: &HfOverrides,
    (precision, launch): (PrecisionRequest, LaunchArgs),
    config: &Config,
) -> Result<(), CliError> {
    let ckpt = Checkpoint::open(dir)?;
    let available = mem_available_bytes()?;
    let sizing = match known_family(dir, overrides)? {
        Ok(family) => {
            let precision = resolve_precision(precision, &*family, false)?;
            let sizing = RunSizing::of(&*family, &ckpt, context, precision.config.kv)?;
            if let Some(note) = family.position_note() {
                println!("{note}");
            }
            println!("{}", family.weight_format().line());
            if family.weight_format().is_nvfp4() {
                println!(
                    "nvfp4: packed values and block scales loaded as stored; one weight_scale_2{} \
                     per fused region (q/k/v, gate/up), checked equal{}",
                    if family.fp4_input_scales() {
                        " and one input_scale"
                    } else {
                        ""
                    },
                    if family.fp4_input_scales() {
                        ""
                    } else {
                        "; weight-only (no input_scale): W4A16 only"
                    }
                );
            }
            for note in family.weight_notes(&ckpt) {
                println!("{note}");
            }
            for line in &precision.lines {
                println!("{line}");
            }
            println!("{}", launch.line());
            if family.tied_embeddings() {
                println!("head: tied to the embedding table, loaded once");
                for name in family.skipped_tensors() {
                    if ckpt.tensors.contains_key(&name) {
                        println!("not loaded: {name} (the embedding table is the head)");
                    }
                }
            }
            Some(sizing)
        }
        Err(reason) => {
            println!("run at a context: not planned ({reason}); the weights alone are judged");
            None
        }
    };
    let (text, fits) = report(&ckpt, available, config.host_reserve_bytes, sizing.as_ref());
    print!("{text}");
    if fits {
        Ok(())
    } else {
        // The plan line above already says why; the exit code carries the verdict.
        Err(CliError::DoesNotFit(
            "the model does not fit in memory".to_string(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use torclm_model::{Dtype, LayerState, ModelShape, StateSpec, TensorInfo};

    use super::*;

    const MIB: u64 = 1 << 20;

    /// Two tensors of 1 MiB each, 2 MiB in all.
    fn checkpoint() -> Checkpoint {
        let tensor = |name: &str, dtype| TensorInfo {
            name: name.to_string(),
            dtype,
            shape: vec![MIB / 2],
            file: PathBuf::from("model.safetensors"),
            offset: 0,
            bytes: MIB,
            inverted: false,
        };
        Checkpoint {
            dir: PathBuf::from("."),
            tensors: [
                ("a".to_string(), tensor("a", Dtype::BF16)),
                ("b".to_string(), tensor("b", Dtype::F32)),
            ]
            .into(),
            fused: Vec::new(),
            host: Default::default(),
        }
    }

    #[test]
    fn inspect_reports_and_refuses() {
        let ckpt = checkpoint();
        let (text, fits) = report(&ckpt, 10 * MIB, 9 * MIB, None);
        assert!(!fits);
        assert!(text.contains("does not fit"), "{text}");
        assert!(text.contains("tensors: 2"), "{text}");
        assert!(text.contains("dtype BF16: 1 tensors"), "{text}");

        let (text, fits) = report(&ckpt, 20 * MIB, 9 * MIB, None);
        assert!(fits);
        assert!(text.contains("plan: fits"), "{text}");
    }

    /// A model of 36 layers keeping 8 heads of 128 BF16 values (147,456 bytes of KV a token),
    /// 16 GB of weights.
    fn synthetic() -> (u64, StateSpec, ModelShape) {
        let spec = StateSpec {
            layers: vec![
                LayerState::FullAttentionKv {
                    kv_heads: 8,
                    head_dim: 128,
                    dtype: torclm_model::KvDtype::Bf16,
                };
                36
            ],
        };
        let shape = ModelShape {
            hidden: 4096,
            layers: 36,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            intermediate: 12288,
            vocab: 151_936,
            max_positions: 40_960,
        };
        (16_000_000_000, spec, shape)
    }

    const GIB: u64 = 1 << 30;

    #[test]
    fn chat_refuses_a_context_that_does_not_fit() {
        let (weights, spec, shape) = synthetic();
        // 25 GiB available, 8 kept for the system: 17 GiB usable (16 GB of weights, the KV
        // cache of 4,096 tokens and the workspace fit; the 40,960-token one does not).
        let (available, reserve) = (25 * GIB, 8 * GIB);

        let small = RunSizing::new(weights, &spec, &shape, 4096).unwrap();
        // The pool and its two padding blocks (32 slots).
        assert_eq!(small.request.state, 147_456 * (4096 + 32));
        small.plan(available, reserve).unwrap();

        let big = RunSizing::new(weights, &spec, &shape, 40_960).unwrap();
        assert_eq!(big.request.state, 147_456 * (40_960 + 32));
        let refusal = big.plan(available, reserve).unwrap_err();
        assert_eq!(refusal.exit_code(), 2);
        let message = refusal.message();
        // The three numbers: needed (weights + KV + workspace), usable, kept for the system.
        let needed = big.request.total() as f64 / GIB as f64;
        assert!(
            needed > 16.0,
            "the KV cache and workspace are counted: {needed}"
        );
        assert!(
            message.contains(&format!("needs {needed:.1} GiB")),
            "{message}"
        );
        assert!(message.contains("only 17.0 GiB usable"), "{message}");
        assert!(message.contains("8.0 GiB kept for the system"), "{message}");
        assert!(message.contains("40960 tokens"), "{message}");
    }

    #[test]
    fn a_context_the_model_does_not_support_is_refused() {
        let (weights, spec, shape) = synthetic();
        for bad in [0, 40_961] {
            let error = RunSizing::new(weights, &spec, &shape, bad).unwrap_err();
            assert_eq!(error.exit_code(), 64, "{bad}");
            assert!(error.message().contains("40960"), "{}", error.message());
        }
    }

    #[test]
    fn inspect_counts_the_kv_cache_and_workspace_when_the_family_is_known() {
        let ckpt = checkpoint();
        let (_, spec, shape) = synthetic();
        let run = RunSizing::new(ckpt.device_bytes(), &spec, &shape, 4096).unwrap();
        let (text, fits) = report(&ckpt, 20 * GIB, 8 * GIB, Some(&run));
        assert!(fits, "{text}");
        // 4,096 slots and the two padding blocks' 32: 608,698,368 bytes.
        assert!(text.contains("KV cache at 4096 tokens: 0.57 GiB"), "{text}");
        assert!(text.contains("workspace at 4096 tokens:"), "{text}");
        assert!(
            text.contains("total (weights + KV cache + workspace)"),
            "{text}"
        );
        let (text, fits) = report(&ckpt, 8 * GIB + GIB / 2, 8 * GIB, Some(&run));
        assert!(!fits);
        assert!(text.contains("plan: does not fit"), "{text}");
    }
}
