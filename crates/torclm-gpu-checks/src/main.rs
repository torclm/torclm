//! GPU checks: what needs a real GPU. Prints `PASS name` or `FAIL name: detail` per check and
//! exits 1 if any fails. Run through `cargo xtask gpu-checks`.

mod checks;
mod engine_equality;
mod engine_smoke;
mod fp8_identity;
mod gate;
mod gemm_inputs;
mod hidden;
mod kernels_attention;
mod kernels_attention_fast;
mod kernels_fused;
mod kernels_fused_a8;
mod kernels_fused_rows;
mod kernels_gemm;
mod kernels_gemm_mma;
mod kernels_gemm_mma_fp8;
mod kernels_gemm_w8a8;
mod kernels_gemv;
mod kernels_gemv_fp8;
mod kernels_gemv_rows;
mod kernels_kv_fp8;
mod kernels_mma;
mod kernels_rows;
mod kit;
mod load_check;
mod model_state;
mod oracle_match;
mod padding;
mod pdl_order;
mod probe;
mod proofs;
mod sass;
mod speed;
mod staging;

use std::path::Path;
use std::process::ExitCode;
use std::sync::OnceLock;

use torclm_engine::launch::{LaunchMode, LaunchOptions};
use torclm_families::{CheckInputs, CheckOutcome};
use torclm_gpu::{Gpu, cuda_version};
use torclm_model::{
    GemmInputChoice, KvCacheChoice, PrecisionConfig, PrecisionRequest, WeightFormat,
};

fn main() -> ExitCode {
    // The `sass` stage of `cargo xtask gpu-checks`: write the embedded cubins and stop (no GPU).
    if let Some(dir) = arg_value("--dump-cubins") {
        return match sass::dump_cubins(Path::new(&dir)) {
            Ok(n) => {
                println!("INFO {n} cubins written to {dir}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                println!("FAIL dump_cubins: {e}");
                ExitCode::FAILURE
            }
        };
    }
    // The first line names the precision of the checks that open the model, or refuses it. A
    // refusal (a bad `--model-dir` among them) fails the run and skips the checks that open the
    // model, but the checks that need none still run.
    let precision_refused = match resolved_precision() {
        Ok((config, auto)) => {
            println!(
                "INFO {} for the checks that open the model{}",
                config.line(),
                if config.is_exact() { " (--exact)" } else { "" }
            );
            if let Some(auto) = auto {
                println!("INFO {auto}");
            }
            false
        }
        Err(e) => {
            println!("FAIL precision: {e}");
            true
        }
    };
    println!(
        "INFO {} for the checks that open the model{}",
        launch_mode().line(),
        if launch_options().pdl {
            ""
        } else {
            " (--no-pdl)"
        }
    );
    let scratch = scratch_dir();
    let gpu = match Gpu::open(0) {
        Ok(gpu) => gpu,
        Err(e) => {
            println!("FAIL open_device: {e}");
            return ExitCode::FAILURE;
        }
    };
    let info = gpu.info();
    println!(
        "INFO device {} (compute capability {}.{}, driver CUDA {}, {} SMs, {} MiB L2, {} bytes of \
         shared memory per block with opt-in)",
        info.name,
        info.compute_capability.0,
        info.compute_capability.1,
        cuda_version(info.driver_cuda_version),
        info.sm_count,
        info.l2_bytes >> 20,
        info.max_shared_per_block_optin,
    );

    println!("INFO libcuda in use: {}", loaded_libcuda());

    let only = arg_value("--only");
    if let Some(prefix) = &only
        && !any_check_matches(prefix)
    {
        println!("FAIL only: no check matches {prefix}");
        return ExitCode::FAILURE;
    }
    let selected = |name: &str| {
        only.as_deref()
            .is_none_or(|prefix| name.starts_with(prefix))
    };
    let mut failed = precision_refused;
    // The gate runs whatever the selection: a kernel that is not registered or pinned must never
    // be hidden by `--only`.
    for (name, check) in checks::all()
        .into_iter()
        .filter(|(name, _)| selected(name) || *name == "resources_match_pins")
    {
        match check(&gpu, &scratch) {
            Ok(()) => println!("PASS {name}"),
            Err(detail) => {
                failed = true;
                println!("FAIL {name}: {detail}");
            }
        }
    }
    if precision_refused {
        println!("INFO the checks that open the model skipped: the precision was refused");
        return ExitCode::FAILURE;
    }
    match arg_value("--model-dir").filter(|_| selected(LOAD_CHECK)) {
        Some(dir) => match load_check::load_checkpoint_round_trip(&gpu, Path::new(&dir)) {
            Ok(()) => println!("PASS load_checkpoint_round_trip"),
            Err(detail) => {
                failed = true;
                println!("FAIL load_checkpoint_round_trip: {detail}");
            }
        },
        None if selected(LOAD_CHECK) => {
            println!("INFO load_checkpoint_round_trip skipped: no --model-dir given");
        }
        None => {}
    }
    // The model families' own checks (a forward pass against its float64 reference). Names are
    // printed with `family_` first, so `--only family` selects them all.
    let model_dir = arg_value("--model-dir");
    let oracle_dir = arg_value("--oracle-dir");
    let rope_reference = arg_value("--rope-reference");
    let inputs = CheckInputs {
        model_dir: model_dir.as_deref().map(Path::new),
        oracle_dir: oracle_dir.as_deref().map(Path::new),
        scratch: &scratch,
        rope_reference: rope_reference.as_deref().map(Path::new),
    };
    for (name, check) in torclm_families::self_checks() {
        let name = format!("{FAMILY_PREFIX}{name}");
        if !selected(&name) {
            continue;
        }
        match check(&gpu, &inputs) {
            Ok(CheckOutcome::Pass) => println!("PASS {name}"),
            Ok(CheckOutcome::PassWith(detail)) => println!("PASS {name}: {detail}"),
            Ok(CheckOutcome::Skip(why)) => println!("INFO {name} skipped: {why}"),
            Err(detail) => {
                failed = true;
                println!("FAIL {name}: {detail}");
            }
        }
    }
    // The FP8 checks of a real FP8 checkpoint: no NaN byte, the dequantized weights against the
    // references' hashes, the model against its dequantized copy (skipped for BF16).
    if fp8_identity::NAMES.iter().any(|n| selected(n)) {
        match &model_dir {
            Some(model) => fp8_identity::run(
                &gpu,
                Path::new(model),
                oracle_dir.as_deref().map(Path::new),
                &selected,
                &mut |name, result| match result {
                    Ok(CheckOutcome::Pass) => println!("PASS {name}"),
                    Ok(CheckOutcome::PassWith(detail)) => println!("PASS {name}: {detail}"),
                    Ok(CheckOutcome::Skip(why)) => println!("INFO {name} skipped: {why}"),
                    Err(detail) => {
                        failed = true;
                        println!("FAIL {name}: {detail}");
                    }
                },
            ),
            None => {
                for name in fp8_identity::NAMES.iter().filter(|n| selected(n)) {
                    println!("INFO {name} skipped: needs --model-dir");
                }
            }
        }
    }
    // The engine against the transformers references: M2's verdict.
    let tolerances = arg_value("--tolerances");
    if selected(ORACLE_MATCH) {
        let missing = oracle_match::missing_inputs(
            model_dir.as_deref(),
            oracle_dir.as_deref(),
            tolerances.as_deref(),
        );
        match (&model_dir, &oracle_dir, &tolerances, missing) {
            (Some(model), Some(oracles), Some(tol), None) => {
                let (model, oracles, tol) = (Path::new(model), Path::new(oracles), Path::new(tol));
                let outcome = oracle_match::check(&gpu, model, oracles, tol);
                let (line, fails) =
                    oracle_match::judged_line(ORACLE_MATCH, outcome, |r| plain(ORACLE_MATCH, r));
                failed |= fails;
                println!("{line}");
            }
            (.., why) => println!("INFO {ORACLE_MATCH} skipped: {}", why.unwrap_or_default()),
        }
    }
    // The other sets of references, beside the standard one: YaRN, and the long prompts (those
    // only when `--only` names them).
    for set in oracle_match::SETS {
        let wanted = if set.long {
            speed_selected(only.as_deref(), set.name)
        } else {
            selected(set.name)
        };
        if !wanted {
            continue;
        }
        let missing = oracle_match::missing_inputs(
            model_dir.as_deref(),
            oracle_dir.as_deref(),
            tolerances.as_deref(),
        );
        let (Some(model), Some(oracles), Some(tol), None) =
            (&model_dir, &oracle_dir, &tolerances, missing.clone())
        else {
            println!("INFO {} skipped: {}", set.name, missing.unwrap_or_default());
            continue;
        };
        let (folder, tol) = set.paths(oracles, tol, precision().is_exact(), &|p: &Path| p.exists());
        println!(
            "INFO {} references {}, tolerances {}",
            set.name,
            folder.display(),
            tol.display()
        );
        if !folder.is_dir() {
            // A set `--only` names must run: missing references are a failure, not a pass.
            let named = only
                .as_deref()
                .is_some_and(|prefix| set.name.starts_with(prefix));
            if named {
                failed = true;
                println!(
                    "FAIL {}: no reference folder {} for {}",
                    set.name,
                    folder.display(),
                    precision().line()
                );
            } else {
                println!(
                    "INFO {} skipped: no reference folder {}",
                    set.name,
                    folder.display()
                );
            }
            continue;
        }
        let result = oracle_match::check_set(
            &gpu,
            set.name,
            Path::new(model),
            &folder,
            &tol,
            set.long,
            rope_reference.as_deref().map(Path::new),
        );
        let (line, fails) =
            oracle_match::judged_line(set.name, result, |r| set.outcome(precision().is_exact(), r));
        failed |= fails;
        println!("{line}");
    }
    // The engine thread on the real model: the oracle prompts at once.
    if selected(ENGINE_SMOKE) {
        match (&model_dir, &oracle_dir) {
            (Some(model), Some(oracles)) => {
                match engine_smoke::check(Path::new(model), Path::new(oracles)) {
                    Ok(()) => println!("PASS {ENGINE_SMOKE}"),
                    Err(detail) => {
                        failed = true;
                        println!("FAIL {ENGINE_SMOKE}: {detail}");
                    }
                }
            }
            _ => println!("INFO {ENGINE_SMOKE} skipped: needs --model-dir and --oracle-dir"),
        }
    }
    // The engine equality checks E1-E8: batching, chunking, preemption and cancellation do not
    // change answers (one load, both modes).
    if engine_equality::names().any(&selected) {
        let missing = oracle_match::missing_inputs(
            model_dir.as_deref(),
            oracle_dir.as_deref(),
            tolerances.as_deref(),
        );
        match (&model_dir, &oracle_dir, &tolerances, missing) {
            (Some(model), Some(oracles), Some(tol), None) => engine_equality::run(
                &gpu,
                Path::new(model),
                Path::new(oracles),
                Path::new(tol),
                &selected,
                &mut |name, result| {
                    let (line, fails) = plain(name, &result);
                    failed |= fails;
                    println!("{line}");
                },
            ),
            (.., why) => {
                for name in engine_equality::names().filter(|name| selected(name)) {
                    println!("INFO {name} skipped: {}", why.clone().unwrap_or_default());
                }
            }
        }
    }
    // The speed receipts (decision 4): minutes long, so only when `--only` names them.
    let explicitly = |name: &str| speed_selected(only.as_deref(), name);
    if speed::names().any(explicitly) {
        match (&model_dir, &oracle_dir) {
            (Some(model), Some(oracles)) => speed::run(
                &gpu,
                Path::new(model),
                Path::new(oracles),
                &explicitly,
                &mut |name, result| match result {
                    Ok(()) => println!("PASS {name}"),
                    Err(detail) => {
                        failed = true;
                        println!("FAIL {name}: {detail}");
                    }
                },
            ),
            _ => {
                for name in speed::names().filter(|name| explicitly(name)) {
                    println!("INFO {name} skipped: needs --model-dir and --oracle-dir");
                }
            }
        }
    }
    // Information for finding a divergence, only when a transformers dump is given.
    let hidden_reference = arg_value("--hidden-reference");
    if selected(HIDDEN_REPORT) {
        match (&model_dir, &oracle_dir, &hidden_reference) {
            (Some(model), Some(oracles), Some(dump)) => {
                let run =
                    hidden::report(&gpu, Path::new(model), Path::new(oracles), Path::new(dump));
                if let Err(detail) = run {
                    failed = true;
                    println!("FAIL {HIDDEN_REPORT}: {detail}");
                }
            }
            _ if hidden_reference.is_some() => {
                failed = true;
                println!(
                    "FAIL {HIDDEN_REPORT}: --hidden-reference needs --model-dir and --oracle-dir"
                );
            }
            _ => {}
        }
    }
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

/// The check that loads a real checkpoint, which runs only with `--model-dir`.
const LOAD_CHECK: &str = "load_checkpoint_round_trip";

/// The comparison with the transformers references (`--model-dir`, `--oracle-dir`, `--tolerances`).
const ORACLE_MATCH: &str = "oracle_match";

/// The engine thread on the real model (`--model-dir`, `--oracle-dir`).
const ENGINE_SMOKE: &str = "engine_smoke";

/// The layer-by-layer report against a transformers dump (`--hidden-reference`).
const HIDDEN_REPORT: &str = "hidden_states_report";

/// What the model families' checks are named with, before their own names.
const FAMILY_PREFIX: &str = "family_";

/// Whether the check `name` that runs only on request (the speed checks, the long-prompt
/// reference sets) runs: only when `--only` gives a prefix of its name (a full run stays short).
fn speed_selected(only: Option<&str>, name: &str) -> bool {
    only.is_some_and(|prefix| name.starts_with(prefix))
}

/// True when some check's name starts with `prefix` (so `--only` selects something).
fn any_check_matches(prefix: &str) -> bool {
    let family: Vec<String> = torclm_families::self_checks()
        .iter()
        .map(|(name, _)| format!("{FAMILY_PREFIX}{name}"))
        .collect();
    let names: Vec<&str> = checks::all()
        .iter()
        .map(|(name, _)| *name)
        .chain(family.iter().map(String::as_str))
        .collect();
    names_match(prefix, &names)
}

/// True when one of `names`, or a check that needs inputs (load, oracle match and the other
/// reference sets, engine smoke, the engine equality checks, the speed checks, hidden-state
/// report), starts with `prefix`.
fn names_match(prefix: &str, names: &[&str]) -> bool {
    names
        .iter()
        .copied()
        .chain([LOAD_CHECK, ORACLE_MATCH, ENGINE_SMOKE, HIDDEN_REPORT])
        .chain(fp8_identity::NAMES)
        .chain(oracle_match::SETS.iter().map(|set| set.name))
        .any(|name| name.starts_with(prefix))
        || engine_equality::names().any(|name| name.starts_with(prefix))
        || speed::names().any(|name| name.starts_with(prefix))
}

/// Where checks put temporary files: `--scratch-dir <dir>`, else the system temporary directory.
fn scratch_dir() -> std::path::PathBuf {
    arg_value("--scratch-dir").map_or_else(std::env::temp_dir, Into::into)
}

/// True with `--cross-checkpoint-info`: the verdicts that compare with the references (the oracle
/// match, its sets, E1) may use references of another checkpoint than the model folder's, and
/// each becomes an `INFO` line that fails nothing. Refused with the checkpoint's own references;
/// refusals and the other checks block as always.
pub(crate) fn cross_checkpoint_info() -> bool {
    std::env::args()
        .skip(1)
        .any(|a| a == oracle_match::CROSS_CHECKPOINT_INFO)
}

/// True with `--cross-precision-info`: the same verdicts may use references made for another
/// `kv` or `gemm_a` than the run's (an FP8 KV cache against the BF16-cache references, say), and
/// each becomes an `INFO` line that fails nothing. Refused with the configuration's own
/// references; every other refusal and check blocks as always.
pub(crate) fn cross_precision_info() -> bool {
    std::env::args()
        .skip(1)
        .any(|a| a == oracle_match::CROSS_PRECISION_INFO)
}

/// `PASS name` or `FAIL name: detail`, and whether it fails the run.
fn plain(name: &str, result: &Result<(), String>) -> (String, bool) {
    match result {
        Ok(()) => (format!("PASS {name}"), false),
        Err(detail) => (format!("FAIL {name}: {detail}"), true),
    }
}

/// The precision configuration of the checks that open the model (the oracle verdict, the
/// engine's equality checks, the smoke and speed checks), resolved as the commands resolve it
/// ([`resolved_precision`]). `main` fails the run first when it is refused. The kernel checks
/// name their kernel themselves.
pub(crate) fn precision() -> PrecisionConfig {
    resolved_precision().map_or_else(|_| PrecisionConfig::default(), |(config, _)| *config)
}

/// `--exact`, `--kv-cache-dtype` and `--gemm-a` resolved for the weights of `--model-dir` (BF16
/// without one), once: the configuration and the line saying what `auto` chose, or the refusal.
fn resolved_precision() -> Result<&'static (PrecisionConfig, Option<String>), &'static String> {
    static RESOLVED: OnceLock<Result<(PrecisionConfig, Option<String>), String>> = OnceLock::new();
    RESOLVED
        .get_or_init(|| {
            let request = PrecisionRequest {
                exact: std::env::args().skip(1).any(|a| a == "--exact"),
                kv: arg_value("--kv-cache-dtype").map_or(Ok(KvCacheChoice::Auto), |v| v.parse())?,
                gemm_a: arg_value("--gemm-a").map_or(Ok(GemmInputChoice::Auto), |v| v.parse())?,
            };
            let weights = match arg_value("--model-dir") {
                Some(dir) => torclm_families::open(Path::new(&dir))
                    .map_err(|e| format!("--model-dir: {e}"))?
                    .weight_format(),
                None => WeightFormat::Bf16,
            };
            let config = PrecisionConfig::resolve(request, weights).map_err(|e| e.to_string())?;
            Ok((config, PrecisionConfig::auto_line(request, weights)))
        })
        .as_ref()
}

/// What the checks that open the model launch their steps with: PDL on unless `--no-pdl` (the
/// commands' switch), graphs as the commands' default.
pub(crate) fn launch_options() -> LaunchOptions {
    LaunchOptions {
        pdl: !std::env::args().skip(1).any(|a| a == "--no-pdl"),
        ..LaunchOptions::default()
    }
}

/// True with `--under-sanitizer`: the run is under compute-sanitizer, which serializes kernels, so
/// no PDL launch overlaps the one before it and the order checks' planted breaches cannot be
/// caught; they are then reported as `INFO`, and the order checks judge the bits alone.
pub(crate) fn under_sanitizer() -> bool {
    std::env::args().skip(1).any(|a| a == "--under-sanitizer")
}

/// The launch mode [`launch_options`] opens a session in (eager until graphs land).
fn launch_mode() -> LaunchMode {
    LaunchMode {
        pdl: launch_options().pdl,
        ..LaunchMode::PLAIN
    }
}

/// The value after `flag` on the command line, if the flag is there.
fn arg_value(flag: &str) -> Option<String> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == flag {
            return args.next();
        }
    }
    None
}

/// The path of the driver library this process loaded, from its memory map: which driver ran.
fn loaded_libcuda() -> String {
    std::fs::read_to_string("/proc/self/maps")
        .ok()
        .and_then(|maps| {
            maps.lines()
                .filter_map(|line| line.split_whitespace().nth(5))
                .find(|path| path.contains("libcuda.so"))
                .map(str::to_string)
        })
        .unwrap_or_else(|| "unknown".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_must_match_some_check() {
        let names = ["arena_view_round_trip", "resources_match_pins"];
        assert!(names_match("arena_", &names));
        assert!(names_match("load_", &names), "the load check counts");
        assert!(names_match("oracle", &names), "the oracle match counts");
        assert!(names_match("yarn_oracle", &names), "the YaRN set counts");
        assert!(names_match("long_oracle_30k", &names), "a long set counts");
        assert!(names_match("engine_", &names), "the engine smoke counts");
        assert!(
            names_match("hidden", &names),
            "the hidden-state report counts"
        );
        assert!(names_match("resources_match_pins", &names));
        assert!(
            names_match("fp8_model_equals", &names),
            "the FP8 model checks count"
        );
        assert!(!names_match("no_such_check", &names));
        assert!(!names_match("arena_viewx", &names));
    }

    #[test]
    fn speed_checks_run_only_when_named() {
        assert!(names_match("speed", &[]), "--only speed selects them");
        for name in speed::names() {
            assert!(name.starts_with("speed_"), "{name}");
            assert!(speed_selected(Some("speed"), name));
            assert!(!speed_selected(None, name), "a full run leaves {name} out");
        }
        assert!(speed_selected(Some("speed_decode"), "speed_decode_batch1"));
        assert!(!speed_selected(Some("speed_decode"), "speed_ttft_http"));
    }

    #[test]
    fn only_knows_the_equality_checks() {
        assert!(names_match("e1_", &[]), "--only e1_ selects E1");
        for name in engine_equality::names() {
            assert!(names_match(name, &[]), "{name} is selectable");
            assert!(
                name.starts_with('e') || name.starts_with("pdl_"),
                "--only e (or pdl_) selects {name}"
            );
        }
    }
}
