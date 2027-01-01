//! The command line the checks read besides the selection: where temporary files go, the
//! verdicts made information, how the sessions launch their steps, and the sanitizer mode.

use torclm_engine::launch::{LaunchMode, LaunchOptions};

use crate::oracle_match;

/// Where checks put temporary files: `--scratch-dir <dir>`, else the system temporary directory.
pub(crate) fn scratch_dir() -> std::path::PathBuf {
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

/// What the checks that open the model launch their steps with: graphs on unless
/// `--enforce-eager`, PDL on unless `--no-pdl` (the commands' switches).
pub(crate) fn launch_options() -> LaunchOptions {
    let given = |flag: &str| std::env::args().skip(1).any(|a| a == flag);
    LaunchOptions {
        graphs: !given("--enforce-eager"),
        pdl: !given("--no-pdl"),
        // Under compute-sanitizer its own allocations land in the graphs' measured memory.
        unchecked_graph_memory_for_test: under_sanitizer(),
        // 0.8.0 W5: the graphed EAGLE-3 chain is off in serving; the checks keep it equal to
        // the eager chain.
        draft_chain_graphs: true,
        ..LaunchOptions::default()
    }
}

/// True with `--under-sanitizer`: the run is under compute-sanitizer, which serializes kernels, so
/// no PDL launch overlaps the one before it and the order checks' planted breaches cannot be
/// caught; they are then reported as `INFO`, and the order checks judge the bits alone.
pub(crate) fn under_sanitizer() -> bool {
    std::env::args().skip(1).any(|a| a == "--under-sanitizer")
}

/// The launch mode [`launch_options`] asks a session for (a session whose capture fails runs
/// eager, and says so).
pub(crate) fn launch_mode() -> LaunchMode {
    let options = launch_options();
    LaunchMode {
        graphs: options.graphs,
        pdl: options.pdl,
        ..LaunchMode::PLAIN
    }
}

/// The EAGLE-3 checks' drafter weights: `--draft-weights fp8` (0.8.0 W6) or `bf16` (the
/// default of this binary, whatever `--speculative-config` defaults to). Any other value stops the run (exit 2) before a check runs.
pub(crate) fn draft_weights() -> torclm_model::eagle3::DraftWeights {
    use torclm_model::eagle3::DraftWeights;
    match arg_value("--draft-weights").as_deref() {
        None | Some("bf16") => DraftWeights::Bf16,
        Some("fp8") => DraftWeights::Fp8,
        Some(other) => {
            eprintln!("--draft-weights: `{other}` is not one of bf16, fp8");
            std::process::exit(2);
        }
    }
}

/// The value after `flag` on the command line, if the flag is there.
pub(crate) fn arg_value(flag: &str) -> Option<String> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == flag {
            return args.next();
        }
    }
    None
}

/// `--events-readers <n>` (0.9.0 W17): every engine core keeps an event tap with `n` draining
/// readers, so a check pass shows its lines do not move with the event stream on.
pub(crate) fn events_readers() {
    let Some(value) = arg_value("--events-readers") else {
        return;
    };
    match value.parse::<usize>() {
        Ok(n) if n <= 64 => {
            torclm_engine::tap::set_harness_readers(Some(n));
            println!("INFO events: every engine core keeps a tap with {n} readers");
        }
        _ => {
            eprintln!("--events-readers: `{value}` is not a number of readers from 0 to 64");
            std::process::exit(2);
        }
    }
}
