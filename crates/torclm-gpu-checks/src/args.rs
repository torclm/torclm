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
pub(crate) fn launch_mode() -> LaunchMode {
    LaunchMode {
        pdl: launch_options().pdl,
        ..LaunchMode::PLAIN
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
