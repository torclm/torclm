//! `cargo xtask rules` checks the repository's structural rules; `cargo xtask gpu-checks` runs
//! the GPU checks on the GPU machine; `cargo xtask oracle-tolerances` derives the oracle tolerances,
//! `oracle-sensitivity` classes each prompt's sensitivity, `oracle-quality` measures a quantized
//! checkpoint against the BF16 model (or two against each other) and `oracle-ablation` names the
//! W8A8 fallback projection.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("rules") => run_rules(),
        Some("gpu-checks") => run_gpu_checks(&args[1..]),
        Some("oracle-tolerances") => xtask::tolerances::run(&args[1..]),
        Some("oracle-sensitivity") => xtask::sensitivity::run(&args[1..]),
        Some("oracle-quality") => xtask::quality::run(&args[1..]),
        Some("oracle-ablation") => xtask::ablation::run(&args[1..]),
        _ => {
            eprintln!(
                "usage: cargo xtask rules | gpu-checks --host <ssh target> [...] | \
                 oracle-tolerances --reference <dir> --second <dir> [--third <dir>] --out <file> | \
                 oracle-sensitivity --reference <dir> --nudged <dir> [--nudged <dir>] [--third <dir>] --tolerances <file> --out <file> | \
                 oracle-quality --reference <dir> --candidate <dir> [--baseline <dir>] --out <file> | \
                 oracle-ablation --all-fp8 <file> --kept <file> ... --out <file>"
            );
            ExitCode::from(2)
        }
    }
}

fn run_gpu_checks(args: &[String]) -> ExitCode {
    let Some(root) = workspace_root() else {
        eprintln!("xtask: no workspace root found above the current directory");
        return ExitCode::from(2);
    };
    xtask::gpu::run(&root, args)
}

fn run_rules() -> ExitCode {
    let Some(root) = workspace_root() else {
        eprintln!("xtask: no workspace root found above the current directory");
        return ExitCode::from(2);
    };
    let violations = xtask::rules::check(&root);
    for v in &violations {
        println!("{}:{}: {}: {}", v.path.display(), v.line, v.rule, v.detail);
    }
    if violations.is_empty() {
        println!("rules: ok");
        ExitCode::SUCCESS
    } else {
        eprintln!("rules: {} violation(s)", violations.len());
        ExitCode::FAILURE
    }
}

/// The nearest ancestor of the current directory whose `Cargo.toml` declares a workspace.
fn workspace_root() -> Option<PathBuf> {
    let cwd = std::env::current_dir().ok()?;
    cwd.ancestors()
        .find(|dir| is_workspace(dir))
        .map(Path::to_path_buf)
}

fn is_workspace(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("Cargo.toml"))
        .is_ok_and(|t| t.lines().any(|l| l.trim() == "[workspace]"))
}
