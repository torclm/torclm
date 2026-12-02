//! `cargo xtask rules`: check the repository's structural rules.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn main() -> ExitCode {
    let task = std::env::args().nth(1);
    match task.as_deref() {
        Some("rules") => run_rules(),
        _ => {
            eprintln!("usage: cargo xtask rules");
            ExitCode::from(2)
        }
    }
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
