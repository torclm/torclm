//! `cargo xtask gpu-checks --host <ssh target> [--lock <file>]... [--remote-dir <dir>]`
//!
//! Copies the working tree to the GPU machine, then, in one ssh session, takes the given lock
//! files, builds `torclm-gpu-checks` in the toolchain image and runs it twice: inside the image
//! (`toolchain/run.sh --gpu`) and on the machine's own driver with PTX JIT disabled, which is the
//! run that proves the precompiled kernels work on the stock driver.
//!
//! The machine comes from `--host` (write `--host "$TORCLM_GPU_HOST"`): the repository never
//! names it and xtask reads no environment variable. Pass one `--lock` per lock file the machine
//! asks you to hold during GPU work; a path starting with `~/` is relative to the remote home.

use std::io::Write;
use std::process::{Command, ExitCode, Stdio};

/// The command line, parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Options {
    /// ssh target, for example `user@machine`.
    pub host: String,
    /// Lock files to hold (with `flock`) for the whole run, taken in this order.
    pub locks: Vec<String>,
    /// Directory on the machine that receives the tree, relative to its home.
    pub remote_dir: String,
}

const USAGE: &str =
    "usage: cargo xtask gpu-checks --host <ssh target> [--lock <file>]... [--remote-dir <dir>]";

/// Parses the arguments after `gpu-checks`.
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut host = None;
    let mut locks = Vec::new();
    let mut remote_dir = "torclm".to_string();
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
            other => return Err(format!("unknown argument `{other}`\n{USAGE}")),
        }
    }
    let host = host.ok_or_else(|| format!("--host is required\n{USAGE}"))?;
    Ok(Options {
        host,
        locks,
        remote_dir,
    })
}

/// Quotes `path` for the remote shell; a leading `~/` becomes `"$HOME"/`.
fn quote(path: &str) -> String {
    let single = |s: &str| format!("'{}'", s.replace('\'', r"'\''"));
    match path.strip_prefix("~/") {
        Some(rest) => format!("\"$HOME\"/{}", single(rest)),
        None => single(path),
    }
}

/// The shell script the machine runs: lock, build, run in the image, run on the host driver.
pub fn remote_script(options: &Options) -> String {
    let mut script = String::from("set -euo pipefail\n");
    script += &format!("cd {}\n", quote(&options.remote_dir));
    // One file descriptor per lock file, from 8 up, each locked in the order given.
    if !options.locks.is_empty() {
        let opens: Vec<String> = options
            .locks
            .iter()
            .enumerate()
            .map(|(i, lock)| format!("{}>{}", 8 + i, quote(lock)))
            .collect();
        script += &format!("exec {}\n", opens.join(" "));
        for i in 0..options.locks.len() {
            script += &format!("flock {}\n", 8 + i);
        }
    }
    script += "toolchain/run.sh --gpu cargo oxide build --arch sm_121a --materialize-cubin \
               -- --release -p torclm-gpu-checks\n";
    script += "echo '== in the toolchain image =='\n";
    script += "toolchain/run.sh --gpu target/release/torclm-gpu-checks --scratch-dir target\n";
    script += "echo '== on the host driver, PTX JIT disabled =='\n";
    script += "CUDA_DISABLE_PTX_JIT=1 target/release/torclm-gpu-checks --scratch-dir target\n";
    script
}

/// Runs the task; returns the exit code of the checks.
pub fn run(root: &std::path::Path, args: &[String]) -> ExitCode {
    let options = match parse_args(args) {
        Ok(o) => o,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::from(2);
        }
    };
    let source = format!("{}/", root.display());
    let destination = format!("{}:{}/", options.host, options.remote_dir);
    // The macOS rsync has no `--mkpath`, so the directory is made first.
    let made = Command::new("ssh")
        .args(["-o", "BatchMode=yes", &options.host, "mkdir", "-p"])
        .arg(quote(&options.remote_dir))
        .status();
    if !matches!(made, Ok(s) if s.success()) {
        eprintln!("gpu-checks: cannot reach the GPU machine over ssh");
        return ExitCode::FAILURE;
    }
    let synced = Command::new("rsync")
        .args(["-a", "--delete"])
        .args([
            "--exclude",
            "target",
            "--exclude",
            ".git",
            "--exclude",
            ".superpowers",
        ])
        .args([&source, &destination])
        .status();
    if !matches!(synced, Ok(s) if s.success()) {
        eprintln!("gpu-checks: rsync to the GPU machine failed");
        return ExitCode::FAILURE;
    }

    let child = Command::new("ssh")
        .args(["-o", "BatchMode=yes", &options.host, "bash", "-s"])
        .stdin(Stdio::piped())
        .spawn();
    let Ok(mut child) = child else {
        eprintln!("gpu-checks: cannot start ssh");
        return ExitCode::FAILURE;
    };
    let script = remote_script(&options);
    if let Some(mut stdin) = child.stdin.take()
        && stdin.write_all(script.as_bytes()).is_err()
    {
        eprintln!("gpu-checks: ssh closed before reading the script");
    }
    match child.wait() {
        Ok(status) if status.success() => ExitCode::SUCCESS,
        _ => ExitCode::FAILURE,
    }
}
