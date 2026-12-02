//! `cargo xtask gpu-checks --host <ssh target> [--lock <file>]... [--remote-dir <dir>]`
//!
//! Copies the working tree to the GPU machine, then, in one ssh session, takes the given lock
//! files, builds `torclm-gpu-checks` in the toolchain image and runs it twice, both times in the
//! image with no network and no home folder: once as it is, once with `CUDA_DISABLE_PTX_JIT=1`,
//! which proves the precompiled kernels work without JIT. The `full` image holds no CUDA
//! forward-compatibility libraries, so the driver library in use is the machine's own (the NVIDIA
//! container runtime mounts it); each run prints the library path and driver version it used.
//! Only what git does not ignore is copied to the machine.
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
    /// Folders on the machine to make visible, read-only, at the same path inside the container
    /// (`--mount-ro`, repeatable): for example the folder holding a model.
    pub mounts: Vec<String>,
    /// Checkpoint folder on the machine for the load check (`--model-dir`); it must be inside a
    /// mounted folder. Without it the load check is skipped.
    pub model_dir: Option<String>,
}

const USAGE: &str = "usage: cargo xtask gpu-checks --host <ssh target> [--lock <file>]... [--remote-dir <dir>] \
     [--mount-ro <dir>]... [--model-dir <dir>]";

/// Parses the arguments after `gpu-checks`.
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut host = None;
    let mut locks = Vec::new();
    let mut remote_dir = "torclm".to_string();
    let mut mounts = Vec::new();
    let mut model_dir = None;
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
        check_model_dir(dir, &mounts)?;
    }
    Ok(Options {
        host,
        locks,
        remote_dir,
        mounts,
        model_dir,
    })
}

/// `--remote-dir` is wiped and refilled by `rsync --delete`, so it must be a plain relative path
/// below the remote home: no empty name, `.`, `..`, absolute path or `~`.
fn check_remote_dir(dir: &str) -> Result<(), String> {
    let plain = !dir.is_empty()
        && !dir.starts_with(['/', '~', '-'])
        && dir.split('/').all(|part| !matches!(part, "" | "." | ".."));
    if plain {
        Ok(())
    } else {
        Err(format!(
            "--remote-dir must be a plain relative path such as `torclm`, not `{dir}`"
        ))
    }
}

/// A mount or model folder is an absolute path (or `~/` below the remote home) that
/// `docker --mount` and the shell read as one plain path: no `:` or `,`, no empty, `.` or `..`
/// component, so it cannot name the root, the home folder or one of its parents.
fn check_folder(flag: &str, dir: &str) -> Result<(), String> {
    let rest = dir.strip_prefix("~/").or_else(|| dir.strip_prefix('/'));
    let plain =
        rest.is_some_and(|rest| rest.split('/').all(|part| !matches!(part, "" | "." | "..")));
    if plain && !dir.contains([':', ',']) {
        Ok(())
    } else {
        Err(format!(
            "{flag} must be a plain absolute folder (or `~/` below the remote home) without `:`, `,`, `.` or `..`, not `{dir}`"
        ))
    }
}

/// The model folder must be a mounted folder or inside one (compared as written).
fn check_model_dir(model_dir: &str, mounts: &[String]) -> Result<(), String> {
    check_folder("--model-dir", model_dir)?;
    let inside = mounts.iter().any(|m| {
        model_dir == m
            || model_dir
                .strip_prefix(m.as_str())
                .is_some_and(|r| r.starts_with('/'))
    });
    if inside {
        Ok(())
    } else {
        Err(format!(
            "--model-dir `{model_dir}` must be inside a folder given with --mount-ro, or the container cannot see it"
        ))
    }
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
    // Both passes run whatever happens to the first, and the script fails if either does.
    script += "status=0\n";
    let mounts: String = options
        .mounts
        .iter()
        .map(|m| format!("--mount-ro {} ", quote(m)))
        .collect();
    let model = options
        .model_dir
        .as_ref()
        .map_or(String::new(), |d| format!(" --model-dir {}", quote(d)));
    script += "echo '== in the toolchain image, no network =='\n";
    script += &format!(
        "toolchain/run.sh --gpu --no-network {mounts}target/release/torclm-gpu-checks \
         --scratch-dir target{model} || status=1\n"
    );
    script += "echo '== in the toolchain image, no network, PTX JIT disabled =='\n";
    script += &format!(
        "toolchain/run.sh --gpu --no-network {mounts}env CUDA_DISABLE_PTX_JIT=1 \
         target/release/torclm-gpu-checks --scratch-dir target{model} || status=1\n"
    );
    script += "exit $status\n";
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
    let destination = format!("{}:{}/", options.host, quote(&options.remote_dir));
    // The macOS rsync has no `--mkpath`, so the directory is made first.
    let made = Command::new("ssh")
        .args(["-o", "BatchMode=yes", "--", &options.host, "mkdir", "-p"])
        .arg(quote(&options.remote_dir))
        .status();
    if !matches!(made, Ok(s) if s.success()) {
        eprintln!("gpu-checks: cannot reach the GPU machine over ssh");
        return ExitCode::FAILURE;
    }
    let synced = Command::new("rsync")
        .args(["-a", "--delete"])
        // What git ignores (build output, local files, anything private) stays here.
        .args(["--exclude", "/target", "--exclude", "/.git"])
        .arg("--filter=:- .gitignore")
        .args([&source, &destination])
        .status();
    if !matches!(synced, Ok(s) if s.success()) {
        eprintln!("gpu-checks: rsync to the GPU machine failed");
        return ExitCode::FAILURE;
    }

    let child = Command::new("ssh")
        .args(["-o", "BatchMode=yes", "--", &options.host, "bash", "-s"])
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
