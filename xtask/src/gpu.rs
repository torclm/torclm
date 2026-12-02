//! `cargo xtask gpu-checks --host <ssh target> [--lock <file>]... [--remote-dir <dir>]`
//!
//! Copies the working tree to the GPU machine and proves the copy is exact, then, in one ssh
//! session, takes the given lock files, builds `torclm-gpu-checks` in the toolchain image and runs
//! it twice, both times in the image with no network and no home folder: once as it is, once with
//! `CUDA_DISABLE_PTX_JIT=1`, which proves the precompiled kernels work without JIT. The `full`
//! image holds no CUDA forward-compatibility libraries, so the driver library in use is the
//! machine's own (the NVIDIA container runtime mounts it); each run prints the library path and
//! driver version it used. Only what git does not ignore is copied to the machine.
//!
//! The copy is verified. Before anything runs, the laptop lists every file it sends as
//! `sha256  path` (the manifest), the machine checks each file against that list with
//! `sha256sum -c` and aborts on any difference, and the manifest's own digest is printed as the
//! receipt of what ran. The remote folder is wiped and refilled by `rsync --delete`, so it must be
//! empty or carry the marker file `.torclm-sync` that an earlier sync wrote; any other folder is
//! refused.
//!
//! The machine comes from `--host` (write `--host "$TORCLM_GPU_HOST"`): the repository never
//! names it and xtask reads no environment variable. Pass one `--lock` per lock file the machine
//! asks you to hold during GPU work; a path starting with `~/` is relative to the remote home.

use std::io::Write;
use std::path::Path;
use std::process::{Command, ExitCode, Stdio};

use sha2::{Digest, Sha256};

/// File that marks a remote folder as one this task may wipe and refill.
pub const MARKER: &str = ".torclm-sync";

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
}

const USAGE: &str = "usage: cargo xtask gpu-checks --host <ssh target> [--lock <file>]... [--remote-dir <dir>] \
     [--mount-ro <dir>]... [--model-dir <dir>] [--only <prefix>]";

/// Parses the arguments after `gpu-checks`.
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut host = None;
    let mut locks = Vec::new();
    let mut remote_dir = "torclm".to_string();
    let mut mounts = Vec::new();
    let mut model_dir = None;
    let mut only = None;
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
    })
}

/// `--remote-dir` is wiped and refilled by `rsync --delete`, so it must be a plain relative path
/// below the remote home: letters, digits, `.`, `_`, `-` and `/` only (rsync and the shell then
/// read it the same way), no empty name, `.`, `..`, absolute path or leading `-`.
fn check_remote_dir(dir: &str) -> Result<(), String> {
    let plain = !dir.is_empty()
        && !dir.starts_with(['/', '-'])
        && dir
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '/'))
        && dir.split('/').all(|part| !matches!(part, "" | "." | ".."));
    if plain {
        Ok(())
    } else {
        Err(format!(
            "--remote-dir must be a plain relative path such as `torclm` (letters, digits, `.`, `_`, `-`, `/`), not `{dir}`"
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

/// What the laptop sends: every file as `sha256  path`, sorted, and the digest of that list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    /// One `sha256  path` line per file, in the format `sha256sum -c` reads.
    pub text: String,
    /// Number of files listed.
    pub files: usize,
    /// SHA-256 of `text`: the receipt of exactly which tree was sent.
    pub digest: String,
}

/// Lists the files git would keep (tracked or not ignored) under `root` and hashes them.
pub fn build_manifest(root: &Path) -> Result<Manifest, String> {
    let listed = Command::new("git")
        .arg("-C")
        .arg(root)
        .args([
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ])
        .output()
        .map_err(|e| format!("cannot run git: {e}"))?;
    if !listed.status.success() {
        return Err("git ls-files failed".into());
    }
    let mut paths: Vec<String> = listed
        .stdout
        .split(|b| *b == 0)
        .filter(|p| !p.is_empty())
        .map(|p| String::from_utf8(p.to_vec()).map_err(|_| "a file name is not UTF-8".to_string()))
        .collect::<Result<_, _>>()?;
    paths.sort();
    paths.dedup();
    let mut text = String::new();
    let mut files = 0;
    for path in paths {
        if path.contains(['\n', '\r', '\\']) {
            return Err(format!(
                "file name `{}` has a newline, carriage return or backslash, which a manifest cannot carry",
                path.escape_debug()
            ));
        }
        let full = root.join(&path);
        match std::fs::symlink_metadata(&full) {
            // Tracked but deleted in the working tree: not sent.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("cannot read `{path}`: {e}")),
            Ok(meta) if !meta.is_file() => {
                return Err(format!(
                    "`{path}` is not a regular file (a link or a folder): the verified copy sends regular files only"
                ));
            }
            Ok(_) => {}
        }
        let mut file =
            std::fs::File::open(&full).map_err(|e| format!("cannot read `{path}`: {e}"))?;
        let mut hasher = Sha256::new();
        std::io::copy(&mut file, &mut hasher).map_err(|e| format!("cannot read `{path}`: {e}"))?;
        text += &format!("{:x}  {path}\n", hasher.finalize());
        files += 1;
    }
    let digest = format!("{:x}", Sha256::digest(text.as_bytes()));
    Ok(Manifest {
        text,
        files,
        digest,
    })
}

/// The script that runs on the machine before the copy: refuse a folder that is not ours, make it
/// and mark it. Exit code 3 means refused.
pub fn prepare_script(options: &Options) -> String {
    let marker = MARKER;
    format!(
        "set -eu\n\
         d={dir}\n\
         if [ -e \"$d\" ]; then\n\
         \x20 if [ ! -d \"$d\" ]; then echo \"gpu-checks: the remote path exists and is not a folder\" >&2; exit 3; fi\n\
         \x20 if [ ! -f \"$d/{marker}\" ] && [ -n \"$(ls -A \"$d\")\" ]; then\n\
         \x20   echo \"gpu-checks: the remote folder exists, is not empty and has no {marker} marker, so it is not wiped\" >&2\n\
         \x20   exit 3\n\
         \x20 fi\n\
         fi\n\
         mkdir -p \"$d\"\n\
         touch \"$d/{marker}\"\n",
        dir = quote(&options.remote_dir)
    )
}

/// The shell script the machine runs: verify the copy, lock, build, run in the image, run on the
/// host driver.
pub fn remote_script(options: &Options, manifest: &Manifest) -> String {
    let mut script = String::from("set -euo pipefail\n");
    script += &format!("cd {}\n", quote(&options.remote_dir));
    // The copy must be exactly what the laptop listed, before anything is locked or run.
    script += "manifest=\"$(mktemp)\"\ntrap 'rm -f \"$manifest\"' EXIT\n";
    script += &format!(
        "cat > \"$manifest\" <<'TORCLM_MANIFEST'\n{}TORCLM_MANIFEST\n",
        manifest.text
    );
    script += &format!(
        "if [ \"$(sha256sum < \"$manifest\" | cut -d' ' -f1)\" != '{}' ]; then \
         echo 'gpu-checks: the manifest arrived changed' >&2; exit 1; fi\n",
        manifest.digest
    );
    script += "sha256sum --strict --quiet -c \"$manifest\" || { echo 'gpu-checks: the copy on the machine differs from the sent tree' >&2; exit 1; }\n";
    script += &format!(
        "echo 'sync verified: {} files, manifest sha256 {}'\n",
        manifest.files, manifest.digest
    );
    // One file descriptor per lock file, from 8 up, each locked in the order given. Opened for
    // append: a lock file is never truncated.
    if !options.locks.is_empty() {
        let opens: Vec<String> = options
            .locks
            .iter()
            .enumerate()
            .map(|(i, lock)| format!("{}>>{}", 8 + i, quote(lock)))
            .collect();
        script += &format!("exec {}\n", opens.join(" "));
        for i in 0..options.locks.len() {
            script += &format!("flock {}\n", 8 + i);
        }
    }
    // Fetch with the network and no GPU; build with neither.
    script += "toolchain/run.sh cargo fetch --locked\n";
    script += "toolchain/run.sh --no-network env CARGO_NET_OFFLINE=true cargo oxide build \
               --arch sm_121a --materialize-cubin -- --release --locked -p torclm-gpu-checks\n";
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
    let model = match &options.only {
        Some(prefix) => format!("{model} --only {}", quote(prefix)),
        None => model,
    };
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
    script += &format!(
        "echo 'receipt: tree manifest sha256 {} ({} files)'\n",
        manifest.digest, manifest.files
    );
    script += "exit $status\n";
    script
}

/// Runs `script` on the machine with `bash -s`; true when it succeeded.
fn ssh_script(host: &str, script: &str) -> bool {
    let child = Command::new("ssh")
        .args(["-o", "BatchMode=yes", "--", host, "bash", "-s"])
        .stdin(Stdio::piped())
        .spawn();
    let Ok(mut child) = child else {
        eprintln!("gpu-checks: cannot start ssh");
        return false;
    };
    if let Some(mut stdin) = child.stdin.take()
        && stdin.write_all(script.as_bytes()).is_err()
    {
        eprintln!("gpu-checks: ssh closed before reading the script");
    }
    matches!(child.wait(), Ok(status) if status.success())
}

/// Runs the task; returns the exit code of the checks.
pub fn run(root: &Path, args: &[String]) -> ExitCode {
    let options = match parse_args(args) {
        Ok(o) => o,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::from(2);
        }
    };
    let manifest = match build_manifest(root) {
        Ok(m) => m,
        Err(message) => {
            eprintln!("gpu-checks: {message}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "gpu-checks: sending {} files, manifest sha256 {}",
        manifest.files, manifest.digest
    );
    if !ssh_script(&options.host, &prepare_script(&options)) {
        eprintln!("gpu-checks: the remote folder could not be prepared");
        return ExitCode::FAILURE;
    }
    // The destination is passed as is, not quoted: rsync 3.2.4 and later escape remote arguments
    // themselves, and a quoted name would become a folder whose name holds the quotes. The folder
    // name is limited to characters that need no quoting anyway.
    let source = format!("{}/", root.display());
    let destination = format!("{}:{}/", options.host, options.remote_dir);
    let synced = Command::new("rsync")
        .args(["-a", "--delete", "-e", "ssh -o BatchMode=yes"])
        // The marker is not in the source, so --delete would remove it: protect it.
        .arg(format!("--filter=P /{MARKER}"))
        // What git ignores (build output, local files, anything private) stays here.
        .args(["--exclude", "/target", "--exclude", "/.git"])
        .arg("--filter=:- .gitignore")
        .args([&source, &destination])
        .status();
    if !matches!(synced, Ok(s) if s.success()) {
        eprintln!("gpu-checks: rsync to the GPU machine failed");
        return ExitCode::FAILURE;
    }
    if ssh_script(&options.host, &remote_script(&options, &manifest)) {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
