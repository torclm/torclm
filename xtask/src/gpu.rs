//! `cargo xtask gpu-checks --host <ssh target> [--lock <file>]... [--remote-dir <dir>]`
//!
//! Copies the working tree to the GPU machine and proves the copy is exact, then builds
//! `torclm-gpu-checks` in the toolchain image and runs it twice, both times in the image with no
//! network and no home folder: once as it is, once with `CUDA_DISABLE_PTX_JIT=1`, which proves
//! the precompiled kernels work without JIT. The `full` image holds no CUDA forward-compatibility
//! libraries, so the driver library in use is the machine's own (the NVIDIA container runtime
//! mounts it); each run prints the library path and driver version it used. Only what git does
//! not ignore is copied to the machine.
//!
//! # Everything happens under the locks
//!
//! The remote folder is shared by whoever uses the same `--remote-dir`. If the copy and its
//! verification came before the locks, a second user could sync a different tree after the first
//! user's verification and before the first user's build, and the first would build and run the
//! other's code. So the locks come first and nothing that touches the tree happens without them:
//! take the locks, prepare the folder, copy, verify, fetch, build, run, in that order, and only
//! then release.
//!
//! The copy runs on the laptop (`rsync`), the rest on the machine, so the locks are held by one
//! long-lived `ssh` session. Its remote shell reads the script from standard input: the first
//! part takes the locks, prepares the folder and prints a line saying the locks are held; the
//! laptop waits for that line, runs `rsync`, then sends the second part (verify, fetch, build,
//! run) to the same shell. The locks belong to that shell and its children, so they are held from
//! before the copy to the end of the last run, and closing the session for any reason (a failed
//! copy, a lost connection, an interrupt) ends the shell and releases them. A second invocation
//! with the same folder waits at the first lock, before it touches anything.
//!
//! The other design considered was to copy into a fresh staging folder, then under the locks move
//! it into place. It needs no long-lived session but doubles the disk use, loses the `rsync`
//! delta (the build cache in `target` must be kept across runs), and still needs the swap and
//! verification under the locks; holding the session is simpler and closes the window completely.
//! The folder has its own lock, `<remote-dir>.torclm-lock` (a sibling file outside the rsync
//! target), taken first whatever `--lock` says, so the window is closed even with no shared
//! machine lock. (The parent folder is made before that lock; harmless.) A `--remote-dir` below a
//! folder that carries the marker is refused, since the inner lock would sit inside an outer copy
//! target. The machine locks must be passed in the same order by everyone, or two runs can wait
//! for each other.
//!
//! What bounds the time the locks are held, exactly: before the copy, the remote shell waits at
//! most 15 minutes for the laptop's go line, and the laptop kills `rsync` if the session ends;
//! ssh and rsync notice a dead connection in about a minute. After the go line the locks are
//! freed when the run ends or hits its time limit: every container step runs under `timeout`
//! (fetch 20 min, build 60 min, each run 30 min), in the background with the shell waiting, so a
//! signal (the session ending delivers HUP or PIPE) interrupts the wait at once and the shell's
//! cleanup kills the containers of the run, which are named after it. A silent laptop with a
//! connection that never resets is not noticed by the machine (no pseudo-terminal, and a
//! machine-side sshd `ClientAliveInterval`, a host setting not in this repository, would shorten
//! that case); the time limits are the bound. Each concurrent user should still pass their own
//! `--remote-dir`; an older checkout copies outside the locks.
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

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, ExitCode, Stdio};
use std::sync::mpsc;
use std::thread;

use sha2::{Digest, Sha256};

/// File that marks a remote folder as one this task may wipe and refill.
pub const MARKER: &str = ".torclm-sync";

/// The line the laptop sends first in the second part of the session. The first part ends by
/// waiting for it, for at most [`GO_TIMEOUT_SECONDS`]: a laptop that goes silent (lid closed, lost
/// Wi-Fi without a TCP reset) must not hold the locks for hours.
pub const GO: &str = "gpu-checks: go";

/// How long the machine waits for [`GO`] while holding the locks: far more than a copy takes.
pub const GO_TIMEOUT_SECONDS: u32 = 900;

/// Time limits, in seconds, of the steps that run in containers on the machine, with the locks
/// held. Generous against real durations (a cold fetch or build takes minutes, a run seconds), but
/// finite, so a hung step cannot hold the GPU and the locks forever.
pub const FETCH_LIMIT: u32 = 1200;
/// See [`FETCH_LIMIT`]: a cold build of the checks.
pub const BUILD_LIMIT: u32 = 3600;
/// See [`FETCH_LIMIT`]: one pass of the checks (model load included).
pub const RUN_LIMIT: u32 = 1800;

/// ssh options for the session and for rsync's ssh: no prompts, and a dead connection is noticed
/// (and the remote shell ended, releasing the locks) after about a minute.
const SSH_OPTIONS: [&str; 6] = [
    "-o",
    "BatchMode=yes",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=4",
];

/// The line the machine prints once it holds every lock and has prepared the folder: the laptop
/// starts the copy only after reading it.
pub const LOCKS_HELD: &str = "gpu-checks: locks held";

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

/// The first part of the session, run before the copy: take the folder's own lock, then every
/// machine lock, then prepare the folder (see [`prepare_script`]), print [`LOCKS_HELD`] and wait
/// for [`GO`].
///
/// The folder lock (`<remote-dir>.torclm-lock`, a sibling file outside the rsync target, descriptor
/// 7) is always taken, first and whatever `--lock` says, so two runs on one folder take turns even
/// if no machine lock is given. The machine locks use descriptors from 8 up, each locked in the
/// order given, opened for append so a lock file is never truncated. Every user must pass the
/// machine locks in the same order, or two runs can wait for each other.
pub fn lock_script(options: &Options) -> String {
    let mut script = String::from("set -euo pipefail\n");
    script += &format!("d={}\n", quote(&options.remote_dir));
    script += "echo 'gpu-checks: waiting for the locks'\n";
    // Before anything is made: a folder below another one that carries the marker would put its
    // lock inside that folder's copy target, where `rsync --delete` can remove it.
    script += &format!(
        "p=\"$d\"\n\
         while p=\"$(dirname -- \"$p\")\"; [ \"$p\" != . ] && [ \"$p\" != / ]; do\n\
         \x20 if [ -e \"$p/{MARKER}\" ]; then echo \"gpu-checks: $p holds a {MARKER} marker, so it is itself a synced folder; the remote folder must not be inside it\" >&2; exit 3; fi\n\
         done\n"
    );
    script += "mkdir -p \"$(dirname -- \"$d\")\"\n";
    script += "exec 7>>\"$d.torclm-lock\"\nflock 7\n";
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
    script += &prepare_script(options);
    script += &format!("echo '{LOCKS_HELD}'\n");
    script += &format!(
        "IFS= read -r -t {GO_TIMEOUT_SECONDS} go && [ \"$go\" = '{GO}' ] || \
         {{ echo 'gpu-checks: no go from the laptop' >&2; exit 1; }}\n"
    );
    script
}

/// Shell definitions for the second part: the run's name, its cleanup and the `step` function.
///
/// Every container is named after the run and killed when the shell ends for any reason, so a dead
/// laptop cannot leave a GPU container running after the locks are released. `step <name> <limit>
/// <command>...` runs the command under `timeout` in the background and waits for it: bash runs
/// traps only between foreground commands, but a trapped signal interrupts `wait` at once. A
/// timeout is reported as such and its status returned.
pub fn prelude() -> String {
    r#"run_id="torclm-gpu-checks-$$-$(date +%s)"
manifest="$(mktemp)"
cleanup() { rm -f "$manifest"; kill $(jobs -p) 2>/dev/null || true; docker ps -q 2>/dev/null --filter "name=^$run_id-" | xargs -r docker kill >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 129' HUP PIPE INT TERM
step() {
  local name="$1" limit="$2" rc=0
  shift 2
  timeout -k 30 "$limit" "$@" &
  wait $! || rc=$?
  if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then echo "gpu-checks: $name timed out after $limit s" >&2; fi
  return "$rc"
}
"#
    .to_string()
}

/// The second part of the session, sent after the copy while the locks are still held: verify the
/// copy, fetch, build, run twice in the image.
pub fn remote_script(options: &Options, manifest: &Manifest) -> String {
    let mut script = String::from("set -euo pipefail\n");
    script += &format!("cd {}\n", quote(&options.remote_dir));
    // The copy must be exactly what the laptop listed, before anything is built or run.
    script += &prelude();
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
    // Fetch with the network and no GPU; build with neither.
    script += &format!(
        "step fetch {FETCH_LIMIT} toolchain/run.sh --name \"$run_id-fetch\" cargo fetch --locked\n\
         step build {BUILD_LIMIT} toolchain/run.sh --name \"$run_id-build\" --no-network \
         env CARGO_NET_OFFLINE=true cargo oxide build --arch sm_121a --materialize-cubin -- \
         --release --locked -p torclm-gpu-checks\n"
    );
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
        "step run {RUN_LIMIT} toolchain/run.sh --gpu --name \"$run_id-run\" --no-network {mounts}\
         target/release/torclm-gpu-checks --scratch-dir target{model} || status=1\n"
    );
    script += "echo '== in the toolchain image, no network, PTX JIT disabled =='\n";
    script += &format!(
        "step run-without-jit {RUN_LIMIT} toolchain/run.sh --gpu --name \"$run_id-nojit\" \
         --no-network {mounts}env CUDA_DISABLE_PTX_JIT=1 \
         target/release/torclm-gpu-checks --scratch-dir target{model} || status=1\n"
    );
    script += &format!(
        "echo 'receipt: tree manifest sha256 {} ({} files)'\n",
        manifest.digest, manifest.files
    );
    script += "exit $status\n";
    script
}

/// Ends the session early: closing its stdin ends the remote shell, which releases the locks.
fn abort(
    stdin: std::process::ChildStdin,
    mut child: std::process::Child,
    reader: thread::JoinHandle<()>,
    message: &str,
) -> ExitCode {
    drop(stdin);
    let _ = child.wait();
    let _ = reader.join();
    eprintln!("gpu-checks: {message}");
    ExitCode::FAILURE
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
    session(&options, &manifest, root, "ssh", "rsync")
}

/// The whole session with the machine, using the given `ssh` and `rsync` programs (the tests pass
/// fakes): one ssh session holds the locks from before the copy to the end of the last run (see
/// the module documentation). Its shell reads the script from stdin, in two parts.
pub fn session(
    options: &Options,
    manifest: &Manifest,
    root: &Path,
    ssh: &str,
    rsync: &str,
) -> ExitCode {
    let child = Command::new(ssh)
        .args(SSH_OPTIONS)
        .args(["--", &options.host, "bash", "-s"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn();
    let Ok(mut child) = child else {
        eprintln!("gpu-checks: cannot start ssh");
        return ExitCode::FAILURE;
    };
    let (Some(mut stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
        eprintln!("gpu-checks: cannot talk to ssh");
        return ExitCode::FAILURE;
    };
    // Show the machine's output as it comes, and tell the main thread when the locks are held.
    let (held_tx, held_rx) = mpsc::channel();
    let reader = thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            println!("{line}");
            if line == LOCKS_HELD {
                let _ = held_tx.send(());
            }
        }
    });
    let sent = stdin
        .write_all(lock_script(options).as_bytes())
        .and_then(|()| stdin.flush());
    if sent.is_err() || held_rx.recv().is_err() {
        return abort(
            stdin,
            child,
            reader,
            "the locks could not be taken or the remote folder could not be prepared",
        );
    }
    // The destination is passed as is, not quoted: rsync 3.2.4 and later escape remote arguments
    // themselves, and a quoted name would become a folder whose name holds the quotes. The folder
    // name is limited to characters that need no quoting anyway.
    let source = format!("{}/", root.display());
    let destination = format!("{}:{}/", options.host, options.remote_dir);
    let copy = Command::new(rsync)
        // A stalled copy ends instead of holding the locks.
        .args([
            "-a",
            "--delete",
            "--timeout=120",
            "-e",
            &format!("ssh {}", SSH_OPTIONS.join(" ")),
        ])
        // The marker is not in the source, so --delete would remove it: protect it.
        .arg(format!("--filter=P /{MARKER}"))
        // What git ignores (build output, local files, anything private) stays here.
        .args(["--exclude", "/target", "--exclude", "/.git"])
        .arg("--filter=:- .gitignore")
        .args([&source, &destination])
        .spawn();
    let Ok(mut copy) = copy else {
        return abort(stdin, child, reader, "cannot start rsync");
    };
    // If the session ends during the copy (the machine gave up waiting, or the connection died),
    // the locks are gone: stop writing at once.
    let synced = loop {
        match copy.try_wait() {
            Ok(Some(status)) => break status.success(),
            Ok(None) => {}
            Err(_) => break false,
        }
        if matches!(child.try_wait(), Ok(Some(_))) {
            let _ = copy.kill();
            let _ = copy.wait();
            return abort(
                stdin,
                child,
                reader,
                "the session ended during the copy, so rsync was stopped",
            );
        }
        thread::sleep(std::time::Duration::from_millis(100));
    };
    if !synced {
        return abort(stdin, child, reader, "rsync to the GPU machine failed");
    }
    let sent = stdin
        .write_all(format!("{GO}\n{}", remote_script(options, manifest)).as_bytes())
        .and_then(|()| stdin.flush());
    if sent.is_err() {
        return abort(stdin, child, reader, "ssh closed before reading the script");
    }
    drop(stdin);
    let ok = matches!(child.wait(), Ok(status) if status.success());
    let _ = reader.join();
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
