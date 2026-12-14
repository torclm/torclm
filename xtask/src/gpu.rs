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
//! What bounds the time the locks are held, exactly. The session is `ssh ... bash -s` without a
//! terminal, so a dropped connection sends the remote shell no HUP, and a PIPE only at its next
//! write. A watchdog in the shell therefore looks every 5 seconds whether the sshd session that
//! started it is still there, and ends the shell when it is not. Before the copy, the shell also
//! gives up if the laptop sends no go line within 15 minutes, and the laptop stops `rsync` (it
//! polls every 0.1 s) when the session ends; ssh and rsync notice a dead connection in about a
//! minute. After the go line, every container step runs under `timeout` (fetch 20 min, build 60
//! min, each run 30 min), in the background with the shell waiting, so a signal interrupts the
//! wait at once. The shell's cleanup then kills the run's containers, which are named after it,
//! and the locks are freed. A step that fails or times out also has its own container killed
//! before the next step starts (stopping the `docker` client does not stop the container; the
//! container runs with `--init` so a TERM reaches the program). So: an ended session is detected
//! within about 5 seconds by the watchdog (or at the next write), the run's containers are killed
//! and the locks are freed; a session that is alive but silent is bounded only by the time
//! limits (a machine-side sshd `ClientAliveInterval`, a host setting outside this repository,
//! would shorten that). Each concurrent user should still pass their own `--remote-dir`; an
//! older checkout copies outside the locks.
//!
//! The copy is verified. Before anything runs, the laptop lists every file it sends as
//! `sha256  path` (the manifest), the machine checks each file against that list with
//! `sha256sum -c` and aborts on any difference, and the manifest's own digest is printed as the
//! receipt of what ran. Files are compared by content and copied without their times (`rsync
//! -rlpD --checksum`), so a changed file is always newer than the remote build and cargo
//! rebuilds it: the receipt never names a tree that did not run. The remote folder is wiped and refilled by `rsync --delete`, so it must be
//! empty or carry the marker file `.torclm-sync` that an earlier sync wrote; any other folder is
//! refused.
//!
//! The code is in three parts: the command line ([`options`]), the scripts sent to the machine
//! ([`script`]), and the session that sends them (here).
//!
//! The machine comes from `--host` (write `--host "$TORCLM_GPU_HOST"`): the repository never
//! names it and xtask reads no environment variable. Pass one `--lock` per lock file the machine
//! asks you to hold during GPU work; a path starting with `~/` is relative to the remote home.

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, ExitCode, Stdio};
use std::sync::mpsc;
use std::thread;

mod folders;
mod manifest;
mod options;
mod script;

pub use manifest::{Manifest, build_manifest};
pub use options::{Options, parse_args};
pub use script::{
    WATCHDOG_SECONDS, lock_script, prelude, prelude_with, prepare_script, remote_script,
};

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
pub(crate) const SSH_OPTIONS: [&str; 6] = [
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
        // Content, not times: `-a` would keep the laptop's modification times, and a file whose
        // content changed but whose time is older than the remote build's would be judged fresh
        // by cargo, so an old binary would run under the new tree's receipt. With `--checksum`
        // and no `-t`, an unchanged file is skipped and keeps its remote time, a changed one
        // lands with the copy's time, newer than any earlier build, and is rebuilt.
        // A stalled copy ends instead of holding the locks.
        .args([
            "-rlpD",
            "--checksum",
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
