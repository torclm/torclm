//! `cargo xtask gpu-checks`: its arguments and the script it sends to the GPU machine.

use std::path::Path;
use std::process::Command;

use xtask::gpu::{
    GO, LOCKS_HELD, MARKER, Manifest, Options, build_manifest, lock_script, parse_args, prelude,
    prelude_with, prepare_script, remote_script, session,
};

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

fn manifest() -> Manifest {
    Manifest {
        text: "aa  one\nbb  two\n".into(),
        files: 2,
        digest: "d1ge57".into(),
    }
}

#[test]
fn host_is_required() {
    let err = parse_args(&args(&[])).unwrap_err();
    assert!(err.contains("--host"), "{err}");
}

#[test]
fn options_are_read() {
    let o = parse_args(&args(&[
        "--host",
        "user@machine",
        "--lock",
        "/tmp/a.lock",
        "--lock",
        "~/b.lock",
        "--remote-dir",
        "src/torclm",
    ]))
    .unwrap();
    assert_eq!(
        o,
        Options {
            host: "user@machine".into(),
            locks: vec!["/tmp/a.lock".into(), "~/b.lock".into()],
            remote_dir: "src/torclm".into(),
            mounts: vec![],
            model_dir: None,
            only: None,
            oracle_dir: None,
            tolerances: None,
            hidden_reference: None,
            rope_reference: None,
            exact: false,
            cross_checkpoint_info: false,
            kv_cache_dtype: None,
            gemm_a: None,
            cross_precision_info: false,
            no_pdl: false,
            enforce_eager: false,
        }
    );
}

#[test]
fn unknown_and_dangling_arguments_are_refused() {
    assert!(parse_args(&args(&["--host", "h", "--bogus"])).is_err());
    assert!(parse_args(&args(&["--host"])).is_err());
}

#[test]
fn locks_come_first_then_the_folder_is_prepared() {
    let o = Options {
        locks: vec!["/tmp/a.lock".into(), "~/b.lock".into()],
        remote_dir: "src/torclm".into(),
        ..options()
    };
    let script = lock_script(&o);
    let at = |needle: &str| {
        script
            .find(needle)
            .unwrap_or_else(|| panic!("missing {needle}:\n{script}"))
    };
    assert!(at("flock 8") < at("flock 9"));
    assert!(
        script.contains("exec 8>>'/tmp/a.lock' 9>>\"$HOME\"/'b.lock'"),
        "{script}"
    );
    // Nothing touches the folder before every lock is held, and the laptop is told only after.
    assert!(at("flock 9") < at("ls -A"));
    assert!(at("flock 9") < at("touch"));
    assert!(at("touch") < at(LOCKS_HELD));
    // The folder's own lock comes first, whatever the machine locks are, and is a sibling file.
    assert!(at("exec 7>>\"$d.torclm-lock\"") < at("flock 7"));
    assert!(at("flock 7") < at("exec 8>>"));
    assert!(at("flock 7") < at("flock 8"));
    // Then the laptop is told, and the machine waits a bounded time for the go line.
    assert!(at(LOCKS_HELD) < at("read -r -t 900 go"));
    assert!(script.contains(&format!("[ \"$go\" = '{GO}' ]")));
    assert!(
        script
            .trim_end()
            .ends_with("echo 'gpu-checks: no go from the laptop' >&2; exit 1; }")
    );
    // Without --lock the folder lock still exists.
    assert!(lock_script(&options()).contains("flock 7"));
    // The locks are not in the second part: they belong to the session.
    assert!(!remote_script(&o, &manifest()).contains("flock"));
}

#[test]
fn script_verifies_then_builds_then_runs_twice() {
    let o = Options {
        remote_dir: "src/torclm".into(),
        ..options()
    };
    let script = remote_script(&o, &manifest());
    let at = |needle: &str| {
        script
            .find(needle)
            .unwrap_or_else(|| panic!("missing {needle}:\n{script}"))
    };
    assert!(at("cd 'src/torclm'") < at("sha256sum --strict --quiet -c"));
    assert!(at("sha256sum --strict --quiet -c") < at("sync verified"));
    // The verified tree is the one that is fetched, built and run.
    assert!(at("sync verified") < at("cargo fetch"));
    assert!(at("cargo fetch") < at("oxide build"));
    assert!(at("oxide build") < at("target/release/torclm-gpu-checks"));
    assert!(at("oxide build") < at("CUDA_DISABLE_PTX_JIT=1"));
    assert!(
        script.contains(
            "step run 1800 run toolchain/run.sh --gpu --name \"$run_id-run\" --no-network target/release/torclm-gpu-checks"
        )
    );
    assert!(script.contains("--no-network env CUDA_DISABLE_PTX_JIT=1"));
    // Every container is named after the run and killed when the shell ends, however it ends.
    assert!(script.contains("trap cleanup EXIT"));
    assert!(script.contains("trap 'exit 129' HUP PIPE INT TERM"));
    assert!(script.contains("docker kill"));
    assert!(at("trap cleanup EXIT") < at("cargo fetch"));
    // Each container step goes through `step`, which runs it under `timeout`.
    assert_eq!(
        script.matches("toolchain/run.sh").count(),
        script.matches("\nstep ").count()
    );
    assert!(script.contains("timeout -k 30 \"$limit\" \"$@\" &"));
    assert_eq!(
        script.matches("toolchain/run.sh").count(),
        script.matches("--name \"$run_id-").count()
    );
    // A failing first pass must not stop the second, and must still fail the script.
    assert_eq!(script.matches("|| status=1").count(), 2, "{script}");
    assert!(script.trim_end().ends_with("exit $status"));
    assert!(script.contains("--arch sm_121a --materialize-cubin"));
    // The SASS stage: after the build, before the runs, in the image that has `cuobjdump`.
    assert!(script.contains("--dump-cubins target/sass"));
    assert!(script.contains("cuobjdump -sass \"$f\" > \"${f%.cubin}.sass\""));
    assert!(script.contains("TORCLM_TOOLCHAIN_IMAGE=torclm-toolchain:full toolchain/run.sh"));
    assert!(at("cargo oxide build") < at("step sass"));
    assert!(at("step sass") < at("step run "));
}

/// Writes an executable fake tool at `path`, through a child `sh`, never from this process.
///
/// Tests run on threads of one process. A file this process holds open for writing is inherited
/// by any child another test thread forks meanwhile (until that child's exec closes it), and
/// Linux refuses to exec a file open for writing (`ETXTBSY`): the spawn of the fake then fails
/// ("cannot start ssh", about 3 % of whole-binary runs at the default thread count). Written by
/// a child that exits before the fake is run, the file is never open for writing in this
/// process, so no fork can inherit it.
#[cfg(unix)]
fn write_executable(path: &Path, body: &str) {
    use std::io::Write;
    let mut child = Command::new("sh")
        .args(["-c", "cat > \"$1\" && chmod 755 \"$1\"", "sh"])
        .arg(path)
        .stdin(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(body.as_bytes())
        .unwrap();
    assert!(
        child.wait().unwrap().success(),
        "writing {}",
        path.display()
    );
}

/// Runs the lock script in a shell where `flock` only logs, to see what happens in what order.
#[cfg(unix)]
#[test]
fn lock_script_waits_for_the_locks_before_touching_the_folder() {
    let dir = tempfile::tempdir().unwrap();
    let bin = dir.path().join("bin");
    std::fs::create_dir(&bin).unwrap();
    let fake = bin.join("flock");
    write_executable(
        &fake,
        "#!/bin/sh\necho \"flock $1\"\nif [ -e ../held-by-someone ]; then echo blocked; exit 9; fi\n",
    );
    let work = dir.path().join("work");
    std::fs::create_dir(&work).unwrap();
    let o = Options {
        locks: vec!["a.lock".into(), "b.lock".into()],
        ..options()
    };
    // The script reads the go line from stdin, as in the session; `go` is what is sent.
    let run = |go: &str| {
        use std::io::Write;
        let mut child = Command::new("bash")
            .arg("-s")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .current_dir(&work)
            .env("PATH", format!("{}:/usr/bin:/bin", bin.display()))
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(lock_script(&o).as_bytes()).unwrap();
        stdin.write_all(go.as_bytes()).unwrap();
        drop(stdin);
        child.wait_with_output().unwrap()
    };
    let ok = run(&format!("{GO}\n"));
    let out = String::from_utf8_lossy(&ok.stdout);
    assert!(ok.status.success(), "{out}");
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(
        lines,
        [
            "gpu-checks: waiting for the locks",
            "flock 7",
            "flock 8",
            "flock 9",
            LOCKS_HELD
        ]
    );
    assert!(work.join("torclm").join(MARKER).is_file());
    // A lock that cannot be taken stops the script: the folder is not touched, nothing is said.
    std::fs::remove_dir_all(work.join("torclm")).unwrap();
    std::fs::write(dir.path().join("held-by-someone"), "").unwrap();
    let blocked = run(&format!("{GO}\n"));
    assert!(!blocked.status.success());
    assert!(!String::from_utf8_lossy(&blocked.stdout).contains(LOCKS_HELD));
    assert!(!work.join("torclm").exists());
    // Anything but the go line (here: EOF, as when the laptop is gone) ends the script with an
    // error, which releases the locks.
    std::fs::remove_file(dir.path().join("held-by-someone")).unwrap();
    let no_go = run("");
    assert!(!no_go.status.success());
    assert!(String::from_utf8_lossy(&no_go.stderr).contains("no go from the laptop"));
    let wrong = run("something else\n");
    assert!(!wrong.status.success());
}

/// The laptop side, with fake `ssh` and `rsync` that log what they are asked to do.
#[cfg(unix)]
mod protocol {
    use super::*;

    /// Fake tools in `dir`; the log is `dir/log`. The fake ssh reads its stdin like the remote
    /// shell: it says the locks are held after the first part (unless `dir/no-ready` exists),
    /// logs the first line of the second part, and logs when stdin closes.
    fn fakes(dir: &Path) -> (String, String) {
        let log = dir.join("log");
        let write = |name: &str, body: String| {
            let path = dir.join(name);
            write_executable(&path, &body);
            path.display().to_string()
        };
        let ssh = write(
            "ssh",
            format!(
                "#!/bin/bash\necho \"ssh $*\" >> '{log}'\n\
                 while IFS= read -r line; do\n\
                 \x20 case \"$line\" in\n\
                 \x20   \"echo '{held}'\") [ -e '{no}' ] && exit 1; echo ready >> '{log}'; echo '{held}'; [ -e '{die}' ] && exit 0; break ;;\n\
                 \x20 esac\n\
                 done\n\
                 while IFS= read -r line; do case \"$line\" in 'IFS= read -r -t'*) break ;; esac; done\n\
                 IFS= read -r first && echo \"first line: $first\" >> '{log}'\n\
                 cat > /dev/null\necho 'stdin closed' >> '{log}'\n",
                log = log.display(),
                held = LOCKS_HELD,
                no = dir.join("no-ready").display(),
                die = dir.join("ssh-dies").display(),
            ),
        );
        let rsync = write(
            "rsync",
            format!(
                "#!/bin/bash\necho \"rsync $*\" >> '{log}'\n[ -e '{hang}' ] && exec sleep 30\n[ -e '{fail}' ] && exit 23\nexit 0\n",
                log = log.display(),
                fail = dir.join("rsync-fails").display(),
                hang = dir.join("rsync-hangs").display(),
            ),
        );
        (ssh, rsync)
    }

    fn logged(dir: &Path) -> Vec<String> {
        std::fs::read_to_string(dir.join("log"))
            .unwrap_or_default()
            .lines()
            .map(String::from)
            .collect()
    }

    fn position(log: &[String], prefix: &str) -> usize {
        log.iter()
            .position(|l| l.starts_with(prefix))
            .unwrap_or_else(|| panic!("no `{prefix}` in {log:?}"))
    }

    #[test]
    fn rsync_runs_after_the_locks_and_the_go_line_comes_after_rsync() {
        let dir = tempfile::tempdir().unwrap();
        let (ssh, rsync) = fakes(dir.path());
        let code = session(&options(), &manifest(), dir.path(), &ssh, &rsync);
        assert_eq!(
            format!("{code:?}"),
            format!("{:?}", std::process::ExitCode::SUCCESS)
        );
        let log = logged(dir.path());
        assert!(position(&log, "ready") < position(&log, "rsync"), "{log:?}");
        assert!(
            position(&log, "rsync") < position(&log, "first line"),
            "{log:?}"
        );
        assert_eq!(
            log[position(&log, "first line")],
            format!("first line: {GO}")
        );
        assert!(position(&log, "first line") < position(&log, "stdin closed"));
        // Both ssh and rsync's ssh notice a dead connection; rsync times out.
        let ssh_call = &log[position(&log, "ssh ")];
        assert!(
            ssh_call.contains("ServerAliveInterval=15 -o ServerAliveCountMax=4"),
            "{ssh_call}"
        );
        let rsync_call = &log[position(&log, "rsync ")];
        assert!(rsync_call.contains("--timeout=120"), "{rsync_call}");
        // By content, and without the laptop's times: a stale remote object can never pass
        // for the new tree (cargo judges freshness by time).
        let flags: Vec<&str> = rsync_call.split_whitespace().collect();
        assert!(flags.contains(&"-rlpD"), "{rsync_call}");
        assert!(flags.contains(&"--checksum"), "{rsync_call}");
        assert!(
            !flags.iter().any(|f| *f == "-a"
                || *f == "--archive"
                || *f == "--times"
                || (f.starts_with('-') && !f.starts_with("--") && f.contains('t'))),
            "times must not be preserved: {rsync_call}"
        );
        assert!(
            rsync_call.contains("ssh -o BatchMode=yes -o ServerAliveInterval=15"),
            "{rsync_call}"
        );
    }

    #[test]
    fn a_failed_rsync_drops_stdin_without_sending_go() {
        let dir = tempfile::tempdir().unwrap();
        let (ssh, rsync) = fakes(dir.path());
        std::fs::write(dir.path().join("rsync-fails"), "").unwrap();
        let code = session(&options(), &manifest(), dir.path(), &ssh, &rsync);
        assert_ne!(
            format!("{code:?}"),
            format!("{:?}", std::process::ExitCode::SUCCESS)
        );
        let log = logged(dir.path());
        assert!(
            position(&log, "rsync") < position(&log, "stdin closed"),
            "{log:?}"
        );
        assert!(!log.iter().any(|l| l.starts_with("first line")), "{log:?}");
    }

    #[test]
    fn rsync_is_stopped_when_the_session_ends_during_the_copy() {
        let dir = tempfile::tempdir().unwrap();
        let (ssh, rsync) = fakes(dir.path());
        std::fs::write(dir.path().join("ssh-dies"), "").unwrap();
        std::fs::write(dir.path().join("rsync-hangs"), "").unwrap();
        let started = std::time::Instant::now();
        let code = session(&options(), &manifest(), dir.path(), &ssh, &rsync);
        // The fake rsync would sleep 30 s; the session ending stops it at once.
        assert!(started.elapsed() < std::time::Duration::from_secs(10));
        assert_ne!(
            format!("{code:?}"),
            format!("{:?}", std::process::ExitCode::SUCCESS)
        );
        assert!(
            !logged(dir.path())
                .iter()
                .any(|l| l.starts_with("first line"))
        );
    }

    #[test]
    fn rsync_never_runs_if_the_locks_are_not_held() {
        let dir = tempfile::tempdir().unwrap();
        let (ssh, rsync) = fakes(dir.path());
        std::fs::write(dir.path().join("no-ready"), "").unwrap();
        let code = session(&options(), &manifest(), dir.path(), &ssh, &rsync);
        assert_ne!(
            format!("{code:?}"),
            format!("{:?}", std::process::ExitCode::SUCCESS)
        );
        assert!(!logged(dir.path()).iter().any(|l| l.starts_with("rsync")));
    }
}

#[test]
fn quoting_survives_a_single_quote() {
    let o = Options {
        host: "h".into(),
        locks: vec!["/tmp/it's.lock".into()],
        remote_dir: "torclm".into(),
        mounts: vec![],
        model_dir: None,
        only: None,
        oracle_dir: None,
        tolerances: None,
        hidden_reference: None,
        rope_reference: None,
        exact: false,
        cross_checkpoint_info: false,
        kv_cache_dtype: None,
        gemm_a: None,
        cross_precision_info: false,
        no_pdl: false,
        enforce_eager: false,
    };
    assert!(lock_script(&o).contains(r"exec 8>>'/tmp/it'\''s.lock'"));
}

#[test]
fn remote_dir_must_be_a_plain_relative_path() {
    for bad in [
        "", ".", "..", "~", "~/x", "/", "/etc", "a/..", "../a", "a//b", "a/./b", "a/", "-o", "./a",
    ] {
        let err = parse_args(&args(&["--host", "h", "--remote-dir", bad])).unwrap_err();
        assert!(err.contains("--remote-dir"), "`{bad}`: {err}");
    }
    // Anything outside [A-Za-z0-9._/-] could be read differently by rsync and the shell.
    for bad in [
        "a b", "it's", "a;b", "a$b", "a`b", "a*b", "é", "a\nb", "a\\b", "'torclm'",
    ] {
        assert!(
            parse_args(&args(&["--host", "h", "--remote-dir", bad])).is_err(),
            "`{bad}` was accepted"
        );
    }
    for good in ["torclm", "work/torclm", "a.b/c_d-e", ".hidden"] {
        assert!(
            parse_args(&args(&["--host", "h", "--remote-dir", good])).is_ok(),
            "{good}"
        );
    }
}

#[test]
fn host_cannot_be_an_option() {
    assert!(parse_args(&args(&["--host", "-oProxyCommand=x"])).is_err());
    assert!(parse_args(&args(&["--host", ""])).is_err());
}

#[test]
fn mounts_and_model_dir_are_read() {
    let o = parse_args(&args(&[
        "--host",
        "h",
        "--mount-ro",
        "~/cache/hub",
        "--mount-ro",
        "/data",
        "--model-dir",
        "~/cache/hub/snap",
    ]))
    .unwrap();
    assert_eq!(o.mounts, ["~/cache/hub", "/data"]);
    assert_eq!(o.model_dir.as_deref(), Some("~/cache/hub/snap"));
}

#[test]
fn mounts_must_be_absolute_and_safe_for_docker() {
    for bad in [
        "", "rel/dir", "~", "/", "//", "~/", "~/..", "~/.", "~/a/..", "/opt/..", "/a/./b", "/a//b",
        "/a/", "/a:b", "/a,b", "-v", "~/a:b",
    ] {
        assert!(
            parse_args(&args(&["--host", "h", "--mount-ro", bad])).is_err(),
            "`{bad}` was accepted"
        );
    }
}

#[test]
fn hidden_folders_are_refused_except_the_huggingface_cache() {
    for bad in [
        "~/.ssh",
        "~/.config/x",
        "~/data/.hidden",
        "/data/.hidden/x",
        "/root/.ssh",
        "~/.cache",
        "~/.cache/other",
        "~/.cache/huggingfacex",
        "/data/.cache/huggingface",
    ] {
        assert!(
            parse_args(&args(&["--host", "h", "--mount-ro", bad])).is_err(),
            "`{bad}` was accepted"
        );
    }
    for good in [
        "~/.cache/huggingface",
        "~/.cache/huggingface/hub",
        "~/.cache/huggingface/hub/models--a--b/snapshots/x",
        "~/data/visible",
    ] {
        assert!(
            parse_args(&args(&["--host", "h", "--mount-ro", good])).is_ok(),
            "`{good}` was refused"
        );
    }
    let o = parse_args(&args(&[
        "--host",
        "h",
        "--mount-ro",
        "~/.cache/huggingface/hub",
        "--model-dir",
        "~/.cache/huggingface/hub/m",
    ]));
    assert!(o.is_ok());
    assert!(
        parse_args(&args(&[
            "--host",
            "h",
            "--mount-ro",
            "/d",
            "--model-dir",
            "/d/.x"
        ]))
        .is_err()
    );
}

#[test]
fn both_passes_mount_read_only_and_get_the_model_dir() {
    let o = Options {
        host: "h".into(),
        locks: vec![],
        remote_dir: "torclm".into(),
        mounts: vec!["~/cache/hub".into()],
        model_dir: Some("~/cache/hub/snap".into()),
        only: None,
        oracle_dir: None,
        tolerances: None,
        hidden_reference: None,
        rope_reference: None,
        exact: false,
        cross_checkpoint_info: false,
        kv_cache_dtype: None,
        gemm_a: None,
        cross_precision_info: false,
        no_pdl: false,
        enforce_eager: false,
    };
    let script = remote_script(&o, &manifest());
    assert_eq!(
        script.matches("--mount-ro \"$HOME\"/'cache/hub' ").count(),
        2,
        "{script}"
    );
    assert_eq!(
        script
            .matches("--model-dir \"$HOME\"/'cache/hub/snap'")
            .count(),
        2,
        "{script}"
    );
    // The build step gets neither: it needs no model and keeps its mounts minimal.
    for step in ["cargo fetch", "oxide build"] {
        let line = script.lines().find(|l| l.contains(step)).unwrap();
        assert!(!line.contains("--mount-ro"), "{line}");
    }
}

#[test]
fn model_dir_must_be_plain_and_inside_a_mount() {
    let with = |mount: &str, model: &str| {
        parse_args(&args(&[
            "--host",
            "h",
            "--mount-ro",
            mount,
            "--model-dir",
            model,
        ]))
    };
    assert!(with("~/hub", "~/hub").is_ok());
    assert!(with("~/hub", "~/hub/a/b").is_ok());
    for bad in [
        "~/hub2",
        "~/hubby/a",
        "~/other",
        "/etc",
        "~/hub/../x",
        "~/hub/.",
        "~/hub//a",
        "~",
    ] {
        assert!(with("~/hub", bad).is_err(), "`{bad}` was accepted");
    }
    // A model folder without any mount cannot be seen by the container.
    assert!(parse_args(&args(&["--host", "h", "--model-dir", "~/hub"])).is_err());
}

#[test]
fn fetch_has_the_network_and_no_gpu_build_has_neither() {
    let script = remote_script(&options(), &manifest());
    let fetch = script.lines().find(|l| l.contains("cargo fetch")).unwrap();
    assert_eq!(
        fetch,
        "step fetch 1200 fetch toolchain/run.sh --name \"$run_id-fetch\" cargo fetch --locked"
    );
    let build = script.lines().find(|l| l.contains("oxide build")).unwrap();
    assert!(build.starts_with(
        "step build 3600 build toolchain/run.sh --name \"$run_id-build\" --no-network env CARGO_NET_OFFLINE=true "
    ));
    assert!(!build.contains("--gpu"), "{build}");
    assert!(build.contains("--release --locked -p torclm-gpu-checks"));
}

#[test]
fn locks_are_opened_for_append_never_truncated() {
    let o = Options {
        locks: vec!["/tmp/a.lock".into()],
        ..options()
    };
    let script = lock_script(&o);
    assert!(script.contains("exec 8>>'/tmp/a.lock'"));
    assert!(!script.contains("8>'"), "{script}");
}

#[test]
fn script_verifies_the_manifest_and_prints_the_receipt() {
    let script = remote_script(&options(), &manifest());
    assert!(
        script.contains("aa  one\nbb  two\nTORCLM_MANIFEST\n"),
        "{script}"
    );
    assert!(script.contains("!= 'd1ge57'"), "{script}");
    assert!(script.contains("sync verified: 2 files, manifest sha256 d1ge57"));
    assert!(script.contains("receipt: tree manifest sha256 d1ge57 (2 files)"));
    // A failed check aborts the script (set -e) before anything is built.
    assert!(script.starts_with("set -euo pipefail\n"));
}

#[test]
fn prepare_refuses_a_folder_that_is_not_ours() {
    let script = prepare_script(&options());
    assert!(script.contains("d='torclm'"), "{script}");
    assert!(script.contains(&format!("\"$d/{MARKER}\"")), "{script}");
    assert!(script.contains("ls -A"), "{script}");
    assert!(script.contains("exit 3"));
    // The marker is written after the checks, never before.
    assert!(script.find("exit 3").unwrap() < script.find("touch").unwrap());
}

#[cfg(unix)]
#[test]
fn prepare_script_behaves_in_a_shell() {
    let run = |dir: &Path, script: String| {
        Command::new("sh")
            .arg("-c")
            .arg(script)
            .current_dir(dir)
            .output()
            .unwrap()
            .status
            .code()
    };
    let home = tempfile::tempdir().unwrap();
    let o = options();
    // Missing: made and marked.
    assert_eq!(run(home.path(), prepare_script(&o)), Some(0));
    assert!(home.path().join("torclm").join(MARKER).is_file());
    // Marked and non-empty: accepted again.
    std::fs::write(home.path().join("torclm/file"), "x").unwrap();
    assert_eq!(run(home.path(), prepare_script(&o)), Some(0));
    // Unmarked and non-empty: refused, nothing written.
    let other = tempfile::tempdir().unwrap();
    std::fs::create_dir(other.path().join("torclm")).unwrap();
    std::fs::write(other.path().join("torclm/precious"), "x").unwrap();
    assert_eq!(run(other.path(), prepare_script(&o)), Some(3));
    assert!(!other.path().join("torclm").join(MARKER).exists());
    // Unmarked and empty: accepted and marked.
    let empty = tempfile::tempdir().unwrap();
    std::fs::create_dir(empty.path().join("torclm")).unwrap();
    assert_eq!(run(empty.path(), prepare_script(&o)), Some(0));
    assert!(empty.path().join("torclm").join(MARKER).is_file());
    // A plain file in the way: refused.
    let file = tempfile::tempdir().unwrap();
    std::fs::write(file.path().join("torclm"), "x").unwrap();
    assert_eq!(run(file.path(), prepare_script(&o)), Some(3));
}

fn options() -> Options {
    Options {
        host: "h".into(),
        locks: vec![],
        remote_dir: "torclm".into(),
        mounts: vec![],
        model_dir: None,
        only: None,
        oracle_dir: None,
        tolerances: None,
        hidden_reference: None,
        rope_reference: None,
        exact: false,
        cross_checkpoint_info: false,
        kv_cache_dtype: None,
        gemm_a: None,
        cross_precision_info: false,
        no_pdl: false,
        enforce_eager: false,
    }
}

fn git(dir: &Path, args: &[&str]) {
    let ok = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .status()
        .unwrap()
        .success();
    assert!(ok, "git {args:?}");
}

#[test]
fn manifest_lists_what_git_keeps_with_its_hashes() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    git(root, &["init", "-q"]);
    std::fs::write(root.join(".gitignore"), "ignored.txt\ntarget/\n").unwrap();
    std::fs::write(root.join("b.txt"), "hello\n").unwrap();
    std::fs::create_dir(root.join("sub")).unwrap();
    std::fs::write(root.join("sub/a.txt"), "").unwrap();
    std::fs::write(root.join("ignored.txt"), "no").unwrap();
    std::fs::create_dir(root.join("target")).unwrap();
    std::fs::write(root.join("target/x"), "no").unwrap();
    // Tracked, then deleted: not sent.
    std::fs::write(root.join("gone.txt"), "x").unwrap();
    git(root, &["add", "gone.txt"]);
    std::fs::remove_file(root.join("gone.txt")).unwrap();

    let m = build_manifest(root).unwrap();
    assert_eq!(m.files, 3);
    // sha256("hello\n") and sha256("") are well known.
    let lines: Vec<&str> = m.text.lines().collect();
    assert_eq!(lines.len(), 3);
    assert!(lines[1].ends_with("  b.txt"));
    assert!(
        lines[1].starts_with("5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03")
    );
    assert!(
        lines[2].starts_with("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
    );
    assert!(lines[2].ends_with("  sub/a.txt"));
    assert!(!m.text.contains("ignored") && !m.text.contains("target") && !m.text.contains("gone"));
    // The digest is the SHA-256 of the manifest text, so it changes with any file.
    std::fs::write(root.join("b.txt"), "hello!\n").unwrap();
    let changed = build_manifest(root).unwrap();
    assert_ne!(changed.digest, m.digest);
    assert_eq!(changed.digest.len(), 64);
}

#[cfg(unix)]
#[test]
fn manifest_refuses_links_and_names_it_cannot_carry() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    git(root, &["init", "-q"]);
    std::fs::write(root.join("real"), "x").unwrap();
    std::os::unix::fs::symlink("real", root.join("link")).unwrap();
    let err = build_manifest(root).unwrap_err();
    assert!(err.contains("link"), "{err}");
    std::fs::remove_file(root.join("link")).unwrap();
    std::fs::write(root.join("two\nlines"), "x").unwrap();
    let err = build_manifest(root).unwrap_err();
    assert!(err.contains("newline"), "{err}");
}

/// Runs the verification part of the remote script (everything before the first build step) in a
/// shell, over a real tree: the sent tree passes, any changed, missing or truncated file fails.
#[cfg(target_os = "linux")]
#[test]
fn verification_catches_a_changed_file() {
    let home = tempfile::tempdir().unwrap();
    let tree = home.path().join("torclm");
    std::fs::create_dir(&tree).unwrap();
    git(&tree, &["init", "-q"]);
    std::fs::write(tree.join("a.rs"), "fn main() {}\n").unwrap();
    std::fs::write(tree.join("b.rs"), "// b\n").unwrap();
    let m = build_manifest(&tree).unwrap();
    let full = remote_script(&options(), &m);
    let verify = &full[..full.find("\nstep fetch").unwrap()];
    let run = || {
        Command::new("bash")
            .arg("-c")
            .arg(verify)
            .current_dir(home.path())
            .output()
            .unwrap()
    };
    let ok = run();
    assert!(
        ok.status.success(),
        "{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    assert!(String::from_utf8_lossy(&ok.stdout).contains(&m.digest));

    std::fs::write(tree.join("a.rs"), "fn main() { stale() }\n").unwrap();
    assert!(!run().status.success(), "a changed file passed");
    std::fs::write(tree.join("a.rs"), "fn main() {}\n").unwrap();
    assert!(run().status.success());
    std::fs::remove_file(tree.join("b.rs")).unwrap();
    assert!(!run().status.success(), "a missing file passed");
}

#[cfg(unix)]
#[test]
fn a_remote_dir_inside_a_synced_folder_is_refused() {
    let home = tempfile::tempdir().unwrap();
    let o = Options {
        remote_dir: "outer/inner".into(),
        ..options()
    };
    let run = |script: String| {
        Command::new("bash")
            .arg("-c")
            .arg(script)
            .current_dir(home.path())
            .env("PATH", "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin")
            .stdin(std::process::Stdio::null())
            .output()
            .unwrap()
    };
    // Without a marker on the way, the lock script gets past the check (it then fails at `flock`
    // only where there is none, so look at what it says, not at the code).
    std::fs::create_dir_all(home.path().join("outer")).unwrap();
    let ok = run(lock_script(&o));
    assert!(!String::from_utf8_lossy(&ok.stderr).contains("marker"));
    // With one in the parent, it is refused with exit code 3, before any lock file exists.
    std::fs::remove_file(home.path().join("outer.torclm-lock")).ok();
    std::fs::remove_file(home.path().join("outer/inner.torclm-lock")).ok();
    std::fs::write(home.path().join("outer").join(MARKER), "").unwrap();
    let refused = run(lock_script(&o));
    assert_eq!(refused.status.code(), Some(3), "{refused:?}");
    assert!(String::from_utf8_lossy(&refused.stderr).contains("outer"));
    assert!(!home.path().join("outer/inner.torclm-lock").exists());
    // An ancestor further up counts too.
    let deep = Options {
        remote_dir: "outer/a/b".into(),
        ..options()
    };
    assert_eq!(run(lock_script(&deep)).status.code(), Some(3));
}

/// The prelude with a fake `timeout` and `docker`: a signal while a step runs ends the shell at
/// once and kills the run's containers; a timeout is reported.
#[cfg(unix)]
#[test]
fn a_signal_interrupts_a_running_step_and_cleans_up() {
    let dir = tempfile::tempdir().unwrap();
    let bin = dir.path().join("bin");
    std::fs::create_dir(&bin).unwrap();
    let log = dir.path().join("log");
    let tool = |name: &str, body: String| {
        let path = bin.join(name);
        write_executable(&path, &body);
    };
    // `timeout -k 30 <limit> cmd...`: run cmd; "hang" exceeds its limit.
    tool(
        "timeout",
        "#!/bin/bash\nshift 3\nif [ \"$1\" = timedout ]; then exit 124; fi\nexec \"$@\"\n".into(),
    );
    tool(
        "docker",
        format!(
            "#!/bin/bash\necho \"docker $*\" >> '{}'\nif [ \"$1\" = ps ]; then echo c1; fi\n",
            log.display()
        ),
    );
    tool(
        "xargs",
        format!(
            "#!/bin/bash\ncat > /dev/null\necho \"xargs $*\" >> '{}'\n",
            log.display()
        ),
    );
    let script = |body: &str| format!("set -euo pipefail\n{}{body}", prelude(0));
    let path = format!("{}:/usr/bin:/bin", bin.display());

    // A timeout is reported, and its status goes to the caller.
    let out = Command::new("bash")
        .arg("-c")
        .arg(script(
            "status=0\nstep thing 5 c timedout || status=$?\necho status=$status\n",
        ))
        .env("PATH", &path)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(text.contains("status=124"), "{text}");
    assert!(String::from_utf8_lossy(&out.stderr).contains("thing timed out after 5 s"));

    // A TERM while a step runs: the shell ends within a moment, not after the step.
    let mut child = Command::new("bash")
        .arg("-c")
        .arg(script("step long 600 c sleep 30\n"))
        .env("PATH", &path)
        .spawn()
        .unwrap();
    std::thread::sleep(std::time::Duration::from_millis(500));
    Command::new("kill")
        .args(["-TERM", &child.id().to_string()])
        .status()
        .unwrap();
    let started = std::time::Instant::now();
    let status = child.wait().unwrap();
    assert!(started.elapsed() < std::time::Duration::from_secs(5));
    assert_eq!(status.code(), Some(129));
    let calls = std::fs::read_to_string(&log).unwrap();
    assert!(
        calls.contains("docker ps -q --filter name=^torclm-gpu-checks-"),
        "{calls}"
    );
    assert!(calls.contains("xargs -r docker kill"), "{calls}");
}

/// With a fake `timeout` and `docker`: a step that fails or times out has its own container
/// killed before the next step starts.
#[cfg(unix)]
#[test]
fn a_timed_out_step_kills_its_container_before_the_next_step() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("log");
    let bin = fake_bin(dir.path(), &log);
    let script = format!(
        "set -euo pipefail\n{}status=0\nstep first 5 one timedout || status=1\necho next-step >> '{}'\n\
         step second 5 two true || status=1\n",
        prelude(0),
        log.display()
    );
    let out = Command::new("bash")
        .arg("-c")
        .arg(script)
        .env("PATH", &bin)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let calls = std::fs::read_to_string(&log).unwrap();
    let kill = calls.find("docker kill torclm-gpu-checks-").expect(&calls);
    assert!(
        calls[kill..].lines().next().unwrap().ends_with("-one"),
        "{calls}"
    );
    assert!(kill < calls.find("next-step").unwrap(), "{calls}");
    // The step that succeeded has no container killed by `step` (the final cleanup only lists).
    assert!(!calls.contains("-two"), "{calls}");
}

/// A session that ends without any signal (a dropped connection with no terminal) is noticed by
/// the watchdog: the shell ends and the cleanup runs within a couple of intervals.
#[cfg(unix)]
#[test]
fn the_watchdog_ends_the_shell_when_its_parent_is_gone() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("log");
    let bin = fake_bin(dir.path(), &log);
    let script = format!(
        "set -euo pipefail\n{}step long 600 c sleep 30\n",
        prelude_with(1, 0)
    );
    let script_file = dir.path().join("inner.sh");
    std::fs::write(&script_file, script).unwrap();
    // The outer shell is the "sshd session": it starts the inner shell and exits.
    let outer = format!(
        "bash '{}' > /dev/null 2>&1 < /dev/null &\nsleep 1\n",
        script_file.display()
    );
    let status = Command::new("sh")
        .arg("-c")
        .arg(outer)
        .env("PATH", &bin)
        .status()
        .unwrap();
    assert!(status.success());
    let started = std::time::Instant::now();
    loop {
        let calls = std::fs::read_to_string(&log).unwrap_or_default();
        if calls.contains("xargs -r docker kill") {
            break;
        }
        assert!(
            started.elapsed() < std::time::Duration::from_secs(8),
            "the shell was not ended by the watchdog: {calls}"
        );
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

/// A directory of fake `timeout`, `docker` and `xargs` that log their calls; returns a PATH.
#[cfg(unix)]
fn fake_bin(dir: &Path, log: &Path) -> String {
    let bin = dir.join("bin");
    std::fs::create_dir(&bin).unwrap();
    let tool = |name: &str, body: String| {
        let path = bin.join(name);
        write_executable(&path, &body);
    };
    tool(
        "timeout",
        "#!/bin/bash\nshift 3\nif [ \"$1\" = timedout ]; then exit 124; fi\nexec \"$@\"\n".into(),
    );
    tool(
        "docker",
        format!(
            "#!/bin/bash\necho \"docker $*\" >> '{}'\nif [ \"$1\" = ps ]; then echo c1; fi\n",
            log.display()
        ),
    );
    tool(
        "xargs",
        format!(
            "#!/bin/bash\ncat > /dev/null\necho \"xargs $*\" >> '{}'\n",
            log.display()
        ),
    );
    format!("{}:/usr/bin:/bin", bin.display())
}

/// The processes that hold `file` open: `lsof` where there is one, else a scan of `/proc`.
#[cfg(unix)]
fn holders(file: &Path) -> Vec<String> {
    if let Ok(out) = Command::new("lsof").arg("-t").arg(file).output() {
        return String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(String::from)
            .collect();
    }
    let mut found = vec![];
    for entry in std::fs::read_dir("/proc").into_iter().flatten().flatten() {
        for fd in std::fs::read_dir(entry.path().join("fd"))
            .into_iter()
            .flatten()
            .flatten()
        {
            if std::fs::read_link(fd.path()).is_ok_and(|t| t == file) {
                found.push(entry.file_name().to_string_lossy().into_owned());
            }
        }
    }
    found
}

/// The watchdog does not inherit the lock descriptors: once the shell has exited, nothing holds
/// the lock file, even though the watchdog's sleep is still running.
#[cfg(unix)]
#[test]
fn the_watchdog_does_not_hold_the_locks() {
    let dir = tempfile::tempdir().unwrap();
    let lock = dir.path().join("lock");
    let log = dir.path().join("log");
    let bin = fake_bin(dir.path(), &log);
    let script = format!(
        "set -euo pipefail\nexec 7>>'{}'\n{}true\n",
        lock.display(),
        prelude_with(30, 1)
    );
    let status = Command::new("bash")
        .arg("-c")
        .arg(script)
        .env("PATH", &bin)
        .status()
        .unwrap();
    assert!(status.success());
    assert_eq!(holders(&lock), Vec::<String>::new());
}

/// With a live parent the watchdog stays quiet over several intervals.
#[cfg(unix)]
#[test]
fn the_watchdog_is_quiet_while_the_parent_lives() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("log");
    let bin = fake_bin(dir.path(), &log);
    let script = format!(
        "set -euo pipefail\n{}step slow 60 c sleep 3\n",
        prelude_with(1, 0)
    );
    let status = Command::new("bash")
        .arg("-c")
        .arg(script)
        .env("PATH", &bin)
        .status()
        .unwrap();
    assert!(status.success(), "{status:?}");
}

/// Each step's container argument is the suffix of the `--name` its command gives the container.
#[test]
fn every_step_names_the_container_it_kills() {
    let script = remote_script(&options(), &manifest());
    let steps: Vec<&str> = script.lines().filter(|l| l.starts_with("step ")).collect();
    assert_eq!(steps.len(), 5, "{steps:?}");
    for line in steps {
        let words: Vec<&str> = line.split_whitespace().collect();
        let container = words[3];
        assert!(
            line.contains(&format!("--name \"$run_id-{container}\"")),
            "{line}"
        );
    }
}

#[test]
fn only_is_passed_to_both_passes_and_must_be_a_plain_prefix() {
    let o = parse_args(&args(&["--host", "h", "--only", "probe_"])).unwrap();
    assert_eq!(o.only.as_deref(), Some("probe_"));
    let script = remote_script(&o, &manifest());
    assert_eq!(script.matches("--only 'probe_'").count(), 2, "{script}");
    for step in ["cargo fetch", "oxide build"] {
        let line = script.lines().find(|l| l.contains(step)).unwrap();
        assert!(!line.contains("--only"), "{line}");
    }
    for bad in ["", "a b", "x;y", "$(id)", "Probe", "-x"] {
        assert!(
            parse_args(&args(&["--host", "h", "--only", bad])).is_err(),
            "`{bad}` was accepted"
        );
    }
    let none = remote_script(&parse_args(&args(&["--host", "h"])).unwrap(), &manifest());
    assert!(!none.contains("--only"));
}

#[test]
fn oracle_dir_is_a_repository_folder_passed_to_both_passes() {
    let dir = "oracles/qwen3-8b/b968826d9c46dd6066d109eabc6255188de91218";
    let o = parse_args(&args(&["--host", "h", "--oracle-dir", dir])).unwrap();
    assert_eq!(o.oracle_dir.as_deref(), Some(dir));
    let script = remote_script(&o, &manifest());
    assert_eq!(
        script.matches(&format!("--oracle-dir '{dir}'")).count(),
        2,
        "{script}"
    );
    for step in ["cargo fetch", "oxide build"] {
        let line = script.lines().find(|l| l.contains(step)).unwrap();
        assert!(!line.contains("--oracle-dir"), "{line}");
    }
    for bad in [
        "",
        "/abs/oracles",
        "~/oracles",
        "../oracles",
        "oracles/../..",
        "oracles//x",
        "./oracles",
        "-x",
        "a b",
        "x;y",
        "$(id)",
    ] {
        assert!(
            parse_args(&args(&["--host", "h", "--oracle-dir", bad])).is_err(),
            "`{bad}` was accepted"
        );
    }
}

#[test]
fn tolerances_is_a_repository_file_passed_to_both_passes() {
    let file = "oracles/qwen3-8b/tolerances-b968826d.json";
    let o = parse_args(&args(&["--host", "h", "--tolerances", file])).unwrap();
    assert_eq!(o.tolerances.as_deref(), Some(file));
    let script = remote_script(&o, &manifest());
    assert_eq!(
        script.matches(&format!("--tolerances '{file}'")).count(),
        2,
        "{script}"
    );
    for bad in [
        "",
        "/abs/t.json",
        "~/t.json",
        "../t.json",
        "a b",
        "x;y",
        "$(id)",
    ] {
        assert!(
            parse_args(&args(&["--host", "h", "--tolerances", bad])).is_err(),
            "`{bad}` was accepted"
        );
    }
}

#[test]
fn hidden_reference_must_be_inside_a_mount_and_is_passed_to_both_passes() {
    let file = "~/scratch/hidden/hidden-01-one-line.safetensors";
    let o = parse_args(&args(&[
        "--host",
        "h",
        "--mount-ro",
        "~/scratch/hidden",
        "--hidden-reference",
        file,
    ]))
    .unwrap();
    assert_eq!(o.hidden_reference.as_deref(), Some(file));
    let script = remote_script(&o, &manifest());
    assert_eq!(
        script
            .matches("--hidden-reference \"$HOME\"/'scratch/hidden/hidden-01-one-line.safetensors'")
            .count(),
        2,
        "{script}"
    );
    for step in ["cargo fetch", "oxide build"] {
        let line = script.lines().find(|l| l.contains(step)).unwrap();
        assert!(!line.contains("--hidden-reference"), "{line}");
    }
    // Outside every mount, or not a plain path: refused.
    for bad in [
        file,
        "~/.ssh/hidden-x.safetensors",
        "~/scratch/hidden/../x",
        "rel/x",
    ] {
        let mounts = if bad == file {
            "~/elsewhere"
        } else {
            "~/scratch/hidden"
        };
        assert!(
            parse_args(&args(&[
                "--host",
                "h",
                "--mount-ro",
                mounts,
                "--hidden-reference",
                bad
            ]))
            .is_err(),
            "`{bad}` was accepted"
        );
    }
}

#[test]
fn rope_reference_must_be_inside_a_mount_and_is_passed_to_both_passes() {
    let dir = "~/rope/model-rev";
    let o = parse_args(&args(&[
        "--host",
        "h",
        "--mount-ro",
        "~/rope",
        "--rope-reference",
        dir,
    ]))
    .unwrap();
    assert_eq!(o.rope_reference.as_deref(), Some(dir));
    let script = remote_script(&o, &manifest());
    assert_eq!(
        script
            .matches("--rope-reference \"$HOME\"/'rope/model-rev'")
            .count(),
        2,
        "{script}"
    );
    for (bad, mount) in [
        (dir, "~/elsewhere"),
        ("~/.ssh/x", "~/rope"),
        ("rel/x", "~/rope"),
    ] {
        assert!(
            parse_args(&args(&[
                "--host",
                "h",
                "--mount-ro",
                mount,
                "--rope-reference",
                bad
            ]))
            .is_err(),
            "`{bad}` was accepted"
        );
    }
}

#[test]
fn exact_is_passed_to_both_passes() {
    let o = parse_args(&args(&["--host", "h", "--exact", "--only", "e1_"])).unwrap();
    assert!(o.exact);
    let script = remote_script(&o, &manifest());
    assert_eq!(
        script.matches("--only 'e1_' --exact").count(),
        2,
        "{script}"
    );
    let plain = parse_args(&args(&["--host", "h"])).unwrap();
    assert!(!plain.exact);
    assert!(!remote_script(&plain, &manifest()).contains("--exact"));
}

#[test]
fn cross_checkpoint_info_is_passed_to_both_passes() {
    let o = parse_args(&args(&[
        "--host",
        "h",
        "--cross-checkpoint-info",
        "--only",
        "long_oracle_30k",
    ]))
    .unwrap();
    assert!(o.cross_checkpoint_info);
    let script = remote_script(&o, &manifest());
    assert_eq!(
        script
            .matches("--only 'long_oracle_30k' --cross-checkpoint-info")
            .count(),
        2,
        "{script}"
    );
    let plain = parse_args(&args(&["--host", "h"])).unwrap();
    assert!(!remote_script(&plain, &manifest()).contains("--cross-checkpoint-info"));
}

#[test]
fn no_pdl_is_passed_to_both_passes() {
    let o = parse_args(&args(&["--host", "h", "--no-pdl"])).unwrap();
    assert!(o.no_pdl);
    let script = remote_script(&o, &manifest());
    let passes: Vec<&str> = script
        .lines()
        .filter(|l| l.contains("torclm-gpu-checks --scratch-dir"))
        .collect();
    assert_eq!(passes.len(), 2);
    for pass in passes {
        assert!(pass.contains(" --no-pdl"), "{pass}");
    }
    let plain = remote_script(&parse_args(&args(&["--host", "h"])).unwrap(), &manifest());
    assert!(!plain.contains("--no-pdl"));
}

#[test]
fn enforce_eager_is_passed_to_both_passes() {
    let o = parse_args(&args(&["--host", "h", "--enforce-eager", "--no-pdl"])).unwrap();
    assert!(o.enforce_eager && o.no_pdl);
    let script = remote_script(&o, &manifest());
    let passes: Vec<&str> = script
        .lines()
        .filter(|l| l.contains("torclm-gpu-checks --scratch-dir"))
        .collect();
    assert_eq!(passes.len(), 2);
    for pass in passes {
        assert!(pass.contains(" --enforce-eager --no-pdl"), "{pass}");
    }
    let plain = remote_script(&parse_args(&args(&["--host", "h"])).unwrap(), &manifest());
    assert!(!plain.contains("--enforce-eager"));
}

#[test]
fn precision_flags_are_passed_to_both_passes() {
    let o = parse_args(&args(&[
        "--host",
        "h",
        "--kv-cache-dtype",
        "bf16",
        "--gemm-a",
        "fp8:keep=o",
        "--cross-precision-info",
    ]))
    .unwrap();
    assert_eq!(o.kv_cache_dtype.as_deref(), Some("bf16"));
    assert_eq!(o.gemm_a.as_deref(), Some("fp8:keep=o"));
    assert!(o.cross_precision_info);
    let script = remote_script(&o, &manifest());
    for pass in script
        .lines()
        .filter(|l| l.contains("torclm-gpu-checks --scratch-dir"))
    {
        assert!(
            pass.contains(" --kv-cache-dtype 'bf16' --gemm-a 'fp8:keep=o' --cross-precision-info"),
            "{pass}"
        );
    }
    assert_eq!(
        script
            .lines()
            .filter(|l| l.contains("--gemm-a 'fp8:keep=o'"))
            .count(),
        2
    );
    let plain = remote_script(&parse_args(&args(&["--host", "h"])).unwrap(), &manifest());
    assert!(!plain.contains("--gemm-a") && !plain.contains("--kv-cache-dtype"));
    assert!(!plain.contains("--cross-precision-info"));
    for (flag, bad) in [
        ("--kv-cache-dtype", "fp16"),
        ("--gemm-a", "int8"),
        ("--gemm-a", "fp8:keep=gate"),
        ("--gemm-a", "bf16 --exact"),
    ] {
        let err = parse_args(&args(&["--host", "h", flag, bad])).unwrap_err();
        assert!(err.contains(flag) && err.contains(bad), "{err}");
    }
}
