//! `cargo xtask gpu-checks`: its arguments and the script it sends to the GPU machine.

use xtask::gpu::{Options, parse_args, remote_script};

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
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
        }
    );
}

#[test]
fn unknown_and_dangling_arguments_are_refused() {
    assert!(parse_args(&args(&["--host", "h", "--bogus"])).is_err());
    assert!(parse_args(&args(&["--host"])).is_err());
}

#[test]
fn script_takes_the_locks_before_building_and_runs_twice() {
    let o = Options {
        host: "h".into(),
        locks: vec!["/tmp/a.lock".into(), "~/b.lock".into()],
        remote_dir: "src/torclm".into(),
        mounts: vec![],
        model_dir: None,
    };
    let script = remote_script(&o);
    let at = |needle: &str| {
        script
            .find(needle)
            .unwrap_or_else(|| panic!("missing {needle}:\n{script}"))
    };
    assert!(at("flock 8") < at("flock 9"));
    assert!(at("flock 9") < at("oxide build"));
    assert!(
        script.contains("exec 8>'/tmp/a.lock' 9>\"$HOME\"/'b.lock'"),
        "{script}"
    );
    assert!(at("oxide build") < at("CUDA_DISABLE_PTX_JIT=1"));
    assert!(
        script.contains("toolchain/run.sh --gpu --no-network target/release/torclm-gpu-checks")
    );
    assert!(script.contains("--no-network env CUDA_DISABLE_PTX_JIT=1"));
    // A failing first pass must not stop the second, and must still fail the script.
    assert_eq!(script.matches("|| status=1").count(), 2, "{script}");
    assert!(script.trim_end().ends_with("exit $status"));
    assert!(script.contains("--arch sm_121a --materialize-cubin"));
}

#[test]
fn quoting_survives_a_single_quote() {
    let o = Options {
        host: "h".into(),
        locks: vec![],
        remote_dir: "it's".into(),
        mounts: vec![],
        model_dir: None,
    };
    assert!(remote_script(&o).contains(r"cd 'it'\''s'"));
}

#[test]
fn remote_dir_must_be_a_plain_relative_path() {
    for bad in [
        "", ".", "..", "~", "~/x", "/", "/etc", "a/..", "../a", "a//b", "a/./b", "a/", "-o", "./a",
    ] {
        let err = parse_args(&args(&["--host", "h", "--remote-dir", bad])).unwrap_err();
        assert!(err.contains("--remote-dir"), "`{bad}`: {err}");
    }
    for good in ["torclm", "work/torclm", "a b", "it's"] {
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
        "", "rel/dir", "~", "/", "//", "~/", "~/..", "~/.", "~/a/..", "/home/..", "/a/./b",
        "/a//b", "/a/", "/a:b", "/a,b", "-v", "~/a:b",
    ] {
        assert!(
            parse_args(&args(&["--host", "h", "--mount-ro", bad])).is_err(),
            "`{bad}` was accepted"
        );
    }
}

#[test]
fn both_passes_mount_read_only_and_get_the_model_dir() {
    let o = Options {
        host: "h".into(),
        locks: vec![],
        remote_dir: "torclm".into(),
        mounts: vec!["~/cache/hub".into()],
        model_dir: Some("~/cache/hub/snap".into()),
    };
    let script = remote_script(&o);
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
    let build = script.lines().find(|l| l.contains("oxide build")).unwrap();
    assert!(!build.contains("--mount-ro"), "{build}");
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
