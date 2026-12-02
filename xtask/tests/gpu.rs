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
