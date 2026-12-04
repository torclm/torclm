//! The `torclm` binary, run as a user runs it. These tests need no GPU.

use std::path::PathBuf;
use std::process::{Command, Output};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tiny")
        .join(name)
}

fn torclm(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_torclm"))
        .args(args)
        .env_remove("TORCLM_HOST_RESERVE_GIB")
        .env_remove("TORCLM_API_KEY")
        .output()
        .expect("the torclm binary runs")
}

fn tokenize(extra: &[&str]) -> Output {
    let dir = fixture("");
    let messages = fixture("messages.json");
    let mut args = vec![
        "tokenize",
        dir.to_str().unwrap(),
        "--messages",
        messages.to_str().unwrap(),
    ];
    args.extend_from_slice(extra);
    torclm(&args)
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn tokenize_prints_ids() {
    let output = tokenize(&[]);
    assert!(output.status.success(), "{}", stderr(&output));
    let text = stdout(&output);
    // <|user|> hello world <|end|> <|assistant|>
    assert!(text.contains("ids: [1, 4, 5, 3, 2]\n"), "{text}");
    assert!(text.contains("tokens: 5\n"), "{text}");
    assert!(
        text.contains("<|user|> hello world<|end|>\n<|assistant|> "),
        "{text}"
    );
}

#[test]
fn tokenize_without_the_generation_prompt() {
    let output = tokenize(&["--no-generation-prompt", "--thinking", "off"]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(stdout(&output).contains("ids: [1, 4, 5, 3]\n"));
}

#[test]
fn a_missing_model_folder_is_an_error_not_a_panic() {
    let messages = fixture("messages.json");
    let output = torclm(&[
        "tokenize",
        "/nonexistent-torclm-folder",
        "--messages",
        messages.to_str().unwrap(),
    ]);
    assert_eq!(output.status.code(), Some(1));
    assert!(
        stderr(&output).starts_with("error: "),
        "{}",
        stderr(&output)
    );
    assert!(!stderr(&output).contains("panicked"));
}

#[test]
fn inspect_of_an_empty_folder_names_what_is_missing() {
    let dir = fixture("");
    let output = torclm(&["inspect", dir.to_str().unwrap()]);
    assert_eq!(output.status.code(), Some(1));
    assert!(
        stderr(&output).contains("model.safetensors"),
        "{}",
        stderr(&output)
    );
}

#[test]
fn a_bad_reserve_is_refused_before_anything_runs() {
    let dir = fixture("");
    let output = Command::new(env!("CARGO_BIN_EXE_torclm"))
        .args(["inspect", dir.to_str().unwrap()])
        .env("TORCLM_HOST_RESERVE_GIB", "lots")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).contains("TORCLM_HOST_RESERVE_GIB"));
}

#[test]
fn a_wrong_command_line_exits_64_and_help_exits_0() {
    let output = torclm(&["frobnicate"]);
    assert_eq!(output.status.code(), Some(64));
    assert!(!stderr(&output).is_empty());
    let help = torclm(&["--help"]);
    assert_eq!(help.status.code(), Some(0));
    assert!(stdout(&help).contains("inspect"));
}

#[cfg(not(feature = "kernels"))]
#[test]
fn chat_without_kernels_exits_3() {
    let dir = fixture("");
    let output = torclm(&["chat", "--model-dir", dir.to_str().unwrap(), "--no-think"]);
    assert_eq!(output.status.code(), Some(3), "{}", stderr(&output));
    assert!(
        stderr(&output).contains("this build has no GPU kernels"),
        "{}",
        stderr(&output)
    );
    assert!(stdout(&output).is_empty());
}

#[test]
fn chat_needs_a_model_folder() {
    let output = torclm(&["chat"]);
    assert_eq!(output.status.code(), Some(64));
    assert!(
        stderr(&output).contains("--model-dir"),
        "{}",
        stderr(&output)
    );
}

#[test]
fn context_out_of_range_exits_64() {
    let dir = fixture("");
    for command in ["chat", "inspect"] {
        let mut args = vec![command];
        if command == "chat" {
            args.extend(["--model-dir", dir.to_str().unwrap()]);
        } else {
            args.push(dir.to_str().unwrap());
        }
        args.extend(["--context", "0"]);
        let output = torclm(&args);
        assert_eq!(
            output.status.code(),
            Some(64),
            "{command}: {}",
            stderr(&output)
        );
        assert!(stderr(&output).contains("--context"), "{}", stderr(&output));
        assert!(stdout(&output).is_empty());
    }
}

#[cfg(not(feature = "kernels"))]
#[test]
fn serve_without_kernels_exits_3() {
    let dir = fixture("");
    let output = Command::new(env!("CARGO_BIN_EXE_torclm"))
        .args(["serve", "--model-dir", dir.to_str().unwrap()])
        .env_remove("TORCLM_HOST_RESERVE_GIB")
        .env("TORCLM_API_KEY", "cli-test-key-text")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(3), "{}", stderr(&output));
    assert!(
        stderr(&output).contains("this build has no GPU kernels"),
        "{}",
        stderr(&output)
    );
    assert!(stdout(&output).is_empty());
    assert!(!stderr(&output).contains("cli-test-key-text"));
}

#[test]
fn serve_listens_on_localhost_by_default() {
    let help = torclm(&["serve", "--help"]);
    assert_eq!(help.status.code(), Some(0));
    let text = stdout(&help);
    assert!(text.contains("[default: 127.0.0.1]"), "{text}");
    assert!(text.contains("[default: 8000]"), "{text}");
    assert!(text.contains("TORCLM_API_KEY"), "{text}");
}

#[test]
fn serve_and_chat_refuse_bad_numbers_with_64() {
    let dir = fixture("");
    let dir = dir.to_str().unwrap();
    for args in [
        vec!["serve", "--model-dir", dir, "--max-running", "0"],
        vec!["serve", "--model-dir", dir, "--host", "localhost"],
        vec!["serve", "--model-dir", dir, "--port", "70000"],
        vec!["chat", "--model-dir", dir, "--temperature", "2.5"],
        vec!["chat", "--model-dir", dir, "--temperature", "-1"],
        vec!["chat", "--model-dir", dir, "--seed", "-3"],
        vec![
            "serve",
            "--model-dir",
            dir,
            "--allowed-host",
            "box.lan:8000",
        ],
        vec!["serve", "--model-dir", dir, "--allowed-host", "[::1]"],
        vec!["serve", "--model-dir", dir, "--allowed-host", ""],
    ] {
        let output = torclm(&args);
        assert_eq!(
            output.status.code(),
            Some(64),
            "{args:?}: {}",
            stderr(&output)
        );
    }
}
