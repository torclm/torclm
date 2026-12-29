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
    let output = torclm(&["chat", "--model", dir.to_str().unwrap(), "--no-think"]);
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
    assert!(stderr(&output).contains("--model"), "{}", stderr(&output));
}

/// The tiny fixture's folder as text.
fn tiny() -> String {
    fixture("").to_str().unwrap().to_string()
}

#[test]
fn the_old_option_names_are_gone() {
    let dir = tiny();
    for old in [
        vec!["serve", "--model", &dir, "--context", "4096"],
        vec!["serve", "--model", &dir, "--kv-tokens", "32768"],
        vec!["serve", "--model", &dir, "--max-running", "4"],
        vec!["serve", "--model", &dir, "--step-rows", "1024"],
        vec!["serve", "--model", &dir, "--prefill-cap", "256"],
        vec!["serve", "--model-dir", &dir],
        vec!["chat", "--model-dir", &dir],
        vec!["chat", "--model", &dir, "--context", "4096"],
        vec!["inspect", &dir, "--context", "4096"],
    ] {
        let output = torclm(&old);
        assert_eq!(
            output.status.code(),
            Some(64),
            "{old:?}: {}",
            stderr(&output)
        );
        assert!(stdout(&output).is_empty(), "{old:?}");
    }
}

#[test]
fn the_model_is_positional_or_an_option_but_not_both_and_not_neither() {
    let dir = tiny();
    for args in [
        vec!["serve"],
        vec!["serve", &dir, "--model", &dir],
        vec!["chat"],
        vec!["chat", &dir, "--model", &dir],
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

#[test]
fn vllm_number_forms_are_judged_before_anything_runs() {
    let dir = tiny();
    for args in [
        vec!["serve", &dir, "--max-model-len", "0"],
        vec!["serve", &dir, "--max-model-len", "1.5K"],
        vec!["serve", &dir, "--max-model-len", "-2"],
        vec![
            "serve",
            &dir,
            "--max-model-len",
            "170141183460469231731687303715884106.0k",
        ],
        vec!["serve", &dir, "--max-model-len", "lots"],
        vec!["serve", &dir, "--kv-cache-memory-bytes", "18GB"],
        vec!["serve", &dir, "--kv-cache-memory-bytes", "0"],
        vec!["serve", &dir, "--max-num-seqs", "0"],
        vec!["inspect", &dir, "--max-model-len", "0"],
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

#[test]
fn only_neutral_vllm_values_are_accepted() {
    let dir = tiny();
    for args in [
        vec!["--dtype", "float16"],
        vec!["--tensor-parallel-size", "2"],
        vec!["--block-size", "32"],
        vec!["--tool-call-parser", "mistral"],
        vec!["--reasoning-parser", "deepseek_r1"],
        vec!["--gpu-memory-utilization", "0"],
        vec!["--gpu-memory-utilization", "1.5"],
        vec!["--gpu-memory-utilization", "most"],
        vec!["--gpu-memory-utilization"],
        vec!["--no-such-vllm-option"],
        vec!["--no-enable-chunked-prefill"],
    ] {
        let mut line = vec!["serve", dir.as_str()];
        line.extend_from_slice(&args);
        let output = torclm(&line);
        assert_eq!(
            output.status.code(),
            Some(64),
            "{args:?}: {}",
            stderr(&output)
        );
    }
}

#[cfg(not(feature = "kernels"))]
#[test]
fn the_new_names_and_the_vllm_forms_are_accepted() {
    let dir = tiny();
    for args in [
        vec!["serve", dir.as_str()],
        vec!["serve", "--model", dir.as_str()],
        vec![
            "serve",
            dir.as_str(),
            "--max-model-len",
            "128k",
            "--kv-cache-memory-bytes",
            "18Gi",
            "--max-num-seqs",
            "4",
            "--max-num-batched-tokens",
            "2k",
            "--long-prefill-token-threshold",
            "256",
        ],
        vec![
            "serve",
            dir.as_str(),
            "--max-model-len",
            "128K",
            "--kv-cache-memory-bytes",
            "18G",
        ],
        vec![
            "serve",
            dir.as_str(),
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "hermes",
            "--reasoning-parser",
            "qwen3",
            "--trust-remote-code",
            "--dtype",
            "bfloat16",
            "--tensor-parallel-size",
            "1",
            "--kv-cache-dtype",
            "auto",
            "--block-size",
            "16",
            "--enable-chunked-prefill",
            "--enforce-eager",
            "--async-scheduling",
        ],
        vec!["serve", dir.as_str(), "--no-async-scheduling"],
        vec!["serve", dir.as_str(), "--gpu-memory-utilization", "0.9"],
        vec![
            "serve",
            dir.as_str(),
            "--gpu-memory-utilization",
            "0.9",
            "--kv-cache-memory-bytes",
            "5Gi",
        ],
        vec!["serve", dir.as_str(), "--max-model-len", "auto"],
        vec!["serve", dir.as_str(), "--max-model-len", "-1"],
        vec!["chat", dir.as_str(), "--max-model-len", "8k"],
        vec!["chat", dir.as_str(), "--max-model-len", "-1"],
        vec!["serve", dir.as_str(), "--enable-prefix-caching"],
        vec!["serve", dir.as_str(), "--no-enable-prefix-caching"],
        vec!["chat", dir.as_str(), "--no-enable-prefix-caching"],
    ] {
        // Parsed, then stopped by the missing kernels (exit 3), not by the command line (64).
        let output = torclm(&args);
        assert_eq!(
            output.status.code(),
            Some(3),
            "{args:?}: {}",
            stderr(&output)
        );
    }
    let output = torclm(&["inspect", &dir, "--max-model-len", "8k"]);
    assert_ne!(output.status.code(), Some(64), "{}", stderr(&output));
    // `inspect` loads nothing and has no cache to switch.
    let output = torclm(&["inspect", &dir, "--no-enable-prefix-caching"]);
    assert_eq!(output.status.code(), Some(64), "{}", stderr(&output));
}

#[cfg(not(feature = "kernels"))]
#[test]
fn the_precision_options_parse_on_every_command() {
    let dir = tiny();
    for command in ["serve", "chat", "bench"] {
        for options in [
            vec!["--kv-cache-dtype", "fp8", "--gemm-a", "fp8"],
            vec!["--kv-cache-dtype", "fp8", "--gemm-a", "fp8:keep=qkv"],
            vec!["--kv-cache-dtype", "bf16", "--gemm-a", "bf16"],
            vec!["--kv-cache-dtype", "auto", "--gemm-a", "auto", "--exact"],
            vec!["--exact", "--kv-cache-dtype", "bf16"],
        ] {
            let mut args = vec![command, dir.as_str()];
            args.extend_from_slice(&options);
            // Parsed, then stopped by the missing kernels (exit 3), not by the command line.
            let output = torclm(&args);
            assert_eq!(
                output.status.code(),
                Some(3),
                "{args:?}: {}",
                stderr(&output)
            );
        }
    }
    let output = torclm(&[
        "inspect",
        &dir,
        "--kv-cache-dtype",
        "fp8",
        "--gemm-a",
        "bf16",
    ]);
    assert_ne!(output.status.code(), Some(64), "{}", stderr(&output));
}

#[test]
fn precision_refusals_exit_64_before_anything_runs() {
    let dir = tiny();
    for command in ["serve", "chat", "bench", "inspect"] {
        let output = torclm(&[command, &dir, "--kv-cache-dtype", "fp16"]);
        assert_eq!(output.status.code(), Some(64), "{command}");
        assert!(stderr(&output).contains("fp16"), "{}", stderr(&output));
        let output = torclm(&[command, &dir, "--gemm-a", "int8"]);
        assert_eq!(output.status.code(), Some(64), "{command}");
        let output = torclm(&[command, &dir, "--gemm-a", "fp8:keep=gate"]);
        assert_eq!(output.status.code(), Some(64), "{command}");
        assert!(stderr(&output).contains("gate_up"), "{}", stderr(&output));
        // `--gemm-a fp4` on weights that are not NVFP4 is refused once the checkpoint is open
        // (`gemm_a_resolution_table`, `check_gemm_a`); this test binary is built without the
        // kernels feature, so it stops at loading them before that point.
        for (flag, value) in [
            ("--gemm-a", "fp8"),
            ("--gemm-a", "fp8:keep=qkv"),
            ("--gemm-a", "fp4"),
            ("--kv-cache-dtype", "fp8"),
        ] {
            let output = torclm(&[command, &dir, "--exact", flag, value]);
            assert_eq!(
                output.status.code(),
                Some(64),
                "{command} {flag}: {}",
                stderr(&output)
            );
            let message = stderr(&output);
            assert!(
                message.contains("`--exact` keeps the KV cache and the activations BF16"),
                "{message}"
            );
            assert!(message.contains(flag), "{message}");
            assert!(stdout(&output).is_empty());
        }
    }
}

#[test]
fn kv_cache_dtype_is_no_longer_a_vllm_no_effect_option() {
    let help = stdout(&torclm(&["serve", "--help"]));
    let (own, vllm) = help
        .split_once("vLLM options accepted without effect")
        .expect("the vLLM heading");
    assert!(own.contains("--kv-cache-dtype <TYPE>"), "{own}");
    assert!(own.contains("--gemm-a <TYPE>"), "{own}");
    assert!(!vllm.contains("--kv-cache-dtype"), "{vllm}");
    assert!(vllm.contains("--block-size"), "{vllm}");
}

/// `torclm` with the hub settings pointed at `cache` and an address nothing listens on.
fn torclm_hub(args: &[&str], cache: &std::path::Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_torclm"))
        .args(args)
        .env_remove("TORCLM_HOST_RESERVE_GIB")
        .env_remove("TORCLM_API_KEY")
        .env_remove("HF_TOKEN")
        .env_remove("HF_HUB_OFFLINE")
        .env("HF_HUB_CACHE", cache)
        .env("HF_HOME", cache)
        .env("HF_ENDPOINT", "http://127.0.0.1:9")
        .output()
        .expect("the torclm binary runs")
}

#[test]
fn a_value_neither_folder_nor_id_exits_64_naming_both_forms() {
    let cache = tempfile::tempdir().unwrap();
    for args in [
        vec!["inspect", "not/a/model"],
        vec!["inspect", "a/../b"],
        vec!["chat", "--model", "bad id"],
        vec!["serve", "--model", "org/name", "--revision", "../x"],
    ] {
        let output = torclm_hub(&args, cache.path());
        assert_eq!(
            output.status.code(),
            Some(64),
            "{args:?}: {}",
            stderr(&output)
        );
        assert!(stdout(&output).is_empty());
    }
    let output = torclm_hub(&["inspect", "a/b/c"], cache.path());
    assert!(
        stderr(&output).contains("owner/name"),
        "{}",
        stderr(&output)
    );
    assert!(stderr(&output).contains("folder"), "{}", stderr(&output));
}

#[test]
fn a_hub_id_offline_and_not_cached_says_what_to_do() {
    let cache = tempfile::tempdir().unwrap();
    for args in [
        vec!["inspect", "org/tiny-model", "--offline"],
        vec![
            "tokenize",
            "org/tiny-model",
            "--messages",
            "m.json",
            "--offline",
        ],
    ] {
        let output = torclm_hub(&args, cache.path());
        assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
        let text = stderr(&output);
        assert!(text.contains("org/tiny-model at revision main"), "{text}");
        assert!(text.contains("hf download org/tiny-model"), "{text}");
        assert!(stdout(&output).is_empty());
    }
    // HF_HUB_OFFLINE does the same.
    let output = Command::new(env!("CARGO_BIN_EXE_torclm"))
        .args(["inspect", "org/tiny-model"])
        .env("HF_HUB_CACHE", cache.path())
        .env("HF_ENDPOINT", "http://127.0.0.1:9")
        .env("HF_HUB_OFFLINE", "1")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).contains("--offline"), "{}", stderr(&output));
}

#[test]
fn model_help_states_the_rule_and_the_alias() {
    for command in ["serve", "chat"] {
        let help = torclm(&[command, "--help"]);
        let text = stdout(&help);
        assert!(text.contains("--model <FOLDER|ID>"), "{text}");
        assert!(!text.contains("model-dir"), "{text}");
        assert!(text.contains("--revision"), "{text}");
        assert!(text.contains("--offline"), "{text}");
        assert!(text.contains("`./`"), "{text}");
    }
}

#[test]
fn context_out_of_range_exits_64() {
    let dir = fixture("");
    for command in ["chat", "inspect"] {
        let mut args = vec![command];
        if command == "chat" {
            args.extend(["--model", dir.to_str().unwrap()]);
        } else {
            args.push(dir.to_str().unwrap());
        }
        args.extend(["--max-model-len", "0"]);
        let output = torclm(&args);
        assert_eq!(
            output.status.code(),
            Some(64),
            "{command}: {}",
            stderr(&output)
        );
        assert!(
            stderr(&output).contains("--max-model-len"),
            "{}",
            stderr(&output)
        );
        assert!(stdout(&output).is_empty());
    }
}

#[cfg(not(feature = "kernels"))]
#[test]
fn serve_without_kernels_exits_3() {
    let dir = fixture("");
    let output = Command::new(env!("CARGO_BIN_EXE_torclm"))
        .args(["serve", "--model", dir.to_str().unwrap()])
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

#[cfg(not(feature = "kernels"))]
#[test]
fn bench_takes_the_model_options_and_without_kernels_exits_3() {
    let dir = fixture("");
    let dir = dir.to_str().unwrap();
    for args in [
        vec!["bench", "--model", dir],
        vec![
            "bench",
            dir,
            "--offline",
            "--max-model-len",
            "32k",
            "--kv-cache-memory-bytes",
            "6Gi",
            "--reproducible",
            "--workloads",
            "decode-b1-short,ttft",
            "--csv",
            "out.csv",
            "--note",
            "CI idle; $(not run) `nor this`",
        ],
    ] {
        let output = torclm(&args);
        assert_eq!(
            output.status.code(),
            Some(3),
            "{args:?}: {}",
            stderr(&output)
        );
        assert!(
            stderr(&output).contains("this build has no GPU kernels"),
            "{}",
            stderr(&output)
        );
        assert!(stdout(&output).is_empty());
    }
    let output = torclm(&["bench", dir, "--max-num-seqs", "4"]);
    assert_eq!(output.status.code(), Some(64), "{}", stderr(&output));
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
        vec!["serve", "--model", dir, "--max-num-seqs", "0"],
        vec!["serve", "--model", dir, "--host", "localhost"],
        vec!["serve", "--model", dir, "--port", "70000"],
        vec!["chat", "--model", dir, "--temperature", "2.5"],
        vec!["chat", "--model", dir, "--temperature", "-1"],
        vec!["chat", "--model", dir, "--seed", "-3"],
        vec!["serve", "--model", dir, "--allowed-host", "box.lan:8000"],
        vec!["serve", "--model", dir, "--allowed-host", "[::1]"],
        vec!["serve", "--model", dir, "--allowed-host", ""],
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

#[test]
fn version_prints_the_release_and_the_commit() {
    let output = torclm(&["--version"]);
    assert!(output.status.success());
    let line = stdout(&output);
    let expected = format!("torclm {} (commit ", env!("CARGO_PKG_VERSION"));
    assert!(line.starts_with(&expected), "{line}");
    assert!(line.trim_end().ends_with(')'), "{line}");
}

/// A pickle file where `model.safetensors` should be: refused with the same exit code for the
/// target model and for an EAGLE-3 drafter (1, a failure, not a wrong command line), before
/// anything is read from it.
#[test]
fn pickle_drafter_exit_code_matches_target_model() {
    let qwen3_config = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/qwen3/tests/fixtures/config.json");
    let pickle: &[u8] = b"\x80\x02}q\x00.";

    // The target: a Qwen3 configuration and a pickle, no safetensors.
    let target = tempfile::tempdir().unwrap();
    std::fs::copy(&qwen3_config, target.path().join("config.json")).unwrap();
    std::fs::write(target.path().join("pytorch_model.bin"), pickle).unwrap();
    let target_output = torclm(&["load", target.path().to_str().unwrap()]);

    // The drafter: a target that opens (a Qwen3 configuration, an empty safetensors file) and a
    // drafter folder holding a pickle.
    let model = tempfile::tempdir().unwrap();
    std::fs::copy(&qwen3_config, model.path().join("config.json")).unwrap();
    let mut empty = 2u64.to_le_bytes().to_vec();
    empty.extend_from_slice(b"{}");
    std::fs::write(model.path().join("model.safetensors"), empty).unwrap();
    let drafter = tempfile::tempdir().unwrap();
    std::fs::write(drafter.path().join("pytorch_model.bin"), pickle).unwrap();
    let spec = format!(
        r#"{{"method": "eagle3", "model": "{}", "num_speculative_tokens": 3}}"#,
        drafter.path().display()
    );
    let drafter_output = torclm(&[
        "load",
        model.path().to_str().unwrap(),
        "--speculative-config",
        &spec,
    ]);
    assert!(
        stderr(&drafter_output).contains("is a pickle file"),
        "{}",
        stderr(&drafter_output)
    );

    assert_eq!(
        target_output.status.code(),
        Some(1),
        "{}",
        stderr(&target_output)
    );
    assert_eq!(
        drafter_output.status.code(),
        target_output.status.code(),
        "{}",
        stderr(&drafter_output)
    );
}
