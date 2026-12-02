//! Structural rules, checked by line-based text scans over the repository's `.rs` files.

use std::fmt;
use std::path::{Path, PathBuf};

/// A rule of the repository.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    /// A model family name outside `models/`.
    ModelName,
    /// `unsafe` outside the kernels and GPU crates.
    Unsafe,
    /// A read of the process environment outside the CLI's `config.rs`.
    EnvRead,
    /// A `.rs` file over the line limit.
    FileTooLong,
    /// A `#[kernel]` function not named `<module>_…`.
    KernelPrefix,
}

impl fmt::Display for Rule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Rule::ModelName => "ModelName",
            Rule::Unsafe => "Unsafe",
            Rule::EnvRead => "EnvRead",
            Rule::FileTooLong => "FileTooLong",
            Rule::KernelPrefix => "KernelPrefix",
        })
    }
}

/// One broken rule at one place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Violation {
    /// Path relative to the checked root.
    pub path: PathBuf,
    /// 1-based line number.
    pub line: usize,
    /// The rule broken.
    pub rule: Rule,
    /// What is wrong, for the human reading the report.
    pub detail: String,
}

/// Model family names: they belong in `models/` only (case-insensitive).
const MODEL_NAMES: [&str; 8] = [
    "qwen", "inkling", "gemma", "bonsai", "llama", "deepseek", "mistral", "nemotron",
];

/// Crates allowed to contain `unsafe`.
const UNSAFE_CRATES: [&str; 2] = ["crates/torclm-kernels", "crates/torclm-gpu"];

/// The one file allowed to read the process environment.
const ENV_FILE: &str = "crates/torclm-cli/src/config.rs";

/// This file spells the patterns it searches for, so its own literals are exempt from the
/// ModelName, Unsafe and EnvRead rules (the one exception; everything else in `xtask/` is checked).
const RULES_FILE: &str = "xtask/src/rules.rs";

const MAX_LINES: usize = 600;

/// Check every rule over the tree at `root`; violations come sorted by path and line.
///
/// Only `.rs` files are scanned. Skipped everywhere: `target/`, `oracles/`, hidden folders.
/// `tests/` folders (fixtures included) are exempt from the content and length rules.
/// `models/` is exempt only at the repository root. `xtask/src/rules.rs` is exempt from the content rules
/// (see `RULES_FILE`).
pub fn check(root: &Path) -> Vec<Violation> {
    let mut files = Vec::new();
    collect(root, root, &mut files);
    files.sort();
    let mut out = Vec::new();
    for rel in files {
        let Ok(text) = std::fs::read_to_string(root.join(&rel)) else {
            continue;
        };
        check_file(&rel, &text, &mut out);
    }
    out
}

fn collect(root: &Path, dir: &Path, files: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if path.is_dir() {
            if name == "target" || name == "oracles" || name.starts_with('.') {
                continue;
            }
            collect(root, &path, files);
        } else if path.extension().is_some_and(|e| e == "rs")
            && let Ok(rel) = path.strip_prefix(root)
        {
            files.push(rel.to_path_buf());
        }
    }
}

fn has_component(rel: &Path, name: &str) -> bool {
    rel.components().any(|c| c.as_os_str() == name)
}

fn check_file(rel: &Path, text: &str, out: &mut Vec<Violation>) {
    // Paths use `/` in the rules below, whatever the platform.
    let unix = rel.to_string_lossy().replace('\\', "/");
    let in_tests = has_component(rel, "tests");
    let is_self = unix == RULES_FILE;
    let mut push = |line: usize, rule: Rule, detail: String| {
        out.push(Violation {
            path: rel.to_path_buf(),
            line,
            rule,
            detail,
        });
    };

    if !in_tests && !is_self && !unix.starts_with("models/") {
        for (i, line) in text.lines().enumerate() {
            let lower = line.to_lowercase();
            for name in MODEL_NAMES {
                if lower.contains(name) {
                    push(
                        i + 1,
                        Rule::ModelName,
                        format!("model family name `{name}` outside models/"),
                    );
                }
            }
        }
    }

    if !is_self
        && !UNSAFE_CRATES
            .iter()
            .any(|c| unix.starts_with(&format!("{c}/")))
    {
        for (i, line) in code_lines(text) {
            if contains_word(line, "unsafe") {
                push(
                    i,
                    Rule::Unsafe,
                    "`unsafe` outside torclm-kernels and torclm-gpu".into(),
                );
            }
        }
    }

    if !in_tests && !is_self && unix != ENV_FILE {
        for (i, line) in code_lines(text) {
            if reads_env(line) {
                push(
                    i,
                    Rule::EnvRead,
                    format!("environment read outside {ENV_FILE}"),
                );
            }
        }
    }

    let total = text.lines().count();
    if !in_tests && total > MAX_LINES && !is_generated(text) {
        push(
            total,
            Rule::FileTooLong,
            format!("{total} lines, the limit is {MAX_LINES}"),
        );
    }

    if let Some(module) = kernel_module(&unix) {
        check_kernel_prefix(text, module, &mut push);
    }
}

/// Non-comment lines with their 1-based numbers.
fn code_lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim_start().starts_with("//"))
        .map(|(i, l)| (i + 1, l))
}

fn is_ident(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// True when `word` appears in `line` as a whole identifier.
fn contains_word(line: &str, word: &str) -> bool {
    line.match_indices(word).any(|(i, _)| {
        let before = line[..i].chars().next_back();
        let after = line[i + word.len()..].chars().next();
        !before.is_some_and(is_ident) && !after.is_some_and(is_ident)
    })
}

/// `env::var`, `env::var_os`, `env::vars`, `env::vars_os` in any path form.
fn reads_env(line: &str) -> bool {
    ["env::var_os", "env::vars_os", "env::vars", "env::var"]
        .iter()
        .any(|p| {
            line.match_indices(p).any(|(i, _)| {
                let after = line[i + p.len()..].chars().next();
                !after.is_some_and(is_ident)
            })
        })
}

fn is_generated(text: &str) -> bool {
    text.lines().take(5).any(|l| l.contains("@generated"))
}

/// For `crates/torclm-kernels/src/<module>.rs` (or `<module>/…`), the module name; `lib`, `main`
/// and `mod` files carry no prefix rule.
fn kernel_module(unix: &str) -> Option<&str> {
    let rest = unix.strip_prefix("crates/torclm-kernels/src/")?;
    let first = rest.split('/').next()?;
    let module = first.strip_suffix(".rs").unwrap_or(first);
    (!matches!(module, "lib" | "main" | "mod")).then_some(module)
}

fn check_kernel_prefix(text: &str, module: &str, push: &mut impl FnMut(usize, Rule, String)) {
    let lines: Vec<&str> = text.lines().collect();
    for (i, line) in lines.iter().enumerate() {
        if line.trim() != "#[kernel]" {
            continue;
        }
        let found = lines[i + 1..]
            .iter()
            .enumerate()
            .find_map(|(j, l)| fn_name(l).map(|n| (i + 2 + j, n)));
        if let Some((at, name)) = found
            && !name.starts_with(&format!("{module}_"))
        {
            push(
                at,
                Rule::KernelPrefix,
                format!("kernel `{name}` must be named `{module}_…`"),
            );
        }
    }
}

/// The name in a line like `pub fn name(`, if it declares a function.
fn fn_name(line: &str) -> Option<&str> {
    let rest = line.trim_start().split("fn ").nth(1)?;
    let end = rest.find(|c: char| !is_ident(c))?;
    Some(&rest[..end])
}
