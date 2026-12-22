//! Structural rules, checked by line-based text scans over the repository's `.rs` files, and two
//! privacy rules over every tracked file: no Python bytecode, no absolute home folder.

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
    /// A file or folder that could not be read: the rules fail closed, never skip.
    Unreadable,
    /// Python bytecode (`*.pyc`, `__pycache__/`): it embeds the absolute paths of the machine
    /// that compiled it.
    Bytecode,
    /// An absolute home folder (`/Users/<name>/`, `/home/<name>/`) in a file: a private path.
    HomePath,
    /// `device-alloc-through-torclm-gpu`: a device allocation (`DeviceBuffer::zeroed`,
    /// `::from_host`, `::uninit…`) in the sources of `torclm-model`, `torclm-kernels`,
    /// `torclm-engine` or a model family, where every allocation goes through
    /// `torclm_gpu::alloc` (which counts them: a step must make none).
    DeviceAlloc,
    /// Inline assembly outside `INLINE_ASM_FILE`, the one module allowed it (`fp4mma`).
    InlineAsm,
}

impl fmt::Display for Rule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Rule::ModelName => "ModelName",
            Rule::Unsafe => "Unsafe",
            Rule::EnvRead => "EnvRead",
            Rule::FileTooLong => "FileTooLong",
            Rule::KernelPrefix => "KernelPrefix",
            Rule::Unreadable => "Unreadable",
            Rule::Bytecode => "Bytecode",
            Rule::HomePath => "HomePath",
            Rule::DeviceAlloc => "DeviceAlloc",
            Rule::InlineAsm => "InlineAsm",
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

/// The one file allowed inline assembly: the NVFP4 tensor-core wrappers.
const INLINE_ASM_FILE: &str = "crates/torclm-kernels/src/fp4mma.rs";

const MAX_LINES: usize = 600;

/// Check every rule over the tree at `root`; violations come sorted by path and line.
///
/// Only `.rs` files are scanned. Skipped everywhere: `target/`, `oracles/`, hidden folders.
/// A file or folder that cannot be read is a violation (`Unreadable`), not a skip.
/// `tests/` folders (fixtures included) are exempt from the content and length rules.
/// `models/` is exempt only at the repository root. `xtask/src/rules.rs` is exempt from the content
/// rules (see `RULES_FILE`).
pub fn check(root: &Path) -> Vec<Violation> {
    let mut files = Vec::new();
    let mut out = Vec::new();
    collect(root, root, &mut files, &mut out);
    files.sort();
    for rel in files {
        match std::fs::read_to_string(root.join(&rel)) {
            Ok(text) => check_file(&rel, &text, &mut out),
            Err(e) => out.push(unreadable(rel, &e)),
        }
    }
    let all = tracked_files(root).unwrap_or_else(|| {
        let mut all = Vec::new();
        collect_all(root, root, &mut all, &mut out);
        all
    });
    check_private(root, &all, &mut out);
    out.sort_by(|a, b| (&a.path, a.line).cmp(&(&b.path, b.line)));
    out
}

/// The home folder the release image's user has: a fixed, public name.
const PUBLIC_HOME: &str = "/home/nonroot/";

/// The privacy rules over `files` (relative to `root`): no Python bytecode, and no absolute home
/// folder (`/Users/<name>/` or `/home/<name>/`, a name starting with a letter or digit, other than
/// the image's `/home/nonroot/`) in any file, read as text whatever it holds.
pub fn check_private(root: &Path, files: &[PathBuf], out: &mut Vec<Violation>) {
    for rel in files {
        let bytecode =
            rel.extension().is_some_and(|e| e == "pyc") || has_component(rel, "__pycache__");
        if bytecode {
            out.push(Violation {
                path: rel.clone(),
                line: 0,
                rule: Rule::Bytecode,
                detail: "Python bytecode embeds the absolute paths of the machine that made it; \
                         remove it (git rm --cached) and keep it ignored"
                    .into(),
            });
            continue;
        }
        let bytes = match std::fs::read(root.join(rel)) {
            Ok(bytes) => bytes,
            Err(e) => {
                out.push(unreadable(rel.clone(), &e));
                continue;
            }
        };
        for (i, line) in String::from_utf8_lossy(&bytes).lines().enumerate() {
            if let Some(path) = home_path(line) {
                out.push(Violation {
                    path: rel.clone(),
                    line: i + 1,
                    rule: Rule::HomePath,
                    detail: format!("absolute home folder `{path}`: a private path"),
                });
            }
        }
    }
}

/// The first absolute home folder in `line`, if any.
fn home_path(line: &str) -> Option<&str> {
    for prefix in ["/Users/", "/home/"] {
        let mut from = 0;
        while let Some(at) = line[from..].find(prefix) {
            let start = from + at;
            let rest = &line[start + prefix.len()..];
            let name_len = rest
                .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-')))
                .unwrap_or(rest.len());
            let name = &rest[..name_len];
            let closed = rest[name_len..].starts_with('/');
            let candidate = &line[start..start + prefix.len() + name_len + usize::from(closed)];
            if closed
                && name.starts_with(|c: char| c.is_ascii_alphanumeric())
                && candidate != PUBLIC_HOME
            {
                return Some(candidate);
            }
            from = start + prefix.len();
        }
    }
    None
}

/// The files git tracks under `root`, or `None` when git cannot say (not a repository, no git,
/// a worktree whose repository is not visible): then every file is checked.
fn tracked_files(root: &Path) -> Option<Vec<PathBuf>> {
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["ls-files", "-z"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(
        out.stdout
            .split(|&b| b == 0)
            .filter(|p| !p.is_empty())
            .map(|p| PathBuf::from(String::from_utf8_lossy(p).into_owned()))
            .collect(),
    )
}

/// Every file under `dir`, skipping `target/` and hidden folders.
fn collect_all(root: &Path, dir: &Path, files: &mut Vec<PathBuf>, out: &mut Vec<Violation>) {
    let relative = |p: &Path| p.strip_prefix(root).unwrap_or(p).to_path_buf();
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => {
            out.push(unreadable(relative(dir), &e));
            return;
        }
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if path.is_dir() {
            if name != "target" && !name.starts_with('.') {
                collect_all(root, &path, files, out);
            }
        } else if !name.starts_with('.') {
            files.push(relative(&path));
        }
    }
}

fn unreadable(path: PathBuf, error: &std::io::Error) -> Violation {
    Violation {
        path,
        line: 0,
        rule: Rule::Unreadable,
        detail: format!("cannot be read ({error}); the rules cannot vouch for it"),
    }
}

fn collect(root: &Path, dir: &Path, files: &mut Vec<PathBuf>, out: &mut Vec<Violation>) {
    let relative = |p: &Path| p.strip_prefix(root).unwrap_or(p).to_path_buf();
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => {
            out.push(unreadable(relative(dir), &e));
            return;
        }
    };
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(e) => {
                out.push(unreadable(relative(dir), &e));
                continue;
            }
        };
        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if path.is_dir() {
            if name == "target" || name == "oracles" || name.starts_with('.') {
                continue;
            }
            collect(root, &path, files, out);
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

    if !in_tests && !is_self && counted_crate(&unix) {
        for (i, line) in code_lines(text) {
            if let Some(call) = device_alloc(line) {
                push(
                    i,
                    Rule::DeviceAlloc,
                    format!(
                        "`DeviceBuffer::{call}` outside torclm-gpu: allocate through \
                         `torclm_gpu::alloc` (device-alloc-through-torclm-gpu)"
                    ),
                );
            }
        }
    }

    if !is_self && unix != INLINE_ASM_FILE {
        for (i, line) in code_lines(text) {
            if inline_asm(line) {
                push(
                    i,
                    Rule::InlineAsm,
                    format!("inline assembly outside {INLINE_ASM_FILE}"),
                );
            }
        }
    }

    if let Some(module) = kernel_module(&unix) {
        check_kernel_prefix(text, module, &mut push);
    }
}

/// A line calling `ptx_asm`, `asm` or `global_asm` (spaces before `!` too) or importing one.
fn inline_asm(line: &str) -> bool {
    let compact: String = line.chars().filter(|c| !c.is_whitespace()).collect();
    let import = line.trim_start().starts_with("use ") || line.trim_start().starts_with("pub use ");
    ["ptx_asm", "asm", "global_asm"].iter().any(|m| {
        (import && contains_word(line, m))
            || compact
                .match_indices(&format!("{m}!"))
                .any(|(j, _)| !compact[..j].chars().next_back().is_some_and(is_ident))
    })
}

/// The sources whose device allocations must go through `torclm_gpu::alloc`.
const COUNTED_CRATES: [&str; 3] = [
    "crates/torclm-model/src/",
    "crates/torclm-kernels/src/",
    "crates/torclm-engine/src/",
];

/// `crates/torclm-{model,kernels,engine}/src/…` and `models/<family>/src/…`.
fn counted_crate(unix: &str) -> bool {
    COUNTED_CRATES.iter().any(|c| unix.starts_with(c))
        || unix
            .strip_prefix("models/")
            .and_then(|rest| rest.split_once('/'))
            .is_some_and(|(_, rest)| rest.starts_with("src/"))
}

/// The allocating constructor a line calls on `DeviceBuffer` (`zeroed`, `from_host` or
/// `uninit…`), with or without a turbofish (`DeviceBuffer::<u32>::zeroed(`).
fn device_alloc(line: &str) -> Option<&'static str> {
    const TYPE: &str = "DeviceBuffer::";
    line.match_indices(TYPE).find_map(|(i, _)| {
        if line[..i].chars().next_back().is_some_and(is_ident) {
            return None;
        }
        let mut rest = &line[i + TYPE.len()..];
        if let Some(generic) = rest.strip_prefix('<') {
            // Skip the turbofish's balanced angle brackets, then `::`.
            let mut depth = 1usize;
            let end = generic.char_indices().find_map(|(j, c)| {
                match c {
                    '<' => depth += 1,
                    '>' => depth -= 1,
                    _ => {}
                }
                (depth == 0).then_some(j)
            })?;
            rest = generic[end + 1..].strip_prefix("::")?;
        }
        ["zeroed(", "from_host(", "uninit"]
            .into_iter()
            .find(|call| rest.starts_with(call))
            .map(|call| call.trim_end_matches('('))
    })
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
    for (at, name) in kernel_functions(text) {
        if !name.starts_with(&format!("{module}_")) {
            push(
                at,
                Rule::KernelPrefix,
                format!("kernel `{name}` must be named `{module}_…`"),
            );
        }
    }
}

/// The names a kernel attribute is spelled with: `kernel`, `cuda_device::kernel`, and every
/// name `kernel` is imported under (`use cuda_device::kernel as k;`, also inside braces).
fn kernel_names(text: &str) -> Vec<String> {
    let mut names = vec!["kernel".to_string(), "cuda_device::kernel".to_string()];
    // Whole `use` items, however many lines they take, up to their `;`.
    let mut items: Vec<String> = Vec::new();
    let mut open = false;
    for line in text.lines().map(str::trim) {
        let starts_use = line.starts_with("use ")
            || line.starts_with("pub use ")
            || (line.starts_with("pub(") && line.contains(") use "));
        if !open && !starts_use {
            continue;
        }
        if !open {
            items.push(String::new());
        }
        let item = items.last_mut().expect("an item was started");
        item.push_str(line);
        item.push(' ');
        open = !line.contains(';');
    }
    for line in &items {
        for (i, _) in line.match_indices("kernel as ") {
            let before_ok = !line[..i].chars().next_back().is_some_and(is_ident);
            let alias: String = line[i + "kernel as ".len()..]
                .trim_start()
                .chars()
                .take_while(|&c| is_ident(c))
                .collect();
            if before_ok && !alias.is_empty() && !names.contains(&alias) {
                names.push(alias);
            }
        }
    }
    names
}

/// For a line that starts with a kernel attribute (`#[kernel]`, `#[kernel(…)]`, the same behind
/// the `cuda_device::` path or an import's alias), what follows the attribute on the line:
/// empty when the attribute is alone, the signature when it is on the same line.
fn kernel_attribute_rest<'a>(trimmed: &'a str, names: &[String]) -> Option<&'a str> {
    let body = trimmed.strip_prefix("#[")?;
    names.iter().find_map(|name| {
        let rest = body.strip_prefix(name.as_str())?;
        let rest = match rest.chars().next()? {
            ']' => &rest[1..],
            '(' => &rest[rest.find(")]")? + 2..],
            _ => return None,
        };
        Some(rest.trim())
    })
}

/// The `#[kernel]` functions of a source text, as `(1-based line of the function, name)`,
/// whatever their visibility, other attributes (also over several lines) and doc lines, and
/// whether the attribute is on its own line or on the signature's, under its own name or an
/// imported one (`use cuda_device::kernel as k;`).
pub fn kernel_functions(text: &str) -> Vec<(usize, String)> {
    let names = kernel_names(text);
    let lines: Vec<&str> = text.lines().collect();
    let mut found = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let Some(mut rest) = kernel_attribute_rest(line.trim(), &names) else {
            continue;
        };
        // Other attributes on the same line, then the signature (if it is there).
        while rest.starts_with("#[") {
            match rest.find(']') {
                Some(end) => rest = rest[end + 1..].trim(),
                None => break,
            }
        }
        if let Some(name) = fn_name(rest) {
            found.push((i + 1, name.to_string()));
            continue;
        }
        for (j, next) in lines.iter().enumerate().skip(i + 1) {
            let next = next.trim();
            if next.starts_with("//") {
                continue;
            }
            if kernel_attribute_rest(next, &names).is_some() {
                break;
            }
            if let Some(name) = fn_name(next) {
                found.push((j + 1, name.to_string()));
                break;
            }
        }
    }
    found
}

/// The name in a function signature line (`fn f(`, `pub fn f(`, `pub(crate) unsafe fn f(` …).
fn fn_name(line: &str) -> Option<&str> {
    let mut rest = line;
    // Skip visibility and qualifiers.
    loop {
        let before = rest;
        rest = rest.trim_start();
        if let Some(r) = rest.strip_prefix("pub(") {
            rest = r.split_once(')')?.1;
        }
        for q in ["pub ", "unsafe ", "const ", "async ", "extern "] {
            if let Some(r) = rest.strip_prefix(q) {
                rest = r;
            }
        }
        if rest == before {
            break;
        }
    }
    let rest = rest.strip_prefix("fn ")?.trim_start();
    let end = rest.find(|c: char| !is_ident(c)).unwrap_or(rest.len());
    (end > 0).then(|| &rest[..end])
}
