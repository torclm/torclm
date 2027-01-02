//! The console's rules (`crates/torclm-console`): every vendored file (Preact, htm, the fonts)
//! matches the SHA-256 pinned in `vendor.lock` and every file there is pinned; and no file the
//! browser loads names another origin (the console fetches nothing from elsewhere at run time).

use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::rules::{Rule, Violation};

/// The console crate, its files, its lock.
const CRATE: &str = "crates/torclm-console";
const WEB: &str = "crates/torclm-console/web";
const LOCK: &str = "crates/torclm-console/vendor.lock";

/// The folders whose every file must be pinned.
const PINNED_DIRS: [&str; 2] = ["vendor", "fonts"];

/// XML namespace names the DOM needs: names, never fetched.
const NAMESPACES: [&str; 4] = [
    "http://www.w3.org/2000/svg",
    "http://www.w3.org/1999/xhtml",
    "http://www.w3.org/1998/Math/MathML",
    "http://www.w3.org/1999/xlink",
];

/// Checks the console's files under `root` (nothing when the crate is absent).
pub fn check(root: &Path, out: &mut Vec<Violation>) {
    if !root.join(CRATE).is_dir() {
        return;
    }
    check_lock(root, out);
    let mut files = Vec::new();
    walk(&root.join(WEB), &mut files);
    for file in files {
        let rel = file.strip_prefix(root).unwrap_or(&file).to_path_buf();
        let text_kind = file.extension().is_some_and(|e| {
            ["js", "mjs", "css", "html", "svg", "json"]
                .iter()
                .any(|k| e == *k)
        });
        if !text_kind {
            continue;
        }
        match std::fs::read_to_string(&file) {
            Ok(text) => {
                for (line, url) in external_urls(&text) {
                    out.push(violation(
                        &rel,
                        line,
                        format!("a URL to another origin: {url}"),
                    ));
                }
            }
            Err(e) => out.push(violation(&rel, 0, format!("cannot read: {e}"))),
        }
    }
}

fn violation(path: &Path, line: usize, detail: String) -> Violation {
    Violation {
        path: path.to_path_buf(),
        line,
        rule: Rule::Console,
        detail,
    }
}

/// `vendor.lock`: lines `<sha256>  <path under web/>  <source>  <licence>`; `#` comments.
fn check_lock(root: &Path, out: &mut Vec<Violation>) {
    let lock = Path::new(LOCK);
    let Ok(text) = std::fs::read_to_string(root.join(LOCK)) else {
        out.push(violation(lock, 0, "missing".to_string()));
        return;
    };
    let mut pinned = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut fields = line.split_whitespace();
        let (Some(sum), Some(path)) = (fields.next(), fields.next()) else {
            out.push(violation(
                lock,
                i + 1,
                "a line without a sum and a path".to_string(),
            ));
            continue;
        };
        pinned.push(path.to_string());
        match std::fs::read(root.join(WEB).join(path)) {
            Ok(bytes) => {
                let hex: String = Sha256::digest(&bytes)
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect();
                if hex != sum {
                    out.push(violation(
                        lock,
                        i + 1,
                        format!("{path}: sha256 {hex}, pinned {sum}"),
                    ));
                }
            }
            Err(e) => out.push(violation(lock, i + 1, format!("{path}: {e}"))),
        }
    }
    for dir in PINNED_DIRS {
        let mut files = Vec::new();
        walk(&root.join(WEB).join(dir), &mut files);
        for file in files {
            let rel = file.strip_prefix(root.join(WEB)).unwrap_or(&file);
            let rel = rel.to_string_lossy().replace('\\', "/");
            if !pinned.contains(&rel) {
                out.push(violation(lock, 0, format!("{rel} is not pinned")));
            }
        }
    }
}

fn walk(dir: &Path, files: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            walk(&path, files);
        } else {
            files.push(path);
        }
    }
}

/// URLs to another origin in `text`, with their line: `http://`, `https://` and
/// protocol-relative `//host/…` after `url(`, `src=`, `href=` or an import, outside the XML
/// namespace names.
pub fn external_urls(text: &str) -> Vec<(usize, String)> {
    let mut found = Vec::new();
    for (i, line) in text.lines().enumerate() {
        for scheme in ["http://", "https://", "url(//", "\"//", "'//"] {
            let mut from = 0;
            while let Some(at) = line[from..].find(scheme) {
                let start = from + at;
                let end = line[start..]
                    .find(|c: char| c.is_whitespace() || matches!(c, ')' | '`' | '<' | '>'))
                    .map_or(line.len(), |e| start + e);
                let url = line[start..end].trim_matches(|c| c == '"' || c == '\'');
                let relative_scheme = !scheme.contains(':') || scheme.starts_with("url(");
                let named = relative_scheme && url.trim_start_matches("url(").starts_with("//");
                if (named || !relative_scheme) && !NAMESPACES.iter().any(|n| url.starts_with(n)) {
                    found.push((i + 1, url.to_string()));
                }
                from = end.max(start + 1);
            }
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_external_urls_and_spares_namespaces() {
        assert!(external_urls("const s = 'http://www.w3.org/2000/svg';").is_empty());
        assert!(external_urls("import x from './lib.js'").is_empty());
        assert_eq!(
            external_urls("import x from 'https://cdn.example/x.js'").len(),
            1
        );
        assert_eq!(
            external_urls("a { src: url(//fonts.example/a.woff2) }").len(),
            1
        );
        assert_eq!(
            external_urls("<script src=\"//cdn.example/a.js\">").len(),
            1
        );
        assert_eq!(external_urls("fetch(\"http://198.51.100.1/x\")")[0].0, 1);
    }

    #[test]
    fn the_repository_console_is_clean() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let mut out = Vec::new();
        check(root, &mut out);
        assert!(out.is_empty(), "{out:?}");
    }
}
