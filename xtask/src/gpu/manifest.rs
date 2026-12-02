//! The manifest of a `gpu-checks` run: what the laptop sends, hashed.

use std::path::Path;
use std::process::Command;

use sha2::{Digest, Sha256};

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
