//! The Hugging Face cache's standard layout, as the Hugging Face CLI writes it (documented in
//! `huggingface_hub`'s "Manage the cache" guide):
//!
//! ```text
//! <cache>/models--<owner>--<name>/
//!     blobs/<sha256 or git blob hash>        the files' bytes
//!     snapshots/<commit>/<file>              relative links to ../../blobs/<hash>
//!     refs/<revision>                        the commit a branch or tag points to
//! ```
//!
//! Writing: each file is handled under the lock the Hugging Face CLI takes for the same blob
//! (`<cache>/.locks/models--<owner>--<name>/<hash>.lock`, an exclusive `flock`, waited for when
//! another download holds it), so TorcLM and the CLI never write the same blob at once. The file
//! is downloaded to `blobs/<hash>.incomplete` (opened without following a link, `flock`ed too,
//! and checked to still be the file at that path), checked (the bytes received, their SHA-256
//! for the large files the hub stores that way, and the length on disk), then renamed to
//! `blobs/<hash>` and linked from the snapshot. A blob already present is used only when its
//! length is the listed one.
//! `refs/<revision>` is written last, once every file is in place, so an interrupted download
//! never looks complete. Every folder written to is checked to be inside the cache. Every name
//! used in a path was validated before (the hub id, the revision, the commit, the hashes and the
//! file names).

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use rustix::fs::{FlockOperation, OFlags, flock, statvfs};
use rustix::io::Errno;
use sha2::{Digest, Sha256};
use tracing::{info, warn};

use super::{is_commit, is_revision};
use crate::error::CliError;
use crate::fmt::size;
use crate::logging::Tenths;

/// The files every model snapshot must hold besides the weights.
pub const REQUIRED: &[&str] = &["config.json", "tokenizer.json", "tokenizer_config.json"];

/// The files an EAGLE-3 drafter's snapshot must hold besides the weights (it has no tokenizer).
pub const DRAFTER_REQUIRED: &[&str] = &["config.json"];

/// A file above this size gets a progress line at each tenth.
const LARGE_FILE: u64 = 100 << 20;

/// A file to download, its name and hash validated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileEntry {
    /// The file's name in the repository (top level, allow-listed).
    pub name: String,
    /// Its size in bytes, as listed.
    pub size: u64,
    /// The blob's name: the SHA-256 of a large (LFS) file, else the git blob hash.
    pub blob: String,
    /// The SHA-256 the bytes must have, for a large (LFS) file.
    pub sha256: Option<String>,
}

/// One repository's folder in the cache.
#[derive(Debug, Clone)]
pub struct RepoCache {
    root: PathBuf,
    /// `models--<owner>--<name>`.
    name: String,
    dir: PathBuf,
    /// The files a snapshot must hold besides the weights ([`REQUIRED`] for a model).
    required: &'static [&'static str],
}

impl RepoCache {
    /// The folder of the hub id `id` (already validated) in the cache `root`.
    pub fn new(root: &Path, id: &str) -> RepoCache {
        let name = format!("models--{}", id.replace('/', "--"));
        RepoCache {
            root: root.to_path_buf(),
            dir: root.join(&name),
            name,
            required: REQUIRED,
        }
    }

    /// The same folder, whose snapshots need `required` besides the weights instead of
    /// [`REQUIRED`] (a drafter: [`DRAFTER_REQUIRED`]).
    pub fn requiring(mut self, required: &'static [&'static str]) -> RepoCache {
        self.required = required;
        self
    }

    /// The first file the engine needs that the snapshot `dir` lacks ([`first_missing`] with this
    /// cache's required files).
    pub fn first_missing(&self, dir: &Path) -> Result<Option<String>, CliError> {
        first_missing(dir, self.required)
    }

    /// The cache folder.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The snapshot folder of `commit`.
    pub fn snapshot(&self, commit: &str) -> PathBuf {
        self.dir.join("snapshots").join(commit)
    }

    fn blob_path(&self, blob: &str) -> PathBuf {
        self.dir.join("blobs").join(blob)
    }

    /// Whether the blob of `file` is already in the cache, at its listed length.
    pub fn has_blob(&self, file: &FileEntry) -> bool {
        std::fs::metadata(self.blob_path(&file.blob))
            .is_ok_and(|m| m.is_file() && m.len() == file.size)
    }

    /// The commit `revision` names in the cache: itself for a commit hash, else what
    /// `refs/<revision>` holds (`None` when there is no such ref, or it is not a commit hash).
    fn commit_of(&self, revision: &str) -> Option<String> {
        if is_commit(revision) {
            return Some(revision.to_string());
        }
        let text = std::fs::read_to_string(self.dir.join("refs").join(revision)).ok()?;
        let commit = text.trim();
        is_commit(commit).then(|| commit.to_string())
    }

    /// The commit and snapshot of `revision`, when the snapshot holds every file the engine
    /// reads. Reads the cache only.
    pub fn complete_snapshot(&self, revision: &str) -> Result<Option<(String, PathBuf)>, CliError> {
        debug_assert!(is_revision(revision));
        let Some(commit) = self.commit_of(revision) else {
            return Ok(None);
        };
        let dir = self.snapshot(&commit);
        if !dir.is_dir() {
            return Ok(None);
        }
        Ok(self.first_missing(&dir)?.is_none().then_some((commit, dir)))
    }

    /// Makes the cache folder (it must exist to measure its free space).
    pub fn prepare(&self) -> Result<(), CliError> {
        std::fs::create_dir_all(&self.root).map_err(|e| {
            CliError::failed(format!(
                "cannot make the cache folder {}: {e}",
                self.root.display()
            ))
        })
    }

    /// Bytes free for this user on the cache's filesystem.
    pub fn free_bytes(&self) -> Result<u64, CliError> {
        let stat = statvfs(&self.root).map_err(|e| {
            CliError::failed(format!(
                "cannot read the free space of {}: {e}",
                self.root.display()
            ))
        })?;
        Ok(stat.f_bavail.saturating_mul(stat.f_frsize))
    }

    /// Makes `dir` (inside the repository's folder) and checks that, links resolved, it is
    /// inside the cache: nothing is written through a link that leads out of it.
    fn folder(&self, dir: &Path) -> Result<PathBuf, CliError> {
        let io = |e: io::Error| CliError::failed(format!("{}: {e}", dir.display()));
        std::fs::create_dir_all(dir).map_err(io)?;
        let real = dir.canonicalize().map_err(io)?;
        let root = self.root.canonicalize().map_err(io)?;
        if !real.starts_with(&root) {
            return Err(CliError::failed(format!(
                "{} leads outside the cache {}; refused",
                dir.display(),
                self.root.display()
            )));
        }
        Ok(real)
    }

    /// Puts `file` of `commit` in the cache: downloaded with `get` (which writes the bytes to
    /// its writer and reports bytes done to its callback) unless its blob is there, then linked
    /// from the snapshot.
    pub fn fetch(
        &self,
        file: &FileEntry,
        commit: &str,
        get: impl FnOnce(&mut dyn Write, &mut dyn FnMut(u64)) -> Result<(), CliError>,
    ) -> Result<(), CliError> {
        let blobs = self.folder(&self.dir.join("blobs"))?;
        let _lock = self.lock(file)?;
        if self.has_blob(file) {
            info!("{}: in the cache", file.name);
        } else {
            if self.blob_path(&file.blob).exists() {
                warn!(
                    "{}: the cached copy is not the listed size; downloading it again",
                    file.name
                );
            }
            info!("downloading {} ({})", file.name, size(file.size));
            self.download_blob(file, &blobs, get)?;
        }
        let snapshot = self.folder(&self.snapshot(commit))?;
        link(&snapshot.join(&file.name), &file.blob)
    }

    /// Takes the Hugging Face CLI's lock of `file`'s blob, waiting while another download holds
    /// it. Held until the returned file is dropped.
    fn lock(&self, file: &FileEntry) -> Result<File, CliError> {
        let dir = self.folder(&self.root.join(".locks").join(&self.name))?;
        let path = dir.join(format!("{}.lock", file.blob));
        let io = |e: io::Error| CliError::failed(format!("{}: {e}", path.display()));
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o664)
            .custom_flags(OFlags::NOFOLLOW.bits() as i32)
            .open(&path)
            .map_err(io)?;
        match flock(&lock, FlockOperation::NonBlockingLockExclusive) {
            Ok(()) => return Ok(lock),
            Err(Errno::WOULDBLOCK) => {}
            Err(e) => return Err(io(e.into())),
        }
        info!(
            "{}: another download holds {}; waiting for it",
            file.name,
            path.display()
        );
        flock(&lock, FlockOperation::LockExclusive).map_err(|e| io(e.into()))?;
        Ok(lock)
    }

    fn download_blob(
        &self,
        file: &FileEntry,
        blobs: &Path,
        get: impl FnOnce(&mut dyn Write, &mut dyn FnMut(u64)) -> Result<(), CliError>,
    ) -> Result<(), CliError> {
        let partial = blobs.join(format!("{}.incomplete", file.blob));
        let io = |e: io::Error| CliError::failed(format!("{}: {e}", partial.display()));
        let out = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .custom_flags(OFlags::NOFOLLOW.bits() as i32)
            .open(&partial)
            .map_err(io)?;
        match flock(&out, FlockOperation::NonBlockingLockExclusive) {
            Ok(()) => {}
            Err(Errno::WOULDBLOCK) => {
                return Err(CliError::failed(format!(
                    "another program is writing {} without the Hugging Face cache's lock; \
                     stop it, or remove the file, and try again",
                    partial.display()
                )));
            }
            Err(e) => return Err(io(e.into())),
        }
        // The file locked must be the one at the path (not one renamed or replaced meanwhile).
        let opened = out.metadata().map_err(io)?;
        let at_path = std::fs::symlink_metadata(&partial).map_err(io)?;
        if (opened.dev(), opened.ino()) != (at_path.dev(), at_path.ino()) {
            return Err(CliError::failed(format!(
                "{} changed while it was being opened; try again",
                partial.display()
            )));
        }
        let mut out = out;
        // Both locks are held: no cooperating writer owns this partial file, so it restarts.
        out.set_len(0).map_err(io)?;
        let result = self
            .write_checked(file, &mut out, get)
            .and_then(|()| {
                let on_disk = out.metadata().map_err(io)?.len();
                if on_disk == file.size {
                    Ok(())
                } else {
                    Err(CliError::failed(format!(
                        "{}: {on_disk} bytes on disk, the hub listed {}; refused",
                        file.name, file.size
                    )))
                }
            })
            .and_then(|()| std::fs::rename(&partial, blobs.join(&file.blob)).map_err(io));
        if result.is_err() {
            let _ = std::fs::remove_file(&partial);
        }
        drop(out);
        result
    }

    fn write_checked(
        &self,
        file: &FileEntry,
        out: &mut File,
        get: impl FnOnce(&mut dyn Write, &mut dyn FnMut(u64)) -> Result<(), CliError>,
    ) -> Result<(), CliError> {
        let mut writer = Checked {
            out,
            hasher: Sha256::new(),
            written: 0,
            limit: file.size,
        };
        let mut tenths = Tenths::default();
        let mut progress = |done: u64| {
            if file.size >= LARGE_FILE
                && let Some(percent) = tenths.advance(done, file.size)
            {
                info!(
                    "{} {percent}% ({:.1} / {:.1} GB)",
                    file.name,
                    done as f64 / 1e9,
                    file.size as f64 / 1e9
                );
            }
        };
        get(&mut writer, &mut progress)?;
        if writer.written != file.size {
            return Err(CliError::failed(format!(
                "{}: received {} bytes, the hub listed {}; refused",
                file.name, writer.written, file.size
            )));
        }
        if let Some(expected) = &file.sha256 {
            let actual = hex(&writer.hasher.finalize());
            if &actual != expected {
                return Err(CliError::failed(format!(
                    "{}: its SHA-256 is not the one the hub listed; refused",
                    file.name
                )));
            }
        }
        writer
            .out
            .sync_all()
            .map_err(|e| CliError::failed(format!("{}: {e}", file.name)))
    }

    /// Writes `refs/<revision>` (validated) to hold `commit`.
    pub fn write_ref(&self, revision: &str, commit: &str) -> Result<(), CliError> {
        let path = self.dir.join("refs").join(revision);
        let parent = path.parent().unwrap_or(&self.dir).to_path_buf();
        let parent = self.folder(&parent)?;
        let name = path.file_name().unwrap_or_default();
        let target = parent.join(name);
        // A name of its own for each attempt: a temporary file left by a crash never blocks.
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let temp = parent.join(format!(
            "{}.torclm-{}-{nanos}",
            name.to_string_lossy(),
            std::process::id()
        ));
        let io = |e: io::Error| CliError::failed(format!("{}: {e}", target.display()));
        let mut out = OpenOptions::new()
            .write(true)
            .create_new(true)
            .custom_flags(OFlags::NOFOLLOW.bits() as i32)
            .open(&temp)
            .map_err(io)?;
        let written = out
            .write_all(commit.as_bytes())
            .and_then(|()| out.sync_all());
        let result = written.and_then(|()| std::fs::rename(&temp, &target));
        if result.is_err() {
            let _ = std::fs::remove_file(&temp);
        }
        result.map_err(io)
    }
}

/// A writer to the partial file that hashes what it writes and refuses more than `limit` bytes.
struct Checked<'a> {
    out: &'a mut File,
    hasher: Sha256,
    written: u64,
    limit: u64,
}

impl Write for Checked<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.written + buf.len() as u64 > self.limit {
            return Err(io::Error::other(
                "the hub sent more bytes than it listed for the file",
            ));
        }
        let n = self.out.write(buf)?;
        self.hasher.update(&buf[..n]);
        self.written += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }
}

/// Links `path` to `../../blobs/<blob>` (a link already there is replaced; a regular file is
/// kept, as the Hugging Face CLI leaves it).
fn link(path: &Path, blob: &str) -> Result<(), CliError> {
    let target = Path::new("../../blobs").join(blob);
    let io = |e: io::Error| CliError::failed(format!("{}: {e}", path.display()));
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            if std::fs::read_link(path).map_err(io)? == target {
                return Ok(());
            }
            std::fs::remove_file(path).map_err(io)?;
        }
        Ok(_) => return Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(io(e)),
    }
    std::os::unix::fs::symlink(&target, path).map_err(io)
}

/// The first file the engine needs that `dir` lacks (links followed), or `None`: the
/// `required` files ([`REQUIRED`] for a model), then every shard `model.safetensors.index.json` names, or
/// `model.safetensors` without an index.
pub fn first_missing(dir: &Path, required: &[&str]) -> Result<Option<String>, CliError> {
    for name in required {
        if !dir.join(name).is_file() {
            return Ok(Some(name.to_string()));
        }
    }
    let index = dir.join("model.safetensors.index.json");
    if !index.is_file() {
        let single = "model.safetensors";
        return Ok((!dir.join(single).is_file()).then(|| single.to_string()));
    }
    let text = std::fs::read_to_string(&index)
        .map_err(|e| CliError::failed(format!("{}: {e}", index.display())))?;
    let json: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| CliError::failed(format!("{}: not JSON: {e}", index.display())))?;
    let Some(map) = json.get("weight_map").and_then(|m| m.as_object()) else {
        return Err(CliError::failed(format!(
            "{}: no `weight_map`",
            index.display()
        )));
    };
    for shard in map.values() {
        let Some(shard) = shard.as_str().filter(|s| super::is_allowed(s)) else {
            return Err(CliError::failed(format!(
                "{}: a shard name is not a plain `*.safetensors` file name",
                index.display()
            )));
        };
        if !dir.join(shard).is_file() {
            return Ok(Some(shard.to_string()));
        }
    }
    Ok(None)
}

/// Lowercase hexadecimal.
fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}
