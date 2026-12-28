//! A model given as a folder or as a Hugging Face hub id, made a folder before anything else runs.
//!
//! **Folder or id.** A value that names an existing folder is a folder. A value starting with
//! `/`, `./`, `../` or `~` is always a folder (missing: "no such folder"; `~` is not expanded).
//! Otherwise a valid hub id is a hub id, and anything else is a wrong command line. A valid id
//! follows the hub's own rule: `name` or `owner/name`, ASCII letters, digits, `-`, `_`, `.`; no
//! part starting or ending with `.` or `-`, no `--` or `..`, not ending with `.git`, at most 96
//! characters a part. (`--` separates the parts in the cache's folder names, so an id holding one
//! could share a folder with another id.)
//!
//! **A hub id** is looked up in the Hugging Face cache first ([`cache`]): the snapshot of the
//! revision's commit, if it holds every file the engine reads, is used without any network call.
//! Otherwise (unless offline) the repository's files at the revision are listed (one call), only
//! the allow-list is kept ([`ALLOWED_FILES`] and `*.safetensors` at the top level), the free disk
//! space is checked, and the files are downloaded one by one into the cache's standard layout
//! ([`client`] for HTTP). The rest of the engine sees the snapshot folder.

mod cache;
mod client;
#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};

use torclm_model::eagle3::{Pin, PinnedDrafter};
use tracing::info;

use crate::config::HubConfig;
use crate::error::CliError;
use crate::fmt::size;
use cache::{FileEntry, RepoCache};
use client::{Client, HubError};

/// The files taken from a repository besides its top-level `*.safetensors`.
pub const ALLOWED_FILES: [&str; 6] = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
];

/// The revision used when `--revision` is not given.
pub const DEFAULT_REVISION: &str = "main";

/// Free space kept on the cache's filesystem beyond the download.
const DISK_MARGIN: u64 = 2 << 30;

/// The largest file believed: 1 TiB (a model's shards are a few GB each).
const MAX_FILE: u64 = 1 << 40;

/// The longest part of a hub id.
const MAX_ID_PART: usize = 96;

/// What `--model` (or the positional model) names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelArg {
    /// A folder on this machine.
    Folder(PathBuf),
    /// A Hugging Face hub id (`name` or `owner/name`).
    Hub(String),
}

/// A model made a folder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Model {
    /// The folder the engine reads.
    pub dir: PathBuf,
    /// The hub id, when the model came from the hub.
    pub hub_id: Option<String>,
}

/// How a hub id is fetched: the command line's part.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fetch {
    /// A branch, a tag or a commit.
    pub revision: String,
    /// `--offline`: the cache only.
    pub offline: bool,
}

/// The rule, for messages.
const BOTH_FORMS: &str = "give a folder (`/path/to/model`, `./model`) or a Hugging Face model \
    id (`owner/name`: letters, digits, `-`, `_`, `.`)";

/// Whether `id` is a valid hub id.
pub fn is_hub_id(id: &str) -> bool {
    let parts: Vec<&str> = id.split('/').collect();
    parts.len() <= 2
        && parts.iter().all(|part| {
            !part.is_empty()
                && part.len() <= MAX_ID_PART
                && part
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
                && !part.starts_with(['.', '-'])
                && !part.ends_with(['.', '-'])
        })
        && !id.contains("--")
        && !id.contains("..")
        && !id.ends_with(".git")
}

/// The hub id a model folder stands for when it is a snapshot inside a Hugging Face cache:
/// `.../models--<owner>--<name>/snapshots/<40 lowercase hex>` gives `<owner>/<name>` (and
/// `models--<name>` gives `<name>`), so the served name is not the commit hash.
///
/// Decided on the path as given (a trailing `/` ignored): no symlink is resolved and no file is
/// read. The metadata is not a source: `config.json`'s `_name_or_path` is often absent or a
/// local path. The decoded id must pass [`is_hub_id`] (which forbids `--` inside a part, so
/// splitting on `--` is unambiguous). This only names the model; it never asks to contact the
/// hub, which is why it is not [`Model::hub_id`].
pub fn cache_snapshot_id(dir: &Path) -> Option<String> {
    let text = dir.to_str()?.trim_end_matches('/');
    let mut parts = text.rsplit('/');
    let commit = parts.next()?;
    let snapshots = parts.next()?;
    let repository = parts.next()?;
    let is_commit = commit.len() == 40
        && commit
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    if !is_commit || snapshots != "snapshots" {
        return None;
    }
    let encoded = repository.strip_prefix("models--")?;
    let pieces: Vec<&str> = encoded.split("--").collect();
    let id = match pieces.as_slice() {
        [name] => (*name).to_string(),
        [owner, name] => format!("{owner}/{name}"),
        _ => return None,
    };
    is_hub_id(&id).then_some(id)
}

/// Whether `revision` is a branch, tag or commit name we accept: `/`-separated parts of ASCII
/// letters, digits, `-`, `_`, `.`, none empty or starting with `.` (so no `..`).
pub fn is_revision(revision: &str) -> bool {
    !revision.is_empty()
        && revision.len() <= 255
        && revision.split('/').all(|part| {
            !part.is_empty()
                && !part.starts_with('.')
                && part
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        })
}

/// Whether `text` is a full commit hash: 40 lowercase hexadecimal digits.
pub fn is_commit(text: &str) -> bool {
    text.len() == 40 && is_lower_hex(text)
}

/// Lowercase hexadecimal digits only (and at least one).
fn is_lower_hex(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Reads a model value: a folder or a hub id (see the module's rule).
pub fn parse_model(value: &str) -> Result<ModelArg, CliError> {
    let path = Path::new(value);
    let path_like = value.starts_with(['/', '~'])
        || value.starts_with("./")
        || value.starts_with("../")
        || value == "."
        || value == "..";
    if path_like {
        return if path.is_dir() {
            Ok(ModelArg::Folder(path.to_path_buf()))
        } else {
            let note = if value.starts_with('~') {
                " (`~` is not expanded here: give the full path)"
            } else {
                ""
            };
            Err(CliError::failed(format!("no such folder: {value}{note}")))
        };
    }
    if !value.is_empty() && path.is_dir() {
        return Ok(ModelArg::Folder(path.to_path_buf()));
    }
    if is_hub_id(value) {
        Ok(ModelArg::Hub(value.to_string()))
    } else {
        Err(CliError::Usage(format!(
            "`{value}` is neither a folder nor a Hugging Face model id: {BOTH_FORMS}"
        )))
    }
}

/// Makes `value` a folder: as it is, or from the hub's cache, downloading when missing.
pub fn resolve(value: &str, fetch: &Fetch, config: &HubConfig) -> Result<Model, CliError> {
    match parse_model(value)? {
        ModelArg::Folder(dir) => Ok(Model { dir, hub_id: None }),
        ModelArg::Hub(id) => {
            let dir = resolve_hub(&id, fetch, config, cache::REQUIRED)?;
            Ok(Model {
                dir,
                hub_id: Some(id),
            })
        }
    }
}

/// An EAGLE-3 drafter made a folder, and how its file is trusted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Drafter {
    /// The folder.
    pub dir: PathBuf,
    /// [`Pin::Pinned`] from the hub (its revision and SHA-256 are the pinned ones), [`Pin::Logged`]
    /// for a folder.
    pub pin: Pin,
}

/// Makes the `model` of `--speculative-config`'s `eagle3` a folder. A folder is taken as it is
/// (its SHA-256 logged when it is opened). A hub id must be the drafter the target's family pins
/// (`pinned`): it is fetched at the pinned revision, whatever `--revision` says (that flag is the
/// target's), from the cache or downloaded (the download checks each file against the SHA-256 the
/// hub lists, and the weights are held to the pinned SHA-256 when opened). Any other hub id is
/// refused: give its folder.
pub fn resolve_drafter(
    value: &str,
    pinned: Option<PinnedDrafter>,
    offline: bool,
    config: &HubConfig,
) -> Result<Drafter, CliError> {
    match (parse_model(value)?, pinned) {
        (ModelArg::Folder(dir), _) => Ok(Drafter {
            dir,
            pin: Pin::Logged,
        }),
        (ModelArg::Hub(id), Some(p)) if id == p.id => {
            let fetch = Fetch {
                revision: p.revision.to_string(),
                offline,
            };
            let dir = resolve_hub(&id, &fetch, config, cache::DRAFTER_REQUIRED)?;
            Ok(Drafter {
                dir,
                pin: Pin::Pinned(p),
            })
        }
        (ModelArg::Hub(id), Some(p)) => Err(CliError::Usage(format!(
            "--speculative-config: the eagle3 drafter `{id}` is not one TorcLM fetches; the hub \
             drafter for this model is {} (revision {}), and any other is given as a folder",
            p.id, p.revision
        ))),
        (ModelArg::Hub(id), None) => Err(CliError::Usage(format!(
            "--speculative-config: no eagle3 drafter is fetched from the hub for this model; \
             give `{id}` as a folder"
        ))),
    }
}

/// The snapshot folder of `id` at `fetch.revision`, holding `required` besides the weights.
fn resolve_hub(
    id: &str,
    fetch: &Fetch,
    config: &HubConfig,
    required: &'static [&'static str],
) -> Result<PathBuf, CliError> {
    let revision = fetch.revision.as_str();
    if !is_revision(revision) {
        return Err(CliError::Usage(format!(
            "--revision `{revision}` is not a branch, tag or commit name"
        )));
    }
    let root = config.cache.as_ref().ok_or_else(|| {
        CliError::failed(
            "no Hugging Face cache folder: set HF_HUB_CACHE or HF_HOME (HOME is not set)",
        )
    })?;
    let repo = RepoCache::new(root, id).requiring(required);
    if let Some((commit, dir)) = repo.complete_snapshot(revision)? {
        info!(folder = %dir.display(), "model {id} at {commit} (cache)");
        return Ok(dir);
    }
    if fetch.offline || config.offline {
        let revision_flag = if revision == DEFAULT_REVISION {
            String::new()
        } else {
            format!(" --revision {revision}")
        };
        return Err(CliError::failed(format!(
            "{id} at revision {revision} is not in the Hugging Face cache ({}) and downloads \
             are off (--offline or HF_HUB_OFFLINE): run without --offline, or fetch it first \
             with `hf download {id}{revision_flag}`",
            root.display()
        )));
    }
    let client = Client::new(&config.endpoint, config.token.clone())
        .map_err(|e| CliError::failed(format!("HF_ENDPOINT: {e}")))?;
    let dir = download(&client, &repo, id, revision, config.token.is_some())?;
    Ok(dir)
}

/// Lists, checks and downloads the allow-listed files of `id` at `revision`; the snapshot.
fn download(
    client: &Client,
    repo: &RepoCache,
    id: &str,
    revision: &str,
    has_token: bool,
) -> Result<PathBuf, CliError> {
    let failed = |e: HubError| hub_failure(e, id, revision, client.endpoint(), has_token);
    info!("looking up {id} at {revision} on {}", client.endpoint());
    let listing = client.listing(id, revision).map_err(failed)?;
    if !is_commit(&listing.commit) {
        return Err(CliError::failed(format!(
            "the hub answered for {id} with a commit that is not a 40-digit hash; refused"
        )));
    }
    if is_commit(revision) && listing.commit != revision {
        return Err(CliError::failed(format!(
            "the hub answered for {id} at {revision} with another commit; refused"
        )));
    }
    let files = select(&listing.files)?;
    if !files.iter().any(|f| f.name.ends_with(".safetensors")) {
        return Err(CliError::failed(format!(
            "{id} at {revision} has no .safetensors files: TorcLM reads safetensors only"
        )));
    }
    // Sizes are the server's numbers: summed without wrapping, an absurd total is refused.
    let sum = |sizes: Vec<u64>| {
        sizes
            .into_iter()
            .try_fold(0u64, u64::checked_add)
            .ok_or_else(|| {
                CliError::failed(format!(
                    "the hub listed sizes for {id} whose total does not fit in 64 bits; refused"
                ))
            })
    };
    let total = sum(files.iter().map(|f| f.size).collect())?;
    let missing = sum(files
        .iter()
        .filter(|f| !repo.has_blob(f))
        .map(|f| f.size)
        .collect())?;
    info!(
        "{id} at {}: {} files, {} ({} to download)",
        listing.commit,
        files.len(),
        size(total),
        size(missing)
    );
    repo.prepare()?;
    let free = repo.free_bytes()?;
    if missing.saturating_add(DISK_MARGIN) > free {
        return Err(CliError::failed(format!(
            "{id} needs {} more in {} and {} is free (2 GiB kept as a margin); free some space \
             or set HF_HUB_CACHE to a larger disk",
            size(missing),
            repo.root().display(),
            size(free)
        )));
    }
    for file in &files {
        repo.fetch(file, &listing.commit, |out, progress| {
            client
                .download(id, &listing.commit, &file.name, out, progress)
                .map_err(failed)
        })?;
    }
    let dir = repo.snapshot(&listing.commit);
    if let Some(absent) = repo.first_missing(&dir)? {
        return Err(CliError::failed(format!(
            "{id} at {revision} was downloaded but `{absent}` is missing from it; TorcLM needs \
             config.json, the weights and (for a model) tokenizer.json and tokenizer_config.json"
        )));
    }
    if revision != listing.commit {
        repo.write_ref(revision, &listing.commit)?;
    }
    info!(folder = %dir.display(), "model {id} at {} (downloaded)", listing.commit);
    Ok(dir)
}

/// The allow-listed files of a listing, small files first and the weights last (so a snapshot
/// whose weights are all there has the rest too). A name a hub can never list (a `..` part, a
/// backslash, a leading `/`, a control character) is refused; other names off the list,
/// subfolders included, are skipped.
fn select(files: &[client::RemoteFile]) -> Result<Vec<FileEntry>, CliError> {
    let mut chosen = Vec::new();
    for file in files {
        let name = file.name.as_str();
        let hostile = name.is_empty()
            || name.starts_with('/')
            || name.contains('\\')
            || name.split('/').any(|part| part == ".." || part == ".")
            || name.chars().any(char::is_control);
        if hostile {
            return Err(CliError::failed(format!(
                "the hub listed a file name no repository can hold ({name:?}); refused"
            )));
        }
        if !is_allowed(name) {
            continue;
        }
        let blob = match (&file.lfs_sha256, &file.blob_id) {
            (Some(sha), _) if sha.len() == 64 && is_lower_hex(sha) => sha.clone(),
            (None, Some(oid)) if oid.len() == 40 && is_lower_hex(oid) => oid.clone(),
            _ => {
                return Err(CliError::failed(format!(
                    "the hub listed `{name}` without a valid content hash; refused"
                )));
            }
        };
        if file.size > MAX_FILE {
            return Err(CliError::failed(format!(
                "the hub listed `{name}` at {} bytes, more than any model file; refused",
                file.size
            )));
        }
        chosen.push(FileEntry {
            name: name.to_string(),
            size: file.size,
            blob,
            sha256: file.lfs_sha256.clone(),
        });
    }
    chosen.sort_by_key(|f| (f.name.ends_with(".safetensors"), f.name.clone()));
    Ok(chosen)
}

/// Whether `name` is one of the files TorcLM takes: a name of [`ALLOWED_FILES`], or a top-level
/// `*.safetensors` of plain characters.
pub fn is_allowed(name: &str) -> bool {
    if ALLOWED_FILES.contains(&name) {
        return true;
    }
    name.len() > ".safetensors".len()
        && name.ends_with(".safetensors")
        && !name.starts_with('.')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

/// The message for a failed hub call. A token is never shown, only whether one was given.
fn hub_failure(e: HubError, id: &str, revision: &str, endpoint: &str, has_token: bool) -> CliError {
    let message = match e {
        HubError::Denied(status) if has_token => format!(
            "the hub refused {id} (HTTP {status}) with the token given: check that the token \
             is valid and that its account has accepted the model's terms"
        ),
        HubError::Denied(status) => format!(
            "the hub refused {id} (HTTP {status}): the model is gated or private and needs a \
             token; accept its terms on the hub, then set HF_TOKEN or log in with `hf auth \
             login`"
        ),
        HubError::NotFound => format!(
            "{id} at revision {revision} was not found on {endpoint}: check the id and the \
             revision (a private model also needs a token)"
        ),
        HubError::Status(status) => {
            format!("the hub answered HTTP {status} for {id} at {revision}")
        }
        HubError::Network(detail) => format!("cannot download {id} from {endpoint}: {detail}"),
        HubError::Protocol(detail) => format!("the hub's answer for {id} is unusable: {detail}"),
        HubError::Io(detail) => format!("writing {id} to the cache: {detail}"),
    };
    CliError::failed(message)
}
