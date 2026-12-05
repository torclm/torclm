//! Folder-or-id parsing, the cache lookup and downloads against a fake hub on the loopback
//! interface (no test reaches any other network).

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde_json::json;
use sha2::{Digest, Sha256};

use super::*;

/// An address nothing listens on: any network call fails.
const UNROUTABLE: &str = "http://127.0.0.1:9";

const ID: &str = "org/tiny";
const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

// --- Folder or id ---

#[test]
fn valid_ids_and_revisions() {
    for id in ["gpt2", "org/tiny", "Org-1/name_2.v3", &"a".repeat(96)] {
        assert!(is_hub_id(id), "{id}");
    }
    for id in [
        "",
        "/",
        "a/",
        "/a",
        "a/b/c",
        "a/../b",
        "..",
        "a..b",
        ".hidden",
        "-flag",
        "org/.x",
        "a b",
        "a\\b",
        "ä",
        &"a".repeat(97),
    ] {
        assert!(!is_hub_id(id), "{id}");
    }
    for rev in ["main", "v1.0", "refs/pr/1", COMMIT] {
        assert!(is_revision(rev), "{rev}");
    }
    for rev in ["", "../x", "a/../b", "a//b", "/a", ".a", "a b", "a\\b"] {
        assert!(!is_revision(rev), "{rev}");
    }
    assert!(is_commit(COMMIT));
    assert!(!is_commit(&COMMIT.to_uppercase()));
    assert!(!is_commit(&COMMIT[1..]));
}

#[test]
fn folders_ids_and_the_rest() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().to_str().unwrap();
    assert_eq!(
        parse_model(path).unwrap(),
        ModelArg::Folder(dir.path().to_path_buf())
    );
    assert_eq!(
        parse_model(".").unwrap(),
        ModelArg::Folder(PathBuf::from("."))
    );
    assert_eq!(
        parse_model("org/tiny").unwrap(),
        ModelArg::Hub("org/tiny".into())
    );
    // Path-like values are folders, even when missing: never a hub id.
    for missing in [
        "/nonexistent-torclm-folder",
        "./org/tiny",
        "../org/tiny",
        "~/models/x",
    ] {
        let error = parse_model(missing).unwrap_err();
        assert_eq!(error.exit_code(), 1, "{missing}");
        assert!(error.message().contains("no such folder"), "{missing}");
    }
    // Neither: a wrong command line naming both forms.
    for bad in ["a/b/c", "a/../b", "bad id", "", ".hidden"] {
        let error = parse_model(bad).unwrap_err();
        assert_eq!(error.exit_code(), 64, "{bad}");
        assert!(error.message().contains("folder"), "{bad}");
        assert!(error.message().contains("owner/name"), "{bad}");
    }
}

// --- The cache ---

fn config(cache: &Path, endpoint: &str, token: Option<&str>) -> HubConfig {
    HubConfig {
        cache: Some(cache.to_path_buf()),
        endpoint: endpoint.to_string(),
        token: token.map(str::to_string),
        offline: false,
    }
}

fn fetch(revision: &str) -> Fetch {
    Fetch {
        revision: revision.to_string(),
        offline: false,
    }
}

/// A cache holding `org/tiny` at [`COMMIT`], as the Hugging Face CLI lays it out.
fn fake_cache(root: &Path) -> PathBuf {
    let repo = root.join("models--org--tiny");
    let snapshot = repo.join("snapshots").join(COMMIT);
    std::fs::create_dir_all(repo.join("blobs")).unwrap();
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::create_dir_all(repo.join("refs")).unwrap();
    for (i, name) in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors",
    ]
    .iter()
    .enumerate()
    {
        let blob = format!("{i:040x}");
        std::fs::write(repo.join("blobs").join(&blob), name).unwrap();
        std::os::unix::fs::symlink(format!("../../blobs/{blob}"), snapshot.join(name)).unwrap();
    }
    std::fs::write(repo.join("refs/main"), COMMIT).unwrap();
    snapshot
}

#[test]
fn a_cache_hit_makes_no_network_call() {
    let root = tempfile::tempdir().unwrap();
    let snapshot = fake_cache(root.path());
    let config = config(root.path(), UNROUTABLE, None);
    for revision in ["main", COMMIT] {
        let model = resolve(ID, &fetch(revision), &config).unwrap();
        assert_eq!(model.dir, snapshot, "{revision}");
        assert_eq!(model.hub_id.as_deref(), Some(ID));
    }
}

#[test]
fn an_incomplete_snapshot_is_not_a_hit() {
    let root = tempfile::tempdir().unwrap();
    let snapshot = fake_cache(root.path());
    std::fs::remove_file(snapshot.join("model.safetensors")).unwrap();
    let mut config = config(root.path(), UNROUTABLE, None);
    config.offline = true;
    let error = resolve(ID, &fetch("main"), &config).unwrap_err();
    assert!(error.message().contains("not in the Hugging Face cache"));
}

#[test]
fn offline_with_an_empty_cache_says_what_to_do() {
    let root = tempfile::tempdir().unwrap();
    let config = config(root.path(), UNROUTABLE, None);
    let offline = Fetch {
        revision: "v2".to_string(),
        offline: true,
    };
    let error = resolve(ID, &offline, &config).unwrap_err();
    let message = error.message();
    assert_eq!(error.exit_code(), 1);
    for part in [
        ID,
        "revision v2",
        root.path().to_str().unwrap(),
        "run without --offline",
        "hf download org/tiny --revision v2",
    ] {
        assert!(message.contains(part), "{part}: {message}");
    }
}

// --- A fake hub ---

/// What a fake server answers.
struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

fn ok(body: impl Into<Vec<u8>>) -> Reply {
    Reply {
        status: 200,
        headers: Vec::new(),
        body: body.into(),
    }
}

fn status(status: u16) -> Reply {
    Reply {
        status,
        headers: Vec::new(),
        body: b"{}".to_vec(),
    }
}

fn redirect(location: &str) -> Reply {
    Reply {
        status: 302,
        headers: vec![("Location".to_string(), location.to_string())],
        body: Vec::new(),
    }
}

/// A request a fake server received: its path and its `Authorization` header.
type Seen = (String, Option<String>);

/// An HTTP server on `127.0.0.1:0`, answering each request with `route(path)` and recording
/// every request.
struct Fake {
    base: String,
    seen: Arc<Mutex<Vec<Seen>>>,
}

impl Fake {
    fn start(route: impl Fn(&str) -> Reply + Send + 'static) -> Fake {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                if reader.read_line(&mut line).is_err() {
                    continue;
                }
                let path = line.split_whitespace().nth(1).unwrap_or("").to_string();
                let mut auth = None;
                loop {
                    let mut header = String::new();
                    if reader.read_line(&mut header).unwrap_or(0) == 0 || header.trim().is_empty() {
                        break;
                    }
                    if let Some((name, value)) = header.split_once(':')
                        && name.eq_ignore_ascii_case("authorization")
                    {
                        auth = Some(value.trim().to_string());
                    }
                }
                log.lock().unwrap().push((path.clone(), auth));
                let reply = route(&path);
                let mut head = format!(
                    "HTTP/1.1 {} X\r\nContent-Length: {}\r\nConnection: close\r\n",
                    reply.status,
                    reply.body.len()
                );
                for (name, value) in &reply.headers {
                    head.push_str(&format!("{name}: {value}\r\n"));
                }
                head.push_str("\r\n");
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(&reply.body);
            }
        });
        Fake { base, seen }
    }

    fn paths(&self) -> Vec<String> {
        self.seen
            .lock()
            .unwrap()
            .iter()
            .map(|(p, _)| p.clone())
            .collect()
    }

    fn auth_of(&self, path_part: &str) -> Vec<Option<String>> {
        self.seen
            .lock()
            .unwrap()
            .iter()
            .filter(|(p, _)| p.contains(path_part))
            .map(|(_, a)| a.clone())
            .collect()
    }
}

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// A repository: `(name, bytes, stored with LFS)`.
fn files() -> Vec<(&'static str, Vec<u8>, bool)> {
    vec![
        ("config.json", b"{\"a\":1}".to_vec(), false),
        ("generation_config.json", b"{}".to_vec(), false),
        ("tokenizer.json", b"{\"t\":1}".to_vec(), false),
        ("tokenizer_config.json", b"{\"c\":1}".to_vec(), false),
        ("model.safetensors", vec![7u8; 4096], true),
        ("model.bin", vec![1u8; 64], true),
        ("x.py", b"print()".to_vec(), false),
        ("README.md", b"# tiny".to_vec(), false),
        ("sub/model.safetensors", vec![2u8; 16], true),
    ]
}

/// The hub's listing of `files` at `commit`.
fn listing(commit: &str, files: &[(&str, Vec<u8>, bool)]) -> Vec<u8> {
    let siblings: Vec<_> = files
        .iter()
        .enumerate()
        .map(|(i, (name, bytes, lfs))| {
            let mut s = json!({"rfilename": name, "size": bytes.len(),
                "blobId": format!("{:040x}", i + 1)});
            if *lfs {
                s["lfs"] = json!({"sha256": sha256(bytes), "size": bytes.len(),
                    "pointerSize": 134});
            }
            s
        })
        .collect();
    serde_json::to_vec(&json!({"id": ID, "sha": commit, "siblings": siblings})).unwrap()
}

/// A hub serving `files` of `org/tiny` at [`COMMIT`] (the listing of `main`).
fn hub(files: Vec<(&'static str, Vec<u8>, bool)>) -> Fake {
    let list = listing(COMMIT, &files);
    Fake::start(move |path| {
        if path == "/api/models/org/tiny/revision/main?blobs=true" {
            return ok(list.clone());
        }
        let prefix = format!("/org/tiny/resolve/{COMMIT}/");
        match path.strip_prefix(&prefix) {
            Some(name) => files
                .iter()
                .find(|(n, _, _)| *n == name)
                .map_or_else(|| status(404), |(_, bytes, _)| ok(bytes.clone())),
            None => status(404),
        }
    })
}

/// Every file under `dir`, links not followed.
fn tree(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if std::fs::symlink_metadata(&path).unwrap().is_dir() {
            found.extend(tree(&path));
        }
        found.push(path);
    }
    found
}

#[test]
fn a_download_takes_the_allow_list_only_and_is_then_a_cache_hit() {
    let root = tempfile::tempdir().unwrap();
    let cache = root.path().join("hub");
    let fake = hub(files());
    let model = resolve(ID, &fetch("main"), &config(&cache, &fake.base, None)).unwrap();
    let snapshot = cache.join("models--org--tiny/snapshots").join(COMMIT);
    assert_eq!(model.dir, snapshot);
    assert_eq!(model.hub_id.as_deref(), Some(ID));

    let mut paths = fake.paths();
    paths.sort();
    let resolve = |name: &str| format!("/org/tiny/resolve/{COMMIT}/{name}");
    let mut expected = vec![
        "/api/models/org/tiny/revision/main?blobs=true".to_string(),
        resolve("config.json"),
        resolve("generation_config.json"),
        resolve("model.safetensors"),
        resolve("tokenizer.json"),
        resolve("tokenizer_config.json"),
    ];
    expected.sort();
    assert_eq!(
        paths, expected,
        "model.bin, x.py and subfolders are never asked for"
    );

    for (name, bytes, _) in &files()[..5] {
        assert_eq!(
            &std::fs::read(snapshot.join(name)).unwrap(),
            bytes,
            "{name}"
        );
        assert!(
            std::fs::symlink_metadata(snapshot.join(name))
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }
    let repo = cache.join("models--org--tiny");
    assert_eq!(
        std::fs::read_to_string(repo.join("refs/main")).unwrap(),
        COMMIT
    );
    assert!(
        repo.join("blobs").join(sha256(&[7u8; 4096])).is_file(),
        "a large file's blob is named by its SHA-256"
    );
    assert!(
        !tree(&repo)
            .iter()
            .any(|p| p.to_string_lossy().ends_with(".incomplete"))
    );

    // The same cache, read with no network at all.
    let again = resolve_offline_unroutable(&cache);
    assert_eq!(again, snapshot);
}

fn resolve_offline_unroutable(cache: &Path) -> PathBuf {
    resolve(ID, &fetch("main"), &config(cache, UNROUTABLE, None))
        .unwrap()
        .dir
}

#[test]
fn a_repository_without_safetensors_is_refused() {
    let root = tempfile::tempdir().unwrap();
    let mut repo = files();
    repo.retain(|(name, _, _)| !name.ends_with(".safetensors"));
    let fake = hub(repo);
    let error = resolve(ID, &fetch("main"), &config(root.path(), &fake.base, None)).unwrap_err();
    assert!(
        error.message().contains("TorcLM reads safetensors only"),
        "{}",
        error.message()
    );
    assert_eq!(fake.paths().len(), 1, "nothing downloaded");
}

#[test]
fn a_refusal_asks_for_a_token_and_never_shows_one() {
    let root = tempfile::tempdir().unwrap();
    let fake = Fake::start(|_| status(401));
    let error = resolve(ID, &fetch("main"), &config(root.path(), &fake.base, None)).unwrap_err();
    assert_eq!(error.exit_code(), 1);
    assert!(error.message().contains("HTTP 401"), "{}", error.message());
    assert!(error.message().contains("HF_TOKEN"), "{}", error.message());

    let fake = Fake::start(|_| status(403));
    let token = "hf_secret-token-text";
    let error = resolve(
        ID,
        &fetch("main"),
        &config(root.path(), &fake.base, Some(token)),
    )
    .unwrap_err();
    assert!(error.message().contains("HTTP 403"), "{}", error.message());
    assert!(!error.message().contains(token));
    assert_eq!(fake.auth_of("/api/"), [Some(format!("Bearer {token}"))]);

    let fake = Fake::start(|_| status(404));
    let error = resolve(ID, &fetch("main"), &config(root.path(), &fake.base, None)).unwrap_err();
    assert!(error.message().contains("not found"), "{}", error.message());
}

/// Resolves against a hub serving `files` with `listing`, expecting a refusal; checks that
/// nothing was written outside the cache and that no ref was written.
fn refused(files: Vec<(&'static str, Vec<u8>, bool)>, list: Vec<u8>) -> String {
    let root = tempfile::tempdir().unwrap();
    let cache = root.path().join("hub");
    let fake = Fake::start(move |path| {
        if path.starts_with("/api/") {
            return ok(list.clone());
        }
        files
            .iter()
            .find(|(n, _, _)| path.ends_with(&format!("/{n}")))
            .map_or_else(|| status(404), |(_, bytes, _)| ok(bytes.clone()))
    });
    let error = resolve(ID, &fetch("main"), &config(&cache, &fake.base, None)).unwrap_err();
    for path in tree(root.path()) {
        assert!(
            path.starts_with(&cache),
            "written outside the cache: {path:?}"
        );
        assert!(!path.to_string_lossy().contains("/refs"), "{path:?}");
        assert!(!path.to_string_lossy().ends_with(".incomplete"), "{path:?}");
    }
    error.message().to_string()
}

#[test]
fn hostile_names_from_the_hub_are_refused() {
    // A traversal in a file name.
    let mut repo = files();
    repo.push(("../../evil.safetensors", vec![1u8; 8], true));
    let message = refused(repo.clone(), listing(COMMIT, &repo));
    assert!(message.contains("no repository can hold"), "{message}");

    // A commit that is not a hash.
    let message = refused(files(), listing("../../../outside", &files()));
    assert!(message.contains("40-digit"), "{message}");

    // A blob hash that is not hexadecimal.
    let mut list: serde_json::Value = serde_json::from_slice(&listing(COMMIT, &files())).unwrap();
    list["siblings"][0]["blobId"] = json!("../../../../outside-blob-name-of-40-chars");
    let message = refused(files(), serde_json::to_vec(&list).unwrap());
    assert!(message.contains("valid content hash"), "{message}");
    let mut list: serde_json::Value = serde_json::from_slice(&listing(COMMIT, &files())).unwrap();
    list["siblings"][4]["lfs"]["sha256"] = json!("ZZ".repeat(32));
    let message = refused(files(), serde_json::to_vec(&list).unwrap());
    assert!(message.contains("valid content hash"), "{message}");
}

#[test]
fn a_sha256_mismatch_is_refused_and_leaves_no_blob() {
    let mut served = files();
    served[4].1 = vec![8u8; 4096]; // the bytes served differ from the listing's hash
    let root = tempfile::tempdir().unwrap();
    let cache = root.path().join("hub");
    let list = listing(COMMIT, &files());
    let fake = Fake::start(move |path| {
        if path.starts_with("/api/") {
            return ok(list.clone());
        }
        served
            .iter()
            .find(|(n, _, _)| path.ends_with(&format!("/{n}")))
            .map_or_else(|| status(404), |(_, bytes, _)| ok(bytes.clone()))
    });
    let error = resolve(ID, &fetch("main"), &config(&cache, &fake.base, None)).unwrap_err();
    assert!(error.message().contains("SHA-256"), "{}", error.message());
    let blobs = cache.join("models--org--tiny/blobs");
    assert!(!blobs.join(sha256(&[7u8; 4096])).exists());
    assert!(!blobs.join(sha256(&[8u8; 4096])).exists());
    assert!(
        !tree(&blobs)
            .iter()
            .any(|p| p.to_string_lossy().ends_with(".incomplete"))
    );
    assert!(!cache.join("models--org--tiny/refs").exists());
}

#[test]
fn the_token_follows_same_origin_redirects_only() {
    let weights = vec![7u8; 4096];
    let cdn = {
        let weights = weights.clone();
        Fake::start(move |_| ok(weights.clone()))
    };
    let cdn_base = cdn.base.clone();
    let list = listing(COMMIT, &files());
    let all = files();
    let hub = Fake::start(move |path| {
        if path.starts_with("/api/") {
            return ok(list.clone());
        }
        if path.ends_with("/model.safetensors") {
            return redirect(&format!("{cdn_base}/signed/blob"));
        }
        if let Some(rest) = path.strip_prefix("/org/tiny/resolve/") {
            // A same-origin redirect, as for a renamed repository.
            return redirect(&format!("/moved/{rest}"));
        }
        let name = path.rsplit('/').next().unwrap();
        all.iter()
            .find(|(n, _, _)| *n == name)
            .map_or_else(|| status(404), |(_, bytes, _)| ok(bytes.clone()))
    });
    let root = tempfile::tempdir().unwrap();
    let token = "hf_redirect-token";
    let model = resolve(
        ID,
        &fetch("main"),
        &config(root.path(), &hub.base, Some(token)),
    )
    .unwrap();
    assert_eq!(
        std::fs::read(model.dir.join("model.safetensors")).unwrap(),
        weights
    );
    let bearer = Some(format!("Bearer {token}"));
    assert!(hub.auth_of("/").iter().all(|a| *a == bearer));
    assert!(!hub.auth_of("/moved/").is_empty());
    assert_eq!(cdn.auth_of("/"), [None], "no token to another origin");
}

#[test]
fn a_download_that_does_not_fit_is_refused_before_any_file() {
    let root = tempfile::tempdir().unwrap();
    let mut list: serde_json::Value = serde_json::from_slice(&listing(COMMIT, &files())).unwrap();
    list["siblings"][4]["lfs"]["size"] = json!(1u64 << 60);
    let list = serde_json::to_vec(&list).unwrap();
    let fake = Fake::start(move |_| ok(list.clone()));
    let error = resolve(ID, &fetch("main"), &config(root.path(), &fake.base, None)).unwrap_err();
    assert!(error.message().contains("is free"), "{}", error.message());
    assert_eq!(fake.paths().len(), 1, "only the listing");
}
