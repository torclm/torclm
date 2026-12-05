//! A fake hub: an HTTP server on `127.0.0.1:0` in the test, and the repositories it serves.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde_json::json;
use sha2::{Digest, Sha256};

use super::*;

/// What a fake server answers.
pub(super) struct Reply {
    pub(super) status: u16,
    pub(super) headers: Vec<(String, String)>,
    pub(super) body: Vec<u8>,
}

pub(super) fn ok(body: impl Into<Vec<u8>>) -> Reply {
    Reply {
        status: 200,
        headers: Vec::new(),
        body: body.into(),
    }
}

pub(super) fn status(status: u16) -> Reply {
    Reply {
        status,
        headers: Vec::new(),
        body: b"{}".to_vec(),
    }
}

pub(super) fn redirect(location: &str) -> Reply {
    Reply {
        status: 302,
        headers: vec![("Location".to_string(), location.to_string())],
        body: Vec::new(),
    }
}

/// A request a fake server received: its path and its `Authorization` header.
pub(super) type Seen = (String, Option<String>);

/// An HTTP server on `127.0.0.1:0`, answering each request with `route(path)` and recording
/// every request.
pub(super) struct Fake {
    pub(super) base: String,
    pub(super) seen: Arc<Mutex<Vec<Seen>>>,
}

impl Fake {
    pub(super) fn start(route: impl Fn(&str) -> Reply + Send + 'static) -> Fake {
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

    pub(super) fn paths(&self) -> Vec<String> {
        self.seen
            .lock()
            .unwrap()
            .iter()
            .map(|(p, _)| p.clone())
            .collect()
    }

    pub(super) fn auth_of(&self, path_part: &str) -> Vec<Option<String>> {
        self.seen
            .lock()
            .unwrap()
            .iter()
            .filter(|(p, _)| p.contains(path_part))
            .map(|(_, a)| a.clone())
            .collect()
    }
}

pub(super) fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// A repository: `(name, bytes, stored with LFS)`.
pub(super) fn files() -> Vec<(&'static str, Vec<u8>, bool)> {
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
pub(super) fn listing(commit: &str, files: &[(&str, Vec<u8>, bool)]) -> Vec<u8> {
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
pub(super) fn hub(files: Vec<(&'static str, Vec<u8>, bool)>) -> Fake {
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
pub(super) fn tree(dir: &Path) -> Vec<PathBuf> {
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

/// Resolves against a hub serving `files` with `listing`, expecting a refusal; checks that
/// nothing was written outside the cache and that no ref was written.
pub(super) fn refused(files: Vec<(&'static str, Vec<u8>, bool)>, list: Vec<u8>) -> String {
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
