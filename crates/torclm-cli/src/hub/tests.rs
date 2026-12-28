//! Folder-or-id parsing and the cache lookup; downloads against a fake hub on the loopback
//! interface (no test reaches any other network) in `downloads` and `safety`.

mod downloads;
mod fake;
mod safety;

use std::path::{Path, PathBuf};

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

#[test]
fn ids_follow_the_hubs_rule() {
    for id in [
        "a--b/c",
        "a/b--c",
        "name-",
        "org./x",
        "org/name.",
        "org/name.git",
    ] {
        assert!(!is_hub_id(id), "{id}");
        assert_eq!(parse_model(id).unwrap_err().exit_code(), 64, "{id}");
    }
    assert!(is_hub_id("org/name.v2"));
    let error = parse_model("~/models/x").unwrap_err();
    assert!(
        error.message().contains("not expanded"),
        "{}",
        error.message()
    );
}

// --- The name of a cache snapshot folder ---

#[test]
fn a_cache_snapshot_folder_is_named_by_its_hub_id() {
    let c = COMMIT;
    let named = |path: String| cache_snapshot_id(Path::new(&path));
    assert_eq!(
        named(format!("/data/hf/hub/models--Acme--Tiny-8B/snapshots/{c}")).as_deref(),
        Some("Acme/Tiny-8B")
    );
    assert_eq!(
        named(format!("/data/hf/hub/models--Acme--Tiny-8B/snapshots/{c}/")).as_deref(),
        Some("Acme/Tiny-8B")
    );
    assert_eq!(
        named(format!("/data/hf/hub/models--gpt2/snapshots/{c}")).as_deref(),
        Some("gpt2")
    );
}

#[test]
fn other_folders_keep_their_own_name() {
    let c = COMMIT;
    let short = &c[..39];
    let upper = c.to_uppercase();
    let not_hex = format!("{}g", &c[..39]);
    for path in [
        format!("/data/hf/hub/models--Acme--Tiny-8B/snapshots/{not_hex}"),
        format!("/data/hf/hub/models--Acme--Tiny-8B/snapshots/{short}"),
        format!("/data/hf/hub/models--Acme--Tiny-8B/snapshots/{upper}"),
        format!("/data/hf/hub/models--Acme--Tiny-8B/other/{c}"),
        format!("/data/hf/hub/Acme--Tiny-8B/snapshots/{c}"),
        format!("/data/hf/hub/datasets--Acme--Tiny-8B/snapshots/{c}"),
        format!("/data/hf/hub/models--a----b/snapshots/{c}"),
        format!("/data/hf/hub/models--..--x/snapshots/{c}"),
        format!("/data/hf/hub/models--a--b--c/snapshots/{c}"),
        format!("snapshots/{c}"),
        "/models/Tiny-8B".to_string(),
    ] {
        assert_eq!(cache_snapshot_id(Path::new(&path)), None, "{path}");
    }
}

// --- An EAGLE-3 drafter ---

const DRAFTER: PinnedDrafter = PinnedDrafter {
    id: "org/head",
    revision: COMMIT,
    sha256: "00",
};

/// A cache holding the drafter `org/head` at [`COMMIT`]: `config.json` and the weights, no
/// tokenizer (none was ever needed).
fn fake_drafter_cache(root: &Path) -> PathBuf {
    let repo = root.join("models--org--head");
    let snapshot = repo.join("snapshots").join(COMMIT);
    std::fs::create_dir_all(repo.join("blobs")).unwrap();
    std::fs::create_dir_all(&snapshot).unwrap();
    for (i, name) in ["config.json", "model.safetensors"].iter().enumerate() {
        let blob = format!("{i:040x}");
        std::fs::write(repo.join("blobs").join(&blob), name).unwrap();
        std::os::unix::fs::symlink(format!("../../blobs/{blob}"), snapshot.join(name)).unwrap();
    }
    snapshot
}

#[test]
fn a_drafter_is_its_folder_or_the_pinned_hub_id() {
    let root = tempfile::tempdir().unwrap();
    let snapshot = fake_drafter_cache(root.path());
    let config = config(root.path(), UNROUTABLE, None);
    // The pinned id, from the cache at the pinned revision, without a tokenizer.
    let pinned = resolve_drafter("org/head", Some(DRAFTER), false, &config).unwrap();
    assert_eq!(pinned.dir, snapshot);
    assert_eq!(pinned.pin, Pin::Pinned(DRAFTER));
    // A folder: its SHA-256 only logged.
    let folder = resolve_drafter(snapshot.to_str().unwrap(), None, false, &config).unwrap();
    assert_eq!(folder.pin, Pin::Logged);
    // Another hub id, or any hub id when the family pins none: refused before any network call.
    for (id, pinned, says) in [
        (
            "org/other",
            Some(DRAFTER),
            "the hub drafter for this model is org/head",
        ),
        ("org/head", None, "give `org/head` as a folder"),
    ] {
        let error = resolve_drafter(id, pinned, false, &config).unwrap_err();
        assert!(
            matches!(&error, CliError::Usage(m) if m.contains(says)),
            "{}",
            error.message()
        );
    }
    // A target's snapshot still needs its tokenizer: the drafter's rule is its own.
    let mut offline = config.clone();
    offline.offline = true;
    assert!(resolve("org/head", &fetch(COMMIT), &offline).is_err());
}
