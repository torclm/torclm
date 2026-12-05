//! What a hostile or broken hub, or a second writer, cannot do to the cache.

use std::path::Path;

use serde_json::json;

use super::fake::*;
use super::*;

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
fn sizes_that_would_overflow_the_total_are_refused_before_any_file() {
    let root = tempfile::tempdir().unwrap();
    let mut repo = files();
    repo.push(("b.safetensors", vec![9u8; 8], true));
    let mut list: serde_json::Value = serde_json::from_slice(&listing(COMMIT, &repo)).unwrap();
    let last = list["siblings"].as_array().unwrap().len() - 1;
    // Two sizes of 2^63: their sum wraps to 0 in 64 bits, which would pass the disk check.
    list["siblings"][4]["lfs"]["size"] = json!(u64::MAX / 2 + 1);
    list["siblings"][last]["lfs"]["size"] = json!(u64::MAX / 2 + 1);
    let list = serde_json::to_vec(&list).unwrap();
    let fake = Fake::start(move |_| ok(list.clone()));
    let error = resolve(ID, &fetch("main"), &config(root.path(), &fake.base, None)).unwrap_err();
    assert!(
        error.message().contains("more than any model file")
            || error.message().contains("does not fit in 64 bits"),
        "{}",
        error.message()
    );
    assert_eq!(fake.paths().len(), 1, "only the listing");
}

#[test]
fn more_bytes_than_listed_are_refused() {
    let mut served = files();
    served[0].1.extend_from_slice(b"     trailing bytes");
    let list = listing(COMMIT, &files());
    let message = refused(served, list);
    assert!(message.contains("more bytes"), "{message}");
}

#[test]
fn links_planted_in_the_cache_are_not_followed() {
    let outside = tempfile::tempdir().unwrap();
    let target = outside.path().join("victim");
    std::fs::write(&target, "keep").unwrap();

    // A link at the partial file's name.
    let root = tempfile::tempdir().unwrap();
    let blobs = root.path().join("models--org--tiny/blobs");
    std::fs::create_dir_all(&blobs).unwrap();
    let config_blob = format!("{:040x}", 1);
    std::os::unix::fs::symlink(&target, blobs.join(format!("{config_blob}.incomplete"))).unwrap();
    let fake = hub(files());
    assert!(resolve(ID, &fetch("main"), &config(root.path(), &fake.base, None)).is_err());
    assert_eq!(std::fs::read_to_string(&target).unwrap(), "keep");

    // The blobs folder itself a link out of the cache.
    let root = tempfile::tempdir().unwrap();
    let repo = root.path().join("models--org--tiny");
    std::fs::create_dir_all(&repo).unwrap();
    std::os::unix::fs::symlink(outside.path(), repo.join("blobs")).unwrap();
    let fake = hub(files());
    let error = resolve(ID, &fetch("main"), &config(root.path(), &fake.base, None)).unwrap_err();
    assert!(
        error.message().contains("outside the cache"),
        "{}",
        error.message()
    );
    assert_eq!(std::fs::read_dir(outside.path()).unwrap().count(), 1);
}

#[test]
fn redirects_are_bounded_and_never_downgraded() {
    let fake = Fake::start(redirect);
    let root = tempfile::tempdir().unwrap();
    let error = resolve(ID, &fetch("main"), &config(root.path(), &fake.base, None)).unwrap_err();
    assert!(
        error.message().contains("too many redirects"),
        "{}",
        error.message()
    );

    let from: ureq::http::Uri = "https://hub.example/a".parse().unwrap();
    assert!(client::redirect_target(&from, "http://cdn.example/x").is_err());
    assert!(client::redirect_target(&from, "//cdn.example/x").is_err());
    assert!(client::redirect_target(&from, "ftp://cdn.example/x").is_err());
    assert_eq!(
        client::redirect_target(&from, "https://cdn.example/x").unwrap(),
        "https://cdn.example/x"
    );
    assert_eq!(
        client::redirect_target(&from, "/b").unwrap(),
        "https://hub.example/b"
    );
}

#[test]
fn an_endpoint_with_a_password_is_refused_unprinted() {
    let root = tempfile::tempdir().unwrap();
    let error = resolve(
        ID,
        &fetch("main"),
        &config(root.path(), "https://user:pass-word@mirror.example", None),
    )
    .unwrap_err();
    assert!(
        !error.message().contains("pass-word"),
        "{}",
        error.message()
    );
    assert!(error.message().contains("user name or password"));
}

#[test]
fn a_blob_of_the_wrong_length_is_downloaded_again() {
    let root = tempfile::tempdir().unwrap();
    let blobs = root.path().join("models--org--tiny/blobs");
    std::fs::create_dir_all(&blobs).unwrap();
    let weights = sha256(&[7u8; 4096]);
    std::fs::write(blobs.join(&weights), [7u8; 10]).unwrap(); // truncated
    let fake = hub(files());
    let model = resolve(ID, &fetch("main"), &config(root.path(), &fake.base, None)).unwrap();
    assert_eq!(
        std::fs::read(model.dir.join("model.safetensors")).unwrap(),
        [7u8; 4096]
    );
    assert!(
        fake.paths()
            .iter()
            .any(|p| p.ends_with("/model.safetensors"))
    );
}

/// Takes the Hugging Face CLI's lock of `blob` in `cache`, as a second program would.
fn hold_cli_lock(cache: &Path, blob: &str) -> std::fs::File {
    let dir = cache.join(".locks/models--org--tiny");
    std::fs::create_dir_all(&dir).unwrap();
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join(format!("{blob}.lock")))
        .unwrap();
    rustix::fs::flock(&file, rustix::fs::FlockOperation::LockExclusive).unwrap();
    file
}

#[test]
fn a_download_waits_for_the_cli_lock_and_never_truncates_its_file() {
    let root = tempfile::tempdir().unwrap();
    let cache = root.path().to_path_buf();
    let weights = sha256(&[7u8; 4096]);
    // Another program (the Hugging Face CLI) is writing the weights' partial file.
    let blobs = cache.join("models--org--tiny/blobs");
    std::fs::create_dir_all(&blobs).unwrap();
    let partial = blobs.join(format!("{weights}.incomplete"));
    std::fs::write(&partial, b"theirs").unwrap();
    let lock = hold_cli_lock(&cache, &weights);

    let fake = hub(files());
    let base = fake.base.clone();
    let worker = {
        let cache = cache.clone();
        std::thread::spawn(move || resolve(ID, &fetch("main"), &config(&cache, &base, None)))
    };
    std::thread::sleep(std::time::Duration::from_millis(400));
    assert!(!worker.is_finished(), "the download waits for the lock");
    assert_eq!(std::fs::read(&partial).unwrap(), b"theirs", "not truncated");
    assert!(
        !fake
            .paths()
            .iter()
            .any(|p| p.ends_with("/model.safetensors"))
    );

    // The other program finishes: its blob is in place, then the lock is released.
    std::fs::write(blobs.join(&weights), [7u8; 4096]).unwrap();
    std::fs::remove_file(&partial).unwrap();
    drop(lock);
    let model = worker.join().unwrap().unwrap();
    assert_eq!(
        std::fs::read(model.dir.join("model.safetensors")).unwrap(),
        [7u8; 4096]
    );
    assert!(
        !fake
            .paths()
            .iter()
            .any(|p| p.ends_with("/model.safetensors")),
        "the blob the other program wrote is used, not downloaded again"
    );
}

#[test]
fn a_partial_file_locked_by_a_writer_ignoring_the_cli_lock_is_left_alone() {
    let root = tempfile::tempdir().unwrap();
    let blobs = root.path().join("models--org--tiny/blobs");
    std::fs::create_dir_all(&blobs).unwrap();
    let partial = blobs.join(format!("{:040x}.incomplete", 1));
    std::fs::write(&partial, b"theirs").unwrap();
    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(&partial)
        .unwrap();
    rustix::fs::flock(&file, rustix::fs::FlockOperation::LockExclusive).unwrap();
    let fake = hub(files());
    let error = resolve(ID, &fetch("main"), &config(root.path(), &fake.base, None)).unwrap_err();
    assert!(
        error.message().contains("another program"),
        "{}",
        error.message()
    );
    assert_eq!(std::fs::read(&partial).unwrap(), b"theirs");
}

#[test]
fn no_error_repeats_an_endpoint_password() {
    let root = tempfile::tempdir().unwrap();
    for endpoint in [
        "https://user:pass-word@mirror.example",
        "http://user:pass-word@127.0.0.1:9/hub",
        "ftp://user:pass-word@mirror.example",
        "user:pass-word@mirror.example",
        "https://user:pass-word@",
        "https://user:pass-word@mirror example/",
        "::user:pass-word@::",
        "https:/user:pass-word@mirror.example",
        "https://u:12/ab@pass-word",
        "https://pass-word/x@y",
    ] {
        let error = resolve(ID, &fetch("main"), &config(root.path(), endpoint, None)).unwrap_err();
        assert!(
            !error.message().contains("pass-word"),
            "{endpoint}: {}",
            error.message()
        );
        assert!(error.message().contains("HF_ENDPOINT"), "{endpoint}");
    }
    // Without user information, an unusable address is refused without repeating it either.
    let error = resolve(
        ID,
        &fetch("main"),
        &config(root.path(), "ftp://mirror.example", None),
    )
    .unwrap_err();
    assert!(
        !error.message().contains("mirror.example"),
        "{}",
        error.message()
    );
    use crate::config::has_userinfo;
    assert!(has_userinfo("https://a@b/c"));
    assert!(has_userinfo("https://u:12/ab@host"));
    assert!(!has_userinfo("https://b?x=@"));
    assert!(!has_userinfo("https://b/c#@"));
}
