//! Downloads from the fake hub: the allow-list, refusals, the token, the disk check.

use std::path::{Path, PathBuf};

use serde_json::json;

use super::fake::*;
use super::*;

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
    // 64 shards of 1 TiB each (the largest file believed): 64 TiB, more than any disk here.
    const SHARDS: usize = 64;
    let mut repo = files();
    repo.extend((0..SHARDS).map(|_| ("x.safetensors", vec![1u8; 8], true)));
    let mut list: serde_json::Value = serde_json::from_slice(&listing(COMMIT, &repo)).unwrap();
    for (i, sibling) in list["siblings"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        if i >= files().len() {
            sibling["rfilename"] = json!(format!("shard-{i}.safetensors"));
            sibling["lfs"]["size"] = json!(1u64 << 40);
        }
    }
    let list = serde_json::to_vec(&list).unwrap();
    let fake = Fake::start(move |_| ok(list.clone()));
    let error = resolve(ID, &fetch("main"), &config(root.path(), &fake.base, None)).unwrap_err();
    assert!(error.message().contains("is free"), "{}", error.message());
    assert_eq!(fake.paths().len(), 1, "only the listing");
}
