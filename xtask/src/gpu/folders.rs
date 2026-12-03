//! The folders a `gpu-checks` command line names, checked before anything runs: each must
//! mean one plain path to the remote shell, `docker --mount` and rsync alike.

/// A folder (or file) of the synced tree, named relative to the repository root: letters, digits, `.`,
/// `_`, `-` and `/` only, no empty name, `.`, `..`, absolute path or leading `-`, so it can only
/// name something inside the tree that was sent and verified.
pub(super) fn check_repository_folder(flag: &str, dir: &str) -> Result<(), String> {
    let plain = !dir.is_empty()
        && !dir.starts_with(['/', '-', '~'])
        && dir
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '/'))
        && dir.split('/').all(|part| !matches!(part, "" | "." | ".."));
    if plain {
        Ok(())
    } else {
        Err(format!(
            "{flag} must be a path of the repository, relative to its root (letters, digits, `.`, `_`, `-`, `/`), not `{dir}`"
        ))
    }
}

/// `--remote-dir` is wiped and refilled by `rsync --delete`, so it must be a plain relative path
/// below the remote home: letters, digits, `.`, `_`, `-` and `/` only (rsync and the shell then
/// read it the same way), no empty name, `.`, `..`, absolute path or leading `-`.
pub(super) fn check_remote_dir(dir: &str) -> Result<(), String> {
    let plain = !dir.is_empty()
        && !dir.starts_with(['/', '-'])
        && dir
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '/'))
        && dir.split('/').all(|part| !matches!(part, "" | "." | ".."));
    if plain {
        Ok(())
    } else {
        Err(format!(
            "--remote-dir must be a plain relative path such as `torclm` (letters, digits, `.`, `_`, `-`, `/`), not `{dir}`"
        ))
    }
}

/// The one hidden folder a mount may be inside: the Hugging Face cache, which holds models.
const HF_CACHE: &str = "~/.cache/huggingface";

/// A mount or model folder is an absolute path (or `~/` below the remote home) that
/// `docker --mount` and the shell read as one plain path: no `:` or `,`, no empty, `.` or `..`
/// component, so it cannot name the root, the home folder or one of its parents. No component may
/// start with `.` (`~/.ssh`, `~/.config`, ...), except inside the Hugging Face cache,
/// `~/.cache/huggingface`.
pub(super) fn check_folder(flag: &str, dir: &str) -> Result<(), String> {
    let rest = dir.strip_prefix("~/").or_else(|| dir.strip_prefix('/'));
    let plain =
        rest.is_some_and(|rest| rest.split('/').all(|part| !matches!(part, "" | "." | "..")));
    if !plain || dir.contains([':', ',']) {
        return Err(format!(
            "{flag} must be a plain absolute folder (or `~/` below the remote home) without `:`, `,`, `.` or `..`, not `{dir}`"
        ));
    }
    let in_cache = dir == HF_CACHE
        || dir
            .strip_prefix(HF_CACHE)
            .is_some_and(|r| r.starts_with('/'));
    if !in_cache && rest.is_some_and(|rest| rest.split('/').any(|part| part.starts_with('.'))) {
        return Err(format!(
            "{flag} refuses hidden folders (a component starting with `.`) except inside `{HF_CACHE}`, not `{dir}`"
        ));
    }
    Ok(())
}

/// A path the checks read on the machine (`--model-dir`, `--hidden-reference`): a plain path
/// as [`check_folder`] wants it, and a mounted folder or inside one (compared as written).
pub(super) fn check_mounted(flag: &str, path: &str, mounts: &[String]) -> Result<(), String> {
    check_folder(flag, path)?;
    let inside = mounts.iter().any(|m| {
        path == m
            || path
                .strip_prefix(m.as_str())
                .is_some_and(|r| r.starts_with('/'))
    });
    if inside {
        Ok(())
    } else {
        Err(format!(
            "{flag} `{path}` must be inside a folder given with --mount-ro, or the container cannot see it"
        ))
    }
}
