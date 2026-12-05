//! The prefix cache's chain root: every part that changes a token's K and V changes it.

use torclm_engine::{ROPE_AS_CONFIGURED, checkpoint_name, prefix_root};

#[test]
fn the_root_names_the_checkpoint_its_config_and_the_mode() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), br#"{"a": 1}"#).unwrap();
    let first = checkpoint_name(dir.path()).unwrap();
    assert!(first.contains("config.json sha256 "));
    let root = prefix_root(&first, ROPE_AS_CONFIGURED, false);
    assert_eq!(root, prefix_root(&first, ROPE_AS_CONFIGURED, false));
    assert_ne!(root, prefix_root(&first, ROPE_AS_CONFIGURED, true));
    assert_ne!(root, prefix_root(&first, "yarn factor 4", false));
    // Another configuration in the same folder is another checkpoint.
    std::fs::write(dir.path().join("config.json"), br#"{"a": 2}"#).unwrap();
    let second = checkpoint_name(dir.path()).unwrap();
    assert_ne!(first, second);
    assert_ne!(root, prefix_root(&second, ROPE_AS_CONFIGURED, false));
    // Another folder with the same configuration too.
    let other = tempfile::tempdir().unwrap();
    std::fs::write(other.path().join("config.json"), br#"{"a": 2}"#).unwrap();
    assert_ne!(second, checkpoint_name(other.path()).unwrap());
    // A folder without one is refused.
    let empty = tempfile::tempdir().unwrap();
    assert!(checkpoint_name(empty.path()).is_err());
}
