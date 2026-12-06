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

#[test]
fn yarn_settings_change_the_root() {
    use torclm_engine::rope_settings;
    use torclm_model::{HfOverrides, Yarn};
    let checkpoint = "folder m; config.json sha256 0";
    let plain = prefix_root(checkpoint, &rope_settings(None), false);
    assert_eq!(rope_settings(None), ROPE_AS_CONFIGURED);
    assert_eq!(plain, prefix_root(checkpoint, ROPE_AS_CONFIGURED, false));
    // vLLM's recipe, as `--hf-overrides` parses it.
    let recipe = HfOverrides::parse(
        r#"{"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768},"max_position_embeddings":131072}"#,
    )
    .unwrap();
    let four = recipe.yarn.unwrap();
    let yarn4 = prefix_root(checkpoint, &rope_settings(Some(&four)), false);
    assert_ne!(yarn4, plain, "YaRN and the plain RoPE share no block");
    assert_eq!(
        yarn4,
        prefix_root(checkpoint, &rope_settings(Some(&four)), false),
        "the same settings name the same root"
    );
    let two = Yarn {
        factor: 2.0,
        ..four
    };
    let yarn2 = prefix_root(checkpoint, &rope_settings(Some(&two)), false);
    assert_ne!(yarn2, yarn4, "two factors share no block");
    assert_ne!(yarn2, plain);
    let other_original = Yarn {
        original_positions: 16_384,
        ..four
    };
    assert_ne!(
        prefix_root(checkpoint, &rope_settings(Some(&other_original)), false),
        yarn4
    );
}
