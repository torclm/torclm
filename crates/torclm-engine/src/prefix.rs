//! The prefix cache's chain root for a loaded checkpoint (design note of 5 December, §2.1).
//!
//! The root names everything besides the tokens that changes a token's K and V, so two settings
//! never share a block: the checkpoint, the RoPE settings, the KV cache's element type, the
//! precision configuration and the reproducible mode. A server's root is one constant for its life; a check makes one per mode.
//! The root is a hash and never leaves the engine (no log, no API field).

use std::path::Path;

use sha2::{Digest, Sha256};
use torclm_cache::{BlockHash, RootParts};
use torclm_model::{PrecisionConfig, WeightFormat, Yarn};

use crate::EngineError;

/// The RoPE settings of a checkpoint served as its configuration says (no YaRN), as the root
/// spells them. A YaRN override gives another spelling, so its blocks never mix with these.
pub const ROPE_AS_CONFIGURED: &str = "rope as configured";

/// The RoPE settings as the root spells them: [`ROPE_AS_CONFIGURED`] without YaRN, otherwise
/// YaRN's factor and original positions (which fix its frequencies and attention factor). Two
/// YaRN factors, or YaRN and none, never share a block.
pub fn rope_settings(yarn: Option<&Yarn>) -> String {
    match yarn {
        None => ROPE_AS_CONFIGURED.to_string(),
        Some(y) => format!(
            "yarn factor {:?} original positions {}",
            y.factor, y.original_positions
        ),
    }
}

/// What names the checkpoint in `dir`: the folder as given and the SHA-256 of its
/// `config.json`. A model fetched from the hub is its cache snapshot,
/// `models--<owner>--<name>/snapshots/<commit>`, so the folder names the hub id and the revision.
/// Never printed: the folder is a local path.
pub fn checkpoint_name(dir: &Path) -> Result<String, EngineError> {
    let config = dir.join("config.json");
    let bytes = std::fs::read(&config).map_err(|e| {
        EngineError::Options(format!(
            "reading the checkpoint's config.json for the prefix cache: {e}"
        ))
    })?;
    let digest: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    Ok(format!(
        "folder {}; config.json sha256 {digest}",
        dir.display()
    ))
}

/// The chain root for `checkpoint` ([`checkpoint_name`], whose weights are `weights`) served
/// with the RoPE settings `rope` ([`rope_settings`]), under `precision` (spelled as its start-up
/// line spells it; its KV cache type is also the root's element type), in the reproducible mode
/// or not, and the linear route they give ([`PrecisionConfig::route`], named for the checkpoint's weights:
/// [`route_label`](torclm_model::blocks::route_label)).
pub fn prefix_root(
    checkpoint: &str,
    weights: WeightFormat,
    rope: &str,
    precision: PrecisionConfig,
    reproducible: bool,
) -> BlockHash {
    BlockHash::root(&RootParts {
        checkpoint,
        rope,
        dtype: precision.kv.as_str(),
        precision: &precision.to_string(),
        route: &torclm_model::blocks::route_label(
            precision.route(reproducible, weights),
            weights.linear_format(),
        ),
        reproducible,
    })
}
