//! Generation settings that live in the checkpoint folder: today, the tokens that end a reply.

use std::path::Path;

use crate::ModelError;

/// The end-of-sequence token ids of the model in `dir`: `eos_token_id` of
/// `generation_config.json` and of `config.json` (each an integer or a list, either file may be
/// missing), sorted and without repeats. Refused when no id is found at all: a model that
/// cannot stop is not started silently.
pub fn eos_ids(dir: &Path) -> Result<Vec<u32>, ModelError> {
    let mut ids = Vec::new();
    for name in ["generation_config.json", "config.json"] {
        let path = dir.join(name);
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => {
                return Err(ModelError::Generation {
                    path,
                    detail: e.to_string(),
                });
            }
        };
        let fail = |detail: String| ModelError::Generation {
            path: path.clone(),
            detail,
        };
        let json: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| fail(format!("not JSON: {e}")))?;
        let to_id = |v: &serde_json::Value| {
            v.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| fail(format!("eos_token_id holds {v}, not a token id")))
        };
        match json.get("eos_token_id") {
            None | Some(serde_json::Value::Null) => {}
            Some(serde_json::Value::Array(list)) => {
                for v in list {
                    ids.push(to_id(v)?);
                }
            }
            Some(v) => ids.push(to_id(v)?),
        }
    }
    ids.sort_unstable();
    ids.dedup();
    if ids.is_empty() {
        return Err(ModelError::Generation {
            path: dir.to_path_buf(),
            detail: "no `eos_token_id` in generation_config.json or config.json".to_string(),
        });
    }
    Ok(ids)
}
