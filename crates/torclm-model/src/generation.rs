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

/// The sampling settings a checkpoint recommends (`generation_config.json`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingDefaults {
    /// Softmax temperature.
    pub temperature: f32,
    /// Keep the `k` best logits; 0 is off.
    pub top_k: usize,
    /// Nucleus mass.
    pub top_p: f32,
}

/// The checkpoint's sampling defaults from `generation_config.json`: `None` when the file is
/// missing or `do_sample` is false or absent (the checkpoint recommends no sampling); a missing
/// field takes its neutral value (temperature 1.0, top-k 0 = off, top-p 1.0). A field of the
/// wrong type, or a temperature outside [0, 2] or top-p outside (0, 1], is refused, naming the
/// file.
pub fn sampling_defaults(dir: &Path) -> Result<Option<SamplingDefaults>, ModelError> {
    let path = dir.join("generation_config.json");
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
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
    match json.get("do_sample") {
        Some(serde_json::Value::Bool(true)) => {}
        None | Some(serde_json::Value::Null | serde_json::Value::Bool(false)) => return Ok(None),
        Some(v) => return Err(fail(format!("do_sample holds {v}, not a boolean"))),
    }
    let number = |name: &str, neutral: f32| -> Result<f32, ModelError> {
        match json.get(name) {
            None | Some(serde_json::Value::Null) => Ok(neutral),
            Some(v) => v
                .as_f64()
                .map(|x| x as f32)
                .ok_or_else(|| fail(format!("{name} holds {v}, not a number"))),
        }
    };
    let temperature = number("temperature", 1.0)?;
    if !(0.0..=2.0).contains(&temperature) {
        return Err(fail(format!("temperature {temperature} is outside [0, 2]")));
    }
    let top_p = number("top_p", 1.0)?;
    if !(top_p > 0.0 && top_p <= 1.0) {
        return Err(fail(format!("top_p {top_p} is outside (0, 1]")));
    }
    let top_k = match json.get("top_k") {
        None | Some(serde_json::Value::Null) => 0,
        Some(v) => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| fail(format!("top_k holds {v}, not a non-negative integer")))?,
    };
    Ok(Some(SamplingDefaults {
        temperature,
        top_k,
        top_p,
    }))
}
