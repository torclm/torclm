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
    /// OpenAI's presence penalty, in `[-2, 2]`; 0 is off. Never in `generation_config.json`: only
    /// `--override-generation-config` sets it.
    pub presence_penalty: f32,
    /// OpenAI's frequency penalty, in `[-2, 2]`; 0 is off. Set like the presence penalty.
    pub frequency_penalty: f32,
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
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
    }))
}

/// What `--override-generation-config` sets (vLLM's option, six keys): the reply cap and the
/// sampling defaults. The sampling keys replace the values of `generation_config.json`; a
/// request's own values still win over both.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GenerationOverride {
    /// `max_new_tokens`: the most tokens a reply holds, and its default.
    pub max_new_tokens: Option<usize>,
    /// `temperature`, in [0, 2].
    pub temperature: Option<f32>,
    /// `top_p`, in (0, 1].
    pub top_p: Option<f32>,
    /// `top_k`; 0 is off.
    pub top_k: Option<usize>,
    /// `presence_penalty`, in [-2, 2].
    pub presence_penalty: Option<f32>,
    /// `frequency_penalty`, in [-2, 2].
    pub frequency_penalty: Option<f32>,
}

impl GenerationOverride {
    /// Reads a JSON object. Any key other than the six is refused by name, a value out of range
    /// is refused naming its key.
    pub fn parse(text: &str) -> Result<GenerationOverride, String> {
        let json: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("not valid JSON: {e}"))?;
        let serde_json::Value::Object(map) = json else {
            return Err("expected a JSON object, such as {\"max_new_tokens\": 4096}".to_string());
        };
        let mut out = GenerationOverride::default();
        for (key, value) in &map {
            match key.as_str() {
                "max_new_tokens" => {
                    out.max_new_tokens = Some(
                        value
                            .as_u64()
                            .and_then(|n| usize::try_from(n).ok())
                            .filter(|n| *n >= 1)
                            .ok_or_else(|| {
                                format!("max_new_tokens holds {value}, not an integer of 1 or more")
                            })?,
                    );
                }
                "temperature" => {
                    let t = value
                        .as_f64()
                        .filter(|t| (0.0..=2.0).contains(t))
                        .ok_or_else(|| {
                            format!("temperature holds {value}, not a number in [0, 2]")
                        })?;
                    out.temperature = Some(t as f32);
                }
                "top_p" => {
                    let p = value
                        .as_f64()
                        .filter(|p| *p > 0.0 && *p <= 1.0)
                        .ok_or_else(|| format!("top_p holds {value}, not a number in (0, 1]"))?;
                    out.top_p = Some(p as f32);
                }
                "top_k" => {
                    out.top_k = Some(
                        value
                            .as_u64()
                            .and_then(|n| usize::try_from(n).ok())
                            .ok_or_else(|| {
                                format!("top_k holds {value}, not a non-negative integer")
                            })?,
                    );
                }
                "presence_penalty" | "frequency_penalty" => {
                    let p = value
                        .as_f64()
                        .filter(|p| (-2.0..=2.0).contains(p))
                        .ok_or_else(|| format!("{key} holds {value}, not a number in [-2, 2]"))?;
                    if key == "presence_penalty" {
                        out.presence_penalty = Some(p as f32);
                    } else {
                        out.frequency_penalty = Some(p as f32);
                    }
                }
                other => {
                    return Err(format!(
                        "`{other}` is not supported; the keys are max_new_tokens, temperature, \
                         top_p, top_k, presence_penalty and frequency_penalty"
                    ));
                }
            }
        }
        Ok(out)
    }

    /// The sampling defaults once the override replaces the checkpoint's: each key given wins;
    /// the others keep the checkpoint's value, or the neutral one (temperature 1, top-k off,
    /// top-p 1, no penalty) when the checkpoint recommends no sampling. No sampling key: `base`
    /// unchanged.
    pub fn apply(&self, base: Option<SamplingDefaults>) -> Option<SamplingDefaults> {
        if !self.sets_sampling() {
            return base;
        }
        // A penalty alone over a checkpoint that recommends nothing stays greedy (temperature 0):
        // it must not turn sampling on.
        let only_penalties =
            self.temperature.is_none() && self.top_p.is_none() && self.top_k.is_none();
        let base = base.unwrap_or(SamplingDefaults {
            temperature: if only_penalties { 0.0 } else { 1.0 },
            top_k: 0,
            top_p: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        });
        Some(SamplingDefaults {
            temperature: self.temperature.unwrap_or(base.temperature),
            top_k: self.top_k.unwrap_or(base.top_k),
            top_p: self.top_p.unwrap_or(base.top_p),
            presence_penalty: self.presence_penalty.unwrap_or(base.presence_penalty),
            frequency_penalty: self.frequency_penalty.unwrap_or(base.frequency_penalty),
        })
    }

    /// Whether any sampling key (not the reply cap) is given.
    pub fn sets_sampling(&self) -> bool {
        self.temperature.is_some()
            || self.top_p.is_some()
            || self.top_k.is_some()
            || self.presence_penalty.is_some()
            || self.frequency_penalty.is_some()
    }
}

#[cfg(test)]
mod override_tests {
    use super::*;

    #[test]
    fn the_keys_parse() {
        let o = GenerationOverride::parse(
            r#"{"max_new_tokens": 100, "temperature": 0.5, "top_p": 0.9, "top_k": 20}"#,
        )
        .unwrap();
        assert_eq!(o.max_new_tokens, Some(100));
        assert_eq!(o.temperature, Some(0.5));
        assert_eq!(o.top_p, Some(0.9));
        assert_eq!(o.top_k, Some(20));
        assert_eq!(
            GenerationOverride::parse("{}").unwrap(),
            GenerationOverride::default()
        );
    }

    #[test]
    fn another_key_is_refused_by_name() {
        for key in ["repetition_penalty", "seed"] {
            let error = GenerationOverride::parse(&format!(r#"{{"{key}": 1}}"#)).unwrap_err();
            assert!(error.contains(key), "{error}");
        }
    }

    #[test]
    fn bad_values_and_shapes_are_refused() {
        for text in [
            "[]",
            "nope",
            r#"{"max_new_tokens": 0}"#,
            r#"{"max_new_tokens": "9"}"#,
            r#"{"temperature": 3}"#,
            r#"{"top_p": 0}"#,
            r#"{"top_k": -1}"#,
        ] {
            assert!(GenerationOverride::parse(text).is_err(), "{text}");
        }
    }

    #[test]
    fn sampling_keys_replace_the_checkpoints_values() {
        let base = Some(SamplingDefaults {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        });
        let o = GenerationOverride::parse(r#"{"temperature": 0.2}"#).unwrap();
        let got = o.apply(base).unwrap();
        assert_eq!((got.temperature, got.top_k, got.top_p), (0.2, 20, 0.95));
        let o = GenerationOverride::parse(r#"{"top_k": 5, "top_p": 0.5}"#).unwrap();
        let got = o.apply(base).unwrap();
        assert_eq!((got.temperature, got.top_k, got.top_p), (0.6, 5, 0.5));
        // No sampling key (the cap alone): the checkpoint's defaults, or none, untouched.
        let cap = GenerationOverride::parse(r#"{"max_new_tokens": 7}"#).unwrap();
        assert_eq!(cap.apply(base), base);
        assert_eq!(cap.apply(None), None);
        // A key over a checkpoint that recommends nothing: neutral for the others.
        let got = GenerationOverride::parse(r#"{"top_k": 3}"#)
            .unwrap()
            .apply(None)
            .unwrap();
        assert_eq!((got.temperature, got.top_k, got.top_p), (1.0, 3, 1.0));
    }

    #[test]
    fn the_penalty_keys_parse_apply_and_are_range_checked() {
        let o = GenerationOverride::parse(r#"{"presence_penalty": 1.5, "frequency_penalty": -2}"#)
            .unwrap();
        assert_eq!(
            (o.presence_penalty, o.frequency_penalty),
            (Some(1.5), Some(-2.0))
        );
        assert!(o.sets_sampling());
        assert!(
            !GenerationOverride::parse(r#"{"max_new_tokens": 1}"#)
                .unwrap()
                .sets_sampling()
        );
        for text in [
            r#"{"presence_penalty": 2.5}"#,
            r#"{"presence_penalty": -2.01}"#,
            r#"{"frequency_penalty": 3}"#,
            r#"{"frequency_penalty": "1"}"#,
            r#"{"presence_penalty": null}"#,
        ] {
            let error = GenerationOverride::parse(text).unwrap_err();
            assert!(error.contains("_penalty"), "{error}");
        }
        // Over the checkpoint's defaults: the penalties are added, the rest kept.
        let base = Some(SamplingDefaults {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        });
        let got = o.apply(base).unwrap();
        assert_eq!((got.temperature, got.top_k, got.top_p), (0.6, 20, 0.95));
        assert_eq!((got.presence_penalty, got.frequency_penalty), (1.5, -2.0));
        // Over a checkpoint that recommends nothing: still greedy.
        let got = o.apply(None).unwrap();
        assert_eq!(got.temperature, 0.0);
        assert_eq!(got.presence_penalty, 1.5);
    }
}
