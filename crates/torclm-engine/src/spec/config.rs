//! `--speculative-config '<json>'`: vLLM's keys where they exist (design §4.5).
//!
//! `{"method": "ngram", "num_speculative_tokens": 8, "prompt_lookup_min": 2,
//! "prompt_lookup_max": 4}` or `{"method": "eagle3", "model": "<path or hub id>",
//! "num_speculative_tokens": 3}`. `method` and `num_speculative_tokens` are required, as are
//! `model` for `eagle3` (no default drafter: nothing is downloaded unless named). `eagle3` also
//! takes `"draft_weights"`: `"bf16"` (the default) or `"fp8"` (the drafter's projections
//! quantized at load, 0.8.0 W6). Unknown keys,
//! a key of the other method, values out of range or of the wrong type are refused with the key
//! named.

use serde_json::{Map, Value};

/// The most drafts a verify step checks: `k + 1` rows of one request in a step of at most 16
/// decode rows (`gemv::MAX_ROWS`, the row-invariant decode path).
pub const MAX_SPECULATIVE_TOKENS: usize = torclm_model::MAX_REQUEST_LOGIT_ROWS - 1;

/// `prompt_lookup_min`'s default (vLLM's names; design §4.3: n from 4 down to 2).
pub const DEFAULT_LOOKUP_MIN: usize = 2;

/// `prompt_lookup_max`'s default.
pub const DEFAULT_LOOKUP_MAX: usize = 4;

/// How requests speculate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpecConfig {
    /// Prompt lookup: the last n-gram of the context (n from `max` down to `min`) matched at its
    /// latest earlier occurrence in the prompt and the reply; up to `k` drafts.
    Ngram {
        /// `num_speculative_tokens`.
        k: usize,
        /// `prompt_lookup_min`.
        min: usize,
        /// `prompt_lookup_max`.
        max: usize,
    },
    /// An EAGLE-3 draft head.
    Eagle3 {
        /// The head's folder or hub id, as given.
        model: String,
        /// `num_speculative_tokens`.
        k: usize,
        /// `draft_weights`: how the head's projections are held on the device.
        draft_weights: DraftWeights,
    },
}

/// How an EAGLE-3 head's projections are held on the device (`"draft_weights"`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum DraftWeights {
    /// As the checkpoint gives them (0.7.0's behaviour, the default).
    #[default]
    Bf16,
    /// Quantized to FP8 E4M3 at load (0.8.0 W6, opt-in).
    Fp8,
}

impl DraftWeights {
    /// The value `"draft_weights"` takes.
    pub fn name(self) -> &'static str {
        match self {
            DraftWeights::Bf16 => "bf16",
            DraftWeights::Fp8 => "fp8",
        }
    }
}

/// Why a `--speculative-config` is refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SpecConfigError {
    /// Not JSON.
    #[error("--speculative-config is not JSON: {0}")]
    NotJson(String),
    /// JSON, but not an object.
    #[error("--speculative-config must be a JSON object")]
    NotObject,
    /// A key this engine does not know.
    #[error(
        "--speculative-config: unknown key `{0}` (known: method, num_speculative_tokens, \
         prompt_lookup_min, prompt_lookup_max, model, draft_weights)"
    )]
    UnknownKey(String),
    /// A key the chosen method does not take.
    #[error("--speculative-config: `{key}` does not apply to method `{method}`")]
    KeyNotForMethod {
        /// The key.
        key: String,
        /// The method.
        method: &'static str,
    },
    /// A required key is missing.
    #[error("--speculative-config: `{0}` is required")]
    Missing(&'static str),
    /// A value of the wrong type.
    #[error("--speculative-config: `{key}` must be {expected}")]
    WrongType {
        /// The key.
        key: &'static str,
        /// What it must be.
        expected: &'static str,
    },
    /// A method this engine does not have.
    #[error("--speculative-config: method `{0}` is not one of ngram, eagle3")]
    UnknownMethod(String),
    /// A number out of its range.
    #[error("--speculative-config: `{key}` is {value}; allowed: {allowed}")]
    OutOfRange {
        /// The key.
        key: &'static str,
        /// The value given.
        value: String,
        /// The range.
        allowed: String,
    },
    /// `prompt_lookup_min` above `prompt_lookup_max`.
    #[error(
        "--speculative-config: `prompt_lookup_min` ({min}) is above `prompt_lookup_max` ({max})"
    )]
    MinAboveMax {
        /// `prompt_lookup_min`.
        min: usize,
        /// `prompt_lookup_max`.
        max: usize,
    },
}

const KNOWN: [&str; 6] = [
    "method",
    "num_speculative_tokens",
    "prompt_lookup_min",
    "prompt_lookup_max",
    "model",
    "draft_weights",
];

/// A whole number of `key`, at least 0.
fn count(map: &Map<String, Value>, key: &'static str) -> Result<Option<u64>, SpecConfigError> {
    match map.get(key) {
        None => Ok(None),
        Some(v) => match v.as_u64() {
            Some(n) => Ok(Some(n)),
            None if v.as_i64().is_some() => Err(SpecConfigError::OutOfRange {
                key,
                value: v.to_string(),
                allowed: "a positive whole number".to_string(),
            }),
            None => Err(SpecConfigError::WrongType {
                key,
                expected: "a whole number",
            }),
        },
    }
}

fn as_usize(n: u64) -> usize {
    usize::try_from(n).unwrap_or(usize::MAX)
}

impl SpecConfig {
    /// Parses `--speculative-config`'s JSON (see the module documentation).
    pub fn parse_json(text: &str) -> Result<SpecConfig, SpecConfigError> {
        let value: Value =
            serde_json::from_str(text).map_err(|e| SpecConfigError::NotJson(e.to_string()))?;
        let Value::Object(map) = value else {
            return Err(SpecConfigError::NotObject);
        };
        if let Some(key) = map.keys().find(|k| !KNOWN.contains(&k.as_str())) {
            return Err(SpecConfigError::UnknownKey(key.clone()));
        }
        let method = match map.get("method") {
            None => return Err(SpecConfigError::Missing("method")),
            Some(Value::String(m)) => m.as_str(),
            Some(_) => {
                return Err(SpecConfigError::WrongType {
                    key: "method",
                    expected: "a string",
                });
            }
        };
        let k = count(&map, "num_speculative_tokens")?
            .ok_or(SpecConfigError::Missing("num_speculative_tokens"))?;
        if !(1..=MAX_SPECULATIVE_TOKENS as u64).contains(&k) {
            return Err(SpecConfigError::OutOfRange {
                key: "num_speculative_tokens",
                value: k.to_string(),
                allowed: format!("1 to {MAX_SPECULATIVE_TOKENS}"),
            });
        }
        let k = as_usize(k);
        let refuse = |key: &str, method: &'static str| {
            map.contains_key(key)
                .then(|| SpecConfigError::KeyNotForMethod {
                    key: key.to_string(),
                    method,
                })
        };
        match method {
            "ngram" => {
                for key in ["model", "draft_weights"] {
                    if let Some(e) = refuse(key, "ngram") {
                        return Err(e);
                    }
                }
                let min = count(&map, "prompt_lookup_min")?.unwrap_or(DEFAULT_LOOKUP_MIN as u64);
                let max = count(&map, "prompt_lookup_max")?.unwrap_or(DEFAULT_LOOKUP_MAX as u64);
                for (key, n) in [("prompt_lookup_min", min), ("prompt_lookup_max", max)] {
                    if n < 1 {
                        return Err(SpecConfigError::OutOfRange {
                            key,
                            value: n.to_string(),
                            allowed: "at least 1".to_string(),
                        });
                    }
                }
                let (min, max) = (as_usize(min), as_usize(max));
                if min > max {
                    return Err(SpecConfigError::MinAboveMax { min, max });
                }
                Ok(SpecConfig::Ngram { k, min, max })
            }
            "eagle3" => {
                for key in ["prompt_lookup_min", "prompt_lookup_max"] {
                    if let Some(e) = refuse(key, "eagle3") {
                        return Err(e);
                    }
                }
                let model = match map.get("model") {
                    None => return Err(SpecConfigError::Missing("model")),
                    Some(Value::String(m)) if !m.trim().is_empty() => m.clone(),
                    Some(_) => {
                        return Err(SpecConfigError::WrongType {
                            key: "model",
                            expected: "a non-empty string (a folder or a hub id)",
                        });
                    }
                };
                let draft_weights = match map.get("draft_weights") {
                    None => DraftWeights::Bf16,
                    Some(Value::String(w)) if w == "bf16" => DraftWeights::Bf16,
                    Some(Value::String(w)) if w == "fp8" => DraftWeights::Fp8,
                    Some(Value::String(w)) => {
                        return Err(SpecConfigError::OutOfRange {
                            key: "draft_weights",
                            value: format!("{w:?}"),
                            allowed: "\"bf16\" or \"fp8\"".to_string(),
                        });
                    }
                    Some(_) => {
                        return Err(SpecConfigError::WrongType {
                            key: "draft_weights",
                            expected: "a string (\"bf16\" or \"fp8\")",
                        });
                    }
                };
                Ok(SpecConfig::Eagle3 {
                    model,
                    k,
                    draft_weights,
                })
            }
            other => Err(SpecConfigError::UnknownMethod(other.to_string())),
        }
    }

    /// `num_speculative_tokens`.
    pub fn k(&self) -> usize {
        match *self {
            SpecConfig::Ngram { k, .. } | SpecConfig::Eagle3 { k, .. } => k,
        }
    }

    /// `ngram` or `eagle3`.
    pub fn method(&self) -> &'static str {
        match self {
            SpecConfig::Ngram { .. } => "ngram",
            SpecConfig::Eagle3 { .. } => "eagle3",
        }
    }

    /// The start-up line: `speculative: ngram k=8 (2-4)`.
    pub fn line(&self) -> String {
        match self {
            SpecConfig::Ngram { k, min, max } => format!("speculative: ngram k={k} ({min}-{max})"),
            SpecConfig::Eagle3 {
                model,
                k,
                draft_weights: DraftWeights::Bf16,
            } => format!("speculative: eagle3 k={k} ({model})"),
            SpecConfig::Eagle3 {
                model,
                k,
                draft_weights,
            } => format!(
                "speculative: eagle3 k={k} ({model}, {} drafter)",
                draft_weights.name()
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Result<SpecConfig, SpecConfigError> {
        SpecConfig::parse_json(text)
    }

    #[test]
    fn config_parses_vllm_ngram() {
        let c = parse(
            r#"{"method": "ngram", "num_speculative_tokens": 8, "prompt_lookup_min": 2,
                "prompt_lookup_max": 4}"#,
        )
        .unwrap();
        assert_eq!(
            c,
            SpecConfig::Ngram {
                k: 8,
                min: 2,
                max: 4
            }
        );
        assert_eq!(c.line(), "speculative: ngram k=8 (2-4)");
        // The lookup's defaults are 2 and 4.
        let c = parse(r#"{"method": "ngram", "num_speculative_tokens": 3}"#).unwrap();
        assert_eq!(
            c,
            SpecConfig::Ngram {
                k: 3,
                min: 2,
                max: 4
            }
        );
        let c = parse(r#"{"method": "eagle3", "model": "org/head", "num_speculative_tokens": 3}"#)
            .unwrap();
        assert_eq!(
            c,
            SpecConfig::Eagle3 {
                model: "org/head".to_string(),
                k: 3,
                draft_weights: DraftWeights::Bf16,
            }
        );
        assert_eq!(c.method(), "eagle3");
    }

    #[test]
    fn refusals_name_the_key() {
        let err = |text: &str| parse(text).unwrap_err().to_string();
        assert!(err("not json").contains("not JSON"));
        assert!(err("[1]").contains("object"));
        assert!(
            err(r#"{"method":"ngram","num_speculative_tokens":3,"lookahead":1}"#)
                .contains("unknown key `lookahead`")
        );
        assert!(err(r#"{"num_speculative_tokens":3}"#).contains("`method` is required"));
        assert!(err(r#"{"method":3,"num_speculative_tokens":3}"#).contains("`method` must be"));
        assert!(
            err(r#"{"method":"medusa","num_speculative_tokens":3}"#).contains("method `medusa`")
        );
        assert!(err(r#"{"method":"ngram"}"#).contains("`num_speculative_tokens` is required"));
        for k in ["0", "16", "-1", "100"] {
            let e = err(&format!(
                r#"{{"method":"ngram","num_speculative_tokens":{k}}}"#
            ));
            assert!(e.contains("`num_speculative_tokens`"), "{k}: {e}");
        }
        assert!(
            err(r#"{"method":"ngram","num_speculative_tokens":2.5}"#)
                .contains("`num_speculative_tokens` must be a whole number")
        );
        assert!(
            err(r#"{"method":"ngram","num_speculative_tokens":"8"}"#)
                .contains("`num_speculative_tokens` must be")
        );
        assert!(parse(r#"{"method":"ngram","num_speculative_tokens":15}"#).is_ok());
        assert!(parse(r#"{"method":"ngram","num_speculative_tokens":1}"#).is_ok());
        assert!(
            err(r#"{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_min":0}"#)
                .contains("`prompt_lookup_min` is 0")
        );
        assert!(
            err(r#"{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_max":0}"#)
                .contains("`prompt_lookup_max` is 0")
        );
        assert!(
            err(r#"{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_min":5,"prompt_lookup_max":4}"#)
                .contains("`prompt_lookup_min` (5) is above `prompt_lookup_max` (4)")
        );
        assert!(
            err(r#"{"method":"ngram","num_speculative_tokens":3,"model":"x"}"#)
                .contains("`model` does not apply to method `ngram`")
        );
        assert!(
            err(r#"{"method":"eagle3","num_speculative_tokens":3}"#)
                .contains("`model` is required")
        );
        assert!(
            err(r#"{"method":"eagle3","num_speculative_tokens":3,"model":""}"#)
                .contains("`model` must be")
        );
        assert!(
            err(r#"{"method":"eagle3","num_speculative_tokens":3,"model":"x","prompt_lookup_max":4}"#)
                .contains("`prompt_lookup_max` does not apply to method `eagle3`")
        );
    }

    const EAGLE: &str = r#""method":"eagle3","model":"org/head","num_speculative_tokens":3"#;

    fn draft_weights(text: &str) -> DraftWeights {
        match parse(text).unwrap() {
            SpecConfig::Eagle3 { draft_weights, .. } => draft_weights,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn spec_config_draft_weights_bf16_default() {
        assert_eq!(draft_weights(&format!("{{{EAGLE}}}")), DraftWeights::Bf16);
        let c = format!(r#"{{{EAGLE},"draft_weights":"bf16"}}"#);
        assert_eq!(draft_weights(&c), DraftWeights::Bf16);
        assert_eq!(
            parse(&c).unwrap().line(),
            "speculative: eagle3 k=3 (org/head)"
        );
    }

    #[test]
    fn spec_config_draft_weights_fp8() {
        let c = format!(r#"{{{EAGLE},"draft_weights":"fp8"}}"#);
        assert_eq!(draft_weights(&c), DraftWeights::Fp8);
        assert_eq!(
            parse(&c).unwrap().line(),
            "speculative: eagle3 k=3 (org/head, fp8 drafter)"
        );
    }

    #[test]
    fn spec_config_draft_weights_refused_on_ngram() {
        for w in ["bf16", "fp8"] {
            let e = parse(&format!(
                r#"{{"method":"ngram","num_speculative_tokens":3,"draft_weights":"{w}"}}"#
            ))
            .unwrap_err()
            .to_string();
            assert!(
                e.contains("`draft_weights` does not apply to method `ngram`"),
                "{e}"
            );
        }
    }

    #[test]
    fn spec_config_draft_weights_refused_unknown() {
        for v in [r#""fp4""#, r#""FP8""#, r#""""#, "8", "null", "true"] {
            let e = parse(&format!(r#"{{{EAGLE},"draft_weights":{v}}}"#))
                .unwrap_err()
                .to_string();
            assert!(e.contains("`draft_weights`"), "{v}: {e}");
        }
    }
}
