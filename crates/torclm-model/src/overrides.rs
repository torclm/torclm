//! `--hf-overrides`: the changes to a model's `config.json` the engine implements, in vLLM's
//! spelling (`vllm/config/model.py`, `hf_overrides`; vLLM's long-context recipes).
//!
//! Only YaRN is implemented: `rope_parameters` (or its older name `rope_scaling`) with
//! `rope_type` `"yarn"`, a `factor` in (1, [`MAX_YARN_FACTOR`]] and
//! `original_max_position_embeddings`, and optionally `max_position_embeddings`. Any other key is
//! refused by name: forwarding an option the forward pass does not compute would give plausible
//! but wrong text. YaRN's tuning keys (`beta_fast`, `beta_slow`, `truncate`, `attention_factor`,
//! `mscale`) are accepted at their defaults only, the values the checks cover. `rope_theta`, if
//! given, must be the model's own (the family checks it).
//!
//! YaRN is never inferred: a context longer than the model serves without it is refused, and the
//! refusal prints the override to add (`Family::context_hint`).

use serde_json::{Map, Value};
use torclm_reference::ops::{YARN_BETA_FAST, YARN_BETA_SLOW, Yarn};

/// The largest YaRN factor accepted. The RoPE table is checked against the reference
/// implementation's at factors 2 and 4, and the model's outputs at 4.
pub const MAX_YARN_FACTOR: f64 = 4.0;

/// The most positions the engine serves with YaRN: its attention kernels are checked at contexts
/// up to this many keys.
pub const MAX_YARN_POSITIONS: usize = 131_072;

/// The parsed `--hf-overrides`; the default overrides nothing.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HfOverrides {
    /// YaRN's settings.
    pub yarn: Option<Yarn>,
    /// `rope_theta` as given inside `rope_parameters`: it must be the model's.
    pub rope_theta: Option<f64>,
    /// `max_position_embeddings`, at most `original_max_position_embeddings x factor`.
    pub max_position_embeddings: Option<usize>,
}

fn number(value: &Value) -> Option<f64> {
    value.as_f64().filter(|x| x.is_finite())
}

fn positive_integer(value: &Value) -> Option<usize> {
    value
        .as_u64()
        .filter(|&n| n > 0)
        .and_then(|n| usize::try_from(n).ok())
}

impl HfOverrides {
    /// Reads the JSON object of `--hf-overrides`. A key outside the implemented ones is refused
    /// by name, a value out of range naming its key.
    pub fn parse(text: &str) -> Result<HfOverrides, String> {
        let json: Value = serde_json::from_str(text).map_err(|e| format!("not valid JSON: {e}"))?;
        let Value::Object(map) = json else {
            return Err(
                "expected a JSON object, such as {\"rope_parameters\": {\"rope_type\": \
                 \"yarn\", \"factor\": 4.0, \"original_max_position_embeddings\": 32768}}"
                    .to_string(),
            );
        };
        for key in map.keys() {
            if !matches!(
                key.as_str(),
                "rope_parameters" | "rope_scaling" | "max_position_embeddings"
            ) {
                return Err(format!(
                    "`{key}` is not supported; the keys are rope_parameters (or rope_scaling) \
                     and max_position_embeddings"
                ));
            }
        }
        let rope = match (map.get("rope_parameters"), map.get("rope_scaling")) {
            (Some(_), Some(_)) => {
                return Err("give rope_parameters or rope_scaling, not both".to_string());
            }
            (Some(rope), None) | (None, Some(rope)) => rope,
            (None, None) => {
                return Err("needs rope_parameters: the overrides turn YaRN on".to_string());
            }
        };
        let Value::Object(rope) = rope else {
            return Err(format!("rope_parameters holds {rope}, not a JSON object"));
        };
        let (yarn, rope_theta) = yarn(rope)?;
        let most = yarn_span(&yarn);
        let max_position_embeddings = match map.get("max_position_embeddings") {
            None => None,
            Some(value) => Some(positive_integer(value).filter(|&n| n <= most).ok_or_else(
                || {
                    format!(
                        "max_position_embeddings holds {value}, not an integer from 1 to {most} \
                         (original_max_position_embeddings x factor)"
                    )
                },
            )?),
        };
        Ok(HfOverrides {
            yarn: Some(yarn),
            rope_theta,
            max_position_embeddings,
        })
    }

    /// Whether nothing is overridden.
    pub fn is_empty(&self) -> bool {
        *self == HfOverrides::default()
    }

    /// The positions served with YaRN: `original_max_position_embeddings x factor`, at most the
    /// overridden `max_position_embeddings` and [`MAX_YARN_POSITIONS`]; `None` without YaRN.
    pub fn yarn_positions(&self) -> Option<usize> {
        let yarn = self.yarn.as_ref()?;
        let positions = yarn_span(yarn).min(MAX_YARN_POSITIONS);
        Some(
            self.max_position_embeddings
                .map_or(positions, |n| positions.min(n)),
        )
    }
}

/// `original_max_position_embeddings x factor`, rounded down.
fn yarn_span(yarn: &Yarn) -> usize {
    (yarn.original_positions as f64 * yarn.factor).floor() as usize
}

/// YaRN's settings from `rope_parameters`, and its `rope_theta` if given.
fn yarn(rope: &Map<String, Value>) -> Result<(Yarn, Option<f64>), String> {
    match rope.get("rope_type").and_then(Value::as_str) {
        Some("yarn") => {}
        _ => {
            return Err(format!(
                "rope_parameters.rope_type is {}; only \"yarn\" is implemented",
                rope.get("rope_type").unwrap_or(&Value::Null)
            ));
        }
    }
    let factor = rope
        .get("factor")
        .and_then(number)
        .filter(|&f| f > 1.0 && f <= MAX_YARN_FACTOR)
        .ok_or_else(|| {
            format!("rope_parameters.factor must be a number in (1, {MAX_YARN_FACTOR}]")
        })?;
    let original_positions = rope
        .get("original_max_position_embeddings")
        .and_then(positive_integer)
        .ok_or("rope_parameters.original_max_position_embeddings must be a positive integer")?;
    let yarn = Yarn {
        factor,
        original_positions,
    };
    let mut rope_theta = None;
    for (key, value) in rope {
        let at_default = match key.as_str() {
            "rope_type" | "factor" | "original_max_position_embeddings" => true,
            "rope_theta" => {
                rope_theta = Some(number(value).filter(|&t| t > 0.0).ok_or_else(|| {
                    format!("rope_parameters.rope_theta holds {value}, not a positive number")
                })?);
                true
            }
            "beta_fast" => value.is_null() || number(value) == Some(YARN_BETA_FAST),
            "beta_slow" => value.is_null() || number(value) == Some(YARN_BETA_SLOW),
            "truncate" => value.is_null() || value.as_bool() == Some(true),
            "mscale" => value.is_null() || number(value) == Some(1.0),
            "attention_factor" => value.is_null() || number(value) == Some(yarn.attention_factor()),
            other => {
                return Err(format!(
                    "rope_parameters.{other} is not supported; the keys are rope_type, factor, \
                     original_max_position_embeddings, rope_theta, and YaRN's beta_fast, \
                     beta_slow, truncate, mscale and attention_factor at their defaults"
                ));
            }
        };
        if !at_default {
            return Err(format!(
                "rope_parameters.{key} holds {value}; only its default is implemented \
                 (beta_fast 32, beta_slow 1, truncate true, mscale 1, attention_factor \
                 0.1 ln(factor) + 1)"
            ));
        }
    }
    Ok((yarn, rope_theta))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RECIPE: &str = r#"{"max_position_embeddings":131072,"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}}"#;

    #[test]
    fn vllms_recipe_parses() {
        let o = HfOverrides::parse(RECIPE).unwrap();
        let yarn = o.yarn.unwrap();
        assert_eq!((yarn.factor, yarn.original_positions), (4.0, 32_768));
        assert_eq!(o.max_position_embeddings, Some(131_072));
        assert_eq!(o.yarn_positions(), Some(131_072));
        assert!(!o.is_empty());
        assert!(HfOverrides::default().is_empty());
        assert_eq!(HfOverrides::default().yarn_positions(), None);
    }

    #[test]
    fn the_older_name_and_the_positions_cap() {
        let o = HfOverrides::parse(
            r#"{"rope_scaling":{"rope_type":"yarn","factor":2,"original_max_position_embeddings":32768,"rope_theta":1000000}}"#,
        )
        .unwrap();
        assert_eq!(o.yarn_positions(), Some(65_536));
        assert_eq!(o.rope_theta, Some(1e6));
        // The overridden length caps the positions; so does the engine's most.
        let o = HfOverrides::parse(
            r#"{"rope_parameters":{"rope_type":"yarn","factor":4,"original_max_position_embeddings":32768},"max_position_embeddings":100000}"#,
        )
        .unwrap();
        assert_eq!(o.yarn_positions(), Some(100_000));
        let o = HfOverrides::parse(
            r#"{"rope_parameters":{"rope_type":"yarn","factor":4,"original_max_position_embeddings":40960}}"#,
        )
        .unwrap();
        assert_eq!(o.yarn_positions(), Some(MAX_YARN_POSITIONS));
    }

    #[test]
    fn yarns_defaults_are_accepted_and_nothing_else() {
        let with = |extra: &str| {
            HfOverrides::parse(&format!(
                r#"{{"rope_parameters":{{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768,{extra}}}}}"#
            ))
        };
        let factor = 0.1 * 4f64.ln() + 1.0;
        for ok in [
            r#""beta_fast":32"#.to_string(),
            r#""beta_slow":1"#.to_string(),
            r#""truncate":true"#.to_string(),
            r#""mscale":1"#.to_string(),
            format!(r#""attention_factor":{factor}"#),
            r#""attention_factor":null"#.to_string(),
        ] {
            assert!(with(&ok).is_ok(), "{ok}");
        }
        for (bad, says) in [
            (r#""beta_fast":16"#, "beta_fast"),
            (r#""beta_slow":2"#, "beta_slow"),
            (r#""truncate":false"#, "truncate"),
            (r#""mscale":0.707"#, "mscale"),
            (r#""attention_factor":1.0"#, "attention_factor"),
            (r#""mscale_all_dim":1"#, "mscale_all_dim"),
            (r#""type":"yarn""#, "type"),
        ] {
            let error = with(bad).unwrap_err();
            assert!(error.contains(says), "{bad}: {error}");
        }
    }

    #[test]
    fn refusals_name_the_key() {
        for (text, says) in [
            ("[]", "JSON object"),
            ("nope", "not valid JSON"),
            ("{}", "needs rope_parameters"),
            (
                r#"{"max_position_embeddings":65536}"#,
                "needs rope_parameters",
            ),
            (r#"{"num_hidden_layers":2}"#, "num_hidden_layers"),
            (r#"{"rope_parameters":{},"rope_scaling":{}}"#, "not both"),
            (r#"{"rope_parameters":4}"#, "not a JSON object"),
            (
                r#"{"rope_parameters":{"rope_type":"linear","factor":4}}"#,
                "rope_type",
            ),
            (
                r#"{"rope_parameters":{"rope_type":"yarn","factor":5,"original_max_position_embeddings":32768}}"#,
                "factor",
            ),
            (
                r#"{"rope_parameters":{"rope_type":"yarn","factor":1,"original_max_position_embeddings":32768}}"#,
                "factor",
            ),
            (
                r#"{"rope_parameters":{"rope_type":"yarn","factor":4}}"#,
                "original_max_position_embeddings",
            ),
            (
                r#"{"rope_parameters":{"rope_type":"yarn","factor":2,"original_max_position_embeddings":32768},"max_position_embeddings":131072}"#,
                "max_position_embeddings",
            ),
            (
                r#"{"rope_parameters":{"rope_type":"yarn","factor":2,"original_max_position_embeddings":32768,"rope_theta":-1}}"#,
                "rope_theta",
            ),
        ] {
            let error = HfOverrides::parse(text).unwrap_err();
            assert!(error.contains(says), "{text}: {error}");
        }
    }
}
