//! Conformance: checks a recorded stream against the spec, for this repository's tests (the
//! engine's server and the mock), included by path (`#[path]`) so its JSON Schema validator stays
//! a test-only dependency of each crate that uses it.
//!
//! A stream conforms when: every SSE event's `data:` is a CloudEvents 1.0 JSON event valid
//! against `cloudevent.schema.json`, its `data` valid against its type's schema, its SSE `event:`
//! the short type and its `dataschema` the type's schema; the first event is `hello`; and, for a
//! reader that asked for every type, each engine event's `seq` follows the one before or the
//! `stream.gap` before it (`from_seq` the next expected, `missed = to_seq - from_seq + 1`), so
//! every event after `hello` is received or counted, once. (A producer sends a pending gap
//! before the next event it delivers, so a `rate` gap's range is contiguous too.)

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;

use torclm_events::data::TYPES;

/// One SSE event of a recorded stream.
#[derive(Debug, Clone)]
pub struct SseFrame {
    /// `event:`.
    pub event: String,
    /// `id:`.
    pub id: String,
    /// `data:`, parsed.
    pub data: Value,
}

/// The SSE events of `text` (complete events only; comments and keepalives skipped). A `data:`
/// that is not JSON is kept as a JSON string, so the checker reports it.
pub fn parse_sse(text: &str) -> Vec<SseFrame> {
    let mut out = Vec::new();
    for block in text.split("\n\n") {
        let (mut event, mut id, mut data) = (String::new(), String::new(), Vec::new());
        for line in block.lines() {
            let (field, value) = line.split_once(':').unwrap_or((line, ""));
            let value = value.strip_prefix(' ').unwrap_or(value);
            match field {
                "event" => event = value.to_string(),
                "id" => id = value.to_string(),
                "data" => data.push(value),
                _ => {}
            }
        }
        if data.is_empty() {
            continue;
        }
        let joined = data.join("\n");
        let data = serde_json::from_str(&joined).unwrap_or(Value::String(joined));
        out.push(SseFrame { event, id, data });
    }
    out
}

/// The spec's schemas, compiled.
pub struct Checker {
    envelope: jsonschema::Validator,
    types: HashMap<String, jsonschema::Validator>,
}

impl Checker {
    /// The schemas of `dir` (`docs/spec/events/v1`).
    pub fn load(dir: &Path) -> Result<Checker, String> {
        let compile = |name: &str| -> Result<jsonschema::Validator, String> {
            let path = dir.join(name);
            let text = std::fs::read_to_string(&path).map_err(|e| format!("{name}: {e}"))?;
            let value: Value = serde_json::from_str(&text).map_err(|e| format!("{name}: {e}"))?;
            jsonschema::draft202012::new(&value).map_err(|e| format!("{name}: {e}"))
        };
        let mut types = HashMap::new();
        for t in TYPES {
            types.insert(t.to_string(), compile(&format!("{t}.schema.json"))?);
        }
        Ok(Checker {
            envelope: compile("cloudevent.schema.json")?,
            types,
        })
    }

    /// The validator of one type's `data`.
    pub fn data_schema(&self, kind: &str) -> Option<&jsonschema::Validator> {
        self.types.get(kind)
    }

    /// What is wrong with one event (empty: nothing).
    pub fn check_frame(&self, f: &SseFrame) -> Vec<String> {
        let mut errors: Vec<String> = self
            .envelope
            .iter_errors(&f.data)
            .map(|e| format!("envelope: {e} at {}", e.instance_path()))
            .collect();
        let kind = f.data["type"].as_str().unwrap_or_default();
        let Some((_, short)) = TYPES
            .iter()
            .find_map(|t| kind.ends_with(&format!(".{t}")).then_some((kind, *t)))
        else {
            errors.push(format!("unknown type {kind:?}"));
            return errors;
        };
        if f.event != short {
            errors.push(format!(
                "SSE event {:?} is not the short type {short}",
                f.event
            ));
        }
        let schema = f.data["dataschema"].as_str().unwrap_or_default();
        if !schema.ends_with(&format!("/v1/{short}.schema.json")) {
            errors.push(format!("dataschema {schema:?} is not {short}'s"));
        }
        if let Some(v) = self.types.get(short) {
            errors.extend(
                v.iter_errors(&f.data["data"])
                    .map(|e| format!("{short}: {e} at {}", e.instance_path())),
            );
        }
        errors
    }

    /// What is wrong with a whole stream (see the module documentation); `all_types` when the
    /// reader asked for every type, so the sequence accounting applies.
    pub fn check_stream(&self, frames: &[SseFrame], all_types: bool) -> Vec<String> {
        let mut errors = Vec::new();
        for (i, f) in frames.iter().enumerate() {
            errors.extend(
                self.check_frame(f)
                    .into_iter()
                    .map(|e| format!("event {i}: {e}")),
            );
        }
        match frames.first() {
            Some(f) if f.event == "hello" => {}
            _ => errors.push("the first event is not hello".to_string()),
        }
        if !all_types || !errors.is_empty() {
            return errors;
        }
        let seq = |f: &SseFrame| f.data["data"]["seq"].as_u64().unwrap_or(0);
        let mut next = seq(&frames[0]) + 1;
        for (i, f) in frames.iter().enumerate().skip(1) {
            let d = &f.data["data"];
            if f.event == "stream.gap" {
                let from = d["from_seq"].as_u64().unwrap_or(0);
                let to = d["to_seq"].as_u64().unwrap_or(0);
                if from != next || d["missed"].as_u64() != Some(to + 1 - from) {
                    errors.push(format!(
                        "event {i}: a gap {from}..={to} where {next} was next"
                    ));
                }
                next = to + 1;
            } else if f.event == "hello" {
                errors.push(format!("event {i}: a second hello"));
            } else {
                if seq(f) != next {
                    errors.push(format!("event {i}: seq {} where {next} was next", seq(f)));
                }
                let ce_id = f.data["id"].as_str().unwrap_or_default();
                if !f.id.ends_with(&format!(":{ce_id}")) {
                    errors.push(format!(
                        "event {i}: SSE id {:?} is not the event's id",
                        f.id
                    ));
                }
                next = seq(f) + 1;
            }
        }
        errors
    }
}
