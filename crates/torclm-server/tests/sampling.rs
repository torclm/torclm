//! The server checks sampling values twice, in `torclm_api::validate` and in
//! `torclm_engine::Sampling::resolve`: both must accept and refuse the same values, at the edges
//! of every range.

use serde_json::{Value, json};
use torclm_api::{parse_request, validate};
use torclm_engine::{Sampling, SamplingRequest};

/// Whether `validate` accepts `field: value`, and whether `Sampling::resolve` accepts the value
/// `validate` parsed (or, when `validate` refused it, the same number given to the engine).
fn both(field: &str, value: Value) -> (bool, bool) {
    let body = json!({"messages": [{"role": "user", "content": "a"}], field: value});
    let request = parse_request(body.to_string().as_bytes()).expect("it parses");
    let fields = SamplingRequest {
        temperature: request.temperature,
        top_k: request.top_k,
        top_p: request.top_p,
        presence_penalty: request.presence_penalty.map(|p| p as f32),
        frequency_penalty: request.frequency_penalty.map(|p| p as f32),
        seed: None,
    };
    let api = validate(request).is_ok();
    let engine = Sampling::resolve(&fields, None, 0).is_ok();
    (api, engine)
}

#[test]
fn validate_and_resolve_agree_on_every_boundary() {
    let table: &[(&str, Value, bool)] = &[
        ("temperature", json!(-0.0), true),
        ("temperature", json!(0), true),
        ("temperature", json!(2), true),
        ("temperature", json!(2.0), true),
        ("temperature", json!(2.0001), false),
        ("temperature", json!(-0.0001), false),
        ("top_p", json!(0), false),
        ("top_p", json!(1e-7), true),
        ("top_p", json!(1), true),
        ("top_p", json!(1.0001), false),
        ("top_k", json!(-2), false),
        ("top_k", json!(-1), true),
        ("top_k", json!(0), true),
        ("top_k", json!(20), true),
        ("presence_penalty", json!(-2), true),
        ("presence_penalty", json!(2.0), true),
        ("presence_penalty", json!(2.0001), false),
        ("presence_penalty", json!(-2.0001), false),
        ("frequency_penalty", json!(-2), true),
        ("frequency_penalty", json!(2), true),
        ("frequency_penalty", json!(2.5), false),
        ("frequency_penalty", json!(-2.5), false),
    ];
    for (field, value, accepted) in table {
        let (api, engine) = both(field, value.clone());
        assert_eq!(
            api, engine,
            "{field} = {value}: validate {api}, resolve {engine}"
        );
        assert_eq!(api, *accepted, "{field} = {value}");
    }
}
