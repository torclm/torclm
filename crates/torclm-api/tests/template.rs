//! The template engine's own behaviour, on small templates (no model files needed).

use serde_json::json;
use torclm_api::{ApiError, ChatTemplate, Message, RenderOptions};

fn render(source: &str, options: &RenderOptions) -> Result<String, ApiError> {
    let messages = [Message {
        role: "user".into(),
        content: "hé".into(),
        reasoning_content: None,
        tool_calls: None,
    }];
    ChatTemplate::from_source(source)?.render(&messages, options)
}

#[test]
fn tojson_writes_what_python_json_dumps_writes() {
    let options = RenderOptions {
        tools: Some(json!({"b": [1, 2.5, "é<&>"], "a": {"x": null, "y": true}})),
        ..RenderOptions::default()
    };
    let text = render("{{ tools | tojson }}", &options).unwrap();
    assert_eq!(
        text,
        r#"{"b": [1, 2.5, "é<&>"], "a": {"x": null, "y": true}}"#
    );
}

#[test]
fn raise_exception_is_the_templates_refusal() {
    let error = render(
        "{{ raise_exception('no system role here') }}",
        &RenderOptions::default(),
    )
    .unwrap_err();
    match error {
        ApiError::TemplateRaised(message) => assert_eq!(message, "no system role here"),
        other => panic!("expected TemplateRaised, got {other:?}"),
    }
}

#[test]
fn unknown_filter_names_the_filter() {
    let error = render("{{ 'a' | frobnicate }}", &RenderOptions::default()).unwrap_err();
    match error {
        ApiError::TemplateFeature { feature } => {
            assert!(feature.contains("frobnicate"), "{feature}")
        }
        other => panic!("expected TemplateFeature, got {other:?}"),
    }
}

#[test]
fn undefined_variable_is_an_error_unless_tested() {
    let options = RenderOptions::default();
    assert!(matches!(
        render("{{ enable_thinking }}", &options),
        Err(ApiError::Template(_))
    ));
    let text = render(
        "{% if enable_thinking is defined %}set{% else %}unset{% endif %}",
        &options,
    )
    .unwrap();
    assert_eq!(text, "unset");
}

#[test]
fn optional_message_fields_are_undefined_when_absent() {
    let text = render(
        "{% if messages[0].reasoning_content is string %}r{% else %}none{% endif %}",
        &RenderOptions::default(),
    )
    .unwrap();
    assert_eq!(text, "none");
}
