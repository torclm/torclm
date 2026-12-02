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

fn feature_of(source: &str) -> String {
    match render(source, &RenderOptions::default()) {
        Err(ApiError::TemplateFeature { feature }) => feature,
        other => panic!("expected TemplateFeature for {source}, got {other:?}"),
    }
}

#[test]
fn unsupported_features_are_named() {
    let table = [
        ("{{ 'a' | frobnicate }}", "filter frobnicate"),
        ("{{ 1 is frobnicate }}", "test frobnicate"),
        ("{{ foo() }}", "function foo"),
        ("{{ 'a'.zfill(3) }}", "method str.zfill"),
        ("{{ [1].frob() }}", "method list.frob"),
        ("{{ {'a': 1}.frob() }}", "method dict.frob"),
        (
            "{% generation %}x{% endgeneration %}",
            "statement generation",
        ),
        ("{{ 1 | tojson(indent=2) }}", "tojson arguments"),
        ("{{ 1 | tojson(2) }}", "tojson arguments"),
    ];
    for (source, expected) in table {
        assert_eq!(feature_of(source), expected, "{source}");
    }
}

#[test]
fn tojson_escapes_and_orders_like_python() {
    let options = RenderOptions {
        tools: Some(json!({
            "q": "\"\\\n\u{1f}\u{1f680}é",
            "z": [1, {"b": 2, "a": []}],
            "e": {},
            "f": [1e-7, 1e16, 0.1, -0.0, 1.5e300, 5e-324]
        })),
        ..RenderOptions::default()
    };
    let text = render("{{ tools | tojson }}", &options).unwrap();
    assert_eq!(
        text,
        "{\"q\": \"\\\"\\\\\\n\\u001f\u{1f680}é\", \"z\": [1, {\"b\": 2, \"a\": []}], \"e\": {}, \"f\": [1e-07, 1e+16, 0.1, -0.0, 1.5e+300, 5e-324]}"
    );
}

#[test]
fn tokenizer_and_template_files_that_are_missing_or_malformed_are_errors() {
    use torclm_api::Tokenizer;
    let dir = tempfile::tempdir().unwrap();
    assert!(matches!(
        Tokenizer::from_dir(dir.path()),
        Err(ApiError::Tokenizer(_))
    ));
    assert!(matches!(
        ChatTemplate::from_dir(dir.path()),
        Err(ApiError::Io { .. })
    ));

    std::fs::write(dir.path().join("tokenizer.json"), "{ not json").unwrap();
    assert!(matches!(
        Tokenizer::from_dir(dir.path()),
        Err(ApiError::Tokenizer(_))
    ));

    std::fs::write(dir.path().join("tokenizer_config.json"), "{ not json").unwrap();
    assert!(matches!(
        ChatTemplate::from_dir(dir.path()),
        Err(ApiError::Json { .. })
    ));
    std::fs::write(dir.path().join("tokenizer_config.json"), "{}").unwrap();
    assert!(matches!(
        ChatTemplate::from_dir(dir.path()),
        Err(ApiError::MissingChatTemplate(_))
    ));

    std::fs::write(
        dir.path().join("chat_template.jinja"),
        "{{ messages[0].content }}",
    )
    .unwrap();
    assert!(ChatTemplate::from_dir(dir.path()).is_ok());
}
