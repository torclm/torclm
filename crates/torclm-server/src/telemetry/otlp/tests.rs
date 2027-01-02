//! The settings' resolution, and the names against the conventions crate.

use super::*;

fn env(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
    move |name| {
        pairs
            .iter()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| v.to_string())
    }
}

#[test]
#[allow(deprecated)]
fn genai_names_match_the_semconv_crate() {
    use opentelemetry_semantic_conventions::{attribute as a, metric as m};
    let pairs = [
        (genai::OPERATION_NAME, a::GEN_AI_OPERATION_NAME),
        (genai::PROVIDER_NAME, a::GEN_AI_PROVIDER_NAME),
        (genai::REQUEST_MODEL, a::GEN_AI_REQUEST_MODEL),
        (genai::REQUEST_MAX_TOKENS, a::GEN_AI_REQUEST_MAX_TOKENS),
        (genai::REQUEST_TEMPERATURE, a::GEN_AI_REQUEST_TEMPERATURE),
        (genai::REQUEST_TOP_P, a::GEN_AI_REQUEST_TOP_P),
        (genai::REQUEST_TOP_K, a::GEN_AI_REQUEST_TOP_K),
        (genai::REQUEST_SEED, a::GEN_AI_REQUEST_SEED),
        (genai::REQUEST_STREAM, a::GEN_AI_REQUEST_STREAM),
        (genai::RESPONSE_ID, a::GEN_AI_RESPONSE_ID),
        (genai::RESPONSE_MODEL, a::GEN_AI_RESPONSE_MODEL),
        (
            genai::RESPONSE_FINISH_REASONS,
            a::GEN_AI_RESPONSE_FINISH_REASONS,
        ),
        (genai::USAGE_INPUT_TOKENS, a::GEN_AI_USAGE_INPUT_TOKENS),
        (genai::USAGE_OUTPUT_TOKENS, a::GEN_AI_USAGE_OUTPUT_TOKENS),
        (
            genai::USAGE_CACHE_READ_INPUT_TOKENS,
            a::GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
        ),
        (genai::INPUT_MESSAGES, a::GEN_AI_INPUT_MESSAGES),
        (genai::OUTPUT_MESSAGES, a::GEN_AI_OUTPUT_MESSAGES),
        (genai::TOKEN_TYPE, a::GEN_AI_TOKEN_TYPE),
        (
            genai::SERVER_REQUEST_DURATION,
            m::GEN_AI_SERVER_REQUEST_DURATION,
        ),
        (
            genai::SERVER_TIME_TO_FIRST_TOKEN,
            m::GEN_AI_SERVER_TIME_TO_FIRST_TOKEN,
        ),
        (
            genai::SERVER_TIME_PER_OUTPUT_TOKEN,
            m::GEN_AI_SERVER_TIME_PER_OUTPUT_TOKEN,
        ),
    ];
    for (ours, crate_name) in pairs {
        assert_eq!(ours, crate_name);
    }
}

#[test]
fn otlp_off_unless_endpoint_or_env() {
    let none = OtlpOptions::default();
    assert_eq!(OtlpSettings::resolve(&none, env(&[])).unwrap(), None);
    // Headers or a service name alone do not switch it on.
    assert_eq!(
        OtlpSettings::resolve(&none, env(&[(HEADERS, "a=b"), (SERVICE_NAME, "x")])).unwrap(),
        None
    );
    let flag = OtlpOptions {
        endpoint: Some("http://127.0.0.1:4318/".into()),
        content: false,
    };
    let on = OtlpSettings::resolve(&flag, env(&[])).unwrap().unwrap();
    assert_eq!(
        on.traces.unwrap().to_string(),
        "http://127.0.0.1:4318/v1/traces"
    );
    assert_eq!(
        on.metrics.unwrap().to_string(),
        "http://127.0.0.1:4318/v1/metrics"
    );
    assert_eq!(on.service_name, "torclm");
    let by_env = OtlpSettings::resolve(&none, env(&[(ENDPOINT, "http://collector:4318")]))
        .unwrap()
        .unwrap();
    assert_eq!(
        by_env.traces.unwrap().to_string(),
        "http://collector:4318/v1/traces"
    );
    // A signal's own variable is used as is, and only that signal is on.
    let traces_only = OtlpSettings::resolve(
        &none,
        env(&[(TRACES_ENDPOINT, "http://collector:4318/custom")]),
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        traces_only.traces.unwrap().to_string(),
        "http://collector:4318/custom"
    );
    assert_eq!(traces_only.metrics, None);
    // The flag wins over the variables.
    let both = OtlpSettings::resolve(&flag, env(&[(TRACES_ENDPOINT, "http://other:1/x")]))
        .unwrap()
        .unwrap();
    assert_eq!(both.traces.unwrap().host(), Some("127.0.0.1"));
    // https is taken (rustls); a non-URL is refused.
    assert!(OtlpSettings::resolve(&none, env(&[(ENDPOINT, "https://collector:4318")])).is_ok());
    assert!(OtlpSettings::resolve(&none, env(&[(ENDPOINT, "collector:4318")])).is_err());
    // Credentials in the URL are refused, pointing to the headers variable.
    let creds =
        OtlpSettings::resolve(&none, env(&[(ENDPOINT, "https://u:p@collector:4318")])).unwrap_err();
    assert!(creds.0.contains("OTEL_EXPORTER_OTLP_HEADERS") && !creds.0.contains("u:p"));
    // So is a query string (a token there would reach error logs), never repeated.
    let query = OtlpSettings::resolve(&none, env(&[(ENDPOINT, "https://c:4318/?token=SECRETQ")]))
        .unwrap_err();
    assert!(query.0.contains("OTEL_EXPORTER_OTLP_HEADERS") && !query.0.contains("SECRETQ"));
}

#[test]
fn otlp_sdk_disabled_wins() {
    let flag = OtlpOptions {
        endpoint: Some("http://127.0.0.1:4318".into()),
        content: true,
    };
    for value in ["true", "TRUE", " True "] {
        let pairs: &'static [(&str, &str)] =
            Box::leak(Box::new([(SDK_DISABLED, value), (ENDPOINT, "http://x:1")]));
        assert_eq!(OtlpSettings::resolve(&flag, env(pairs)).unwrap(), None);
    }
    // Anything else leaves it on.
    assert!(
        OtlpSettings::resolve(&flag, env(&[(SDK_DISABLED, "false")]))
            .unwrap()
            .is_some()
    );
}

#[test]
fn content_only_from_the_flag() {
    let flag = OtlpOptions {
        endpoint: Some("http://127.0.0.1:4318".into()),
        content: false,
    };
    assert!(
        !OtlpSettings::resolve(&flag, env(&[]))
            .unwrap()
            .unwrap()
            .content
    );
    // The common variable is ignored, with a warning naming the flag.
    let by_env = OtlpSettings::resolve(&flag, env(&[(CAPTURE_CONTENT, "true")]))
        .unwrap()
        .unwrap();
    assert!(!by_env.content);
    assert!(by_env.line().contains("not exported"));
    let warnings = by_env.warnings();
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("ignored") && warnings[0].contains("--otlp-content"));
    assert!(
        OtlpSettings::resolve(&flag, env(&[]))
            .unwrap()
            .unwrap()
            .warnings()
            .is_empty()
    );
    let with = OtlpOptions {
        content: true,
        ..flag
    };
    assert!(
        OtlpSettings::resolve(&with, env(&[]))
            .unwrap()
            .unwrap()
            .content
    );
}

#[test]
fn headers_are_counted_never_shown() {
    let flag = OtlpOptions {
        endpoint: Some("http://127.0.0.1:4318/base".into()),
        content: false,
    };
    let settings = OtlpSettings::resolve(
        &flag,
        env(&[(
            HEADERS,
            "authorization=Bearer SECRETVALUE, x-team = SECRETTEAM",
        )]),
    )
    .unwrap()
    .unwrap();
    assert_eq!(settings.traces_headers.len(), 2);
    assert_eq!(settings.traces_headers["x-team"], "SECRETTEAM");
    for text in [settings.line(), format!("{settings:?}")] {
        for secret in ["SECRETVALUE", "SECRETTEAM", "user", "pw", "token", "base"] {
            assert!(!text.contains(secret), "{secret} in {text}");
        }
    }
    assert!(settings.line().contains("2 headers set"));
    assert!(settings.line().contains("http://127.0.0.1:4318"));
}
