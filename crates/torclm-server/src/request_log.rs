//! The one log line of each request (a `tracing` event at `info`; `debug` for `/health`).
//!
//! The line never holds text of the client's: not the prompt, not the reply, not a message (a
//! message names the client's values: a stop string, a field name, a number), not a header (so
//! never the key). Its fields are the method and path when they are ones this server knows
//! (anything else is `other`), the status, counts and timings, and fixed words. A refusal adds
//! the field at fault, cleaned (see [`field_name`]).
//!
//! [`RequestRecord::line`] makes the text from plain values, so what a line holds is tested
//! without a subscriber; [`RequestLog`] follows one chat completion and writes its line once, when
//! the request ends or is dropped (its client went away).

use std::fmt::Write as _;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use axum::extract::Request;
use axum::http::{Method, Uri};
use axum::middleware::Next;
use axum::response::Response;
use tracing::{Level, debug, info};

use crate::error::HttpError;
use crate::telemetry::otlp::{RequestParams, RequestSpan, SpanEnd};
use crate::telemetry::{FinishedReason, RequestEnd, Telemetry};

/// What one request's log line says. Absent fields are left out of the line.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct RequestRecord {
    /// The short id: the start of the `chatcmpl-` id the reply carries.
    pub id: Option<String>,
    /// The method, already reduced to a known word.
    pub method: &'static str,
    /// The path, already reduced to a known route.
    pub path: &'static str,
    /// The HTTP status; `None` when no response was sent (a client that left a JSON request).
    pub status: Option<u16>,
    /// Whether the reply is streamed (known once the body is parsed).
    pub stream: Option<bool>,
    /// The prompt's tokens (a request the engine accepted).
    pub prompt_tokens: Option<usize>,
    /// Prompt tokens the prefix cache held (once the engine said: its first token, or the end).
    pub cached_tokens: Option<usize>,
    /// The reply's tokens so far.
    pub completion_tokens: Option<usize>,
    /// Time from the request's start to its first token, when one came.
    pub ttft: Option<Duration>,
    /// Time from the request's start to its end.
    pub duration: Duration,
    /// Why it ended: `stop`, `length`, `cancelled` or `error`.
    pub finish: Option<&'static str>,
    /// The function calls the reply holds (only a count: never a name or an argument).
    pub tool_calls: Option<usize>,
    /// The field a refusal names.
    pub param: Option<String>,
    /// Speculative decoding's counts, for a request that speculated.
    pub spec: Option<torclm_engine::SpecStats>,
}

impl RequestRecord {
    /// Tokens after the first, per second of decoding (the time between the first token and
    /// the end); `None` for fewer than 2 tokens or a decode time under 1 ms.
    pub fn tokens_per_second(&self) -> Option<f64> {
        let (completion, ttft) = (self.completion_tokens?, self.ttft?);
        let decode = self.duration.checked_sub(ttft)?.as_secs_f64();
        (completion > 1 && decode >= 0.001).then(|| (completion - 1) as f64 / decode)
    }

    /// The line: `request` then `key=value` pairs, in a fixed order.
    pub fn line(&self) -> String {
        let mut line = String::from("request");
        if let Some(id) = &self.id {
            let _ = write!(line, " id={id}");
        }
        let _ = write!(line, " method={} path={}", self.method, self.path);
        match self.status {
            Some(status) => {
                let _ = write!(line, " status={status}");
            }
            None => line.push_str(" status=-"),
        }
        if let Some(stream) = self.stream {
            let _ = write!(line, " stream={stream}");
        }
        if let Some(n) = self.prompt_tokens {
            let _ = write!(line, " prompt_tokens={n}");
        }
        if let Some(n) = self.cached_tokens {
            let _ = write!(line, " cached={n}");
        }
        if let Some(n) = self.completion_tokens {
            let _ = write!(line, " completion_tokens={n}");
        }
        if let Some(ttft) = self.ttft {
            let _ = write!(line, " ttft_ms={}", ttft.as_millis());
        }
        let _ = write!(line, " duration_ms={}", self.duration.as_millis());
        if let Some(rate) = self.tokens_per_second() {
            let _ = write!(line, " tok_s={rate:.1}");
        }
        if let Some(finish) = self.finish {
            let _ = write!(line, " finish={finish}");
        }
        if let Some(n) = self.tool_calls.filter(|&n| n > 0) {
            let _ = write!(line, " tool_calls={n}");
        }
        if let Some(param) = &self.param {
            let _ = write!(line, " param={param}");
        }
        if let Some(spec) = &self.spec {
            let _ = write!(line, " {}", spec.fields());
        }
        line
    }

    /// Writes the line at `level` (`info`, or `debug` for a route that is polled).
    pub fn emit(&self, level: Level) {
        if level == Level::DEBUG {
            debug!("{}", self.line());
        } else {
            info!("{}", self.line());
        }
    }
}

/// The method as logged: a standard one, or `other` (a client may send any token).
pub(crate) fn method_word(method: &Method) -> &'static str {
    [
        Method::GET,
        Method::POST,
        Method::PUT,
        Method::DELETE,
        Method::HEAD,
        Method::OPTIONS,
        Method::PATCH,
    ]
    .iter()
    .find(|m| *m == method)
    .map_or("other", Method::as_str)
}

/// The path as logged: one of this server's routes, or `other` (a client may ask for any path,
/// and the query string is never logged).
pub(crate) fn path_word(uri: &Uri) -> &'static str {
    match uri.path() {
        CHAT => CHAT,
        METRICS => METRICS,
        MODELS => MODELS,
        HEALTH => HEALTH,
        // The name asked for is the client's: never repeated.
        path if path.starts_with("/v1/models/") => MODEL,
        _ => "other",
    }
}

/// The chat completions route.
pub(crate) const CHAT: &str = "/v1/chat/completions";
/// The model list route.
pub(crate) const MODELS: &str = "/v1/models";
/// The retrieve-model route, whatever name it was asked with.
pub(crate) const MODEL: &str = "/v1/models/{model}";
/// The health route.
pub(crate) const HEALTH: &str = "/health";
/// The metrics route.
pub(crate) const METRICS: &str = "/metrics";

/// The level of a route's line: `/health` and `/metrics` are polled, so only `debug`.
pub(crate) fn level_of(path: &str) -> Level {
    if path == HEALTH || path == METRICS {
        Level::DEBUG
    } else {
        Level::INFO
    }
}

/// The short id of a `chatcmpl-` id: its first eight hex digits.
fn short_id(id: &str) -> String {
    id.strip_prefix("chatcmpl-")
        .unwrap_or(id)
        .chars()
        .take(8)
        .collect()
}

/// Marks a response whose request wrote its own line ([`RequestLog`]), so [`access_log`] does not
/// write a second one.
#[derive(Clone, Copy)]
pub(crate) struct Logged;

impl Logged {
    /// `response`, marked.
    pub fn mark(mut response: Response) -> Response {
        response.extensions_mut().insert(Logged);
        response
    }
}

/// Writes the line of every request that did not write its own: a refused key or host, an
/// unknown route, the model list, `/health` (at `debug`). Outermost, so it sees every status.
pub(crate) async fn access_log(request: Request, next: Next) -> Response {
    let (method, path) = (method_word(request.method()), path_word(request.uri()));
    let started = Instant::now();
    let response = next.run(request).await;
    if response.extensions().get::<Logged>().is_none() {
        RequestRecord {
            method,
            path,
            status: Some(response.status().as_u16()),
            duration: started.elapsed(),
            ..RequestRecord::default()
        }
        .emit(level_of(path));
    }
    response
}

/// A chat completion's log line, from its start to its end, and what it records in the metrics
/// (once the engine accepted it: [`RequestLog::admitted`]).
pub(crate) struct RequestLog {
    id: String,
    record: RequestRecord,
    started: Instant,
    written: bool,
    telemetry: Arc<Telemetry>,
    /// When it was submitted to the engine (which accepted it); `None` for a request refused
    /// before.
    admitted: Option<Instant>,
    /// Its wait in the engine's queue, once the engine said (with the first token).
    queued: Option<Duration>,
    /// When its first and its latest tokens arrived.
    first_token: Option<Instant>,
    last_token: Option<Instant>,
    /// Tokens already counted in the metrics.
    tokens_counted: usize,
    /// Its OpenTelemetry span, when OTLP exports traces; ended with the line.
    span: Option<RequestSpan>,
}

impl RequestLog {
    /// A request just received. `id` is the `chatcmpl-` id its reply will carry.
    pub fn new(id: String, method: &Method, uri: &Uri, telemetry: Arc<Telemetry>) -> RequestLog {
        let record = RequestRecord {
            id: Some(short_id(&id)),
            method: method_word(method),
            path: path_word(uri),
            ..RequestRecord::default()
        };
        RequestLog {
            id,
            record,
            started: Instant::now(),
            written: false,
            telemetry,
            admitted: None,
            queued: None,
            first_token: None,
            last_token: None,
            tokens_counted: 0,
            span: None,
        }
    }

    /// The request's span (OTLP), ended with the line.
    pub fn traced(&mut self, span: Option<RequestSpan>) {
        self.span = span;
    }

    /// What the request asked for, on its span.
    pub fn params(&mut self, params: impl FnOnce() -> RequestParams) {
        if let Some(span) = self.span.as_mut() {
            span.request(&params());
        }
    }

    /// Parts of the reply, for the span (kept only with `--otlp-content`).
    pub fn output(&mut self, parts: &[torclm_api::Part]) {
        self.span.iter_mut().for_each(|s| s.output(parts));
    }

    /// The span's `traceparent` for the response, if the request carried one (else empty).
    pub fn trace_headers(&self) -> axum::http::HeaderMap {
        let mut headers = axum::http::HeaderMap::new();
        self.span.iter().for_each(|s| s.respond(&mut headers));
        headers
    }

    /// The engine accepted the request, submitted at `submitted`: its end is recorded in the
    /// metrics.
    pub fn admitted(&mut self, submitted: Instant) {
        self.admitted.get_or_insert(submitted);
    }

    /// Its wait in the engine's queue, when known (the engine sends it with the first token).
    pub fn queued(&mut self, queued: Option<Duration>) {
        if queued.is_some() {
            self.queued = queued;
        }
    }

    /// The full `chatcmpl-` id, for the reply.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The reply is streamed: its 200 goes out before its end.
    pub fn streaming(&mut self) {
        self.record.stream = Some(true);
        self.record.status = Some(200);
    }

    /// The request's body said whether its reply is streamed.
    pub fn stream(&mut self, stream: bool) {
        self.record.stream = Some(stream);
    }

    /// The counts so far, for a request that ends without saying (its client went away). The
    /// first token's time is kept.
    pub fn counts(&mut self, prompt_tokens: usize, completion_tokens: usize) {
        self.record.prompt_tokens = Some(prompt_tokens);
        self.record.completion_tokens = Some(completion_tokens);
        if completion_tokens > 0 && self.record.ttft.is_none() {
            self.record.ttft = Some(self.started.elapsed());
        }
        if self.admitted.is_some() && !self.written && completion_tokens > self.tokens_counted {
            let now = Instant::now();
            let gap = self.last_token.map(|last| now.duration_since(last));
            self.telemetry
                .tokens(completion_tokens - self.tokens_counted, gap);
            self.tokens_counted = completion_tokens;
            if self.first_token.is_none()
                && let Some(span) = &mut self.span
            {
                span.first_token(SystemTime::now());
            }
            self.first_token.get_or_insert(now);
            self.last_token = Some(now);
        }
    }

    /// Prompt tokens the prefix cache held, when known (a count, never a name or text).
    pub fn cached(&mut self, cached_tokens: Option<usize>) {
        if cached_tokens.is_some() {
            self.record.cached_tokens = cached_tokens;
        }
    }

    /// Speculative decoding's counts, when the request speculated (counts only).
    pub fn spec(&mut self, spec: Option<torclm_engine::SpecStats>) {
        if spec.is_some() {
            self.record.spec = spec;
        }
    }

    /// The reply holds `n` function calls so far.
    pub fn tool_calls(&mut self, n: usize) {
        self.record.tool_calls = Some(n);
    }

    /// A refusal: the status and the field, never the message.
    pub fn refused(&mut self, error: &HttpError) {
        self.record.status = Some(error.status.as_u16());
        self.record.param = error.param().map(field_name);
        self.write();
    }

    /// A reply's end. `finish` is a fixed word (`stop`, `length`, `cancelled`, `error`);
    /// `status` is the one sent (a streamed reply's is 200 even when it ends in an error).
    pub fn ended(
        &mut self,
        finish: &'static str,
        status: u16,
        prompt_tokens: usize,
        completion_tokens: usize,
    ) {
        self.counts(prompt_tokens, completion_tokens);
        self.record.finish = Some(finish);
        self.record.status = Some(status);
        self.write();
    }

    fn write(&mut self) {
        if self.written {
            return;
        }
        self.written = true;
        self.record.duration = self.started.elapsed();
        self.record.emit(Level::INFO);
        if let Some(admitted) = self.admitted {
            self.telemetry.request_ended(&self.end(admitted));
        }
        if let Some(span) = self.span.take() {
            let r = &self.record;
            span.end(&SpanEnd {
                response_id: self.id.clone(),
                finish: r.finish,
                status: r.status,
                prompt_tokens: r.prompt_tokens,
                completion_tokens: r.completion_tokens,
                cached_tokens: r.cached_tokens,
                queued: self.queued,
                spec: r.spec.as_ref().map(|s| (s.drafted, s.accepted)),
            });
        }
    }

    /// What the metrics record of this request's end. The phases follow vLLM's: the queue
    /// (submission to first step, both read by the engine handle and thread, so the control
    /// channel's wait counts), the prefill (first step to first token), the decode (first token
    /// to last).
    fn end(&self, submitted: Instant) -> RequestEnd {
        let r = &self.record;
        let prefill = self.first_token.map(|first| {
            first
                .duration_since(submitted)
                .saturating_sub(self.queued.unwrap_or_default())
        });
        let decode = self
            .first_token
            .zip(self.last_token)
            .map(|(first, last)| last.duration_since(first));
        RequestEnd {
            reason: r.finish.map(FinishedReason::of_log_word),
            prompt_tokens: r.prompt_tokens.unwrap_or(0),
            completion_tokens: r.completion_tokens.unwrap_or(0),
            cached_tokens: r.cached_tokens,
            e2e: r.duration,
            ttft: r.ttft,
            queued: self.queued,
            prefill,
            decode,
            spec: r.spec.clone(),
        }
    }
}

impl Drop for RequestLog {
    /// A request dropped before it ended: its client went away (the guard beside this one
    /// cancelled it in the engine).
    fn drop(&mut self) {
        if !self.written {
            self.record.finish = Some("cancelled");
            self.write();
        }
    }
}

/// A field name as logged. The names `validate` puts in `param` are the server's own words, or
/// the name of a field this server does not know, which the client chose: kept to 64 characters
/// of `[A-Za-z0-9_.[]]` (others become `?`), so a log line stays one short line and carries no
/// client text beyond a field name.
pub(crate) fn field_name(param: &str) -> String {
    param
        .chars()
        .take(64)
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '[' | ']') {
                c
            } else {
                '?'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn done() -> RequestRecord {
        RequestRecord {
            id: Some("0a1b2c3d".to_string()),
            method: "POST",
            path: CHAT,
            status: Some(200),
            stream: Some(true),
            prompt_tokens: Some(12),
            cached_tokens: Some(0),
            completion_tokens: Some(41),
            ttft: Some(Duration::from_millis(250)),
            duration: Duration::from_millis(3250),
            finish: Some("stop"),
            tool_calls: None,
            param: None,
            spec: None,
        }
    }

    #[test]
    fn a_speculating_request_logs_its_counts_last() {
        let mut record = done();
        record.spec = Some(torclm_engine::SpecStats {
            drafted: 30,
            accepted: 21,
            steps: 19,
            ..torclm_engine::SpecStats::default()
        });
        assert!(
            record
                .line()
                .ends_with("finish=stop spec_drafted=30 spec_accepted=21 spec_steps=19")
        );
    }

    #[test]
    fn a_reply_line_has_every_field_in_order_and_nothing_else() {
        assert_eq!(
            done().line(),
            "request id=0a1b2c3d method=POST path=/v1/chat/completions status=200 stream=true \
             prompt_tokens=12 cached=0 completion_tokens=41 ttft_ms=250 duration_ms=3250 tok_s=13.3 \
             finish=stop"
        );
    }

    #[test]
    fn a_line_counts_function_calls_and_names_none() {
        let mut record = done();
        record.tool_calls = Some(0);
        assert!(!record.line().contains("tool_calls"));
        record.tool_calls = Some(2);
        assert_eq!(
            record.line(),
            "request id=0a1b2c3d method=POST path=/v1/chat/completions status=200 stream=true \
             prompt_tokens=12 cached=0 completion_tokens=41 ttft_ms=250 duration_ms=3250 tok_s=13.3 \
             finish=stop tool_calls=2"
        );
    }

    #[test]
    fn a_refusal_line_has_no_token_fields_and_names_the_field() {
        let record = RequestRecord {
            id: Some("0a1b2c3d".to_string()),
            method: "POST",
            path: CHAT,
            status: Some(400),
            duration: Duration::from_millis(2),
            param: Some("temperature".to_string()),
            ..RequestRecord::default()
        };
        assert_eq!(
            record.line(),
            "request id=0a1b2c3d method=POST path=/v1/chat/completions status=400 \
             duration_ms=2 param=temperature"
        );
    }

    #[test]
    fn a_line_without_an_id_or_a_response_says_so() {
        let record = RequestRecord {
            method: "GET",
            path: HEALTH,
            ..RequestRecord::default()
        };
        assert_eq!(
            record.line(),
            "request method=GET path=/health status=- duration_ms=0"
        );
    }

    #[test]
    fn the_rate_counts_the_tokens_after_the_first_over_the_decode_time() {
        let mut record = done();
        assert!((record.tokens_per_second().unwrap() - 40.0 / 3.0).abs() < 1e-9);
        record.completion_tokens = Some(1);
        assert_eq!(record.tokens_per_second(), None);
        // A decode time under a millisecond gives no rate (it would be noise).
        record.completion_tokens = Some(5);
        record.duration = Duration::from_millis(250) + Duration::from_micros(500);
        assert_eq!(record.tokens_per_second(), None);
        record.duration = Duration::from_millis(251);
        assert!(record.tokens_per_second().is_some());
        record.ttft = None;
        assert_eq!(record.tokens_per_second(), None);
    }

    #[test]
    fn methods_and_paths_a_client_chose_are_not_repeated() {
        let method = Method::from_bytes(b"SECRETWORD").unwrap();
        assert_eq!(method_word(&method), "other");
        assert_eq!(method_word(&Method::POST), "POST");
        let uri: Uri = "/v1/models?key=SECRETWORD".parse().unwrap();
        assert_eq!(path_word(&uri), MODELS);
        let uri: Uri = "/SECRETWORD".parse().unwrap();
        assert_eq!(path_word(&uri), "other");
        let uri: Uri = "/v1/models/SECRET/WORD".parse().unwrap();
        assert_eq!(path_word(&uri), MODEL);
    }

    #[test]
    fn a_param_is_cleaned_and_cut() {
        assert_eq!(field_name("messages[0].content"), "messages[0].content");
        assert_eq!(field_name("a b\nc"), "a?b?c");
        assert_eq!(field_name(&"x".repeat(100)).len(), 64);
    }

    #[test]
    fn the_short_id_is_eight_hex_digits() {
        assert_eq!(short_id("chatcmpl-0123456789abcdef"), "01234567");
    }
}
