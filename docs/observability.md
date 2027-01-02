# Observability

What `torclm serve` tells the outside about its work, and what it never tells. Three ways, all built on public standards:

- **Pull:** `GET /metrics`, counts and timings in the Prometheus text format, open by default ([Serving, Metrics](serving.md#metrics)).
- **Push:** OTLP export of traces and metrics to an OpenTelemetry collector, off unless an endpoint is set (below).
- **Describe:** `GET /v1/engine/describe`, what the engine runs ([`docs/spec/describe/`](spec/describe/)).

A live event stream (`GET /v1/engine/events`) comes later in 0.9.0 with its own spec; this page will point to it.

Nothing is written to disk by any of them.

## OTLP export

**Standard.** OTLP over HTTP with protobuf bodies (the collector's port 4318), traces and metrics; W3C Trace Context (`traceparent`, `tracestate`) for propagation; the OpenTelemetry **GenAI semantic conventions** for names. It is built on the OpenTelemetry project's own Rust crates, pinned together at 0.33.1 (`opentelemetry`, `opentelemetry_sdk`, `opentelemetry-otlp`, `opentelemetry-http` with hyper, `opentelemetry-semantic-conventions`; Apache-2.0). There is no gRPC exporter: every collector accepts OTLP/HTTP. TLS is rustls (the `ring` provider, no OpenSSL) through `hyper-rustls`. The batch span processor and the periodic metric reader are the SDK's tokio-runtime versions, behind features the SDK still marks experimental (`experimental_trace_batch_span_processor_with_async_runtime`, `experimental_metrics_periodicreader_with_async_runtime`): they let export run on the server's runtime with the hyper client, without a second, blocking HTTP stack; the crates are pinned at exactly 0.33.1 so they cannot change under us.

**Conventions followed: [`open-telemetry/semantic-conventions-genai`](https://github.com/open-telemetry/semantic-conventions-genai) v0.1.0** (commit `d0e74ba6c48b`). The GenAI conventions are still "Development" status. They moved out of the main semantic conventions into that repository (semantic conventions 1.42.0, shipped by `opentelemetry-semantic-conventions` 0.33.1, marks the GenAI names as moved), so TorcLM spells the names itself and a test checks each against the crate's constant. TorcLM emits only the latest names: `OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental` changes nothing, as there is no older set to switch from.

### Switching it on

| Setting | Effect |
| --- | --- |
| `--otlp-endpoint http://127.0.0.1:4318` | traces to `…/v1/traces`, metrics to `…/v1/metrics`; wins over the variables |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | the same, when the flag is not given |
| `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT` | one signal, to this exact URL (only that signal is on if the base one is not set) |
| `OTEL_SDK_DISABLED=true` | off, whatever else is set |
| `OTEL_EXPORTER_OTLP_HEADERS` (and `_TRACES_`, `_METRICS_` forms) | `key=value` pairs sent with each export, for a collector that needs a key. **Never logged**: the start-up line gives their count only |
| `OTEL_EXPORTER_OTLP_CERTIFICATE` (and `_TRACES_`, `_METRICS_` forms) | a PEM file of the CA(s) the collector's certificate must chain to, for an `https://` endpoint; without it, the platform's roots (the Mozilla roots only if those cannot be loaded) |
| `OTEL_SERVICE_NAME` | `service.name` (default `torclm`) |
| `--otlp-content` (only this flag: `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT`, which some instrumentations read, is ignored and a start-up warning says so) | also export the prompt's and the reply's text (below) |

With none of the endpoints, nothing is exported and no exporter is started. The endpoint may be `http://` (a collector beside the server) or `https://` (a hosted backend; its certificate is checked, there is no switch to skip the check); anything else, and a URL holding credentials (`user:password@`) or a query string (put a key in `OTEL_EXPORTER_OTLP_HEADERS`), is refused at start-up (exit 64). When on, one start-up line says where each signal goes (scheme, host and port only), how many headers are set, and whether text is exported.

A local collector for a try:

```sh
docker run --rm -p 127.0.0.1:4318:4318 otel/opentelemetry-collector:<version>
torclm serve Qwen/Qwen3-8B-FP8 --otlp-endpoint http://127.0.0.1:4318
```

### Traces

One span per chat completion, kind `SERVER`, named `chat {gen_ai.request.model}`, from the request's arrival to its end (a streamed reply ends with its last event). Its parent is the request's `traceparent`, if it has one (a parent marked not sampled means no span is exported); otherwise the span starts a new trace. The response carries `traceparent` back only when the request sent one. There is no span per engine step: a step serves several requests at once.

| Attribute | Value |
| --- | --- |
| `gen_ai.operation.name` | `chat` |
| `gen_ai.provider.name` | `torclm` |
| `gen_ai.request.model`, `gen_ai.response.model` | the served model name |
| `gen_ai.request.max_tokens`, `gen_ai.request.seed` | when the request set them |
| `gen_ai.request.temperature`, `gen_ai.request.top_p`, `gen_ai.request.top_k` | the values the request runs with (its own, else the model's defaults) |
| `gen_ai.request.stream` | whether the reply is streamed |
| `gen_ai.response.id` | the reply's `chatcmpl-` id |
| `gen_ai.response.finish_reasons` | `stop`, `length`, `tool_calls`, or `cancelled`, `error` |
| `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens` | the prompt's and the reply's tokens |
| `gen_ai.usage.cache_read.input_tokens` | prompt tokens taken from the prefix cache, when not zero |
| `server.address`, `server.port` | where the server listens |
| `error.type` | a refused request's HTTP status (`400`, ...), `500` for a reply that failed, `cancelled` when the client went away |
| `torclm.cached_tokens` | prompt tokens taken from the prefix cache (0 included) |
| `torclm.queue_ms` | the request's wait in the engine's queue |
| `torclm.precision` | the precision served (`attention_p=bf16 kv=fp8 gemm_a=fp8`) |
| `torclm.spec.kind`, `torclm.spec.k`, `torclm.spec.proposed`, `torclm.spec.accepted` | speculative decoding's method, `k`, and the request's drafted and accepted tokens |

Span event: `first_token`, when the reply's first token arrives. A `preempted` event is planned for later: the server does not yet learn of a request's preemption. The span's status is an error only for a server failure (5xx).

### Metrics

| Instrument | Type | Attributes | What |
| --- | --- | --- | --- |
| `gen_ai.server.request.duration` | histogram, `s` | operation, provider, model; `error.type` if the request did not succeed | arrival to end, for every request the engine admitted |
| `gen_ai.server.time_to_first_token` | histogram, `s` | operation, provider, model | arrival to first token, successful requests |
| `gen_ai.server.time_per_output_token` | histogram, `s` | operation, provider, model | decode time over the tokens after the first, successful requests |
| `torclm.tokens` | counter, `{token}` | operation, provider, model, `gen_ai.token.type` (`input`, `output`) | prompt tokens of admitted requests, and generated tokens: the same counts as `torclm_prompt_tokens_total` and `torclm_generation_tokens_total` |
| `torclm.requests.running`, `torclm.requests.waiting` | gauge | | the engine's batch and queue, read at each export |
| `torclm.kv_cache.usage` | gauge, `1` | | KV cache blocks held by requests, 0 to 1 |

The histograms use the bucket bounds the conventions advise. The conventions define no server-side token counter, hence `torclm.tokens`. Metrics are exported every 60 s (cumulative).

One recording point in the server feeds both `/metrics` and these instruments, so the two agree (a test checks it).

### Bounds: the export never slows a request

- A span's end hands it to a queue of **2,048 spans** at most (queued, batched, or being sent). When it is full, the span is dropped and counted in **`torclm_otlp_dropped_total`** on `/metrics`.
- Batches of up to 512 spans go out **every 5 s**, each try limited to **10 s**. A batch the collector refuses, or does not take in time, is dropped and counted in the same counter; an unreachable collector costs dropped spans, never a slower reply.
- Export runs on the HTTP server's threads. The engine thread never touches a span or an instrument.
- A collector's answer is read up to 64 KiB (an OTLP answer is a short message); a longer one fails the export, which is counted.
- At shutdown, what is queued is sent once more, for **5 s at most** in all: then the engine stops anyway, and the spans still held are counted as dropped (a warning says how many). A stalled collector never holds up the exit.

## Privacy

- **`/metrics`**: counts and timings only; every label has a fixed set of values, so no label can carry a prompt, a reply, a key or a client's address. Open by default; block it at your reverse proxy when the server is reachable ([Serving, Metrics](serving.md#metrics)).
- **OTLP**: off unless an endpoint is set. By default the spans and metrics carry no text: no prompt, no reply, no tool call, no client address, no API key. The attributes above are the whole list.
- **`--otlp-content`** (the flag only; the common environment variable is ignored) adds `gen_ai.input.messages` (the conversation: each message's role and parts, as the conventions' JSON) and `gen_ai.output.messages` (the reply's reasoning, text and function calls, and its finish reason). This sends your users' text to the collector and to whatever stores it: switch it on only where that is allowed. The start-up line says so.
- **Headers** set for the collector (often a key) are sent with each export and never logged or shown. Send them over `https://` when the collector is not on the same machine.
- **The engine stores nothing**: no trace, metric or text is written to disk by TorcLM.
