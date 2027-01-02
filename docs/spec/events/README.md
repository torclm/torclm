# TorcLM engine events, version 1

A live, typed, versioned stream of what an inference engine does: requests entering, starting,
producing their first token, being preempted and finishing; each scheduler step with its rows and
time; speculative drafts proposed and verified; the KV cache's blocks. One way, engine to reader,
for consoles, dashboards and tools that want to see an engine work as it works.

The spec is written engine-neutral. TorcLM implements it (`torclm serve --events`); so does the
CPU-only mock engine in this repository (`torclm-mock`), which is its reference emitter. Nothing
here is TorcLM-specific except the names of the CloudEvents `type` prefix and the schema URLs.

The key words MUST, MUST NOT, SHOULD and MAY are to be read as in RFC 2119 and RFC 8174.

- Version: **1.0**. Schemas: [`v1/`](v1/) (JSON Schema draft 2020-12), published at
  `https://torclm.dev/spec/events/v1/<type>.schema.json`.
- Conformance: [`tools/events-conformance/`](../../../tools/events-conformance/).
- Licence: Apache-2.0, as the repository.

## 1. Transport

Server-Sent Events (the WHATWG HTML Living Standard's `text/event-stream`) over plain HTTP:
`GET /v1/engine/events`. Each event is one SSE event:

```
event: step.decode
id: 118734
data: {"specversion":"1.0","id":"118734","source":"torclm/4f0c…","type":"dev.torclm.engine.step.decode", …}

```

- `event:` is the event's short type (so a browser's `EventSource` can listen per type).
- `id:` is `<instance>:<seq>`, the producer instance (the random id of `source`) and the
  position a reconnecting reader resumes after (section 7).
- `data:` is one line of JSON: the envelope (section 2).
- A comment line (`: keepalive`) every 15 seconds while nothing else is sent, so idle proxies
  keep the connection. Readers MUST ignore comments.

SSE was chosen because the flow is one way, it is plain HTTP (proxies, load balancers, `curl`,
every HTTP client, the browser's `EventSource`), and OpenAI-compatible APIs already stream this
way. A producer MAY also offer the same events over another transport; this spec defines SSE.

## 2. Envelope

Each `data:` is a [CloudEvents 1.0](https://github.com/cloudevents/spec/blob/v1.0.2/cloudevents/spec.md)
event in JSON structured mode (the CloudEvents JSON Event Format), so a stream can be forwarded
into CloudEvents tooling unchanged. Schema: [`v1/cloudevent.schema.json`](v1/cloudevent.schema.json).

| Attribute | Value |
| --- | --- |
| `specversion` | `"1.0"` |
| `id` | Engine events: the decimal sequence number (`data.seq`). Connection events (`hello`, `stream.gap`): a connection-scoped id (`<connection>/<n>`). Unique per `source`. |
| `source` | The producer instance: a random id made at start (`torclm/<id>`). MUST NOT name a host, an address or a user. |
| `type` | `dev.torclm.engine.<short type>`, e.g. `dev.torclm.engine.request.finished`. Unversioned within a major. |
| `time` | When the event happened, RFC 3339, UTC. |
| `datacontenttype` | `"application/json"` |
| `dataschema` | `https://torclm.dev/spec/events/v1/<short type>.schema.json` (carries the major). |
| `data` | The event's data (section 3). |

## 3. Event types

Every `data` has `seq`: one counter per producer process, increased by one for each engine event,
so a reader can tell what it missed. Units are in the names: `_ms` milliseconds (a number), `_us`
whole microseconds, `_tokens` tokens, `_s` per second. Where a field means what an
[OpenTelemetry GenAI semantic convention](https://opentelemetry.io/docs/specs/semconv/gen-ai/)
attribute means, it carries that attribute's name (`gen_ai.request.model`,
`gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.response.finish_reasons`).

`req` is the request's public id: the `id` of its API response (OpenTelemetry's
`gen_ai.response.id`). Readers MUST treat it as opaque. (TorcLM keeps a finished request's name
for as many later endings as its ring holds events; a reader lagging further may see an
engine-internal `engine-<n>` instead.)

| Type | When | `data` besides `seq` |
| --- | --- | --- |
| `hello` | First event of every connection | `spec_version`, `server` {`name`, `version`, `commit`?, `spec_majors`}, `granted` {`types`, `max_rate`, `thinned`}, `describe_etag`?, `resumed`? {`missed`, `from_seq`, `to_seq`}, `snapshot` {`requests` [{`req`, `phase` (`waiting`, `prefill`, `decode`), `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `spec`?}], `kv`, `counters` {`requests_admitted`, `requests_finished`, `steps`, `preemptions`, `output_tokens`}}. Its `seq` is the last engine event the snapshot includes. |
| `request.admitted` | A request entered the engine's queue | `req`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `spec`? {`kind`, `k`} |
| `request.started` | Its first rows were scheduled | `req`, `queue_ms`, `cached_tokens` (prompt tokens a prefix cache held) |
| `request.first_token` | Its first output token | `req`, `ttft_ms` (from admission) |
| `request.preempted` | It gave its KV blocks back and waits again | `req`, `reason` (`kv_blocks`) |
| `request.finished` | It ended, whatever the reason | `req`, `gen_ai.response.finish_reasons` (one of `stop`, `length`, `cancelled`, `error`), `gen_ai.usage.output_tokens`, `duration_ms`, `decode_tok_s`? (tokens after the first over the time after the first; absent below two tokens), `spec`? {`proposed`, `accepted`, `steps`} |
| `step.prompt` | A step computed prefill rows | `step`, `dur_us`, `rows`, `step_rows`, `reqs` [{`req`, `start`, `rows`, `context_tokens`}] |
| `step.decode` | A step computed decode or verify rows | `step`, `dur_us`, `rows`, `step_rows`, `graph`? (`replayed`, `eager`), `reqs` [{`req`, `tokens`}], `weight_bytes_read`? |
| `draft.proposed` | A drafter proposed tokens for a request | `req`, `step`, `source` (`ngram`, `eagle3`, …), `tokens` |
| `draft.verified` | The target model checked them | `req`, `step`, `proposed`, `accepted`, `out_pos` (index in the reply of the step's first token) |
| `kv.blocks` | The KV pool, at most every 250 ms | `total`, `used`, `shared`, `free`, `cached`, `block_tokens`, `reqs` [{`req`, `blocks`, `shared`}] |
| `stream.gap` | This reader did not receive some events | `missed`, `from_seq`, `to_seq`, `reason` (`lagged`, `rate`); its `seq` is `to_seq` |

Choices in 1.0 (each differs from a first draft, for a reason):

- `cached_tokens` is on `request.started`, not `request.admitted`: a prefix cache knows the hit only
  when the scheduler admits the request.
- A prefill chunk is `start`, `rows` and `context_tokens`, not "chunk i of n": the number of chunks
  is not known in advance (the chunk size depends on what else runs), and after a preemption the
  recomputed context includes the output so far.
- `gen_ai.response.finish_reasons` holds `stop`, `length`, `cancelled` or `error`: an engine sees
  token ids, not whether the text is a tool call (`tool_calls` is the API layer's).
- `stream.gap` carries a `reason` (`lagged`, `rate`), so a reader can tell a slow socket from its
  own rate cap; what a reconnecting reader missed is in `hello.resumed`, so SSE ids strictly
  increase along a connection.
- Thinning above `max_rate` applies to the per-step families only (`step.*`, `draft.*`), listed in
  `hello.granted.thinned`; TorcLM's default rate equals its ceiling, 2,000 events a second.

Notes on the step events:

- A step with both prefill and decode rows sends both events with the same `step` and `dur_us`
  (the whole step's wall time); `rows` is each kind's, `step_rows` the step's.
- A prefill chunk covers `start .. start + rows` of the request's `context_tokens`: its prompt, or
  after a preemption its prompt and the output so far, computed again. The chunk that reaches
  `context_tokens` gives the request one output token; the decode steps give the rest, so a
  request's output is the sum of those.
- `draft.proposed` and `draft.verified` of a step come before that step's `step.decode`.

Per request the order is `request.admitted`, `request.started`, `request.first_token`,
`request.finished`, each once (a request cancelled or failed early skips the middle ones;
`request.preempted` may come any number of times after `request.started`).

**Privacy.** No event carries prompt or reply text, token ids, a client address or an API key,
in 1.0 or in any version by default. Every object in the schemas is closed
(`additionalProperties: false`) so a conformance check fails on a producer that adds one. A
future capability for content would be an explicit ask of the reader (section 6), never a
default.

## 4. Order and delivery

- Engine events are delivered in `seq` order. A reader that asked for every type receives each
  number after `hello.seq`, or a `stream.gap` covering it, exactly once.
- A producer MUST NOT block or slow its engine for a reader: events go into a bounded ring
  (TorcLM: 4,096 events), and a reader that falls behind loses the oldest ones. It then receives
  `stream.gap` with `reason: "lagged"` and the exact count, and goes on from the oldest event still
  held.
- A producer sends a pending gap before the next frame it sends (a lagged gap included), and a
  pending `rate` gap after at most 500 ms of quiet, so gaps, as every frame, come in `seq` order.
  (TorcLM counts the 500 ms from the last event received, delivered or not: while events the
  reader filters out keep arriving, the gap waits for the next delivered frame.)
- For `reason: "rate"`, `missed` counts the thinned events; with a `types` filter it may be
  smaller than `to_seq - from_seq + 1` (filtered-out types inside the range are not counted).
- Nothing is stored: there is no replay.
- Sequence numbers advance only while at least one reader is connected (a producer with no reader
  emits nothing). A reader that reconnects after everyone left therefore gets no gap for that
  time; it relies on `hello`'s snapshot for the state, not on gap detection.

## 5. Versioning and compatibility

- The spec version is `MAJOR.MINOR`. A **minor** version adds event types, optional fields or
  enum values. A **major** version removes or renames a field, or changes a unit or a meaning.
- Readers MUST ignore event types and fields they do not know, and values of open enums (`kind`,
  `source`, `reason`, `finish_reasons`) they do not know. Producers MUST NOT change a field's
  meaning within a major.
- A reader asks for a major with `Accept: text/event-stream; version=1` or the query `?v=1`;
  neither asks for the highest major served. The producer answers with the highest minor it has
  of that major, or `406 Not Acceptable` with a JSON body listing the majors it serves
  (`{"error": {...}, "spec_majors": [1]}`). When 2.0 exists, 1.x is served alongside it for at
  least one release.
- The published schemas of a major describe its latest minor. They are closed to catch producer
  mistakes; a reader MUST NOT reject an event for a field the schema does not know.

## 6. Handshake

The request names what the reader wants; `hello.granted` says what it got.

| Query | Meaning |
| --- | --- |
| `types=request,step.decode` | Comma-separated; each names a type, or a family on a dot boundary (`request` is every `request.*`). Unknown names are ignored. `hello` and `stream.gap` are always granted. Default: every type. |
| `max_rate=<n>` | Events a second this reader receives at most (at least 1). The producer lowers it to its ceiling (TorcLM: 2,000, also the default). Above it the per-step families (`granted.thinned`: `step`, `draft`) are thinned and a `stream.gap` with `reason: "rate"` says how many; the others are never thinned. |
| `v=<major>` | As the `Accept` parameter. |
| `last_event_id=<seq>` | As the `Last-Event-ID` header. |

A malformed parameter is a `400` with a JSON error. Fields a reader may not have (none in 1.0)
would be listed in `granted` in a later minor.

## 7. Reconnecting

A reader that reconnects with `Last-Event-ID: <instance>:<seq>` (browsers' `EventSource` does it
by itself) receives `hello`, whose `resumed` says how many engine events were sent between that
number and `hello.seq` (the snapshot stands for them), then live events. `hello`'s SSE `id:`
carries its `seq`, a gap's its `to_seq`, so ids strictly increase and the last id a reader saw is
always where it stands.

`hello`'s snapshot is the source of truth, not gap detection:

- Sequence numbers advance only while a reader is connected, so a reconnect after a time with no
  reader gets no `resumed` count for that time.
- An id from another instance (the producer restarted: its numbers start again) resumes nothing:
  the reader gets `hello` alone.

## 8. Bounds and access (TorcLM)

- Off unless `torclm serve --events`; served on the API listener under `/v1/`, behind the API key
  when the server has one (`Authorization: Bearer <key>`): unlike `/metrics`, the stream names
  requests and their timings.
- At most 8 readers at once (`--events-max-readers`, 1 to 64); one more is refused with `503` and
  `Retry-After`. A connection lasts until the reader leaves or the server shuts down.
- Each reader has a buffer of 256 frames between the ring and its socket; a reader slower than
  that lags in the ring, never in the engine.
- Cost on the engine thread: with no reader, a relaxed atomic load and a few counter additions a
  step (no per-request work; the first reader's subscription rebuilds what it needs); with
  readers, the events built from the step's own data and one non-blocking ring send each,
  fixed-size values, no allocation, no serialization. Measured with the paged fake at 8 and 64
  running requests (`events_tap_cost`): under 1 µs a step with no reader, under 5 µs with two.
- A reader that stops reading without closing its connection keeps its place until the
  connection drops (it loses events meanwhile; the engine does not wait).
- Browsers' `EventSource` cannot send an `Authorization` header: against a server with a key, a
  browser reader uses a `fetch`-based SSE reader with the header.

## 9. Conformance

A producer conforms when every event of a stream validates against `cloudevent.schema.json` and
its type's schema, its SSE `event:` is the short type, its `dataschema` is its type's schema,
the first event is `hello`, and the sequence accounting of section 4 holds.

- [`tools/events-conformance/conformance.py`](../../../tools/events-conformance/conformance.py)
  reads a live stream and checks all of it: any engine can run it against its endpoint.
- In this repository, the Rust checker (`crates/torclm-events/conformance/checker.rs`, test-only)
  runs in CI on every event the engine's server emits over a scripted fake-model run (greedy and
  sampled, n-gram and EAGLE-3 speculation) and on every scenario of the mock engine.

## 10. The reference emitter

`torclm-mock` (crate `crates/torclm-mock`) serves `/metrics`, `/v1/engine/describe` and
`/v1/engine/events` from scenario fixtures, with no model and no GPU:

```
cargo run -p torclm-mock -- --scenario busy        # quiet, busy, eagle3, moe, slow-reader
curl -N http://127.0.0.1:8001/v1/engine/events
python3 tools/events-conformance/conformance.py http://127.0.0.1:8001/v1/engine/events
```
