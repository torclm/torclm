#!/usr/bin/env python3
"""Check a live engine event stream against "TorcLM engine events v1".

Reads an SSE stream (GET <url>, default http://127.0.0.1:8000/v1/engine/events) for a while and
checks every event: a CloudEvents 1.0 JSON event valid against cloudevent.schema.json, its data
valid against its type's schema, the SSE `event:` the short type, `dataschema` the type's schema,
`hello` first; and, when every type was asked for, the sequence accounting: each event's seq
follows the one before or the stream.gap before it, so every event after hello is received or
counted, once.

Any engine can run it against its own endpoint. Needs Python 3.9+ and the `jsonschema` package
(pip install 'jsonschema>=4.18'). The API key, if any, is read from the environment variable
named by --key-env (default TORCLM_API_KEY), never from the command line.

Exit status: 0 conforming, 1 not conforming, 2 the stream could not be read.
"""

import argparse
import json
import os
import pathlib
import sys
import time
import urllib.request

try:
    import jsonschema
except ImportError:
    sys.exit("conformance.py needs the jsonschema package: pip install 'jsonschema>=4.18'")

TYPES = [
    "hello", "request.admitted", "request.started", "request.first_token", "request.preempted",
    "request.finished", "step.prompt", "step.decode", "draft.proposed", "draft.verified",
    "kv.blocks", "stream.gap",
]
HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_SCHEMAS = HERE.parent.parent / "docs" / "spec" / "events" / "v1"


def load_schemas(folder):
    def compile_one(name):
        schema = json.loads((folder / name).read_text())
        cls = jsonschema.validators.validator_for(schema)
        cls.check_schema(schema)
        return cls(schema, format_checker=cls.FORMAT_CHECKER)

    return compile_one("cloudevent.schema.json"), {t: compile_one(f"{t}.schema.json") for t in TYPES}


def read_events(url, headers, seconds, limit):
    """The SSE events read within `seconds` (at most `limit`), as (event, id, data) tuples."""
    request = urllib.request.Request(url, headers={"Accept": "text/event-stream; version=1", **headers})
    events, fields, deadline = [], {"event": "", "id": "", "data": []}, time.monotonic() + seconds
    with urllib.request.urlopen(request, timeout=max(seconds, 20)) as response:
        if response.status != 200:
            raise OSError(f"status {response.status}")
        for raw in response:
            line = raw.decode("utf-8").rstrip("\r\n")
            if line == "":
                if fields["data"]:
                    events.append((fields["event"], fields["id"], "\n".join(fields["data"])))
                fields = {"event": "", "id": "", "data": []}
                if time.monotonic() > deadline or len(events) >= limit:
                    break
                continue
            name, _, value = line.partition(":")
            value = value[1:] if value.startswith(" ") else value
            if name == "data":
                fields["data"].append(value)
            elif name in ("event", "id"):
                fields[name] = value
    return events


def check(events, envelope, types, all_types):
    errors = []
    parsed = []
    for i, (event, sse_id, data) in enumerate(events):
        try:
            doc = json.loads(data)
        except json.JSONDecodeError as e:
            errors.append(f"event {i}: data is not JSON: {e}")
            continue
        parsed.append((i, event, sse_id, doc))
        errors += [f"event {i}: envelope: {e.message}" for e in envelope.iter_errors(doc)]
        kind = str(doc.get("type", ""))
        short = next((t for t in TYPES if kind.endswith("." + t)), None)
        if short is None:
            errors.append(f"event {i}: unknown type {kind!r}")
            continue
        if event != short:
            errors.append(f"event {i}: SSE event {event!r} is not the short type {short}")
        if not str(doc.get("dataschema", "")).endswith(f"/v1/{short}.schema.json"):
            errors.append(f"event {i}: dataschema is not {short}'s")
        errors += [f"event {i}: {short}: {e.message}" for e in types[short].iter_errors(doc.get("data"))]
    if not parsed or parsed[0][1] != "hello":
        errors.append("the first event is not hello")
    if errors or not all_types:
        return errors
    nxt = parsed[0][3]["data"]["seq"] + 1
    for i, event, sse_id, doc in parsed[1:]:
        d = doc["data"]
        if event == "stream.gap":
            if d["from_seq"] != nxt or d["missed"] != d["to_seq"] - d["from_seq"] + 1:
                errors.append(f"event {i}: a gap {d['from_seq']}..={d['to_seq']} where {nxt} was next")
            nxt = d["to_seq"] + 1
        elif event == "hello":
            errors.append(f"event {i}: a second hello")
        else:
            if d["seq"] != nxt:
                errors.append(f"event {i}: seq {d['seq']} where {nxt} was next")
            if not sse_id.endswith(":" + str(doc["id"])):
                errors.append(f"event {i}: SSE id {sse_id!r} is not the event's id")
            nxt = d["seq"] + 1
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("url", nargs="?", default="http://127.0.0.1:8000/v1/engine/events")
    parser.add_argument("--seconds", type=float, default=10.0, help="how long to read (default 10)")
    parser.add_argument("--max-events", type=int, default=100000)
    parser.add_argument("--schemas", type=pathlib.Path, default=DEFAULT_SCHEMAS,
                        help="the folder of the v1 schemas (default: this repository's)")
    parser.add_argument("--key-env", default="TORCLM_API_KEY",
                        help="environment variable holding the API key, if one is needed")
    args = parser.parse_args()

    envelope, types = load_schemas(args.schemas)
    headers = {}
    key = os.environ.get(args.key_env)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        events = read_events(args.url, headers, args.seconds, args.max_events)
    except OSError as e:
        print(f"cannot read {args.url}: {e}", file=sys.stderr)
        return 2
    all_types = "types=" not in args.url
    errors = check(events, envelope, types, all_types)
    counts = {}
    for event, _, _ in events:
        counts[event] = counts.get(event, 0) + 1
    print(f"{len(events)} events: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    for e in errors[:50]:
        print(e)
    if errors:
        print(f"NOT CONFORMING: {len(errors)} errors")
        return 1
    print("conforming")
    return 0


if __name__ == "__main__":
    sys.exit(main())
