# The web console

`torclm serve --console` serves a web console from the engine's own binary: how the server is doing (throughput, first-token time, the queue, the KV cache, speculation, the share of the memory ceiling), and where its observability goes (`/metrics`, OTLP, the live event stream). It reads only the engine's self-description (`GET /v1/engine/describe`) and its event stream ([spec](spec/events/README.md)); it shows no prompt or reply text, and the engine stores nothing for it: history is kept in the browser tab that is open, from the moment it opened.

## Switching it on

```text
torclm serve --model <model> --console                                  # under /console/ on the API port
torclm serve --model <model> --console --console-port 8081              # on its own port, same address
torclm serve --model <model> --console --console-key-file ./console.key # ask for a key
```

| Option | What |
| --- | --- |
| `--console` | Serve the console. Off by default. The engine keeps its event tap for it; `/v1/engine/events` stays off on the API listener unless `--events` is given too. |
| `--console-port N` | The console alone on port `N` (same address as `--host`). The API listener is unchanged and does not serve the console. |
| `--console-key-file PATH` | The console's key, read from a file (at least 16 characters; trailing white space is ignored). A file, never a command-line value: `ps` shows arguments. The console then asks for the key once and keeps a session. Without this file but with an API key, the console asks for the API key instead: it is never more open than the API (an API key shorter than 16 characters is then refused at start). |

With neither key the console is open to whoever reaches it. When only the machine itself can (a loopback address, the default `127.0.0.1`, and no `--allowed-host` other than loopback names), that is its own user. Otherwise (another address, or a name given with `--allowed-host`, the sign of a reverse proxy in front) the server starts, logs a warning, and the console shows the same warning in its header while it lasts: anyone who can reach it sees every request's timings. To reach a console on a remote machine without exposing it, keep it on loopback and forward the port (`ssh -L 8081:127.0.0.1:8081 <machine>`).

## Trying it without a GPU

The CPU-only mock engine serves the same console over simulated traffic (scenarios `quiet`, `busy`, `eagle3`, `moe`, `slow-reader`), on any machine with Rust:

```text
cargo run -p torclm-mock -- --scenario eagle3 --console
# then open http://127.0.0.1:8001/console/
```

`--console-key-file` works there too. In a debug build the console's files are read from `crates/torclm-console/web/` at each request, so an edit shows on reload.

## Screens

- **Overview.** Six tiles (now) and six charts: output tokens per second; time to first token, p50 and p95 over 15-second windows; requests running and waiting; KV cache in use; tokens per step (with speculation: accepted drafts + 1); the share of the memory ceiling (weight bytes a decode step reads per second of step time, against the device's measured peak when the description states one; GB/s otherwise). One bucket a second, kept six hours in the tab; ranges 5 min, 15 min, 1 h, 6 h, labelled "since HH:MM" until the tab has that much history. Pause freezes the view (collection goes on). A chart opens enlarged on click, Enter or Space, and shows as a table on demand.
- **Observe.** The three ways out: `/metrics` (on, when it was last scraped), OTLP export (the collector's scheme and host, dropped count), the event stream (readers, events they missed); a live feed of events with pause; how each is switched on.

## Security

- **Session.** `POST /console/api/login` with the key (compared through SHA-256 digests in constant time) sets a cookie `torclm_console`, `HttpOnly; SameSite=Strict; Path=/console`, holding a random 256-bit session id; the server keeps only the id's digest. A session unused for 12 hours ends (an open console tab uses it every few seconds, so in practice a session ends 12 hours after its last tab closed); all end on restart; at most 256 live at once (the least recently used goes). An event stream opened in a session ends with it (sign-out, expiry, or pushed out).
- **Sign-in attempts.** Paced per peer address (an IPv4-mapped IPv6 address counts as its IPv4 address, other IPv6 addresses by their /64) by a token bucket: five attempts at once, then one a second. The token is taken before the key is compared; with none left the answer is 429 with `Retry-After` (about a second) and the key is not evaluated. Guessing from one address therefore runs at about one key a second, hopeless against a console key of 16 random characters or more. The right key gets in within about a second, unless another client behind the same address is failing at the same time: then their attempts compete for one token a second, and the right key may have to be sent a few times. Behind a reverse proxy every client has the proxy's address and shares one bucket (the console does not read `X-Forwarded-For` in 0.9.0), so use a long random key, and rate-limit per client at the proxy if the console is exposed. A success refills its address's bucket. Wrong keys from everyone together beyond a hundred in 15 minutes also get 429, after the comparison (a right key is not refused by it).
- **Origin.** `login` and `logout` require `Origin` to be the console's own and `Content-Type: application/json`; every console route checks `Host` like the API (DNS rebinding; `--allowed-host` adds names).
- **Headers on every console response.** `Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'` (no inline script or style, no `eval`), `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Resource-Policy: same-origin`, `X-Frame-Options: DENY`.
- **Nothing from elsewhere.** The page, its modules, the vendored libraries and the fonts are embedded in the binary; `cargo xtask rules` refuses a URL to another origin in them, and a headless-browser test checks that the screens make no request outside the origin.
- **Behind a reverse proxy** (TLS terminated there): keep the console on loopback and let the proxy forward to it, **preserving the `Host` header** (nginx `proxy_set_header Host $host;`, Caddy does by default), and give the public name with `--allowed-host <name>` so the `Host` check admits it. The sign-in accepts an `Origin` of `https://<name>` (the same host and port as `Host`, over http or https) and then marks the session cookie `Secure`; a plain-http console on loopback gets a cookie without it. A name given with `--allowed-host` counts as exposure: without a key, the server warns.

## The console's routes

All under `/console/`, JSON unless said.

| Route | Session | What |
| --- | --- | --- |
| `GET /console/` and its files | no | The page (strong `ETag`, `Cache-Control: no-cache`). |
| `GET /console/api/session` | no | `key_required`, `signed_in`, `warning`. |
| `POST /console/api/login` | no | `{"key": "…"}`: 204 with the cookie; 401, 403, 415, 429. |
| `POST /console/api/logout` | no | Ends the session. |
| `GET /console/api/describe` | yes | The engine's description. |
| `GET /console/api/events` | yes | The event stream, same spec and query as `/v1/engine/events`; its own cap of 4 readers, apart from the public route's. |
| `GET /console/api/metrics-snapshot` | yes | `health`, `started_unix_ms`, `metrics` (`last_scrape_unix_ms`), `otlp` (`enabled`, `endpoint`, `dropped_total`), `events` (`public`, `readers`, `max_readers`, `dropped_total`). |

`describe` and `events` are the server's own handlers called in-process: no second listener, no CORS.

## How it is built

Plain ES modules and CSS in `crates/torclm-console/web/`, no build step and no Node toolchain in the engine's build: [Preact](https://preactjs.com) and its hooks with [htm](https://github.com/developit/htm) (JSX-like tagged templates), vendored as single files pinned by SHA-256 in `crates/torclm-console/vendor.lock`; the charts are hand-drawn SVG. The fonts (Space Grotesk, Inter, IBM Plex Mono; SIL OFL 1.1) are Latin-subset WOFF2 files, about 100 KB. Licences: [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). The files are embedded with `rust-embed`.

Accessibility: every control is reachable by keyboard (a skip link, the screens, the charts; the enlarged chart moves along its line with the arrow keys and closes on Escape, returning focus), each chart has an accessible name with its current value and a table view, colours meet WCAG 2.2 AA on the dark surface, the layout holds at 360 px wide, and `prefers-reduced-motion: reduce` stops the animations (charts are redrawn once a second, without a transition).

Tests: `cargo test -p torclm-console` (headers on every route, sign-in, sessions, origin, rate, the file scan), `cargo test -p torclm-server --test console` (off unless asked, the separate port, the private stream), and the browser tests in `crates/torclm-console/tests/browser/` (Playwright, headless Chromium, against the mock):

```text
cargo build -p torclm-mock
cd crates/torclm-console/tests/browser && npm ci && npx playwright install chromium-headless-shell && npx playwright test
```
