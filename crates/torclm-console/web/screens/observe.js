// Observe: the three ways out (pull, push, stream), the live event feed, and how each is
// switched on. The engine stores nothing; whoever reads decides what to keep.

import { html, useState } from '../lib.js';
import { store, useStore } from '../store.js';

function agoText(ms) {
  if (!ms) return null;
  const s = Math.max(0, Math.round((Date.now() - ms) / 1000));
  if (s < 90) return `${s} s ago`;
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  return `${(s / 3600).toFixed(1)} h ago`;
}

function family(type) {
  if (type === 'stream.gap') return 'ev-gap';
  if (type === 'hello') return 'ev-hello';
  return `ev-${type.split('.')[0]}`;
}

function Outputs() {
  const s = store.snapshot;
  const metrics = s?.metrics;
  const otlp = s?.otlp;
  const events = s?.events;
  const scraped = agoText(metrics?.last_scrape_unix_ms);
  const metricsState = !s
    ? ['', 'reading…']
    : metrics?.enabled === false
      ? ['', 'off']
      : ['ok', scraped ? `on · scraped ${scraped}` : 'on · not scraped yet'];
  const otlpState = !s
    ? ['', 'reading…']
    : otlp?.enabled
      ? [otlp.dropped_total ? 'accent' : 'ok', `→ ${otlp.endpoint ?? 'collector'} · ${(otlp.dropped_total ?? 0).toLocaleString('en')} dropped`]
      : ['', 'off · no --otlp-endpoint'];
  const readers = events?.readers ?? 0;
  const dropped = events?.dropped_total ?? 0;
  const streamState = !s
    ? ['', 'reading…']
    : [dropped ? 'accent' : 'ok',
      `${readers} reader${readers === 1 ? '' : 's'} · ${dropped.toLocaleString('en')} missed in all${events?.public ? '' : ' · public route off'}`];
  const card = (id, kicker, title, text, [tone, state], stream = false) => html`<section
      class=${`output${stream ? ' stream' : ''}`} aria-labelledby=${id}>
    <div class="kicker">${kicker}</div>
    <h2 id=${id}>${title}</h2>
    <p>${text}</p>
    <div class="state"><span class=${`dot ${tone}`}></span><span>${state}</span></div>
  </section>`;
  return html`<div class="outputs">
    ${card('o-metrics', 'PULL · PROMETHEUS', '/metrics',
      "Counts and timings for any scraper. Open like vLLM's; block it at the proxy when exposed.", metricsState)}
    ${card('o-otlp', 'PUSH · OPENTELEMETRY', 'OTLP export',
      html`A span per request with the GenAI conventions, nested under the caller's trace through <span class="mono">traceparent</span>.`, otlpState)}
    ${card('o-events', 'STREAM · TORCLM EVENTS v1', 'Live engine events',
      'Step by step: batch shape, drafts proposed and accepted, KV blocks. Bounded: a slow reader misses events, generation never waits.', streamState, true)}
  </div>`;
}

function Feed() {
  useStore('feed');
  const [frozen, setFrozen] = useState(null);
  const shown = frozen ?? store.feed;
  const waiting = frozen ? store.feedCount - (frozen.at(-1)?.n ?? 0) : 0;
  const start = store.feedStart ?? Date.now();
  const rows = [...shown].reverse().slice(0, 120);
  return html`<section class="feed-box" aria-labelledby="ev-h">
    <div class="feed-head">
      <h2 id="ev-h">Event stream, as a reader sees it</h2>
      <span class="hint">GET /v1/engine/events · text/event-stream · each event typed and versioned</span>
      <button type="button" class="btn" aria-pressed=${frozen ? 'true' : 'false'}
        onClick=${() => setFrozen(frozen ? null : [...store.feed])}>${frozen ? 'Resume' : 'Pause'}</button>
    </div>
    <p class="hint visually-hidden" aria-live="polite">${frozen ? `Paused. ${waiting} new events since.` : ''}</p>
    ${frozen && html`<p class="hint paused-note">paused · ${waiting.toLocaleString('en')} new events since</p>`}
    <ol class="feed" aria-label="Newest events first" tabindex="0">
      ${rows.length === 0 && html`<li><span class="body">${store.stream === 'live' ? 'waiting for the first event' : 'connecting to the event stream…'}</span></li>`}
      ${rows.map((e) => html`<li key=${e.n}>
        <span class="t">+${((e.at - start) / 1000).toFixed(3)} s</span>
        <span class=${`type ${family(e.type)}`}>${e.type}</span>
        <span class="body">${e.body}</span>
      </li>`)}
    </ol>
  </section>`;
}

export function Observe() {
  useStore('data');
  const model = store.describe?.model?.id ?? '<model>';
  return html`<div class="page">
    <div class="section">
      <h1>Three ways out, nothing kept</h1>
      <p class="lede">The engine stores nothing. It exposes what it knows, and whoever reads decides what to keep: nothing, a week, or forever.</p>
    </div>
    <${Outputs} />
    <${Feed} />
    <section class="section" aria-labelledby="flags-h">
      <h2 id="flags-h">How it's switched on</h2>
      <pre class="command" tabindex="0">torclm serve --model ${model} \\
  --console --console-port 8081 --console-key-file ./console.key \\
  --otlp-endpoint ${'<collector URL>'} \\
  --events            # off unless asked; prompt text never included</pre>
    </section>
  </div>`;
}
