// Overview: how the server is doing. Six tiles and six charts from the live event stream,
// kept in this tab (one bucket a second, six hours), over 5 minutes to 6 hours.

import { html, useEffect, useRef, useState } from '../lib.js';
import { HISTORY, store, useReducedMotion, useStore } from '../store.js';
import { BigChart, ChartCard, Spark, downsample, finiteMax, niceMax } from '../charts.js';

/** The ranges: label and seconds. A view draws at most 300 points. */
const RANGES = [['5m', 300], ['15m', 900], ['1h', 3600], ['6h', 21600]];
const POINTS = 300;

const int = (v) => Math.round(v).toLocaleString('en');
const one = (v) => v.toFixed(1);
const two = (v) => v.toFixed(2);

function clock(ms) {
  return new Date(ms).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' });
}

function clockSeconds(ms) {
  return new Date(ms).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

function last(values) {
  for (let i = values.length - 1; i >= 0; i -= 1) if (Number.isFinite(values[i])) return values[i];
  return NaN;
}

/** The charts of the Overview over `seconds`, `behind` buckets before the newest. */
function charts(seconds, behind) {
  const by = Math.max(1, Math.ceil(seconds / POINTS));
  const kept = Math.max(0, store.buckets - behind);
  const filled = kept >= seconds;
  const rangeLabel = RANGES.find(([, s]) => s === seconds)?.[0] ?? `${seconds}s`;
  const startLabel = filled || store.firstBucketMs === null
    ? `-${rangeLabel}`
    : `since ${clock(store.firstBucketMs)}`;
  const end = store.bucketTime(behind);
  const get = (name, agg) => downsample(store.series[name].window(seconds, behind), by, agg);
  const describe = store.describe;
  const drafter = describe?.modules?.find((m) => m.role === 'drafter');
  const peak = describe?.device?.measured_peak_bytes_per_s;
  const base = (id, title, source, unit, fmt, series, opts = {}) => {
    const max = opts.max ?? niceMax(finiteMax(...series.map((s) => s.values)) * 1.1 || opts.floor || 1);
    const n = series[0].values.length;
    return {
      id, title, source, unit, fmt, series, max, step: by, startLabel,
      area: Boolean(opts.area), emptyText: opts.emptyText,
      timeAt: (i) => clockSeconds(end - (n - 1 - i) * by * 1000),
    };
  };
  return [
    base('tput', 'Output tokens per second', 'sum over running requests', 'tok/s', int,
      [{ name: 'output', cls: 'a', values: get('tput') }], { area: true, floor: 10 }),
    base('ttft', 'Time to first token', 'p50 and p95 over 15 s windows', 's', two,
      [{ name: 'p50', cls: 'b', values: get('p50') }, { name: 'p95', cls: 'a', values: get('p95', 'max') }],
      { floor: 0.5, emptyText: 'no first token in the window' }),
    base('load', 'Requests running and waiting', 'scheduler', 'requests', int,
      [{ name: 'running', cls: 'b', values: get('running', 'max') }, { name: 'waiting', cls: 'a', values: get('waiting', 'max') }],
      { floor: 4 }),
    base('kv', 'KV cache in use', 'blocks used, prefix-shared included', '%', int,
      [{ name: 'used', cls: 'a', values: get('kv') }], { max: 100, area: true }),
    base('tps', drafter ? 'Tokens per step with speculation' : 'Tokens per step',
      drafter ? 'accepted drafts + 1, live requests' : 'no drafter: one token a request a step',
      'tok/step', one, [{ name: 'tokens', cls: 'a', values: get('tps') }],
      { floor: drafter ? (drafter.k ?? 3) + 1 : 2, emptyText: 'no decode step' }),
    peak
      ? base('bw', 'Share of the memory ceiling', 'bytes a decode step reads ÷ measured peak', '%', int,
        [{ name: 'share', cls: 'a', values: get('bw') }], { max: 100, emptyText: 'no decode step' })
      : base('bw', 'Weight bytes read per second', 'no measured peak in the description: GB/s while stepping',
        'GB/s', int, [{ name: 'read', cls: 'a', values: get('bw') }], { floor: 100, emptyText: 'no decode step' }),
  ];
}

function tiles(behind) {
  const w = (name) => store.series[name].window(30, behind);
  const describe = store.describe;
  const drafter = describe?.modules?.find((m) => m.role === 'drafter');
  const kvTokens = describe?.memory_plan?.kv_tokens;
  const peak = describe?.device?.measured_peak_bytes_per_s;
  const show = (v, fmt) => (Number.isFinite(v) ? fmt(v) : '–');
  const running = last(w('running'));
  const waiting = last(w('waiting'));
  const tput = w('tput');
  const p50 = w('p50');
  const kv = w('kv');
  const tps = w('tps');
  const bw = w('bw');
  return [
    { label: 'OUTPUT', value: show(last(tput), int), unit: 'tok/s', note: 'all requests', spark: tput, max: niceMax(finiteMax(tput) * 1.1 || 10) },
    { label: 'REQUESTS', value: `${show(running, int)} / ${show(waiting, int)}`, unit: 'run / wait', note: 'now', spark: w('running'), max: niceMax(finiteMax(w('running')) || 4) },
    { label: 'FIRST TOKEN p50', value: show(last(p50), two), unit: 's', note: `p95 ${show(last(w('p95')), two)} s`, spark: p50, max: niceMax(finiteMax(p50) * 1.1 || 0.5) },
    { label: 'KV CACHE', value: show(last(kv), int), unit: '%', note: kvTokens ? `of ${int(kvTokens)} tokens` : 'of the pool', spark: kv, max: 100 },
    { label: 'DRAFTS', value: show(last(tps), two), unit: 'tok/step', note: drafter ? `${drafter.kind} · k ${drafter.k}` : 'no drafter', spark: tps, max: niceMax(finiteMax(tps) || 4) },
    peak
      ? { label: 'MEMORY CEILING', value: show(last(bw), int), unit: '%', note: 'decode reads vs peak', spark: bw, max: 100 }
      : { label: 'WEIGHT READS', value: show(last(bw), int), unit: 'GB/s', note: 'no measured peak', spark: bw, max: niceMax(finiteMax(bw) || 100) },
  ];
}

export function Overview() {
  const tick = useStore('tick', 'data');
  const reduced = useReducedMotion();
  const [range, setRange] = useState(900);
  const [pausedAt, setPausedAt] = useState(null);
  const [big, setBig] = useState(null); // { id, n } of the enlarged chart
  const opener = useRef(null);
  const opens = useRef(0);
  const behind = pausedAt === null ? 0 : Math.min(store.buckets - pausedAt, HISTORY - range);
  const list = charts(range, Math.max(0, behind));
  const bigChart = big && list.find((c) => c.id === big.id);
  const glide = !reduced && pausedAt === null;
  const since = store.firstBucketMs === null ? 'now' : clock(store.firstBucketMs);
  const open = (id, element) => {
    if (element?.dataset) element.dataset.chartId = id;
    opener.current = element;
    // A new key each time: a dialog closed a moment ago is never reused half-unmounted.
    opens.current += 1;
    setBig({ id, n: opens.current });
  };
  const close = () => setBig(null);
  // Once the dialog is gone, focus goes back to what opened it.
  useEffect(() => {
    if (big !== null) return;
    const el = opener.current;
    opener.current = null;
    if (!el) return;
    // The element that opened it, or, if a redraw replaced it, its chart's plot.
    const target = el.isConnected
      ? el
      : document.querySelector(`[data-chart="${el.dataset?.chartId ?? ''}"] .plot`);
    target?.focus();
  }, [big]);
  return html`<div class="page">
    <div class="page-head">
      <h1>How the server is doing</h1>
      <span class="hint">live from the event stream · kept in this tab since ${since} · click a chart to enlarge it</span>
      <div class="controls">
        <button type="button" class="btn" aria-pressed=${pausedAt !== null ? 'true' : 'false'}
          onClick=${() => setPausedAt(pausedAt === null ? store.buckets : null)}>
          ${pausedAt === null ? 'Pause' : 'Resume'}
        </button>
        <div class="range" role="group" aria-label="Time range">
          ${RANGES.map(([label, seconds]) => {
            const filled = store.buckets >= seconds;
            return html`<button type="button" class="btn" aria-pressed=${range === seconds ? 'true' : 'false'}
              title=${filled ? `the last ${label}` : `history starts at ${since}: this tab opened then`}
              onClick=${() => setRange(seconds)}>${label}</button>`;
          })}
        </div>
      </div>
    </div>
    <div class="tiles" role="list" aria-label="Now">
      ${tiles(Math.max(0, behind)).map((t) => html`<div class="tile" role="listitem">
        <span class="tile-label">${t.label}</span>
        <span class="tile-value">${t.value} <span class="tile-unit">${t.unit}</span></span>
        <${Spark} values=${t.spark} max=${t.max} />
        <span class="tile-note">${t.note}</span>
      </div>`)}
    </div>
    <div class="charts">
      ${list.map((c) => html`<${ChartCard} key=${c.id} chart=${c} onOpen=${open} glide=${glide} tick=${tick} />`)}
    </div>
    ${bigChart && html`<${BigChart} key=${`${bigChart.id}-${big.n}`} chart=${bigChart} onClose=${close} glide=${glide} tick=${tick} />`}
  </div>`;
}
