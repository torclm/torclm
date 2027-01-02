// Hand-drawn SVG charts (no chart library): a sparkline, a chart card that opens enlarged, the
// enlarged chart in a modal dialog, and the same numbers as a table.
//
// A series is an array of numbers, one a point, NaN where there is nothing to draw (the line
// breaks there). The plot's view box is 600 × 160 and stretched to its box; strokes keep their
// width (`vector-effect`). In full motion the lines glide one point to the left each second;
// with reduced motion they are redrawn once a second, without a transition.

import { html, useEffect, useLayoutEffect, useRef, useState } from './lib.js';

const W = 600;
const H = 160;

/** A round upper bound for an axis: at least `v`, from 1, 2, 2.5, 5 × a power of ten. */
export function niceMax(v) {
  if (!Number.isFinite(v) || v <= 0) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}

/** The largest finite value of several series (0 if none). */
export function finiteMax(...lists) {
  let m = 0;
  for (const list of lists) for (const v of list) if (Number.isFinite(v) && v > m) m = v;
  return m;
}

/** `values` grouped `by` at a time into their mean (or max), NaN for an all-NaN group. */
export function downsample(values, by, agg = 'mean') {
  if (by <= 1) return values;
  const out = [];
  const offset = values.length % by;
  for (let i = offset === 0 ? 0 : offset - by; i < values.length; i += by) {
    let sum = 0;
    let n = 0;
    let max = -Infinity;
    for (let j = Math.max(0, i); j < i + by; j += 1) {
      const v = values[j];
      if (Number.isFinite(v)) {
        sum += v;
        n += 1;
        if (v > max) max = v;
      }
    }
    out.push(n === 0 ? NaN : agg === 'max' ? max : sum / n);
  }
  return out;
}

/** An SVG path through `values` on a `w` × `h` box up to `max`, broken at NaN. */
export function linePath(values, max, w = W, h = H) {
  const n = values.length;
  if (n === 0) return '';
  const dx = n > 1 ? w / (n - 1) : 0;
  let d = '';
  let pen = false;
  for (let i = 0; i < n; i += 1) {
    const v = values[i];
    if (!Number.isFinite(v)) {
      pen = false;
      continue;
    }
    const x = n > 1 ? i * dx : w;
    const y = h - (Math.min(Math.max(v, 0), max) / max) * h;
    d += `${pen ? 'L' : 'M'}${x.toFixed(1)} ${y.toFixed(1)} `;
    pen = true;
  }
  return d.trim();
}

/** The area under `values` (each unbroken run closed down to the axis). */
export function areaPath(values, max, w = W, h = H) {
  const n = values.length;
  const dx = n > 1 ? w / (n - 1) : 0;
  let d = '';
  let run = [];
  const close = () => {
    if (run.length > 1) {
      d += `M${run[0][0]} ${h} ${run.map(([x, y]) => `L${x} ${y}`).join(' ')} L${run[run.length - 1][0]} ${h} Z `;
    }
    run = [];
  };
  for (let i = 0; i < n; i += 1) {
    const v = values[i];
    if (!Number.isFinite(v)) {
      close();
      continue;
    }
    const y = h - (Math.min(Math.max(v, 0), max) / max) * h;
    run.push([(i * dx).toFixed(1), y.toFixed(1)]);
  }
  close();
  return d.trim();
}

/** The index of the last finite value of `values`, or -1. */
function lastFinite(values) {
  for (let i = values.length - 1; i >= 0; i -= 1) if (Number.isFinite(values[i])) return i;
  return -1;
}

/** "now", or how long before the newest point point `i` of `n` is, `step` seconds a point. */
export function ago(i, n, step) {
  const s = (n - 1 - i) * step;
  if (s <= 0) return 'now';
  if (s < 120) return `${s} s ago`;
  if (s < 7200) return `${Math.round(s / 60)} min ago`;
  return `${(s / 3600).toFixed(1)} h ago`;
}

/** What a chart says at point `i`: "now · p50 0.42 · p95 1.10 s", or "no data" there. */
export function readoutAt(chart, i) {
  const n = chart.series[0].values.length;
  if (n === 0 || i < 0) return 'waiting for data';
  const parts = chart.series.map((s) => {
    const v = s.values[i];
    const shown = Number.isFinite(v) ? chart.fmt(v) : '–';
    return chart.series.length > 1 ? `${s.name} ${shown}` : shown;
  });
  return `${ago(i, n, chart.step)} · ${parts.join(' · ')} ${chart.unit}`;
}

/** A sparkline of `values` up to `max`, 120 × 24, decorative (the tile states the value). */
export function Spark({ values, max }) {
  return html`<svg class="spark" viewBox="0 0 120 24" preserveAspectRatio="none" aria-hidden="true" focusable="false">
    <path class="line-a" d=${linePath(values, max, 120, 24)} fill="none" stroke-width="1.5"
      vector-effect="non-scaling-stroke" stroke-linejoin="round" />
  </svg>`;
}

/** The plot area: rules, area, lines, the newest point, the hover line. */
function Plot({ chart, big, hover, setHover, glide, tick, label, onKeyDown, onActivate }) {
  const group = useRef(null);
  const n = chart.series[0].values.length;
  const max = chart.max;
  // One point to the left a second: start shifted right by a point, glide back to rest.
  useLayoutEffect(() => {
    const g = group.current;
    if (!g) return;
    g.style.transition = 'none';
    if (!glide || n < 2) {
      g.style.transform = 'none';
      return;
    }
    g.style.transform = `translateX(${(W / (n - 1)).toFixed(2)}px)`;
    g.getBoundingClientRect();
    g.style.transition = 'transform 1s linear';
    g.style.transform = 'translateX(0px)';
  }, [tick, glide]);
  const onMove = (e) => {
    const box = e.currentTarget.getBoundingClientRect();
    if (box.width <= 0 || n < 2) return;
    const i = Math.round(((e.clientX - box.left) / box.width) * (n - 1));
    setHover(Math.max(0, Math.min(n - 1, i)));
  };
  const first = chart.series[0].values;
  const last = lastFinite(chart.series[chart.series.length - 1].values);
  const lastValue = last >= 0 ? chart.series[chart.series.length - 1].values[last] : NaN;
  const headTop = Number.isFinite(lastValue) && last === n - 1
    ? `${((1 - Math.min(lastValue, max) / max) * 100).toFixed(2)}%`
    : null;
  const empty = last < 0;
  return html`<button type="button" class="plot" aria-label=${label}
      onPointerMove=${onMove} onPointerLeave=${() => setHover(null)}
      onKeyDown=${onKeyDown} onClick=${onActivate}>
    <span class="rule top"></span>
    ${big && html`<span class="rule q1"></span>`}
    <span class="rule mid"></span>
    ${big && html`<span class="rule q3"></span>`}
    <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true" focusable="false">
      <g ref=${group} class="glide">
        ${chart.area && html`<path class="area-a" d=${areaPath(first, max)} />`}
        ${chart.series.map((s) => html`<path class=${`line-${s.cls}`} d=${linePath(s.values, max)}
            fill="none" stroke-width=${big ? 2.5 : 2} vector-effect="non-scaling-stroke"
            stroke-linejoin="round" />`)}
      </g>
    </svg>
    ${headTop && hover === null && html`<span class="head" style=${{ top: headTop }}></span>`}
    ${hover !== null && n > 1 && html`<span class="cross" style=${{ left: `${((hover / (n - 1)) * 100).toFixed(2)}%` }}></span>`}
    ${empty && html`<span class="empty">${chart.emptyText ?? 'no data yet'}</span>`}
  </button>`;
}

/** The numbers of a chart as a table: the newest first, at most 60 rows. */
export function DataTable({ chart }) {
  const n = chart.series[0].values.length;
  const rows = [];
  for (let i = n - 1; i >= 0 && rows.length < 60; i -= 1) rows.push(i);
  return html`<div class="table-wrap" tabindex="0" role="region" aria-label=${`${chart.title}, as a table`}>
    <table class="data">
      <caption class="visually-hidden">${chart.title} (${chart.unit}), newest first</caption>
      <thead><tr><th scope="col">when</th>${chart.series.map((s) => html`<th scope="col">${s.name} (${chart.unit})</th>`)}</tr></thead>
      <tbody>
        ${rows.map((i) => html`<tr>
          <td>${chart.timeAt(i)}</td>
          ${chart.series.map((s) => html`<td>${Number.isFinite(s.values[i]) ? chart.fmt(s.values[i]) : '–'}</td>`)}
        </tr>`)}
      </tbody>
    </table>
  </div>`;
}

function Legend({ chart, readout }) {
  return html`<div class="legend">
    ${chart.series.length > 1 && chart.series.map((s) => html`<span><span class=${`swatch ${s.cls}`}></span>${s.name}</span>`)}
    <span class="readout" aria-hidden="true">${readout}</span>
  </div>`;
}

function Axes({ chart, children }) {
  return html`<div class="plot-row">
      <div class="y-axis" aria-hidden="true"><span>${chart.fmt(chart.max)}</span><span>${chart.fmt(chart.max / 2)}</span><span>0</span></div>
      ${children}
    </div>
    <div class="x-axis" aria-hidden="true"><span>${chart.startLabel}</span><span>now</span></div>`;
}

/** A chart card: a click (or Enter, Space on the plot) opens it enlarged. */
export function ChartCard({ chart, onOpen, glide, tick }) {
  const [hover, setHover] = useState(null);
  const [table, setTable] = useState(false);
  const n = chart.series[0].values.length;
  const at = hover ?? lastFinite(chart.series[chart.series.length - 1].values);
  const readout = readoutAt(chart, at);
  const label = `${chart.title}, ${readoutAt(chart, lastFinite(chart.series[chart.series.length - 1].values))}. Enlarge`;
  const open = (e) => onOpen(chart.id, e.currentTarget);
  return html`<section class="card" aria-labelledby=${`h-${chart.id}`} data-chart=${chart.id}
      onClick=${(e) => {
        if (e.target.closest('button, a, .table-wrap')) return;
        onOpen(chart.id, e.currentTarget.querySelector('.plot'));
      }}>
    <div class="card-head">
      <h2 id=${`h-${chart.id}`}>${chart.title}</h2>
      <span class="card-source">${chart.source}</span>
      <span class="card-tools">
        <button type="button" class="btn small" aria-pressed=${table ? 'true' : 'false'}
          onClick=${() => setTable(!table)}>${table ? 'Chart' : 'Table'}</button>
      </span>
    </div>
    <${Legend} chart=${chart} readout=${readout} />
    ${table
      ? html`<${DataTable} chart=${chart} />`
      : html`<${Axes} chart=${chart}>
          <${Plot} chart=${chart} hover=${hover} setHover=${setHover} glide=${glide && hover === null && n > 1}
            tick=${tick} label=${label} onActivate=${open} />
        </${Axes}>`}
  </section>`;
}

/** The enlarged chart, in a modal dialog: Escape or Close shuts it and focus goes back. */
export function BigChart({ chart, onClose, glide, tick }) {
  const dialog = useRef(null);
  const [hover, setHover] = useState(null);
  const [table, setTable] = useState(false);
  // The parent owns the dialog's life: Escape (the dialog's `cancel`) and Close ask it to
  // unmount this component, which removes the dialog; nothing closes it behind its back.
  useEffect(() => {
    const d = dialog.current;
    if (d && !d.open) d.showModal();
    const cancel = (e) => {
      e.preventDefault();
      onClose();
    };
    d.addEventListener('cancel', cancel);
    return () => d.removeEventListener('cancel', cancel);
  }, []);
  const n = chart.series[0].values.length;
  const at = hover ?? lastFinite(chart.series[chart.series.length - 1].values);
  const onKeyDown = (e) => {
    if (n < 2) return;
    const from = hover ?? n - 1;
    if (e.key === 'ArrowLeft') setHover(Math.max(0, from - 1));
    else if (e.key === 'ArrowRight') setHover(from + 1 >= n ? null : from + 1);
    else if (e.key === 'Home') setHover(0);
    else if (e.key === 'End') setHover(null);
    else return;
    e.preventDefault();
  };
  const first = chart.series[0].values.filter(Number.isFinite);
  const stat = (v) => (Number.isFinite(v) ? `${chart.fmt(v)} ${chart.unit}` : '–');
  const mean = first.length ? first.reduce((a, b) => a + b, 0) / first.length : NaN;
  const stats = [
    ['now', chart.series[0].values[n - 1]],
    ['average', mean],
    ['min', first.length ? Math.min(...first) : NaN],
    ['max', first.length ? Math.max(...first) : NaN],
  ];
  return html`<dialog ref=${dialog} class="big" aria-labelledby="big-title">
    <div class="card-head">
      <h2 id="big-title">${chart.title}</h2>
      <span class="card-source">${chart.source}</span>
      <span class="card-tools">
        <button type="button" class="btn small" aria-pressed=${table ? 'true' : 'false'}
          onClick=${() => setTable(!table)}>${table ? 'Chart' : 'Table'}</button>
        <button type="button" class="close" aria-label="Close" onClick=${onClose}>
          <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M3 3 L13 13 M13 3 L3 13" stroke="currentColor" stroke-width="1.6" /></svg>
        </button>
      </span>
    </div>
    <${Legend} chart=${chart} readout=${readoutAt(chart, at)} />
    <p class="visually-hidden" aria-live="polite">${hover !== null ? readoutAt(chart, hover) : ''}</p>
    ${table
      ? html`<${DataTable} chart=${chart} />`
      : html`<${Axes} chart=${chart}>
          <${Plot} chart=${chart} big=${true} hover=${hover} setHover=${setHover}
            glide=${glide && hover === null && n > 1} tick=${tick}
            label=${`${chart.title}. Left and right arrows move along the line.`} onKeyDown=${onKeyDown} />
        </${Axes}>`}
    <div class="stats">
      ${stats.map(([k, v]) => html`<div><span class="k">${chart.series.length > 1 ? `${k} (${chart.series[0].name})` : k}</span><span class="v">${stat(v)}</span></div>`)}
    </div>
  </dialog>`;
}
