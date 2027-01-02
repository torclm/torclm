// The console's data: the session, the engine's description, the observability counts, and
// the live event stream (spec "TorcLM engine events v1"), read over the console's own routes.
//
// History lives here, in this tab only (the engine stores nothing): one bucket a second, kept
// for six hours in ring buffers, from the moment the tab opened.

import { useEffect, useState } from './lib.js';

/** One-second buckets kept: six hours. */
export const HISTORY = 21600;
/** The window of the first-token percentiles, in seconds. */
export const TTFT_WINDOW = 15;
/** Events kept for the live feed. */
export const FEED = 300;

/** The event types of spec 1.0 the console listens for. */
export const EVENT_TYPES = [
  'hello', 'request.admitted', 'request.started', 'request.first_token', 'request.preempted',
  'request.finished', 'step.prompt', 'step.decode', 'draft.proposed', 'draft.verified',
  'kv.blocks', 'stream.gap',
];

/** The series the Overview draws, one value a second each (NaN: nothing to say that second). */
export const SERIES = ['tput', 'p50', 'p95', 'running', 'waiting', 'kv', 'tps', 'bw'];

/** A fixed-size ring of numbers, oldest overwritten first. */
export class Ring {
  constructor(n) {
    this.n = n;
    this.buf = new Float64Array(n);
    this.len = 0;
    this.head = 0;
  }
  push(v) {
    this.buf[this.head] = v;
    this.head = (this.head + 1) % this.n;
    if (this.len < this.n) this.len += 1;
  }
  /** The `k` values ending `behind` buckets before the newest, oldest first. */
  window(k, behind = 0) {
    const end = Math.max(0, this.len - behind);
    const count = Math.min(k, end);
    const out = new Array(count);
    for (let i = 0; i < count; i += 1) {
      const age = end - count + i; // index from the oldest kept
      out[i] = this.buf[(this.head - this.len + age + this.n * 2) % this.n];
    }
    return out;
  }
}

/** The `q` quantile (0..1) of `values` (nearest rank); NaN when empty. */
export function quantile(values, q) {
  if (!values.length) return NaN;
  const sorted = [...values].sort((a, b) => a - b);
  const rank = Math.min(sorted.length - 1, Math.max(0, Math.ceil(q * sorted.length) - 1));
  return sorted[rank];
}

function freshAccumulator() {
  return { tokens: 0, pairs: 0, bytes: 0, dur: 0, decodeSteps: 0 };
}

const RUNNING = new Set(['prefill', 'decode', 'running']);

class Store {
  constructor() {
    this.session = null;
    this.describe = null;
    this.describeEtag = null;
    this.snapshot = null;
    this.snapshotAt = 0;
    this.stream = 'idle';
    this.hello = null;
    this.series = Object.fromEntries(SERIES.map((s) => [s, new Ring(HISTORY)]));
    this.firstBucketMs = null;
    this.buckets = 0;
    this.acc = freshAccumulator();
    this.ttft = [];
    this.reqs = new Map();
    this.kv = null;
    this.feed = [];
    this.feedCount = 0;
    this.missed = 0;
    this.gaps = 0;
    this.error = null;
    this.channels = new Map();
    this.timers = [];
    this.source = null;
    this.pendingFeed = false;
    this.feedStart = null;
  }

  // Channels: 'session', 'data' (describe, snapshot, stream state), 'tick' (a second of
  // history), 'feed' (new events, at most four times a second).
  on(channel, fn) {
    if (!this.channels.has(channel)) this.channels.set(channel, new Set());
    this.channels.get(channel).add(fn);
    return () => this.channels.get(channel).delete(fn);
  }
  emit(channel) {
    for (const fn of this.channels.get(channel) ?? []) fn();
  }

  async request(path, options) {
    const response = await fetch(path, { credentials: 'same-origin', ...options });
    if (response.status === 401 && this.session?.key_required) {
      this.signedOut();
      throw new Error('signed out');
    }
    return response;
  }

  async start() {
    try {
      const response = await fetch('api/session', { credentials: 'same-origin' });
      this.session = await response.json();
    } catch {
      this.session = { key_required: false, signed_in: false, warning: null, unreachable: true };
    }
    this.emit('session');
    if (this.session.signed_in) this.connect();
  }

  /** Signs in with `key`; resolves to an error message, or null. */
  async signIn(key) {
    let response;
    try {
      response = await fetch('api/login', {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ key }),
      });
    } catch {
      return 'The console cannot reach the server.';
    }
    if (response.status === 204) {
      this.session = { ...this.session, signed_in: true };
      this.emit('session');
      this.connect();
      return null;
    }
    if (response.status === 429) {
      const wait = response.headers.get('Retry-After');
      return `Too many failed attempts: try again in ${wait ?? 60} s.`;
    }
    if (response.status === 401) return 'That is not the console key.';
    return `The server refused the sign-in (${response.status}).`;
  }

  async signOut() {
    try {
      await fetch('api/logout', {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        body: '{}',
      });
    } catch {
      // Signed out locally all the same.
    }
    this.signedOut();
  }

  signedOut() {
    this.disconnect();
    this.session = { ...this.session, signed_in: false };
    this.emit('session');
  }

  connect() {
    this.disconnect();
    this.loadDescribe();
    this.loadSnapshot();
    this.timers.push(setInterval(() => this.loadSnapshot(), 5000));
    this.openStream();
    // The history's clock: a bucket closes at each full second.
    const startTicking = () => {
      this.tick();
      this.timers.push(setInterval(() => this.tick(), 1000));
    };
    this.timers.push(setTimeout(startTicking, 1000 - (Date.now() % 1000)));
  }

  disconnect() {
    for (const t of this.timers) {
      clearInterval(t);
      clearTimeout(t);
    }
    this.timers = [];
    if (this.source) this.source.close();
    this.source = null;
    this.stream = 'idle';
  }

  async loadDescribe() {
    try {
      const response = await this.request('api/describe');
      if (!response.ok) throw new Error(`describe: ${response.status}`);
      this.describeEtag = response.headers.get('ETag');
      this.describe = await response.json();
      this.error = null;
    } catch (e) {
      if (e.message !== 'signed out') this.error = 'The engine description could not be read.';
    }
    this.emit('data');
  }

  async loadSnapshot() {
    try {
      const response = await this.request('api/metrics-snapshot');
      if (!response.ok) throw new Error(`snapshot: ${response.status}`);
      this.snapshot = await response.json();
      this.snapshotAt = Date.now();
    } catch {
      // Kept as it was; the header says when the stream is down.
    }
    this.emit('data');
  }

  openStream() {
    const source = new EventSource('api/events');
    this.source = source;
    this.stream = 'connecting';
    source.onopen = () => {
      this.stream = 'live';
      this.emit('data');
    };
    source.onerror = () => {
      if (source.readyState === EventSource.CLOSED) {
        // Refused (signed out, too many readers, the engine gone): ask again in a while.
        this.stream = 'closed';
        this.timers.push(setTimeout(() => this.retryStream(), 5000));
      } else {
        this.stream = 'connecting';
      }
      this.emit('data');
    };
    for (const type of EVENT_TYPES) {
      source.addEventListener(type, (e) => {
        try {
          this.onEvent(type, JSON.parse(e.data));
        } catch {
          // An event that is not JSON is skipped: readers ignore what they cannot read.
        }
      });
    }
  }

  async retryStream() {
    if (this.source !== null && this.source.readyState !== EventSource.CLOSED) return;
    try {
      const response = await fetch('api/session', { credentials: 'same-origin' });
      this.session = await response.json();
      this.emit('session');
    } catch {
      this.timers.push(setTimeout(() => this.retryStream(), 5000));
      return;
    }
    if (this.session.signed_in) this.openStream();
    else this.signedOut();
  }

  onEvent(type, envelope) {
    const data = envelope.data ?? {};
    const now = Date.now();
    switch (type) {
      case 'hello': {
        this.hello = data;
        this.reqs = new Map();
        for (const r of data.snapshot?.requests ?? []) this.reqs.set(r.req, r.phase);
        if (data.snapshot?.kv) this.kv = data.snapshot.kv;
        if (data.describe_etag && this.describeEtag && data.describe_etag !== this.describeEtag) {
          this.loadDescribe();
        }
        this.emit('data');
        break;
      }
      case 'request.admitted':
        this.reqs.set(data.req, 'waiting');
        break;
      case 'request.started':
        this.reqs.set(data.req, 'prefill');
        break;
      case 'request.first_token':
        this.reqs.set(data.req, 'decode');
        if (Number.isFinite(data.ttft_ms)) this.ttft.push([now, data.ttft_ms / 1000]);
        break;
      case 'request.preempted':
        this.reqs.set(data.req, 'waiting');
        break;
      case 'request.finished':
        this.reqs.delete(data.req);
        break;
      case 'step.decode': {
        const a = this.acc;
        a.decodeSteps += 1;
        for (const r of data.reqs ?? []) {
          a.tokens += r.tokens ?? 0;
          a.pairs += 1;
        }
        if (Number.isFinite(data.weight_bytes_read) && data.dur_us > 0) {
          a.bytes += data.weight_bytes_read;
          a.dur += data.dur_us;
        }
        break;
      }
      case 'kv.blocks':
        this.kv = data;
        break;
      case 'stream.gap':
        this.missed += data.missed ?? 0;
        this.gaps += 1;
        break;
      default:
        break;
    }
    this.pushFeed(type, data, now);
  }

  pushFeed(type, data, now) {
    if (this.feedStart === null) this.feedStart = now;
    const { seq, ...rest } = data;
    const body = type === 'hello'
      ? JSON.stringify({ spec_version: rest.spec_version, server: rest.server?.name,
        running: rest.snapshot?.requests?.length ?? 0 })
      : JSON.stringify(rest);
    this.feedCount += 1;
    this.feed.push({ n: this.feedCount, at: now, seq, type, body });
    if (this.feed.length > FEED) this.feed.splice(0, this.feed.length - FEED);
    if (!this.pendingFeed) {
      this.pendingFeed = true;
      setTimeout(() => {
        this.pendingFeed = false;
        this.emit('feed');
      }, 250);
    }
  }

  /** Closes the second that just ended into every series. */
  tick() {
    const now = Date.now();
    if (this.firstBucketMs === null) this.firstBucketMs = now - 1000;
    const live = this.stream === 'live';
    const a = this.acc;
    const peak = this.describe?.device?.measured_peak_bytes_per_s;
    const push = (name, v) => this.series[name].push(live ? v : NaN);
    push('tput', a.tokens);
    push('tps', a.pairs ? a.tokens / a.pairs : NaN);
    const rate = a.dur > 0 ? a.bytes / (a.dur / 1e6) : NaN;
    push('bw', peak ? (rate / peak) * 100 : rate / 1e9);
    const since = now - TTFT_WINDOW * 1000;
    this.ttft = this.ttft.filter(([t]) => t >= since);
    const ttfts = this.ttft.map(([, v]) => v);
    push('p50', quantile(ttfts, 0.5));
    push('p95', quantile(ttfts, 0.95));
    let running = 0;
    let waiting = 0;
    for (const phase of this.reqs.values()) {
      if (RUNNING.has(phase)) running += 1;
      else waiting += 1;
    }
    push('running', running);
    push('waiting', waiting);
    push('kv', this.kv && this.kv.total ? (this.kv.used / this.kv.total) * 100 : NaN);
    this.acc = freshAccumulator();
    this.buckets += 1;
    this.emit('tick');
  }

  /** The wall time of the bucket `behind` buckets before the newest. */
  bucketTime(behind = 0) {
    if (this.firstBucketMs === null) return Date.now();
    return this.firstBucketMs + (this.buckets - behind) * 1000;
  }
}

export const store = new Store();

/** Re-renders the calling component when `channels` fire; returns a counter. */
export function useStore(...channels) {
  const [n, setN] = useState(0);
  useEffect(() => {
    const offs = channels.map((c) => store.on(c, () => setN((v) => v + 1)));
    // What fired between the first render and this subscription is read now.
    setN((v) => v + 1);
    return () => offs.forEach((off) => off());
  }, []);
  return n;
}

/** Whether the reader asked for reduced motion, kept current. */
export function useReducedMotion() {
  const query = window.matchMedia('(prefers-reduced-motion: reduce)');
  const [reduced, setReduced] = useState(query.matches);
  useEffect(() => {
    const change = () => setReduced(query.matches);
    query.addEventListener('change', change);
    return () => query.removeEventListener('change', change);
  }, []);
  return reduced;
}
