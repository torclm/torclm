// The console's shell: sign-in when the server has a console key, the header (name, screens,
// the server's state), the warning banner, and the screen named by the address's fragment.

import { html, render, useEffect, useRef, useState } from './lib.js';
import { store, useReducedMotion, useStore } from './store.js';
import { Overview } from './screens/overview.js';
import { Observe } from './screens/observe.js';

/** The screens, in the order of the approved design. */
const SCREENS = [
  { id: 'overview', name: 'Overview', view: Overview },
  { id: 'observe', name: 'Observe', view: Observe },
];

function currentScreen() {
  const id = window.location.hash.replace(/^#\/?/, '');
  return SCREENS.find((s) => s.id === id) ?? SCREENS[0];
}

function uptime(ms) {
  const s = Math.max(0, Math.floor(ms / 1000));
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (d > 0) return `${d} d ${h} h`;
  if (h > 0) return `${h} h ${m} min`;
  return `${m} min`;
}

function Logo() {
  return html`<svg width="28" height="28" viewBox="0 0 28 28" aria-hidden="true" focusable="false">
    <path d="M14 2 L26 8 L26 20 L14 26 L2 20 L2 8 Z" fill="none" stroke="#9aa4ad" stroke-width="1.5" />
    <path d="M14 2 L14 14 M2 8 L14 14 L26 8" fill="none" stroke="#9aa4ad" stroke-width="1.5" />
    <path d="M14 14 L26 8 L26 20 L14 26 Z" fill="#f29a3f" />
  </svg>`;
}

function Status() {
  useStore('data', 'tick');
  const model = store.describe?.model?.id;
  const snap = store.snapshot;
  const failed = snap?.health === 'failed';
  let tone = '';
  let text = 'connecting…';
  if (failed) {
    tone = 'bad';
    text = 'the engine failed';
  } else if (store.stream === 'live') {
    tone = 'ok live';
    const up = snap?.started_unix_ms ? ` · up ${uptime(Date.now() - snap.started_unix_ms)}` : '';
    text = `healthy · ${model ?? 'model'}${up}`;
  } else if (store.stream === 'closed') {
    tone = 'bad';
    text = 'event stream closed · retrying';
  }
  return html`<div class="status" role="status">
    <span class=${`dot ${tone}`}></span><span>${text}</span>
    ${store.session?.key_required && html`<button type="button" class="signout" onClick=${() => store.signOut()}>Sign out</button>`}
  </div>`;
}

function Header({ screen }) {
  const version = store.describe?.server?.version;
  return html`<header class="top">
    <div class="brand">
      <${Logo} />
      <span class="brand-name">TorcLM</span>
      <span class="brand-sub">console${version ? ` · ${version}` : ''}</span>
    </div>
    <nav class="nav" aria-label="Console">
      ${SCREENS.map((s) => html`<a href=${`#/${s.id}`} aria-current=${s.id === screen.id ? 'page' : undefined}>${s.name}</a>`)}
    </nav>
    <${Status} />
  </header>`;
}

function Banner() {
  useStore('session', 'data');
  const warning = store.session?.warning;
  return html`${warning && html`<div class="banner" role="alert"><strong>warning</strong><span>${warning}</span></div>`}
    ${store.error && html`<div class="banner error" role="alert"><strong>error</strong><span>${store.error}</span></div>`}`;
}

function SignIn() {
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const input = useRef(null);
  useEffect(() => {
    input.current?.focus();
    document.title = 'Sign in · TorcLM console';
  }, []);
  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    const message = await store.signIn(input.current.value);
    setBusy(false);
    if (message) {
      setError(message);
      input.current.select();
    }
  };
  return html`<main id="main" class="signin">
    <form onSubmit=${submit} aria-describedby=${error ? 'signin-error' : undefined}>
      <h1>Sign in to the console</h1>
      <input type="text" name="username" autocomplete="username" value="console" hidden readonly />
      <label for="key">Console key (the content of the server's --console-key-file)</label>
      <input id="key" ref=${input} type="password" autocomplete="current-password" required
        aria-invalid=${error ? 'true' : 'false'} />
      ${error && html`<p id="signin-error" class="error" role="alert">${error}</p>`}
      <button type="submit" class="btn primary" disabled=${busy}>${busy ? 'Signing in…' : 'Sign in'}</button>
    </form>
  </main>`;
}

function App() {
  useStore('session');
  const reduced = useReducedMotion();
  const [screen, setScreen] = useState(currentScreen());
  useEffect(() => {
    const change = () => setScreen(currentScreen());
    window.addEventListener('hashchange', change);
    return () => window.removeEventListener('hashchange', change);
  }, []);
  useEffect(() => {
    document.documentElement.dataset.motion = reduced ? 'reduced' : 'full';
  }, [reduced]);
  const session = store.session;
  const signedIn = Boolean(session?.signed_in);
  useEffect(() => {
    if (signedIn) document.title = `${screen.name} · TorcLM console`;
  }, [screen, signedIn]);
  if (session === null) return html`<p class="loading">Loading the console…</p>`;
  if (session.unreachable) {
    return html`<main id="main" class="loading" role="alert">The console cannot reach the server. Reload when it is back.</main>`;
  }
  if (!session.signed_in) {
    return html`<div class="app"><${Banner} /><${SignIn} /></div>`;
  }
  const View = screen.view;
  return html`<div class="app">
    <a class="skip" href="#main" onClick=${(e) => { e.preventDefault(); document.getElementById('main')?.focus(); }}>Skip to the content</a>
    <${Header} screen=${screen} />
    <${Banner} />
    <main id="main" tabindex="-1"><${View} /></main>
  </div>`;
}

render(html`<${App} />`, document.getElementById('app'));
store.start();
