/* eslint-disable @typescript-eslint/no-require-imports -- Load UI after jsdom. */
import assert from 'node:assert/strict';
import { indexedDB } from 'fake-indexeddb';
import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { runInNewContext } from 'node:vm';
import { afterEach, beforeEach, it } from 'node:test';
import React, { act } from 'react';
// @ts-expect-error -- jsdom has no declarations in this dependency tree.
import { JSDOM } from 'jsdom';
const dom = new JSDOM('', { url: 'http://localhost' });
Object.assign(globalThis, {
  window: dom.window,
  document: dom.window.document,
  Event: dom.window.Event,
  IS_REACT_ACT_ENVIRONMENT: true,
});
const { createRoot } = require('react-dom/client') as typeof import('react-dom/client');
let pathname = '/launch-model';
const redirects: string[] = [];
const pushed: string[] = [];
const router = {
  replace: (path: string) => redirects.push(path),
  push: (path: string) => pushed.push(path),
};
require('next/navigation');
require.cache[require.resolve('next/navigation')]!.exports = {
  useRouter: () => router,
  usePathname: () => pathname,
};
let auth: boolean | null = true;
let ready = true;
let globalLoads = 0;
require('./global-context');
require.cache[require.resolve('./global-context')]!.exports = {
  useGlobal: () => ({
    clusterAuth: auth === null ? null : { auth },
    globalReady: ready,
    setClusterAuth() {},
    fetchGlobalAfterAuth() {
      globalLoads++;
    },
  }),
};
const AppInit = require('./app-init').default as typeof import('./app-init').default;
const originalFetch = globalThis.fetch;
let requests = 0;
let root: ReturnType<typeof createRoot>;
let host: HTMLDivElement;
beforeEach(() => {
  dom.reconfigure({ url: 'http://localhost' });
  pushed.length = 0;
  pathname = '/launch-model';
  auth = true;
  ready = true;
  redirects.length = 0;
  requests = 0;
  globalLoads = 0;
  window.localStorage.clear();
  window.localStorage.setItem('token', 'access');
  window.localStorage.setItem('refresh_token', 'refresh');
  Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'visible' });
  globalThis.fetch = async () => {
    requests++;
    return new Response(JSON.stringify({ auth: true, needs_setup: false }));
  };
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});
afterEach(async () => {
  await act(async () => root.unmount());
  host.remove();
  globalThis.fetch = originalFetch;
});
function clearCredentials() {
  window.localStorage.removeItem('token');
  window.localStorage.removeItem('refresh_token');
}
for (const trigger of ['focus', 'visible', 'navigation']) {
  it(
    'redirects after shared credentials are removed on ' + trigger + ' without waiting for 401',
    async () => {
      await act(async () => root.render(<AppInit />));
      assert.deepEqual(redirects, []);
      const initialRequests = requests;
      clearCredentials();
      await act(async () => {
        if (trigger === 'navigation') {
          pathname = '/running-model';
          root.render(<AppInit />);
        } else if (trigger === 'visible') {
          document.dispatchEvent(new Event('visibilitychange'));
        } else {
          window.dispatchEvent(new Event('focus'));
        }
      });
      assert.deepEqual(redirects, ['/login']);
      assert.equal(requests, initialRequests);
    }
  );
}
it('waits until a hidden tab becomes visible before checking credentials', async () => {
  await act(async () => root.render(<AppInit />));
  clearCredentials();
  Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'hidden' });
  await act(async () => document.dispatchEvent(new Event('visibilitychange')));
  assert.deepEqual(redirects, []);
  Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'visible' });
  await act(async () => document.dispatchEvent(new Event('visibilitychange')));
  assert.deepEqual(redirects, ['/login']);
});
it('keeps a refresh-only login available to the existing token refresh flow', async () => {
  await act(async () => root.render(<AppInit />));
  window.localStorage.removeItem('token');
  await act(async () => window.dispatchEvent(new Event('focus')));
  assert.deepEqual(redirects, []);
});
for (const mode of ['no-auth', 'unknown-auth', 'initializing', '/login', '/setup']) {
  it('does not redirect a missing login in ' + mode + ' mode', async () => {
    await act(async () => root.render(<AppInit />));
    clearCredentials();
    if (mode === 'no-auth') auth = false;
    else if (mode === 'unknown-auth') auth = null;
    else if (mode === 'initializing') ready = false;
    else pathname = mode;
    await act(async () => root.render(<AppInit />));
    await act(async () => window.dispatchEvent(new Event('focus')));
    assert.deepEqual(redirects, []);
  });
}
it('removes login check listeners when unmounted', async () => {
  await act(async () => root.render(<AppInit />));
  await act(async () => root.render(null));
  clearCredentials();
  window.dispatchEvent(new Event('focus'));
  document.dispatchEvent(new Event('visibilitychange'));
  assert.deepEqual(redirects, []);
});

it('hands the real OIDC callback credentials to console initialization from empty localStorage', async () => {
  window.localStorage.clear();
  const candidates = [
    resolve(__dirname, '../../../xinference/api/oauth2/advanced/oidc.py'),
    resolve(__dirname, '../../../../third_party/xinference/xinference/api/oauth2/advanced/oidc.py'),
  ];
  const source = readFileSync(candidates.find((path) => existsSync(path))!, 'utf8');
  const html = source.split('    html = f"""')[1].split('"""')[0];
  const script = html
    .split('<script>')[1]
    .split('</script>')[0]
    .replaceAll('{access_token}', 'oidc-access')
    .replaceAll('{refresh_token}', 'oidc-refresh')
    .replaceAll('{session_id}', 'oidc-session')
    .replaceAll('{{', '{')
    .replaceAll('}}', '}');
  const location = { href: '/api/oidc/callback' };
  runInNewContext(script, {
    indexedDB,
    localStorage: window.localStorage,
    document,
    window: { location },
  });
  await new Promise<void>((resolve, reject) => {
    const deadline = Date.now() + 2000;
    const check = () => {
      if (location.href === '/') resolve();
      else if (Date.now() > deadline) reject(new Error('OIDC handoff timed out'));
      else setTimeout(check, 1);
    };
    check();
  });
  assert.equal(location.href, '/');
  assert.equal(window.localStorage.getItem('token'), 'oidc-access');
  assert.equal(window.localStorage.getItem('refresh_token'), 'oidc-refresh');
  assert.equal(window.sessionStorage.getItem('token'), null);
  await act(async () => root.render(<AppInit />));
  assert.deepEqual(redirects, []);
  await act(async () => window.dispatchEvent(new Event('focus')));
  assert.deepEqual(redirects, []);
});

it('finishes no-auth startup when the IndexedDB coordinator fails', async (context) => {
  auth = false;
  Object.defineProperty(window, 'indexedDB', { configurable: true, value: indexedDB });
  context.mock.method(indexedDB, 'open', () => {
    throw new Error('IndexedDB I/O failure');
  });
  globalThis.fetch = async () => new Response(JSON.stringify({ auth: false }));
  await act(async () => root.render(<AppInit />));
  assert.equal(globalLoads, 1);
  assert.equal(window.localStorage.getItem('token'), null);
  assert.equal(window.localStorage.getItem('refresh_token'), null);
  assert.deepEqual(redirects, []);
});

for (const replaced of [false, true]) {
  it(
    'scopes committed-password sign-in recovery to its originating login: replacement=' + replaced,
    async () => {
      pathname = '/login';
      dom.reconfigure({ url: 'http://localhost/login?reauthenticate=session-A' });
      window.localStorage.setItem('xinference_auth_session', replaced ? 'session-B' : 'session-A');
      await act(async () => root.render(<AppInit />));
      assert.deepEqual(pushed, replaced ? ['/'] : []);
      assert.deepEqual(redirects, []);
      assert.equal(globalLoads, replaced ? 1 : 0);
      assert.equal(window.localStorage.getItem('token'), 'access');
      assert.equal(window.localStorage.getItem('refresh_token'), 'refresh');
    }
  );
}
