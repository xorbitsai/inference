/* eslint-disable @typescript-eslint/no-require-imports -- Initialize browser globals before UI modules. */
import assert from 'node:assert/strict';
import { indexedDB } from 'fake-indexeddb';
import { afterEach, beforeEach, it, mock } from 'node:test';
import React, { act } from 'react';
import axios, { AxiosError } from 'axios';
import type { AxiosRequestConfig } from 'axios';
// @ts-expect-error -- jsdom has no declarations in this dependency tree.
import { JSDOM } from 'jsdom';
import type { Root } from 'react-dom/client';
import type { RequestErrorExtension, RequestErrorEvent } from '@/lib/request-extension-types';
import type { Locale } from '@/types/common';

const dom = new JSDOM('<!doctype html><html><body></body></html>', { url: 'http://localhost' });
Object.assign(globalThis, {
  window: dom.window,
  Event: dom.window.Event,
  document: dom.window.document,
  localStorage: dom.window.localStorage,
  sessionStorage: dom.window.sessionStorage,
  IS_REACT_ACT_ENVIRONMENT: true,
});
// Cross-tab lease behavior is covered in auth-refresh.integration.test.ts.
// Keep these UI/timeout tests independent of IndexedDB task scheduling.
require('@/lib/auth-refresh-lock');
require.cache[require.resolve('@/lib/auth-refresh-lock')]!.exports = {
  withAuthRefreshLock: (action: (held: () => Promise<boolean>) => Promise<unknown>) =>
    action(Object.assign(async () => true, { owner: 'test' })),
  withAuthMutation: (action: (lease: { owner: string; expires: number }) => unknown) =>
    Promise.resolve(action({ owner: 'test', expires: Date.now() + 15000 })),
};
Object.defineProperty(window, 'indexedDB', { configurable: true, value: indexedDB });
Object.defineProperty(globalThis, 'navigator', { configurable: true, value: dom.window.navigator });

let responseHeaders: Record<string, string>;
let responseBlob: Blob | undefined;
let detail: unknown;
let responseStatus = 429;
axios.defaults.adapter = async (config) => {
  throw new AxiosError(
    `Request failed with status code ${responseStatus}`,
    'ERR_BAD_RESPONSE',
    config,
    undefined,
    {
      config,
      data: responseBlob ?? { detail },
      status: responseStatus,
      statusText: 'Too Many Requests',
      headers: responseHeaders,
    }
  );
};
let navigations: string[];
const router = { replace: (url: string) => navigations.push(url) };
require('next/navigation');
require.cache[require.resolve('next/navigation')]!.exports = { useRouter: () => router };
const { createRoot } = require('react-dom/client') as typeof import('react-dom/client');
const { toast } = require('sonner') as typeof import('sonner');
const { I18nProvider } =
  require('@/contexts/i18n-context') as typeof import('@/contexts/i18n-context');
const RequestProvider = require('@/contexts/request-context')
  .default as typeof import('@/contexts/request-context').default;
const { RequestExtensionHandlers } =
  require('@/contexts/request-context') as typeof import('@/contexts/request-context');
const { requestManager } = require('./request-manager') as typeof import('./request-manager');
const { validateRequestErrorExtensions } =
  require('./request-extension-types') as typeof import('./request-extension-types');
const extensions = (require('./request-extensions') as typeof import('./request-extensions'))
  .requestErrorExtensions as RequestErrorExtension[];
let received: RequestErrorEvent | null = null;
function Handler({ event }: { event: RequestErrorEvent | null }) {
  received = event;
  return event ? <button onClick={event.release}>release extension</button> : null;
}
function register(statuses = [503], event = 'extension:test:unavailable', handler = Handler) {
  extensions.push({ statuses, event, Handler: handler });
}
const { default: request, refreshAccessTokenIfExpiring } =
  require('./request') as typeof import('./request');
let notifications: { message: unknown; options: unknown }[];
let root: Root;
let host: HTMLDivElement;

beforeEach((context) => {
  (context as import('node:test').TestContext).mock.timers.enable({ apis: ['setTimeout'] });
  extensions.length = 0;
  received = null;
  responseStatus = 429;
  responseBlob = undefined;
  requestManager.reset401();
  requestManager.reset403();
  responseHeaders = { 'x-xinference-error-code': 'ip_banned', 'retry-after': '120' };
  detail = 'Too many failed attempts. IP temporarily banned.';
  notifications = [];
  navigations = [];
  localStorage.clear();
  sessionStorage.clear();
  window.localStorage.clear();
  mock.method(toast, 'error', (message: unknown, options: unknown) => {
    notifications.push({ message, options });
    return 'test-toast';
  });
  host = document.body.appendChild(document.createElement('div'));
  root = createRoot(host);
});

afterEach(async () => {
  await act(async () => root.unmount());
  host.remove();
  mock.restoreAll();
});

async function render(locale: Locale = 'zh') {
  localStorage.setItem('app_locale', locale);
  await act(async () => {
    root.render(
      <I18nProvider initialLocale={locale}>
        <RequestProvider>
          <RequestExtensionHandlers />
          app
        </RequestProvider>
      </I18nProvider>
    );
  });
}

it('delivers successful response headers once while returning only the response body', async () => {
  const data = { choices: [] };
  const headers = { 'x-xinference-router-backend': 'external:fast', 'x-request-id': 'test-id' };
  const received: string[] = [];
  const result = await request.post(
    '/v1/chat/completions',
    {},
    {
      adapter: async (config) => ({ config, data, headers, status: 200, statusText: 'OK' }),
      onResponseHeaders(response) {
        assert.equal(response['x-request-id'], 'test-id');
        received.push(response['x-xinference-router-backend']);
      },
    }
  );
  assert.deepEqual(received, ['external:fast']);
  assert.deepEqual(result, data);
});

it('explains an IP ban in Chinese with recovery steps and remaining time', async () => {
  await render();
  await assert.rejects(request.get('/v1/models'));
  assert.equal(notifications.length, 1);
  assert.match(String(notifications[0].message), /IP.*临时封禁/);
  assert.match(String(notifications[0].message), /系统管理 → 安全设置/);
  assert.match(String(notifications[0].message), /120 秒/);
  assert.deepEqual(notifications[0].options, { id: 'auth-ban-ip' });
  assert.deepEqual(navigations, []);
});

it('distinguishes a key ban from an IP ban', async () => {
  await render();
  responseHeaders['x-xinference-error-code'] = 'key_banned';
  detail = 'Too many failed attempts for this key.';
  await assert.rejects(request.get('/v1/models'));
  assert.match(String(notifications[0].message), /API Key 在此 IP 下被临时封禁/);
  assert.deepEqual(notifications[0].options, { id: 'auth-ban-key' });
});

it('keeps an unrelated model rate limit as a regular 429 error', async () => {
  await render();
  responseHeaders = {};
  detail = 'Rate limit reached for the model';
  await assert.rejects(request.get('/v1/models'));
  assert.equal(notifications[0].message, 'Server error: 429 - Rate limit reached for the model');
});

it('recognizes legacy ban messages without inventing a remaining time', async () => {
  await render();
  responseHeaders = {};
  await assert.rejects(request.get('/v1/models'));
  assert.match(String(notifications[0].message), /临时封禁/);
  assert.doesNotMatch(String(notifications[0].message), /秒后/);
});

it('honors suppressed and request-specific error handling', async () => {
  await render();
  await assert.rejects(request.get('/v1/models', { suppressGlobalError: true }));
  assert.equal(notifications.length, 0);
  await assert.rejects(request.get('/v1/models', { errorMessages: { 429: 'Custom message' } }));
  assert.equal(notifications[0].message, 'Server error: 429 - Custom message');
});

it('reports the API detail when a mesh request receives a JSON error as a Blob', async () => {
  await render();
  responseStatus = 400;
  responseHeaders = { 'content-type': 'application/json' };
  detail = 'Invalid mesh reference image';
  responseBlob = new Blob([JSON.stringify({ detail })], { type: 'application/json' });

  await assert.rejects(
    request.post('/v1/meshes/generations', undefined, { responseType: 'blob' }),
    (error) =>
      axios.isAxiosError(error) &&
      error.response?.status === 400 &&
      error.response.data?.detail === detail
  );

  assert.equal(notifications.length, 1);
  assert.equal(notifications[0].message, `Server error: 400 - ${detail}`);
});

it('keeps the original HTTP error when a Blob does not contain valid JSON', async () => {
  await render();
  responseStatus = 502;
  responseHeaders = {};
  for (const [body, type] of [
    ['{', 'application/json'],
    ['{"detail":"Not a JSON response"}', 'text/plain'],
  ]) {
    responseBlob = new Blob([body], { type });
    await assert.rejects(
      request.get('/v1/models', { responseType: 'blob' }),
      (error) => axios.isAxiosError(error) && error.response?.data === responseBlob
    );
  }
  assert.deepEqual(
    notifications.map(({ message }) => message),
    [
      'Server error: 502 - Request failed with status code 502',
      'Server error: 502 - Request failed with status code 502',
    ]
  );
});

for (const [locale, expected] of [
  ['en', /temporarily blocked/],
  ['zh-TW', /暫時封鎖/],
  ['ja', /一時的にブロック/],
  ['ko', /일시적으로 차단/],
] as const) {
  it(`uses the selected ${locale} locale`, async () => {
    await render(locale);
    await assert.rejects(request.get('/v1/models'));
    assert.match(String(notifications[0].message), expected);
    assert.match(String(notifications[0].message), /120/);
  });
}

it('dispatches one extension event, honors suppression and releases on close/unmount', async () => {
  register();
  responseStatus = 503;
  await render();
  await act(async () => {
    await assert.rejects(request.get('/models', { suppressGlobalError: true }));
  });
  assert.equal(received, null);
  await act(async () => {
    await Promise.all([
      assert.rejects(request.get('/models')),
      assert.rejects(request.get('/models')),
    ]);
  });
  const first = received!;
  assert.equal(first.status, 503);
  assert.equal(notifications.length, 0);
  await act(async () => {
    await assert.rejects(request.get('/models'));
  });
  assert.equal(received, first);
  await act(async () => first.release());
  assert.equal(received, null);
  await act(async () => {
    await assert.rejects(request.get('/models'));
  });
  assert.notEqual(received, first);
  await act(async () => root.render(<div>app</div>));
  const release = requestManager.acquireErrorLock('extension:test:unavailable');
  assert.ok(release);
  release();
});
it('preserves ban notifications and authentication handling over extensions', async () => {
  register([401, 403, 429]);
  await render();
  await assert.rejects(request.get('/models'));
  assert.equal(received, null);
  assert.deepEqual(notifications[0].options, { id: 'auth-ban-ip' });
  responseStatus = 401;
  window.localStorage.setItem('token', 'expired');
  window.localStorage.setItem('refresh_token', 'expired-refresh');
  await assert.rejects(request.get('/models', { skipAuthRefresh: true }));
  assert.deepEqual(navigations, ['/login']);
  assert.equal(window.localStorage.getItem('token'), null);
  assert.equal(window.localStorage.getItem('refresh_token'), null);
  assert.equal(received, null);
  responseStatus = 403;
  await assert.rejects(request.get('/models'));
  assert.equal(notifications.at(-1)?.message, 'Server error: 403 No auth');
  assert.equal(received, null);
});

it('bounds a shared token refresh and permits another attempt after timeout', async (context) => {
  const payload = Buffer.from(JSON.stringify({ exp: Math.floor(Date.now() / 1000) + 60 })).toString(
    'base64url'
  );
  window.localStorage.setItem('token', `header.${payload}.signature`);
  window.localStorage.setItem('refresh_token', 'refresh-token');
  window.localStorage.setItem('xinference_auth_session', 'test-session');
  let attempts = 0;
  const refresh = context.mock.method(
    axios,
    'post',
    async (_url: string, _data: unknown, config?: AxiosRequestConfig) => {
      if (++attempts === 1) {
        await new Promise((_, reject) => {
          setTimeout(
            () => reject(new AxiosError('Refresh timed out', 'ECONNABORTED')),
            config?.timeout
          );
        });
      }
      return { data: { access_token: 'new-access-token' } };
    }
  );

  const pending = Promise.all([
    assert.rejects(refreshAccessTokenIfExpiring(120_000), { code: 'ECONNABORTED' }),
    assert.rejects(refreshAccessTokenIfExpiring(120_000), { code: 'ECONNABORTED' }),
  ]);
  assert.equal(refresh.mock.callCount(), 1);
  context.mock.timers.tick(10_000);
  await pending;
  assert.equal(refresh.mock.calls[0].arguments[2]?.timeout, 10_000);

  await refreshAccessTokenIfExpiring(120_000);
  assert.equal(refresh.mock.callCount(), 2);
  assert.equal(window.localStorage.getItem('token'), 'new-access-token');
});

it('allows ordinary 429 extensions after ban detection', async () => {
  register([429]);
  responseHeaders = {};
  detail = 'Model rate limit';
  await render();
  await act(async () => {
    await assert.rejects(request.get('/models'));
  });
  assert.equal(received!.message, 'Model rate limit');
  assert.equal(notifications.length, 0);
});
it('expires abandoned locks without allowing stale releases to unlock a new owner', (context) => {
  const first = requestManager.acquireErrorLock('extension:test:lock')!;
  assert.equal(requestManager.acquireErrorLock('extension:test:lock'), null);
  context.mock.timers.tick(30_000);
  const second = requestManager.acquireErrorLock('extension:test:lock');
  assert.ok(second);
  first();
  assert.equal(requestManager.acquireErrorLock('extension:test:lock'), null);
  second();
});
it('recovers from errors emitted before subscription and toast-only handlers', async (context) => {
  register();
  responseStatus = 503;
  await assert.rejects(request.get('/models'));
  context.mock.timers.tick(30_000);
  await render();
  await act(async () => {
    await assert.rejects(request.get('/models'));
  });
  const first = received;
  await act(async () => context.mock.timers.tick(30_000));
  await act(async () => {
    await assert.rejects(request.get('/models'));
  });
  assert.notEqual(received, first);
});
it('rejects duplicate and non-namespaced events including built-in names', () => {
  register();
  assert.equal(validateRequestErrorExtensions(extensions), extensions);
  register();
  assert.throws(() => validateRequestErrorExtensions(extensions), /Duplicate/);
  extensions.pop();
  extensions[0].event = 'SERVER_ERROR';
  assert.throws(() => validateRequestErrorExtensions(extensions), /Invalid/);
});
it('isolates a throwing extension and releases its active lock', async () => {
  register([503], 'extension:test:broken', ({ event }) => {
    if (event) throw new Error('broken handler');
    return null;
  });
  mock.method(console, 'error', () => {});
  responseStatus = 503;
  await render();
  await act(async () => {
    await assert.rejects(request.get('/models'));
  });
  assert.match(host.textContent!, /app/);
  const release = requestManager.acquireErrorLock('extension:test:broken');
  assert.ok(release);
  release();
});

for (const [name, validation] of [
  [
    'validation array',
    [{ type: 'missing', loc: ['body', 'model'], msg: 'Field required', input: {} }],
  ],
  ['detail object', { code: 'invalid_model', message: 'Invalid model' }],
  ['numeric detail', 42],
] as const) {
  it(
    'renders a string for ' + name + ' and keeps the handler available for a later event',
    async () => {
      register([422, 503], 'extension:test:displayable', ({ event }) => {
        received = event;
        return event ? <button onClick={event.release}>{event.message}</button> : null;
      });
      responseStatus = 422;
      responseHeaders = {};
      detail = validation;
      await render();
      let originalError: unknown;
      await act(async () => {
        await assert.rejects(request.get('/models'), (error: unknown) => {
          originalError = error;
          return true;
        });
      });
      assert.equal(typeof received!.message, 'string');
      assert.equal(host.querySelector('button')?.textContent, JSON.stringify(validation));
      assert.equal(received!.error, originalError);
      assert.deepEqual(received!.error.response?.data, { detail: validation });
      await act(async () => host.querySelector<HTMLButtonElement>('button')!.click());
      responseStatus = 503;
      detail = 'Service temporarily unavailable';
      await act(async () => {
        await assert.rejects(request.get('/models'));
      });
      assert.equal(host.querySelector('button')?.textContent, detail);
      assert.equal(received!.status, 503);
      assert.equal(notifications.length, 0);
    }
  );
}

for (const method of ['get', 'post', 'put', 'patch', 'delete'] as const) {
  for (const replaced of [false, true]) {
    it(
      'captures invocation session before queued interceptor: ' +
        method +
        ' / replacement=' +
        replaced,
      async () => {
        window.localStorage.setItem('token', 'access-A');
        window.localStorage.setItem('xinference_auth_session', 'session-A');
        const sent: unknown[] = [];
        const config: import('axios').AxiosRequestConfig = {
          adapter: async (config) => {
            sent.push(config.headers.Authorization);
            return { config, data: {}, status: 200, statusText: 'OK', headers: {} };
          },
        };
        const result =
          method === 'get' || method === 'delete'
            ? request[method]('/v1/private', config)
            : request[method]('/v1/private', {}, config);
        window.localStorage.setItem('token', replaced ? 'access-B' : 'access-A-rotated');
        if (replaced) window.localStorage.setItem('xinference_auth_session', 'session-B');
        if (replaced) await assert.rejects(result, (error) => axios.isCancel(error));
        else await result;
        assert.deepEqual(sent, replaced ? [] : ['Bearer access-A-rotated']);
      }
    );
  }
}

it('also fences the invocation actor while another tab is publishing a credential pair', async () => {
  const token = (id: number) =>
    'header.' + Buffer.from(JSON.stringify({ user_id: id })).toString('base64url') + '.signature';
  window.localStorage.setItem('token', token(1));
  window.localStorage.setItem('xinference_auth_session', 'session-marker-not-yet-replaced');
  let dispatched = false;
  const result = request.put(
    '/v1/user/me',
    {},
    {
      adapter: async (config) => {
        dispatched = true;
        return { config, data: {}, status: 200, statusText: 'OK', headers: {} };
      },
    }
  );
  window.localStorage.setItem('token', token(2));
  await assert.rejects(result, (error) => axios.isCancel(error));
  assert.equal(dispatched, false);
});

it('keeps storage read failures as promise rejections at the invocation boundary', async (context) => {
  context.mock.method(Object.getPrototypeOf(window.localStorage), 'getItem', () => {
    throw new Error('Storage unavailable');
  });
  for (const method of ['get', 'post', 'put', 'patch', 'delete'] as const) {
    let result!: Promise<unknown>;
    assert.doesNotThrow(() => {
      result = request[method]('/v1/private');
    });
    await assert.rejects(result, /Storage unavailable/);
  }
});

it('still sends explicit revocation of the old refresh token after another login publishes', async () => {
  const revoked: string[] = [];
  const result = request.post(
    '/v1/auth/logout',
    { refresh_token: 'old-refresh-A' },
    {
      adapter: async (config) => {
        revoked.push(JSON.parse(config.data).refresh_token);
        return { config, data: {}, status: 200, statusText: 'OK', headers: {} };
      },
    }
  );
  window.localStorage.setItem('token', 'access-B');
  window.localStorage.setItem('xinference_auth_session', 'session-B');
  await result;
  assert.deepEqual(revoked, ['old-refresh-A']);
  assert.equal(window.localStorage.getItem('token'), 'access-B');
});
