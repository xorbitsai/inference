/* eslint-disable @typescript-eslint/no-require-imports -- Isolate module realms. */
import assert from 'node:assert/strict';
import { afterEach, beforeEach, it } from 'node:test';
import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { runInNewContext } from 'node:vm';
import axios, { AxiosError, type InternalAxiosRequestConfig } from 'axios';
import { IDBFactory } from 'fake-indexeddb';
import { transformSync } from 'next/dist/build/swc';
// @ts-expect-error -- jsdom has no declarations in this dependency tree.
import { JSDOM } from 'jsdom';

let db: IDBFactory;
let tabs: ReturnType<typeof realm>[];
let adapter: typeof axios.defaults.adapter;
function realm(uncoordinated = false) {
  const dom = new JSDOM('', { url: 'http://cluster.example' });
  if (tabs.length)
    Object.defineProperty(dom.window, 'localStorage', { value: tabs[0].window.localStorage });
  Object.defineProperty(dom.window, 'indexedDB', { value: db });
  const events: string[] = [];
  const cache = new Map<string, unknown>();
  // eslint-disable-next-line @typescript-eslint/no-explicit-any -- Execute isolated module exports.
  const load = (name: string): any => {
    if (cache.has(name)) return cache.get(name);
    const mocks: Record<string, unknown> = {
      axios: require('axios'),
      '@/constants': {
        NO_AUTH: 'no_auth',
        RequestEvents: { UNAUTHORIZED: '401', SERVER_ERROR: '500' },
      },
      '@/lib/utils': { getApiUrl: () => 'http://cluster.example', decodeJwtPayload: () => null },
      '@/lib/event-bus': { eventBus: { emit: (event: string) => events.push(event) } },
      '@/lib/request-manager': { requestManager: { canHandle401: () => true } },
      '@/lib/request-extension-types': { validateRequestErrorExtensions: () => [] },
      '@/lib/request-extensions': { requestErrorExtensions: [] },
    };
    if (name in mocks) return mocks[name];
    const filename = resolve(__dirname, name.replace('@/lib/', '') + '.ts');
    const { code } = transformSync(readFileSync(filename, 'utf8'), {
      filename,
      jsc: { parser: { syntax: 'typescript' }, target: 'es2022' },
      module: { type: 'commonjs' },
    });
    const loadedModule = { exports: {} };
    cache.set(name, loadedModule.exports);
    runInNewContext(code, {
      module: loadedModule,
      exports: loadedModule.exports,
      require: load,
      window: dom.window,
      Event: dom.window.Event,
      setTimeout,
      clearTimeout,
      console,
    });
    if (uncoordinated && name === '@/lib/auth-refresh-lock') {
      const actual = loadedModule.exports as typeof import('./auth-refresh-lock');
      loadedModule.exports = {
        ...actual,
        withAuthRefreshLock: (fn: (held: unknown) => unknown) =>
          fn(Object.assign(async () => true, { owner: 'legacy' })),
        withAuthMutation: (action: (lease: unknown) => unknown) =>
          actual.withAuthMutation(() => action({ owner: 'legacy', expires: Date.now() + 15000 })),
      };
    }
    cache.set(name, loadedModule.exports);
    return loadedModule.exports;
  };
  return {
    window: dom.window,
    load,
    events,
    replace: (name: string, overrides: Record<string, unknown>) =>
      cache.set(name, { ...load(name), ...overrides }),
    close: () => dom.window.close(),
  };
}
function defer<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((yes, no) => {
    resolve = yes;
    reject = no;
  });
  return { promise, resolve, reject };
}
function unauthorized(config: InternalAxiosRequestConfig) {
  return new AxiosError('Unauthorized', 'ERR_BAD_RESPONSE', config, undefined, {
    config,
    data: {},
    status: 401,
    statusText: 'Unauthorized',
    headers: {},
  });
}
function response(config: InternalAxiosRequestConfig, data: unknown) {
  return { config, data, status: 200, statusText: 'OK', headers: {} };
}
async function until(predicate: () => boolean) {
  const deadline = Date.now() + 2000;
  while (!predicate()) {
    assert.ok(Date.now() < deadline, 'timed out waiting for request');
    await new Promise((resolve) => setTimeout(resolve, 1));
  }
}
beforeEach(async () => {
  db = new IDBFactory();
  tabs = [];
  adapter = axios.defaults.adapter;
  tabs.push(realm());
  tabs.push(realm());
  const auth = tabs[0].load('@/lib/auth-storage');
  await auth.setAccessToken('old-access');
  await auth.setRefreshToken('R');
});
afterEach(() => {
  axios.defaults.adapter = adapter;
  tabs.forEach((tab) => tab.close());
});

it('serializes two independent tab realms around one-use refresh rotation on HTTP', async () => {
  const gate = defer<void>();
  let refreshes = 0;
  axios.defaults.adapter = async (config) => {
    if (config.url?.endsWith('/v1/auth/refresh')) {
      refreshes++;
      assert.equal(JSON.parse(config.data).refresh_token, 'R');
      assert.equal(refreshes, 1, 'a one-use token must be submitted only once');
      await gate.promise;
      return response(config, { access_token: 'new-access', refresh_token: 'R1' });
    }
    if (config.headers.Authorization !== 'Bearer new-access') throw unauthorized(config);
    return response(config, { ok: true });
  };
  const a = tabs[0].load('@/lib/request').default.get('/protected');
  const b = tabs[1].load('@/lib/request').default.get('/protected');
  await until(() => refreshes === 1);
  gate.resolve();
  assert.deepEqual(await Promise.all([a, b]), [{ ok: true }, { ok: true }]);
  assert.equal(refreshes, 1);
  assert.equal(tabs[1].window.localStorage.getItem('refresh_token'), 'R1');
  assert.deepEqual(
    tabs.flatMap((tab) => tab.events),
    []
  );
});
it('a delayed losing refresh failure cannot clear the winning generation', async () => {
  // Model an older/uncoordinated client already in flight before this version.
  tabs.forEach((tab) => tab.close());
  tabs = [];
  tabs.push(realm(true));
  tabs.push(realm(true));
  const auth = tabs[0].load('@/lib/auth-storage');
  await auth.setAccessToken('old-access');
  await auth.setRefreshToken('R');
  const winner = defer<void>();
  const loser = defer<void>();
  let refreshes = 0;
  axios.defaults.adapter = async (config) => {
    if (config.url?.endsWith('/v1/auth/refresh')) {
      const n = ++refreshes;
      await (n === 1 ? winner.promise : loser.promise);
      if (n === 2) throw unauthorized(config);
      return response(config, { access_token: 'new-access', refresh_token: 'R1' });
    }
    if (config.headers.Authorization !== 'Bearer new-access') throw unauthorized(config);
    return response(config, { ok: true });
  };
  const a = tabs[0].load('@/lib/request').default.get('/protected');
  const b = tabs[1].load('@/lib/request').default.get('/protected');
  await until(() => refreshes === 2);
  winner.resolve();
  await a;
  loser.resolve();
  await b;
  assert.equal(auth.getAccessToken(), 'new-access');
  assert.equal(auth.getRefreshToken(), 'R1');
  assert.deepEqual(
    tabs.flatMap((tab) => tab.events),
    []
  );
});
for (const action of ['logout', 'replace-account']) {
  it('discards a refresh response delivered after ' + action, async () => {
    const gate = defer<void>();
    let rotated = false;
    axios.defaults.adapter = async (config) => {
      if (config.url?.endsWith('/v1/auth/refresh')) {
        rotated = true;
        await gate.promise;
        return response(config, { access_token: 'resurrected', refresh_token: 'R1' });
      }
      throw unauthorized(config);
    };
    const pending = tabs[0].load('@/lib/request').default.get('/protected');
    const rejected = assert.rejects(pending, (error: unknown) => axios.isCancel(error));
    await until(() => rotated);
    const auth = tabs[1].load('@/lib/auth-storage');
    await auth.removeAuthTokens();
    if (action === 'replace-account') {
      await auth.setAccessToken('other-access');
      await auth.setRefreshToken('other-refresh');
    }
    gate.resolve();
    await rejected;
    assert.equal(auth.getAccessToken(), action === 'logout' ? undefined : 'other-access');
    assert.equal(auth.getRefreshToken(), action === 'logout' ? undefined : 'other-refresh');
    assert.deepEqual(
      tabs.flatMap((tab) => tab.events),
      []
    );
  });
}
it('keeps a replacement login when an old protected request returns 401', async () => {
  const gate = defer<void>();
  let started = false;
  axios.defaults.adapter = async (config) => {
    started = true;
    await gate.promise;
    throw unauthorized(config);
  };
  const pending = tabs[0]
    .load('@/lib/request')
    .default.get('/protected', { skipAuthRefresh: true });
  const rejected = assert.rejects(
    pending,
    (error: unknown) => axios.isAxiosError(error) && error.response?.status === 401
  );
  await until(() => started);
  const auth = tabs[1].load('@/lib/auth-storage');
  await auth.setAccessToken('other-access');
  gate.resolve();
  await rejected;
  assert.equal(auth.getAccessToken(), 'other-access');
  assert.deepEqual(tabs[0].events, []);
});

it('preserves login when the cross-tab coordinator is unavailable', async () => {
  db.open = () => {
    throw new Error('IndexedDB unavailable');
  };
  axios.defaults.adapter = async (config) => {
    throw unauthorized(config);
  };
  await assert.rejects(tabs[0].load('@/lib/request').default.get('/protected'), (error: unknown) =>
    axios.isCancel(error)
  );
  const auth = tabs[0].load('@/lib/auth-storage');
  assert.equal(auth.getAccessToken(), 'old-access');
  assert.equal(auth.getRefreshToken(), 'R');
  assert.deepEqual(tabs[0].events, []);
});
for (const fails of [false, true]) {
  it(
    'discards a late refresh ' + (fails ? 'failure' : 'success') + ' after its lease is replaced',
    async () => {
      const gate = defer<void>();
      let started = false;
      axios.defaults.adapter = async (config) => {
        if (config.url?.endsWith('/v1/auth/refresh')) {
          started = true;
          await gate.promise;
          if (fails) throw unauthorized(config);
          return response(config, { access_token: 'stale', refresh_token: 'stale-refresh' });
        }
        throw unauthorized(config);
      };
      const pending = tabs[0].load('@/lib/request').default.get('/protected');
      const rejected = assert.rejects(pending, (error: unknown) => axios.isCancel(error));
      await until(() => started);
      const connection = await new Promise<IDBDatabase>((resolve, reject) => {
        const request = db.open('xinference-auth-locks', 1);
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
      });
      await new Promise<void>((resolve, reject) => {
        const tx = connection.transaction('locks', 'readwrite');
        tx.objectStore('locks').put({ owner: 'successor', expires: Date.now() + 15000 }, 'refresh');
        tx.oncomplete = () => resolve();
        tx.onabort = () => reject(tx.error);
      });
      gate.resolve();
      await rejected;
      const auth = tabs[0].load('@/lib/auth-storage');
      assert.equal(auth.getAccessToken(), 'old-access');
      assert.equal(auth.getRefreshToken(), 'R');
      const owner = await new Promise<string>((resolve) => {
        const request = connection.transaction('locks').objectStore('locks').get('refresh');
        request.onsuccess = () => resolve(request.result.owner);
      });
      assert.equal(owner, 'successor');
      assert.deepEqual(tabs[0].events, []);
      connection.close();
    }
  );
}

async function oidcLogin(tab: ReturnType<typeof realm>) {
  const candidates = [
    resolve(__dirname, '../../../xinference/api/oauth2/advanced/oidc.py'),
    resolve(__dirname, '../../../../third_party/xinference/xinference/api/oauth2/advanced/oidc.py'),
  ];
  const source = readFileSync(candidates.find((path) => existsSync(path))!, 'utf8');
  const script = source
    .split('    html = f"""')[1]
    .split('"""')[0]
    .split('<script>')[1]
    .split('</script>')[0]
    .replaceAll('{access_token}', 'oidc-access')
    .replaceAll('{refresh_token}', 'oidc-refresh')
    .replaceAll('{session_id}', 'oidc-session')
    .replaceAll('{password_change_required}', 'false')
    .replaceAll('{{', '{')
    .replaceAll('}}', '}');
  const location = { href: '/callback' };
  runInNewContext(script, {
    indexedDB: db,
    localStorage: tab.window.localStorage,
    document: tab.window.document,
    window: { location },
  });
  await until(() => location.href === '/');
}
for (const action of ['logout', 'password-login', 'oidc-login']) {
  it(
    'serializes ' + action + ' started after refresh validation but before its first write',
    async () => {
      axios.defaults.adapter = async (config) => {
        if (config.url?.endsWith('/v1/auth/refresh'))
          return response(config, { access_token: 'new-access', refresh_token: 'R1' });
        if (config.headers.Authorization === 'Bearer old-access') throw unauthorized(config);
        return response(config, { ok: true });
      };
      const prototype = Object.getPrototypeOf(tabs[0].window.localStorage);
      const original = prototype.setItem;
      let competing: Promise<unknown> | undefined;
      prototype.setItem = function (this: Storage, key: string, value: string) {
        if (key === 'refresh_token' && value === 'R1' && !competing) {
          const auth = tabs[1].load('@/lib/auth-storage');
          competing =
            action === 'logout'
              ? auth.removeAuthTokens()
              : action === 'password-login'
                ? auth.setAuthTokens('other-access', 'other-refresh')
                : oidcLogin(tabs[1]);
        }
        return original.call(this, key, value);
      };
      try {
        const pending = tabs[0]
          .load('@/lib/request')
          .default.get('/protected')
          .catch(() => undefined);
        await until(() => Boolean(competing));
        await competing;
        await pending;
        const auth = tabs[0].load('@/lib/auth-storage');
        assert.equal(
          auth.getAccessToken(),
          action === 'logout'
            ? undefined
            : action === 'password-login'
              ? 'other-access'
              : 'oidc-access'
        );
        assert.equal(
          auth.getRefreshToken(),
          action === 'logout'
            ? undefined
            : action === 'password-login'
              ? 'other-refresh'
              : 'oidc-refresh'
        );
      } finally {
        prototype.setItem = original;
      }
    }
  );
}
it('validates a queued 401 cleanup inside the same mutation boundary as a new login', async () => {
  const auth = tabs[0].load('@/lib/auth-storage');
  const expected = auth.getAuthSnapshot();
  await tabs[1].load('@/lib/auth-storage').setAuthTokens('other-access', 'other-refresh');
  assert.equal(await auth.removeAuthTokens(expected), undefined);
  assert.equal(auth.getAccessToken(), 'other-access');
  assert.equal(auth.getRefreshToken(), 'other-refresh');
});

async function changeLease(
  change: (lease: { owner: string; expires: number }) => { owner: string; expires: number }
) {
  const connection = await new Promise<IDBDatabase>((resolve, reject) => {
    const opening = db.open('xinference-auth-locks', 1);
    opening.onsuccess = () => resolve(opening.result);
    opening.onerror = () => reject(opening.error);
  });
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = connection.transaction('locks', 'readwrite');
      const store = tx.objectStore('locks');
      const request = store.get('refresh');
      request.onsuccess = () => store.put(change(request.result), 'refresh');
      tx.oncomplete = () => resolve();
      tx.onabort = () => reject(tx.error);
    });
  } finally {
    connection.close();
  }
}
for (const successor of [false, true]) {
  it(
    'recovers a suspended refresh only while its owner remains unchanged: successor=' + successor,
    async () => {
      const auth = tabs[0].load('@/lib/auth-storage');
      const publish = auth.publishRefreshedTokens;
      tabs[0].replace('@/lib/auth-storage', {
        publishRefreshedTokens: async (...args: unknown[]) => {
          // Suspend a second time between the preliminary renewal and final publication.
          await changeLease((lease) => ({
            owner: successor ? 'successor' : lease.owner,
            expires: 0,
          }));
          return publish(...args);
        },
      });
      let refreshes = 0;
      axios.defaults.adapter = async (config) => {
        if (config.url?.endsWith('/v1/auth/refresh')) {
          refreshes++;
          // The server consumed R; suspend before the first ownership check.
          await changeLease((lease) => ({ ...lease, expires: 0 }));
          return response(config, { access_token: 'new-access', refresh_token: 'R1' });
        }
        if (config.headers.Authorization !== 'Bearer new-access') throw unauthorized(config);
        return response(config, { ok: true });
      };
      const pending = tabs[0].load('@/lib/request').default.get('/protected');
      if (successor) await assert.rejects(pending, axios.isCancel);
      else assert.deepEqual(await pending, { ok: true });
      assert.equal(refreshes, 1);
      assert.equal(auth.getRefreshToken(), successor ? 'R' : 'R1');
      assert.deepEqual(tabs[0].events, []);
    }
  );
}

for (const keyAtLogout of ['refresh_token', 'token']) {
  it(
    'fences emergency deletion between refresh validation and its ' + keyAtLogout + ' write',
    async () => {
      const auth = tabs[0].load('@/lib/auth-storage');
      const expected = auth.getAuthSnapshot();
      const lock = tabs[0].load('@/lib/auth-refresh-lock');
      const prototype = Object.getPrototypeOf(tabs[0].window.localStorage);
      const original = prototype.setItem;
      let deleted = false;
      prototype.setItem = function (this: Storage, key: string, value: string) {
        if (key === keyAtLogout && (value === 'R1' || value === 'new-access')) {
          // Synchronous deletion represents a different realm's emergency logout
          // interleaving while this realm holds the healthy DB transaction.
          deleted = true;
          tabs[1].window.localStorage.removeItem('xinference_auth_session');
          tabs[1].window.localStorage.removeItem('token');
          tabs[1].window.localStorage.removeItem('refresh_token');
        }
        return original.call(this, key, value);
      };
      try {
        const published = await lock.withAuthRefreshLock(async (owns: { owner: string }) =>
          auth.publishRefreshedTokens(expected, 'new-access', 'R1', owns.owner)
        );
        assert.equal(deleted, true);
        assert.equal(published, false);
        assert.equal(auth.getAccessToken(), undefined);
        assert.equal(auth.getRefreshToken(), undefined);
        assert.equal(auth.getAuthSnapshot().session, undefined);
      } finally {
        prototype.setItem = original;
      }
    }
  );
}

it('rejects an orphaned credential pair before consuming its refresh token', async () => {
  tabs[0].window.localStorage.removeItem('xinference_auth_session');
  let refreshes = 0;
  axios.defaults.adapter = async (config) => {
    if (config.url?.endsWith('/v1/auth/refresh')) refreshes++;
    throw unauthorized(config);
  };
  await assert.rejects(tabs[0].load('@/lib/request').default.get('/protected'));
  assert.equal(refreshes, 0);
  assert.deepEqual(tabs[0].events, ['401']);
});

for (const failure of ['network', 'timeout', 429, 500, 503, 400, 401] as const) {
  it('distinguishes retryable refresh failure from an invalid login: ' + failure, async () => {
    let recovered = false,
      refreshes = 0;
    axios.defaults.adapter = async (config) => {
      if (config.url?.endsWith('/v1/auth/refresh')) {
        refreshes++;
        if (!recovered) {
          if (typeof failure === 'string')
            throw new AxiosError(
              failure,
              failure === 'timeout' ? 'ECONNABORTED' : 'ERR_NETWORK',
              config
            );
          throw new AxiosError('refresh failed', 'ERR_BAD_RESPONSE', config, undefined, {
            config,
            data: {},
            status: failure,
            statusText: 'Refresh failed',
            headers: {},
          });
        }
        return response(config, { access_token: 'recovered-access', refresh_token: 'R1' });
      }
      if (config.headers.Authorization !== 'Bearer recovered-access') throw unauthorized(config);
      return response(config, { ok: true });
    };
    const auth = tabs[0].load('@/lib/auth-storage');
    const before = auth.getAuthSnapshot();
    await assert.rejects(tabs[0].load('@/lib/request').default.get('/protected'));
    const invalid = failure === 400 || failure === 401;
    assert.equal(tabs[0].events.includes('401'), invalid);
    if (!invalid) {
      assert.deepEqual(auth.getAuthSnapshot(), before);
      assert.equal(tabs[1].load('@/lib/auth-storage').getRefreshToken(), 'R');
      recovered = true;
      assert.deepEqual(await tabs[1].load('@/lib/request').default.get('/protected'), { ok: true });
      assert.equal(refreshes, 2);
      assert.equal(auth.getRefreshToken(), 'R1');
      assert.equal(tabs[1].events.includes('401'), false);
    }
  });
}
for (const replaced of [false, true]) {
  it(
    'scopes authoritative password-required 403 recovery to the request login: replacement=' +
      replaced,
    async () => {
      const auth = tabs[0].load('@/lib/auth-storage');
      axios.defaults.adapter = async (config) => {
        if (replaced)
          await tabs[1].load('@/lib/auth-storage').setAuthTokens('account-B', 'refresh-B');
        throw new AxiosError('password required', 'ERR_BAD_RESPONSE', config, undefined, {
          config,
          status: 403,
          statusText: 'Forbidden',
          headers: {},
          data: { detail: 'Password change required before using this account.' },
        });
      };
      await assert.rejects(tabs[0].load('@/lib/request').default.get('/protected'));
      assert.equal(auth.isPasswordChangeRequired(), !replaced);
      if (replaced) assert.equal(auth.getAccessToken(), 'account-B');
      assert.equal(tabs[0].events.includes('401'), false);
    }
  );
}
it('keeps a pending password change attached to its login through a real refresh', async () => {
  const auth = tabs[0].load('@/lib/auth-storage');
  await auth.setAuthTokens('old-access', 'R', true);
  const owner = auth.getAuthSnapshot().session;
  axios.defaults.adapter = async (config) => {
    if (config.url?.endsWith('/v1/auth/refresh'))
      return response(config, { access_token: 'new-access', refresh_token: 'R1' });
    if (config.headers.Authorization !== 'Bearer new-access') throw unauthorized(config);
    return response(config, { ok: true });
  };
  await tabs[0].load('@/lib/request').default.get('/protected');
  assert.equal(auth.getAuthSnapshot().session, owner);
  assert.equal(tabs[1].load('@/lib/auth-storage').isPasswordChangeRequired(), true);
  await tabs[1].load('@/lib/auth-storage').setAuthTokens('B', 'refresh-B');
  assert.equal(auth.isPasswordChangeRequired(), false);
});
