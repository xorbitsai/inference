/* eslint-disable @typescript-eslint/no-require-imports -- Load storage after jsdom. */
import assert from 'node:assert/strict';
import { indexedDB, IDBObjectStore } from 'fake-indexeddb';
import { it } from 'node:test';
// @ts-expect-error -- jsdom has no declarations in this dependency tree.
import { JSDOM } from 'jsdom';
const dom = new JSDOM('', { url: 'http://localhost' });
Object.assign(globalThis, { window: dom.window, Event: dom.window.Event });
Object.defineProperty(window, 'indexedDB', { configurable: true, value: indexedDB });
const { getAccessToken, getRefreshToken, setAccessToken, setRefreshToken, removeAuthTokens } =
  require('./auth-storage') as typeof import('./auth-storage');

it('shares access and refresh credentials with a new tab that has an empty session', async () => {
  await setAccessToken('access');
  await setRefreshToken('refresh');
  const secondTab = new JSDOM('', { url: 'http://localhost' });
  Object.defineProperty(secondTab.window, 'indexedDB', { value: indexedDB });
  Object.defineProperty(secondTab.window, 'localStorage', { value: dom.window.localStorage });
  Object.assign(globalThis, { window: secondTab.window });
  try {
    assert.equal(secondTab.window.sessionStorage.length, 0);
    assert.equal(getAccessToken(), 'access');
    assert.equal(getRefreshToken(), 'refresh');
    await removeAuthTokens();
    assert.equal(dom.window.localStorage.getItem('token'), null);
    assert.equal(dom.window.localStorage.getItem('refresh_token'), null);
  } finally {
    Object.assign(globalThis, { window: dom.window });
    secondTab.window.close();
  }
});

it('does not resurrect an old tab session after shared logout', async () => {
  window.sessionStorage.setItem('token', 'old-access');
  window.sessionStorage.setItem('refresh_token', 'old-refresh');
  await removeAuthTokens();
  assert.equal(getAccessToken(), undefined);
  assert.equal(getRefreshToken(), undefined);
  window.sessionStorage.clear();
});

it('deletes credentials and completes logout when marker writes would exceed storage quota', async (context) => {
  await setAccessToken('valid-access');
  await setRefreshToken('valid-refresh');
  const prototype = Object.getPrototypeOf(window.localStorage);
  const original = prototype.setItem;
  const writes = context.mock.method(
    prototype,
    'setItem',
    function (this: Storage, key: string, value: string) {
      if (key === 'xinference_auth_session')
        throw new dom.window.DOMException('Storage full', 'QuotaExceededError');
      return original.call(this, key, value);
    }
  );
  let changes = 0;
  const changed = () => changes++;
  window.addEventListener('xinference-auth-change', changed);
  try {
    const removed = await removeAuthTokens();
    assert.equal(removed?.refreshToken, 'valid-refresh');
    assert.equal(getAccessToken(), undefined);
    assert.equal(getRefreshToken(), undefined);
    assert.equal(window.localStorage.getItem('xinference_auth_session'), null);
    assert.equal(changes, 1);
    assert.equal(writes.mock.callCount(), 0);
  } finally {
    window.removeEventListener('xinference-auth-change', changed);
  }
});

for (const failure of ['open', 'read']) {
  it(
    'completes explicit logout but keeps conditional cleanup fenced on DB ' + failure + ' failure',
    async (context) => {
      const auth = require('./auth-storage') as typeof import('./auth-storage');
      await auth.setAuthTokens('access', 'refresh');
      const expected = auth.getAuthSnapshot();
      const fail = () => {
        throw new Error('IndexedDB I/O failure');
      };
      if (failure === 'open') context.mock.method(indexedDB, 'open', fail);
      else context.mock.method(IDBObjectStore.prototype, 'get', fail);
      await assert.rejects(auth.removeAuthTokens(expected), /I\/O failure/);
      await assert.rejects(
        auth.removeAuthTokens({ session: expected.session }, 'session'),
        /I\/O failure/
      );
      assert.equal(auth.getAccessToken(), 'access');
      const removed = await auth.removeAuthTokens();
      assert.equal(removed?.refreshToken, 'refresh');
      assert.equal(auth.getAccessToken(), undefined);
      assert.equal(auth.getRefreshToken(), undefined);
      assert.equal(window.localStorage.getItem('xinference_auth_session'), null);
    }
  );
}

it('cleans a password-change login after rotation without relaxing ordinary 401 cleanup', async () => {
  const auth = require('./auth-storage') as typeof import('./auth-storage');
  await auth.setAuthTokens('access-A', 'refresh-A');
  const before = auth.getAuthSnapshot();
  window.localStorage.setItem('token', 'rotated-access-A');
  window.localStorage.setItem('refresh_token', 'rotated-refresh-A');
  assert.equal(await auth.removeAuthTokens(before), undefined);
  assert.equal(auth.getAccessToken(), 'rotated-access-A');
  assert.ok(await auth.removeAuthTokens({ session: before.session }, 'session'));
  assert.equal(auth.getAccessToken(), undefined);
  assert.equal(auth.getRefreshToken(), undefined);
});
it('rejects password completion after a fresh login even when token values are identical', async () => {
  const auth = require('./auth-storage') as typeof import('./auth-storage');
  await auth.setAuthTokens('access', 'refresh');
  const before = auth.getAuthSnapshot();
  await auth.setAuthTokens('access', 'refresh');
  const current = auth.getAuthSnapshot();
  assert.notEqual(current.session, before.session);
  assert.equal(await auth.removeAuthTokens({ session: before.session }, 'session'), undefined);
  assert.deepEqual(auth.getAuthSnapshot(), current);
});

it('serializes concurrent no-auth startup without replacing an installed anonymous generation', async () => {
  const auth = require('./auth-storage') as typeof import('./auth-storage');
  await auth.removeAuthTokens();
  await Promise.all([auth.setNoAuthToken(), auth.setNoAuthToken()]);
  const owner = auth.getAuthSnapshot().session;
  assert.ok(owner);
  await auth.setNoAuthToken();
  assert.equal(auth.getAuthSnapshot().session, owner);
  assert.equal(auth.getRefreshToken(), undefined);
});
it('fences authenticated credentials and inconsistent anonymous refresh tokens when entering no-auth mode', async () => {
  const auth = require('./auth-storage') as typeof import('./auth-storage');
  const { NO_AUTH } = require('@/constants') as typeof import('@/constants');
  for (const token of ['authenticated-A', NO_AUTH]) {
    await auth.setAuthTokens(token, 'refresh-A');
    const previous = auth.getAuthSnapshot();
    await auth.setNoAuthToken();
    assert.notEqual(auth.getAuthSnapshot().session, previous.session);
    assert.equal(auth.getAccessToken(), NO_AUTH);
    assert.equal(auth.getRefreshToken(), undefined);
    assert.equal(
      await auth.publishRefreshedTokens(previous, 'late-A', 'late-refresh', 'stale-owner'),
      false
    );
  }
});
it('preserves an existing anonymous generation when the auxiliary coordinator fails', async (context) => {
  const auth = require('./auth-storage') as typeof import('./auth-storage');
  await auth.setNoAuthToken();
  const owner = auth.getAuthSnapshot().session;
  context.mock.method(indexedDB, 'open', () => {
    throw new Error('IndexedDB unavailable');
  });
  await auth.setNoAuthToken();
  assert.equal(auth.getAuthSnapshot().session, owner);
  assert.equal(
    auth.getAccessToken(),
    (require('@/constants') as typeof import('@/constants')).NO_AUTH
  );
});

it('persists password-required recovery only for its originating login and clears it with credentials', async () => {
  const auth = require('./auth-storage') as typeof import('./auth-storage');
  await auth.setAuthTokens('account-A', 'R', true);
  const previous = auth.getAuthSnapshot();
  assert.equal(auth.isPasswordChangeRequired(), true);
  await auth.setAuthTokens('account-B', 'refresh-B');
  assert.equal(auth.isPasswordChangeRequired(), false);
  assert.equal(await auth.markPasswordChangeRequired(previous), false);
  assert.equal(auth.isPasswordChangeRequired(), false);
  await auth.markPasswordChangeRequired(auth.getAuthSnapshot());
  assert.equal(auth.isPasswordChangeRequired(), true);
  await auth.removeAuthTokens();
  assert.equal(window.localStorage.getItem('xinference_password_change_required'), null);
});
it('fails closed if password-required metadata cannot be persisted', async (context) => {
  const auth = require('./auth-storage') as typeof import('./auth-storage');
  const prototype = Object.getPrototypeOf(window.localStorage),
    original = prototype.setItem;
  context.mock.method(prototype, 'setItem', function (this: Storage, key: string, value: string) {
    if (key === 'xinference_password_change_required') throw new Error('Site storage full');
    return original.call(this, key, value);
  });
  await assert.rejects(auth.setAuthTokens('A', 'R', true), /Site storage full/);
  assert.equal(auth.getAccessToken(), undefined);
  assert.equal(auth.getRefreshToken(), undefined);
  assert.equal(auth.isPasswordChangeRequired(), false);
});
