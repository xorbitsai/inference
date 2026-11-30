/* eslint-disable @typescript-eslint/no-require-imports -- Load storage after jsdom. */
import assert from 'node:assert/strict';
import { it } from 'node:test';
// @ts-expect-error -- jsdom has no declarations in this dependency tree.
import { JSDOM } from 'jsdom';
const dom = new JSDOM('', { url: 'http://localhost' });
Object.assign(globalThis, { window: dom.window, Event: dom.window.Event });
const { getAccessToken, getRefreshToken, setAccessToken, setRefreshToken, removeAuthTokens } =
  require('./auth-storage') as typeof import('./auth-storage');

it('shares access and refresh credentials with a new tab that has an empty session', () => {
  setAccessToken('access');
  setRefreshToken('refresh');
  const secondTab = new JSDOM('', { url: 'http://localhost' });
  Object.defineProperty(secondTab.window, 'localStorage', { value: dom.window.localStorage });
  Object.assign(globalThis, { window: secondTab.window });
  try {
    assert.equal(secondTab.window.sessionStorage.length, 0);
    assert.equal(getAccessToken(), 'access');
    assert.equal(getRefreshToken(), 'refresh');
    removeAuthTokens();
    assert.equal(dom.window.localStorage.getItem('token'), null);
    assert.equal(dom.window.localStorage.getItem('refresh_token'), null);
  } finally {
    Object.assign(globalThis, { window: dom.window });
    secondTab.window.close();
  }
});

it('does not resurrect an old tab session after shared logout', () => {
  window.sessionStorage.setItem('token', 'old-access');
  window.sessionStorage.setItem('refresh_token', 'old-refresh');
  removeAuthTokens();
  assert.equal(getAccessToken(), undefined);
  assert.equal(getRefreshToken(), undefined);
  window.sessionStorage.clear();
});
