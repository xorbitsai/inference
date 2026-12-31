/* eslint-disable @typescript-eslint/no-require-imports -- Load the route components after jsdom. */
import assert from 'node:assert/strict';
import { afterEach, it } from 'node:test';
import React, { act } from 'react';
import type { Root } from 'react-dom/client';
import { AxiosError } from 'axios';
// @ts-expect-error -- jsdom has no declarations in this dependency tree.
import { JSDOM } from 'jsdom';
import { ModelAbility } from '@/constants';
import { I18nProvider } from '@/contexts/i18n-context';
import en from '@/i18n/locales/en';
import type { ChatRoute } from './chat-routes';

const dom = new JSDOM('', { url: 'http://localhost', pretendToBeVisual: true });
dom.window.localStorage.setItem('app_locale', 'en');
Object.defineProperty(globalThis, 'navigator', { configurable: true, value: dom.window.navigator });
Object.assign(globalThis, {
  window: dom.window,
  document: dom.window.document,
  Event: dom.window.Event,
  CustomEvent: dom.window.CustomEvent,
  IS_REACT_ACT_ENVIRONMENT: true,
});
for (const key of Reflect.ownKeys(dom.window)) {
  if (!(key in globalThis))
    Object.defineProperty(globalThis, key, Object.getOwnPropertyDescriptor(dom.window, key)!);
}
// Floating UI probes native top-layer selectors which recurse in jsdom's selector engine.
// These Radix menus and popovers render in portals, outside the native top layer.
const matches = Element.prototype.matches;
Element.prototype.matches = function (selector) {
  if (selector === ':modal' || selector === ':popover-open') return false;
  return matches.call(this, selector);
};
const { createRoot } = require('react-dom/client') as typeof import('react-dom/client');
const { toast } = require('sonner') as typeof import('sonner');
const request = require('@/lib/request').default as typeof import('@/lib/request').default;
const { ChatRouteActions } =
  require('./chat-route-actions') as typeof import('./chat-route-actions');
const { RouteEditor } = require('./route-editor') as typeof import('./route-editor');

const route: ChatRoute = {
  id: 'team',
  strategy: 'local_first',
  primary: 'local',
  fallback: 'external:fast',
  allow_external: true,
  fallback_on_overload: true,
  enabled: true,
  revision: 'original',
};
const models = ['local', 'external:fast', 'external:other'].map((id) => ({
  id,
  model_name: id,
  model_type: 'LLM',
  model_ability: [ModelAbility.Chat],
  virtual_model_type: id.startsWith('external:') ? 'external' : undefined,
  runtimeAvailable: true,
}));
const path = '/v1/routed_models/team';
const host = document.body.appendChild(document.createElement('div'));
let root: Root;

async function render(component: React.ReactElement) {
  root = createRoot(host);
  await act(async () => {
    root.render(<I18nProvider initialLocale="en">{component}</I18nProvider>);
  });
}

afterEach(async () => {
  await act(async () => root.unmount());
});

function button(label: string) {
  const item = [...document.querySelectorAll('button')].find((b) => b.textContent === label);
  assert.ok(item, 'Missing button ' + label);
  return item;
}

async function click(element: HTMLElement) {
  await act(async () => element.click());
}

async function grantConsent() {
  const label = [...document.querySelectorAll('label')].find(
    (item) => item.textContent === en.routing.consent
  );
  const checkbox = label?.control;
  assert.ok(checkbox instanceof HTMLInputElement);
  assert.equal(checkbox.checked, false);
  await click(checkbox);
}

async function action(label: string) {
  const trigger = host.querySelector('button')!;
  await act(async () => {
    trigger.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
  });
  const item = [...document.querySelectorAll<HTMLElement>('[role="menuitem"]')].find(
    (el) => el.textContent === label
  );
  assert.ok(item, 'Missing menu item ' + label);
  await click(item);
}

async function conflict() {
  throw Object.assign(new AxiosError('Stale revision'), { response: { status: 409 } });
}

it('sends the original revision as a query parameter only after confirming deletion', async (t) => {
  const remove = t.mock.method(request, 'delete', async () => ({}));
  const success = t.mock.method(toast, 'success', () => 1);
  const refresh = t.mock.fn();
  await render(<ChatRouteActions route={route} onEdit={() => {}} refresh={refresh} />);
  await action(en.common.delete);
  assert.equal(remove.mock.callCount(), 0);
  await click(button(en.common.delete));
  assert.equal(remove.mock.callCount(), 1);
  assert.deepEqual(remove.mock.calls[0].arguments, [
    path,
    { params: { revision: 'original' }, suppressGlobalError: true },
  ]);
  assert.equal(success.mock.calls[0].arguments[0], en.common.deleteSuccess);
  assert.equal(refresh.mock.callCount(), 1);
});

it('disables a route with its full configuration and original revision', async (t) => {
  const put = t.mock.method(request, 'put', async () => ({}));
  const success = t.mock.method(toast, 'success', () => 1);
  const refresh = t.mock.fn();
  await render(<ChatRouteActions route={route} onEdit={() => {}} refresh={refresh} />);
  await action(en.tokenRouter.disable);
  assert.deepEqual(put.mock.calls[0].arguments, [
    path,
    { ...route, enabled: false },
    { suppressGlobalError: true },
  ]);
  assert.equal(success.mock.calls[0].arguments[0], en.routing.saved);
  assert.equal(refresh.mock.callCount(), 1);
});

it('reports a stale enable operation and refreshes without retrying', async (t) => {
  const put = t.mock.method(request, 'put', conflict);
  const error = t.mock.method(toast, 'error', () => 1);
  const refresh = t.mock.fn();
  await render(
    <ChatRouteActions route={{ ...route, enabled: false }} onEdit={() => {}} refresh={refresh} />
  );
  await action(en.tokenRouter.enable);
  assert.equal(put.mock.callCount(), 1);
  assert.deepEqual(put.mock.calls[0].arguments, [path, route, { suppressGlobalError: true }]);
  assert.equal(error.mock.calls[0].arguments[0], en.routing.conflict);
  assert.equal(refresh.mock.callCount(), 1);
});

it('requires distinct targets and external consent before creating a fallback route without a revision', async (t) => {
  const post = t.mock.method(request, 'post', async () => ({}));
  t.mock.method(toast, 'success', () => 1);
  const saved = t.mock.fn();
  await render(
    <RouteEditor
      strategy="fallback"
      models={models}
      onClose={() => {}}
      onSaved={saved}
      refresh={() => {}}
    />
  );
  const id = document.querySelector<HTMLInputElement>('fieldset input')!;
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(id, 'team');
    id.dispatchEvent(new Event('input', { bubbles: true }));
  });
  const save = button(en.common.save);
  await click(button(en.routing.any));
  await click(button('local' + en.modelServices.local));
  assert.equal(save.disabled, true);
  await click(button(en.routing.any));
  assert.equal(button('local' + en.modelServices.local).disabled, true);
  await click(button('external:fast' + en.providers.external));
  assert.equal(save.disabled, true);
  await click(save);
  assert.equal(post.mock.callCount(), 0);
  await grantConsent();
  assert.equal(save.disabled, false);
  await click(save);
  assert.equal(post.mock.callCount(), 1);
  assert.deepEqual(post.mock.calls[0].arguments.slice(0, 2), [
    '/v1/routed_models',
    {
      id: 'team',
      strategy: 'fallback',
      targets: [{ model: 'local' }, { model: 'external:fast' }],
      enabled: true,
      allow_external: true,
      fallback_on_overload: false,
    },
  ]);
  assert.equal(saved.mock.callCount(), 1);
});

it('renews consent for a changed alias and keeps the edit open on a revision conflict', async (t) => {
  const put = t.mock.method(request, 'put', conflict);
  const saved = t.mock.fn();
  const refresh = t.mock.fn();
  await render(
    <RouteEditor
      strategy="local_first"
      route={route}
      models={models}
      onClose={() => {}}
      onSaved={saved}
      refresh={refresh}
    />
  );
  const save = button(en.common.save);
  assert.equal(save.disabled, false);
  await click(button('external:fast'));
  await click(button('external:other' + en.providers.external));
  assert.equal(save.disabled, true);
  await grantConsent();
  assert.equal(save.disabled, false);
  await click(save);
  assert.equal(put.mock.callCount(), 1);
  assert.deepEqual(put.mock.calls[0].arguments, [
    path,
    { ...route, fallback: 'external:other' },
    { suppressGlobalError: true },
  ]);
  assert.equal(document.querySelector('[role=alert]')?.textContent, en.routing.conflict);
  assert.equal(refresh.mock.callCount(), 1);
  assert.equal(saved.mock.callCount(), 0);
});
