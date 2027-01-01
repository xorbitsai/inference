/* eslint-disable @typescript-eslint/no-require-imports -- Load UI after jsdom. */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import React, { act } from 'react';
// @ts-expect-error -- jsdom has no declarations in this dependency tree.
import { JSDOM } from 'jsdom';

const dom = new JSDOM('<!doctype html><body></body>', { url: 'http://localhost' });
Object.assign(globalThis, {
  window: dom.window,
  document: dom.window.document,
  Event: dom.window.Event,
  CustomEvent: dom.window.CustomEvent,
  IS_REACT_ACT_ENVIRONMENT: true,
  requestAnimationFrame: (callback: FrameRequestCallback) => setTimeout(callback, 0),
  cancelAnimationFrame: clearTimeout,
  ResizeObserver: class {
    observe() {}
    disconnect() {}
  },
});
for (const key of Reflect.ownKeys(dom.window)) {
  if (!(key in globalThis))
    Object.defineProperty(globalThis, key, Object.getOwnPropertyDescriptor(dom.window, key)!);
}
const { createRoot } = require('react-dom/client') as typeof import('react-dom/client');
const config = {
  grafana_bundled: true,
  token_router_enabled: false,
  grafana_url: '/grafana',
  grafana_dashboards: { overview: 'overview', gpu: 'gpu' },
  grafana_dashboards_configured: ['overview', 'gpu'],
  grafana_dashboard_locales: { overview: { ja: 'overview-ja' } },
};
require('@/contexts/global-context');
require.cache[require.resolve('@/contexts/global-context')]!.exports = {
  useGlobal: () => ({ globalReady: true, clusterAuth: { auth: false }, clusterUIConfig: config }),
};
require('@/contexts/i18n-context');
require.cache[require.resolve('@/contexts/i18n-context')]!.exports = {
  useI18n: () => ({ locale: 'ja', t: (key: string) => key }),
};
const request = require('@/lib/request').default as typeof import('@/lib/request').default;
const MonitorCenter = require('./monitor-center')
  .default as typeof import('./monitor-center').default;
const { MonitorConfigDialog } =
  require('./monitor-config-dialog') as typeof import('./monitor-config-dialog');

test('renewal recovers an expired iframe session without reloading a healthy dashboard', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout', 'setInterval'] });
  sessionStorage.setItem('monitoring_grafana_refresh', 'off');
  sessionStorage.setItem('monitoring_refresh_interval', '0');
  let status = 200;
  t.mock.method(globalThis, 'fetch', async () => new Response(null, { status }));
  const renew = t.mock.method(request, 'post', async () => undefined);
  const host = document.createElement('div');
  document.body.appendChild(host);
  const root = createRoot(host);
  t.after(async () => {
    await act(async () => root.unmount());
    host.remove();
  });
  await act(async () => root.render(<MonitorCenter />));
  const frame = host.querySelector('iframe')!;
  const url = new URL(frame.src);
  assert.equal(url.pathname, '/grafana/d/overview-ja');
  assert.equal(url.searchParams.get('lang'), 'ja-JP');
  assert.equal(url.searchParams.has('refresh'), false);
  assert.equal(renew.mock.calls[0].arguments[0], '/v1/cluster/monitor_session');
  await act(async () => t.mock.timers.tick(60000));
  assert.equal(host.querySelector('iframe'), frame);
  status = 401;
  await act(async () => t.mock.timers.tick(60000));
  assert.equal(renew.mock.callCount(), 3);
  assert.ok(host.querySelector('iframe'));
  assert.notEqual(host.querySelector('iframe'), frame);
});

test('bundled settings omit disabled Token Router and preserve its stored UID', async (t) => {
  t.mock.method(request, 'get', async () => ({
    ...config,
    grafana_url: '/grafana/',
    grafana_bundled_url: '/grafana',
    grafana_datasource: 'external',
    cluster_name: 'other',
  }));
  const save = t.mock.method(request, 'put', async () => undefined);
  const root = createRoot(document.createElement('div'));
  t.after(async () => act(async () => root.unmount()));
  await act(async () => root.render(<MonitorConfigDialog open onOpenChange={() => {}} />));
  assert.ok(!document.body.textContent?.includes('monitorCenter.tab.tokenRouter'));
  const button = Array.from(document.querySelectorAll('button')).find(
    (b) => b.textContent === 'monitorCenter.config.save'
  );
  await act(async () => button!.click());
  assert.deepEqual(save.mock.calls[0].arguments[1], {
    grafana_url: '/grafana',
    grafana_dashboards: {
      overview: 'overview',
      gpu: 'gpu',
      model_load: '',
      llm_slo: '',
      host: '',
      security: '',
    },
  });
});
