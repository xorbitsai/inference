/* eslint-disable @typescript-eslint/no-require-imports -- Load UI after jsdom. */
import assert from 'node:assert/strict';
import { afterEach, beforeEach, it } from 'node:test';
import React, { act } from 'react';
import axios, { type AxiosAdapter } from 'axios';
let transport: AxiosAdapter = async () => {
  throw new Error('Unexpected HTTP request');
};
axios.defaults.adapter = (config) => transport(config);
// @ts-expect-error -- jsdom has no declarations in this dependency tree.
import { JSDOM } from 'jsdom';
import type { Root } from 'react-dom/client';
import type { Locale } from '@/types/common';
import type { NavigationExtension, NavigationGroupExtension } from '@/lib/ui-extensions';

const dom = new JSDOM('<!doctype html><html><body></body></html>', {
  url: 'http://localhost',
  pretendToBeVisual: true,
});
Object.assign(globalThis, {
  window: dom.window,
  document: dom.window.document,
  Event: dom.window.Event,
  CustomEvent: dom.window.CustomEvent,
  localStorage: dom.window.localStorage,
  sessionStorage: dom.window.sessionStorage,
  IS_REACT_ACT_ENVIRONMENT: true,
  requestAnimationFrame: (callback: FrameRequestCallback) => setTimeout(callback, 0),
  cancelAnimationFrame: (id: number) => clearTimeout(id),
  ResizeObserver: class {
    observe() {}
    unobserve() {}
    disconnect() {}
  },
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
Object.defineProperty(globalThis, 'navigator', { configurable: true, value: dom.window.navigator });
let hasRouterList = false;
let compactMode = false;
Object.defineProperty(window, 'matchMedia', {
  configurable: true,
  value: () => ({ matches: compactMode, addEventListener() {}, removeEventListener() {} }),
});
for (const key of Reflect.ownKeys(dom.window)) {
  if (!(key in globalThis))
    Object.defineProperty(globalThis, key, Object.getOwnPropertyDescriptor(dom.window, key)!);
}
const { createRoot } = require('react-dom/client') as typeof import('react-dom/client');
let pathname: string;
const redirects: string[] = [];
require('next/navigation');
require.cache[require.resolve('next/navigation')]!.exports = {
  usePathname: () => pathname,
  useRouter: () => ({
    push() {},
    replace(path: string) {
      redirects.push(path);
    },
  }),
};
require('next/link');
require.cache[require.resolve('next/link')]!.exports = {
  __esModule: true,
  default: ({ children, ...props }: React.AnchorHTMLAttributes<HTMLAnchorElement>) => (
    <a {...props}>{children}</a>
  ),
};
require('next/image');
require.cache[require.resolve('next/image')]!.exports = {
  __esModule: true,
  default: () => <span />,
};
let locale: Locale, isAdmin: boolean, hasModelsList: boolean, hasModelsRead: boolean;
const hidden = new Set<string>();
require('@/contexts/i18n-context');
require.cache[require.resolve('@/contexts/i18n-context')]!.exports = {
  useI18n: () => ({ locale, t: (key: string) => key }),
};
require('@/contexts/global-context');
require.cache[require.resolve('@/contexts/global-context')]!.exports = {
  ...require('@/contexts/global-context'),
  useGlobal: () => ({
    globalReady: true,
    fetchGlobalAfterAuth() {},
    clusterAuth: { auth: true },
    clusterUIConfig: { auth_advanced: true },
  }),
};
require('@/hooks/use-menu-auth');
require.cache[require.resolve('@/hooks/use-menu-auth')]!.exports = {
  useMenuAuth: () => ({
    isAdmin,
    hasRouterList,
    canRegisterModel: isAdmin,
    hasModelsList,
    hasModelsRead,
    permissionsReady: true,
    canChangePassword: true,
    hasPageAccess: (path: string) => !hidden.has(path),
  }),
};
const extensions = require('@/lib/ui-extensions') as typeof import('@/lib/ui-extensions');
const items = extensions.navigationExtensions as NavigationExtension[];
const groups = extensions.navigationGroupExtensions as NavigationGroupExtension[];
const { AppHeader } = require('./app-header') as typeof import('./app-header');
const { Sidebar } = require('./sidebar') as typeof import('./sidebar');
const { LayoutContent } = require('./layout-content') as typeof import('./layout-content');
const { default: PageContainer } =
  require('@/components/ui/page-container') as typeof import('@/components/ui/page-container');
const { default: request } = require('@/lib/request') as typeof import('@/lib/request');
let host: HTMLDivElement, root: Root;
beforeEach(() => {
  pathname = '/custom-job';
  redirects.length = 0;
  locale = 'zh';
  isAdmin = true;
  hasModelsList = true;
  hasRouterList = true;
  compactMode = false;
  hasModelsRead = false;
  hidden.clear();
  items.length = groups.length = 0;
  host = document.body.appendChild(document.createElement('div'));
  root = createRoot(host);
});
afterEach(async () => {
  await act(async () => root.unmount());
  host.remove();
  sessionStorage.clear();
  window.localStorage.clear();
  items.length = groups.length = 0;
});
async function render() {
  await act(async () =>
    root.render(
      <>
        <Sidebar />
        <AppHeader />
      </>
    )
  );
}
function section(path: string) {
  return host.querySelector(`a[href="${path}"]`)?.closest('section');
}

it('groups local deployment separately from gateway services and admin tools', async () => {
  pathname = '/model-services';
  await render();
  const deployment = section('/launch-model')!;
  const gateway = section('/model-services')!;
  assert.notEqual(deployment, gateway);
  assert.equal(section('/running-model'), deployment);
  assert.equal(section('/register-model'), deployment);
  assert.equal(section('/providers'), gateway);
  assert.equal(section('/token-router'), undefined);
  assert.match(gateway.textContent!, /menu.modelGateway.*menu.modelServices.*providers.title/);
  isAdmin = false;
  await render();
  assert.ok(section('/model-services'));
  assert.equal(section('/providers'), undefined);
  assert.equal(section('/token-router'), undefined);
  hasModelsList = false;
  await render();
  assert.ok(section('/model-services'));
  hasRouterList = false;
  await render();
  assert.equal(section('/model-services'), undefined);
  assert.doesNotMatch(host.textContent!, /menu.modelGateway/);
});

it('keeps legacy items in system and adds localized items to existing or custom sections', async () => {
  groups.push({ id: 'jobs', label: 'Jobs', labels: { zh: '任务' }, before: 'monitoring' });
  items.push(
    { path: '/legacy', label: 'Legacy' },
    { path: '/custom-model', label: 'Model tool', labels: { zh: '模型工具' }, group: 'models' },
    { path: '/custom-job', label: 'Custom job', labels: { zh: '自定义任务' }, group: 'jobs' }
  );
  await render();
  assert.match(section('/legacy')!.textContent!, /menu.systemManagement/);
  assert.match(section('/custom-model')!.textContent!, /menu.modelManagement.*模型工具/);
  assert.match(section('/custom-job')!.textContent!, /^任务自定义任务$/);
  const sections = [...host.querySelectorAll('nav section')];
  assert.ok(
    sections.indexOf(section('/custom-job')!) < sections.indexOf(section('/cluster-information')!)
  );
  locale = 'en';
  await render();
  assert.match(section('/custom-job')!.textContent!, /^JobsCustom job$/);
  locale = 'ja';
  await render();
  assert.match(section('/custom-job')!.textContent!, /^JobsCustom job$/);
});

it('filters restricted items before removing empty sections and retains collapsed link labels', async () => {
  groups.push({ id: 'jobs', label: 'Jobs' }, { id: 'empty', label: 'Empty' });
  items.push(
    { path: '/private', label: 'Private', group: 'empty', adminOnly: true },
    { path: '/denied', label: 'Denied', group: 'jobs' },
    { path: '/custom-job', label: 'Job', labels: { zh: '任务入口' }, group: 'jobs' }
  );
  isAdmin = false;
  hidden.add('/denied');
  await render();
  assert.equal(section('/private'), undefined);
  assert.equal(section('/denied'), undefined);
  assert.ok(!host.querySelector('nav')!.textContent!.includes('Empty'));
  await act(async () => host.querySelector<HTMLButtonElement>('button')!.click());
  assert.equal(host.querySelector('a[href="/custom-job"]')!.getAttribute('aria-label'), '任务入口');
});

it('keeps Model API and both project Star links available with expanded and collapsed navigation', async () => {
  await render();
  const cloud = host.querySelector<HTMLAnchorElement>(
    'nav a[href="https://cloud.xinference.co/en/hosted-models"]'
  )!;
  assert.ok(cloud);
  assert.equal(cloud.target, '_blank');
  assert.equal(cloud.textContent, 'cloudModelApi.menu');
  for (const collapsed of [false, true]) {
    if (collapsed) {
      await act(async () => host.querySelector<HTMLButtonElement>('button')!.click());
    }
    const support = host.querySelector('section[aria-label="openSource.support"]')!;
    assert.ok(support && !support.closest('nav'));
    const links = [...support.querySelectorAll<HTMLAnchorElement>('a')];
    assert.deepEqual(
      links.map((link) => link.href),
      ['https://github.com/xorbitsai/inference', 'https://github.com/xorbitsai/xagent']
    );
    assert.deepEqual(
      links.map((link) => link.textContent),
      [collapsed ? 'Xinf' : 'Xinference', 'Xagent']
    );
    for (const link of links) {
      assert.equal(link.target, '_blank');
      assert.equal(link.rel, 'noopener noreferrer');
      assert.equal(link.getAttribute('aria-label'), 'openSource.starProject');
    }
  }
});

function assistantLauncher() {
  return host.querySelector<HTMLButtonElement>('header button[aria-label^="assistant."]');
}

it('keeps the assistant before generation history in the app header across navigation', async () => {
  hasModelsRead = true;
  const get = request.get;
  const post = request.post;
  let sessions = 0;
  const renewals: unknown[] = [];
  request.get = (async (path: string) =>
    path === '/v1/generation-tasks' ? { items: [] } : { enabled: true }) as typeof request.get;
  request.post = (async (path: string, data: unknown) => {
    if (path === '/v1/assistant/session/renew') {
      renewals.push(data);
      return;
    }
    sessions += 1;
    return {
      widget_url: 'https://xagent.example/widget/chat/1#embed_ticket=example',
      session_id: 'example-session',
    };
  }) as typeof request.post;

  async function renderRoute(path: string, title: string) {
    pathname = path;
    await act(async () => {
      root.render(
        <LayoutContent>
          <PageContainer key={path} title={title} extraContent={<button>Page action</button>}>
            Page content
          </PageContainer>
        </LayoutContent>
      );
    });
  }

  try {
    await renderRoute('/launch-model/llm', 'Launch models');
    const launcher = assistantLauncher();
    assert.ok(launcher);
    assert.equal(launcher.getAttribute('aria-label'), 'assistant.ask');
    assert.equal(launcher.closest('main'), null);
    assert.equal(launcher.nextElementSibling?.getAttribute('aria-label'), 'generations.recent');
    assert.equal(host.querySelector('main header h1')?.textContent, 'Launch models');
    assert.equal(host.querySelector('main header > button')?.textContent, 'Page action');
    assert.equal(host.querySelector('main [aria-label="assistant.ask"]'), null);
    assert.equal(launcher.getAttribute('aria-expanded'), 'false');
    await act(async () => launcher.click());
    const panel = document.getElementById(launcher.getAttribute('aria-controls')!);
    assert.ok(panel);
    assert.equal(panel.closest('main'), null);
    const iframe = panel.querySelector('iframe')!;
    assert.equal(
      iframe.src,
      'https://xagent.example/widget/chat/1?process_view=tools#embed_ticket=example'
    );

    await renderRoute('/running-model', 'Running models');
    const nextLauncher = assistantLauncher();
    assert.equal(nextLauncher, launcher);
    assert.equal(host.querySelector('main header h1')?.textContent, 'Running models');
    assert.equal(nextLauncher.getAttribute('aria-label'), 'assistant.close');
    assert.equal(nextLauncher.getAttribute('aria-expanded'), 'true');
    assert.equal(nextLauncher.getAttribute('aria-controls'), panel.id);
    assert.equal(host.querySelector('iframe'), iframe);
    assert.equal(sessions, 1);
    assert.deepEqual(renewals, [{ session_id: 'example-session' }]);
    await act(async () => window.dispatchEvent(new window.Event('focus')));
    assert.deepEqual(renewals, [
      { session_id: 'example-session' },
      { session_id: 'example-session' },
    ]);
    assert.equal(host.querySelector('iframe'), iframe);

    async function sendFromWidget(origin: string, type = 'widget_close') {
      await act(async () => {
        window.dispatchEvent(
          new window.MessageEvent('message', {
            origin,
            source: iframe.contentWindow,
            data: { xagent: true, v: 1, type },
          })
        );
      });
    }

    await sendFromWidget('https://other.example');
    assert.equal(nextLauncher.getAttribute('aria-expanded'), 'true');
    await sendFromWidget('https://xagent.example', 'widget_escape');
    assert.equal(nextLauncher.getAttribute('aria-expanded'), 'true');
    await sendFromWidget('https://xagent.example');
    assert.equal(nextLauncher.getAttribute('aria-expanded'), 'false');
    assert.equal(host.querySelector('iframe'), null);
    await act(async () => window.dispatchEvent(new window.Event('focus')));
    assert.equal(renewals.length, 2);
  } finally {
    request.get = get;
    request.post = post;
  }
});

for (const closeDuringRefresh of [false, true]) {
  it(
    closeDuringRefresh
      ? 'does not create an assistant session after the panel closes during refresh'
      : 'refreshes a near-expiry access token before creating the assistant session',
    async (context) => {
      const payload = Buffer.from(
        JSON.stringify({ exp: Math.floor(Date.now() / 1000) + 30 })
      ).toString('base64url');
      window.localStorage.setItem('token', `header.${payload}.signature`);
      window.localStorage.setItem('refresh_token', 'refresh-token');
      window.localStorage.setItem('xinference_auth_session', 'test-session');
      let finishRefresh!: () => void;
      const refreshGate = new Promise<void>((resolve) => {
        finishRefresh = resolve;
      });
      const refresh = context.mock.method(axios, 'post', async (url: string) => {
        assert.ok(url.endsWith('/v1/auth/refresh'));
        await refreshGate;
        return { data: { access_token: 'new-token' } };
      });
      context.mock.method(request, 'get', async () => ({ enabled: true }));
      const sessionTokens: (string | null)[] = [];
      context.mock.method(request, 'post', async (path: string) => {
        assert.equal(path, '/v1/assistant/session');
        sessionTokens.push(window.localStorage.getItem('token'));
        return { widget_url: 'https://xagent.example/widget/chat/1' };
      });

      await act(async () => {
        root.render(
          <LayoutContent>
            <PageContainer title="Models">Page content</PageContainer>
          </LayoutContent>
        );
      });
      const launcher = assistantLauncher()!;
      await act(async () => launcher.click());
      assert.equal(refresh.mock.callCount(), 1);
      assert.deepEqual(sessionTokens, []);

      if (closeDuringRefresh) await act(async () => launcher.click());
      await act(async () => finishRefresh());
      assert.deepEqual(sessionTokens, closeDuringRefresh ? [] : ['new-token']);
      assert.equal(Boolean(host.querySelector('iframe')), !closeDuringRefresh);
    }
  );
}

it('keeps one-minute assistant access valid in a hidden tab', async (context) => {
  const startedAt = Date.UTC(2026, 0, 1);
  context.mock.timers.enable({ apis: ['Date', 'setTimeout', 'setInterval'], now: startedAt });
  const delegationLifetime = 60_000;
  const ticketDelay = 2_000;
  let tokenExpiresAt = startedAt + delegationLifetime;
  function accessToken() {
    const payload = Buffer.from(JSON.stringify({ exp: tokenExpiresAt / 1000 })).toString(
      'base64url'
    );
    return `header.${payload}.signature`;
  }
  window.localStorage.setItem('token', accessToken());
  window.localStorage.setItem('refresh_token', 'refresh-token');
  window.localStorage.setItem('xinference_auth_session', 'test-session');
  context.mock.method(axios, 'post', async () => {
    tokenExpiresAt = Date.now() + delegationLifetime;
    return { data: { access_token: accessToken() } };
  });
  context.mock.method(request, 'get', async () => ({ enabled: true }));
  let delegatedUntil = 0;
  let sessionCreations = 0;
  const renewals: { body: unknown; time: number; previousExpiry: number }[] = [];
  context.mock.method(request, 'post', async (path: string, body: unknown) => {
    if (path === '/v1/assistant/session') {
      sessionCreations += 1;
      delegatedUntil = tokenExpiresAt;
      await new Promise((resolve) => setTimeout(resolve, ticketDelay));
      return { widget_url: 'https://xagent.example/widget/chat/1', session_id: 'existing-session' };
    }
    assert.equal(path, '/v1/assistant/session/renew');
    renewals.push({ body, time: Date.now(), previousExpiry: delegatedUntil });
    delegatedUntil = tokenExpiresAt;
  });

  await act(async () => {
    root.render(
      <LayoutContent>
        <PageContainer title="Models">Page content</PageContainer>
      </LayoutContent>
    );
  });
  const launcher = assistantLauncher()!;
  await act(async () => launcher.click());
  assert.equal(renewals.length, 0);
  await act(async () => context.mock.timers.tick(ticketDelay));
  assert.equal(renewals.length, 1);
  assert.equal(renewals[0].time, startedAt + ticketDelay);

  context.mock.getter(document, 'visibilityState', () => 'hidden');
  await act(async () => context.mock.timers.tick(delegationLifetime / 2));
  await act(async () => context.mock.timers.tick(delegationLifetime / 2));
  assert.equal(sessionCreations, 1);
  assert.equal(renewals.length, 3);
  for (const { body, time, previousExpiry } of renewals) {
    assert.deepEqual(body, { session_id: 'existing-session' });
    assert.ok(time < previousExpiry);
  }
});

it('closes the compact assistant on Escape from its own Widget iframe', async (context) => {
  compactMode = true;
  context.mock.method(request, 'get', async () => ({ enabled: true }));
  context.mock.method(request, 'post', async () => ({
    widget_url: 'https://xagent.example/widget/chat/1',
  }));
  await act(async () => {
    root.render(
      <LayoutContent>
        <PageContainer title="Models">Page content</PageContainer>
      </LayoutContent>
    );
  });
  const launcher = assistantLauncher()!;
  await act(async () => launcher.click());
  const iframe = host.querySelector('iframe')!;
  assert.equal(iframe.closest('aside')?.getAttribute('aria-modal'), 'true');

  async function sendEscape(origin: string, source: Window | null) {
    await act(async () => {
      window.dispatchEvent(
        new window.MessageEvent('message', {
          origin,
          source,
          data: { xagent: true, v: 1, type: 'widget_escape' },
        })
      );
    });
  }
  await sendEscape('https://other.example', iframe.contentWindow);
  await sendEscape('https://xagent.example', window);
  assert.equal(host.querySelector('iframe'), iframe);

  await sendEscape('https://xagent.example', iframe.contentWindow);
  assert.equal(host.querySelector('iframe'), null);
  assert.equal(launcher.getAttribute('aria-expanded'), 'false');
});

it('shows the assistant only when model list access and the integration are available', async () => {
  const get = request.get;
  let availabilityChecks = 0;
  request.get = (async () => {
    availabilityChecks += 1;
    return { enabled: false };
  }) as typeof request.get;

  async function renderPage() {
    await act(async () => {
      root.render(
        <LayoutContent>
          <PageContainer title="Models">Page content</PageContainer>
        </LayoutContent>
      );
    });
  }

  try {
    isAdmin = false;
    hasModelsList = false;
    await renderPage();
    assert.equal(availabilityChecks, 0);
    assert.equal(assistantLauncher(), null);

    hasModelsList = true;
    hasRouterList = true;
    await renderPage();
    assert.equal(availabilityChecks, 1);
    assert.equal(assistantLauncher(), null);
  } finally {
    request.get = get;
  }
});

function accountToken(id: number, name: string) {
  return (
    'e30.' +
    Buffer.from(JSON.stringify({ user_id: id, sub: name, scopes: ['admin'] })).toString(
      'base64url'
    ) +
    '.signature'
  );
}
it('keeps generation history and account controls outside the page action bar', async () => {
  const auth = require('@/lib/auth-storage') as typeof import('@/lib/auth-storage');
  const { GenerationContext } = require('./generation-context');
  await auth.setAuthTokens(accountToken(11, 'alice'), 'refresh-A');
  await act(async () => {
    root.render(
      <GenerationContext.Provider value={{ launcher: <button>Recent generations</button> }}>
        <AppHeader />
        <main>
          <PageContainer title="Fine tuning" extraContent={<button>Create task</button>} />
        </main>
      </GenerationContext.Provider>
    );
  });
  const header = host.querySelector('header')!;
  assert.ok(header.textContent?.includes('Recent generations'));
  assert.ok(host.querySelector('main header')?.textContent?.includes('Create task'));
  assert.ok(!host.querySelector('main')?.textContent?.includes('Recent generations'));
  const account = header.querySelector<HTMLButtonElement>(
    '[aria-label^="preferences.accountSettings"]'
  )!;
  assert.equal(account.getAttribute('aria-expanded'), 'false');
  // A disclosure over the account panel, not an ARIA menu: the panel is a plain
  // container of links, so no menu popup role is advertised.
  assert.equal(account.getAttribute('aria-haspopup'), null);
  assert.equal(account.getAttribute('aria-controls'), 'account-menu-panel');
  await act(async () => account.click());
  assert.equal(account.getAttribute('aria-expanded'), 'true');
  assert.equal(
    header.querySelector('a[href="/account"]')?.textContent,
    'preferences.accountSettings'
  );
  assert.equal(header.querySelectorAll('a[href^="/account"]').length, 1);
  assert.ok(header.querySelector('[aria-label="common.loginOut"]'));
  await act(async () => {
    account.dispatchEvent(new MouseEvent('click', { bubbles: true, detail: 1 }));
  });
  assert.equal(account.getAttribute('aria-expanded'), 'false');
  await act(async () => account.click());
  assert.equal(account.getAttribute('aria-expanded'), 'true');
  await act(async () => {
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
  });
  assert.equal(account.getAttribute('aria-expanded'), 'false');
  assert.equal(document.getElementById('account-menu-panel')?.hasAttribute('hidden'), true);
});

async function openPassword() {
  const account = host.querySelector<HTMLButtonElement>(
    '[aria-label^="preferences.accountSettings"]'
  )!;
  if (account.getAttribute('aria-expanded') !== 'true') {
    await act(async () => account.click());
  }
  const panel = document.getElementById('account-menu-panel');
  assert.ok(panel);
  assert.equal(panel.hasAttribute('hidden'), false);
  const button = panel.querySelector<HTMLButtonElement>(
    '[aria-label="userManagement.changePassword"]'
  );
  assert.ok(button);
  await act(async () => button.click());
  assert.ok(document.querySelector('[role="dialog"]'));
}
async function submitForm(form: HTMLFormElement) {
  await act(async () => {
    for (const input of form.querySelectorAll<HTMLInputElement>('input')) {
      Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value')!.set!.call(
        input,
        'Password123!'
      );
      input.dispatchEvent(new window.Event('input', { bubbles: true }));
    }
  });
  await act(async () =>
    form.dispatchEvent(new window.Event('submit', { bubbles: true, cancelable: true }))
  );
}
async function submitPassword() {
  await submitForm(document.querySelector('[role="dialog"] form')!);
}
it('updates the password target after a cross-tab account switch and rejects a stale form bearer', async () => {
  const auth = require('@/lib/auth-storage') as typeof import('@/lib/auth-storage');
  const originalFetch = globalThis.fetch;
  const originalAdapter = transport;
  globalThis.fetch = async () => new Response('{}');
  const sent: { url?: string; bearer: unknown }[] = [];
  transport = async (config) => {
    sent.push({ url: config.url, bearer: config.headers.Authorization });
    throw new axios.CanceledError('Test completed');
  };
  try {
    await auth.setAuthTokens(accountToken(11, 'alice'), 'refresh-A');
    await render();
    await openPassword();
    // Another realm writes the shared store without emitting this window's event.
    window.localStorage.setItem('token', accountToken(22, 'bob'));
    window.localStorage.setItem('refresh_token', 'refresh-B');
    window.localStorage.setItem('xinference_auth_session', 'session-B');
    await act(async () => window.dispatchEvent(new Event('focus')));
    assert.equal(
      document.querySelector('[role="dialog"]') === null,
      true,
      'password dialog must close'
    );
    assert.ok(host.querySelector('[title="bob"]'));
    assert.equal(host.querySelector('[title="alice"]'), null);
    await openPassword();
    await submitPassword();
    assert.deepEqual(sent, [
      { url: '/v1/admin/users/22/password', bearer: 'Bearer ' + accountToken(22, 'bob') },
    ]);
    // No focus event: even an already-open B form cannot act on B with C's token.
    window.localStorage.setItem('token', accountToken(33, 'carol'));
    window.localStorage.setItem('xinference_auth_session', 'session-C');
    await submitPassword();
    assert.equal(sent.length, 1);
  } finally {
    globalThis.fetch = originalFetch;
    transport = originalAdapter;
  }
});
it('finishes explicit logout and server revocation when the coordinator fails', async (context) => {
  const auth = require('@/lib/auth-storage') as typeof import('@/lib/auth-storage');
  await auth.setAuthTokens(accountToken(11, 'alice'), 'refresh-A');
  await render();
  const coordinator =
    require('@/lib/auth-refresh-lock') as typeof import('@/lib/auth-refresh-lock');
  context.mock.method(coordinator, 'withAuthMutation', async () => {
    throw new Error('IndexedDB I/O failure');
  });
  const originalAdapter = transport;
  const revoked: unknown[] = [];
  transport = async (config) => {
    assert.equal(config.url, '/v1/auth/logout');
    revoked.push(JSON.parse(config.data));
    return { config, data: { ok: true }, status: 200, statusText: 'OK', headers: {} };
  };
  try {
    const button = host.querySelector<HTMLButtonElement>('[aria-label="common.loginOut"]');
    assert.ok(button);
    await act(async () => button.click());
    assert.deepEqual(revoked, [{ refresh_token: 'refresh-A' }]);
    assert.deepEqual(redirects, ['/login']);
    assert.equal(auth.getAccessToken(), undefined);
    assert.equal(auth.getRefreshToken(), undefined);
  } finally {
    transport = originalAdapter;
  }
});

for (const entry of ['sidebar', 'forced-login']) {
  for (const outcome of [
    'replacement',
    'logout',
    'late-replacement',
    'rotation',
    'queued-cleanup',
    'cleanup-failure',
    'cleanup-replacement',
  ]) {
    it(
      'owns password-change completion by login session: ' + entry + ' / ' + outcome,
      async (context) => {
        const auth = require('@/lib/auth-storage') as typeof import('@/lib/auth-storage');
        const coordinator =
          require('@/lib/auth-refresh-lock') as typeof import('@/lib/auth-refresh-lock');
        const originalFetch = globalThis.fetch;
        const originalAdapter = transport;
        const gate = deferred();
        const replacementGate = deferred();
        let replacementRequests = 0;
        const cleanupGate = deferred();
        let passwordRequests = 0,
          refreshes = 0,
          cleanupQueued = false,
          pauseCleanup = false,
          navigations = 0,
          failCleanup = false,
          passwordCommitted = false;
        globalThis.fetch = async () => new Response('{}');
        const emit = dom.virtualConsole.emit;
        context.mock.method(dom.virtualConsole, 'emit', (event: string, ...args: unknown[]) => {
          if (event === 'jsdomError' && String(args[0]).includes('Not implemented: navigation')) {
            navigations++;
            return true;
          }
          return emit.call(dom.virtualConsole, event, ...args);
        });
        context.mock.method(
          coordinator,
          'withAuthMutation',
          async (action: (lease: { owner: string; expires: number }) => unknown) => {
            if (pauseCleanup) {
              pauseCleanup = false;
              cleanupQueued = true;
              await cleanupGate.promise;
            }
            if (failCleanup) {
              failCleanup = false;
              throw new Error('IndexedDB read failed');
            }
            return action({ owner: 'test', expires: Date.now() + 15000 });
          }
        );
        const access = accountToken(11, 'alice');
        let loginAccess = access,
          loginRefresh = 'R';
        transport = async (config) => {
          if (config.url === '/v1/cluster/ui_config')
            return {
              config,
              data: { auth_advanced: true },
              status: 200,
              statusText: 'OK',
              headers: {},
            };
          if (config.url === '/token')
            return {
              config,
              data: {
                access_token: loginAccess,
                refresh_token: loginRefresh,
                must_change_password: !passwordCommitted,
              },
              status: 200,
              statusText: 'OK',
              headers: {},
            };
          if (config.url === '/v1/sso/providers')
            return {
              config,
              data: { data: [] },
              status: 200,
              statusText: 'OK',
              headers: {},
            };
          if (config.url === '/v1/admin/users/22/password') {
            replacementRequests++;
            assert.equal(config.headers.Authorization, 'Bearer ' + accountToken(22, 'bob'));
            await replacementGate.promise;
            throw new axios.AxiosError('policy', 'ERR_BAD_RESPONSE', config, undefined, {
              config,
              data: { detail: 'Test password policy' },
              status: 400,
              statusText: 'Bad Request',
              headers: {},
            });
          }
          assert.equal(config.url, '/v1/admin/users/11/password');
          passwordRequests++;
          if (outcome === 'rotation' && passwordRequests === 1) {
            throw new axios.AxiosError('expired', 'ERR_BAD_RESPONSE', config, undefined, {
              config,
              data: {},
              status: 401,
              statusText: 'Unauthorized',
              headers: {},
            });
          }
          assert.equal(
            config.headers.Authorization,
            'Bearer ' + (outcome === 'rotation' ? accountToken(11, 'alice-rotated') : access)
          );
          await gate.promise;
          passwordCommitted = true;
          return { config, data: { ok: true }, status: 200, statusText: 'OK', headers: {} };
        };
        context.mock.method(axios, 'post', async () => {
          refreshes++;
          return { data: { access_token: accountToken(11, 'alice-rotated'), refresh_token: 'R1' } };
        });
        try {
          if (entry === 'sidebar') {
            await auth.setAuthTokens(access, 'R');
            await render();
            await openPassword();
          } else {
            const Login = require('@/components/pages/login').default as React.ComponentType;
            await act(async () => root.render(<Login />));
            await submitForm(host.querySelector('form')!);
            assert.ok(document.querySelector('[role="dialog"]'));
          }
          const originatingSession = auth.getAuthSnapshot().session;
          await submitPassword();
          assert.equal(passwordRequests, outcome === 'rotation' ? 2 : 1);
          assert.equal(refreshes, outcome === 'rotation' ? 1 : 0);
          if (outcome === 'replacement' || outcome === 'late-replacement') {
            // Keep the real page mounted. Another tab emits no local auth event.
            window.localStorage.setItem('token', accountToken(22, 'bob'));
            window.localStorage.setItem('refresh_token', 'refresh-B');
            window.localStorage.setItem('xinference_auth_session', 'session-B');
            if (outcome === 'replacement') {
              await act(async () => window.dispatchEvent(new Event('focus')));
              assert.equal(
                document.querySelector('[role="dialog"]') === null,
                true,
                'password dialog must close'
              );
              if (entry === 'sidebar') {
                await openPassword();
              } else {
                loginAccess = accountToken(22, 'bob');
                loginRefresh = 'refresh-B';
                await submitForm(host.querySelector('form')!);
              }
              const submit = document.querySelector<HTMLButtonElement>(
                '[role="dialog"] button[type="submit"]'
              )!;
              assert.equal(submit.disabled, false, 'B must not inherit A loading');
              await submitPassword();
              assert.equal(replacementRequests, 1, 'B submits before A completes');
              assert.equal(submit.disabled, true);
              const draft = document.querySelector<HTMLInputElement>('[role="dialog"] input')!;
              assert.ok(draft);
              await act(async () => {
                Object.getOwnPropertyDescriptor(
                  window.HTMLInputElement.prototype,
                  'value'
                )!.set!.call(draft, 'KeepThisNewDraft');
                draft.dispatchEvent(new Event('input', { bubbles: true }));
              });
            }
          }
          if (outcome === 'logout') {
            window.localStorage.removeItem('token');
            window.localStorage.removeItem('refresh_token');
            window.localStorage.removeItem('xinference_auth_session');
            await act(async () => document.dispatchEvent(new Event('visibilitychange')));
            assert.equal(
              document.querySelector('[role="dialog"]') === null,
              true,
              'password dialog must close'
            );
          }
          if (outcome === 'queued-cleanup' || outcome === 'cleanup-replacement')
            pauseCleanup = true;
          if (outcome === 'cleanup-failure') failCleanup = true;
          await act(async () => gate.resolve());
          if (outcome === 'queued-cleanup' || outcome === 'cleanup-replacement') {
            assert.equal(cleanupQueued, true);
            await act(async () => auth.setAuthTokens(accountToken(22, 'bob'), 'refresh-B'));
            if (outcome === 'cleanup-replacement') failCleanup = true;
            await act(async () => cleanupGate.resolve());
          }
          if (outcome === 'replacement') {
            const submit = document.querySelector<HTMLButtonElement>(
              '[role="dialog"] button[type="submit"]'
            )!;
            assert.equal(submit.disabled, true, 'A finally must not unlock pending B');
            await act(async () => replacementGate.resolve());
            assert.equal(submit.disabled, false, 'B unlocks only after its own response');
            assert.equal(
              document.querySelector<HTMLInputElement>('[role="dialog"] input')?.value,
              'KeepThisNewDraft'
            );
          } else {
            assert.equal(
              document.querySelector('[role="dialog"]') === null,
              true,
              'password dialog must close'
            );
          }
          if (outcome === 'cleanup-failure') {
            assert.equal(passwordCommitted, true);
            assert.equal(passwordRequests, 1);
            assert.equal(auth.getAccessToken(), access);
            assert.equal(auth.getRefreshToken(), 'R');
            assert.equal(auth.getAuthSnapshot().session, originatingSession);
            if (entry === 'sidebar') {
              assert.deepEqual(redirects, [
                '/login?reauthenticate=' + encodeURIComponent(originatingSession ?? ''),
              ]);
            }
            if (entry === 'forced-login') {
              const loginForm = host.querySelector('form')!;
              assert.ok(loginForm);
              assert.ok(
                [...loginForm.querySelectorAll('input')].every((input) => input.value === '')
              );
              await submitForm(loginForm);
              assert.notEqual(auth.getAuthSnapshot().session, originatingSession);
              assert.equal(passwordRequests, 1);
            }
          } else if (outcome === 'rotation' || outcome === 'logout') {
            assert.equal(auth.getAccessToken(), undefined);
            assert.equal(auth.getRefreshToken(), undefined);
            assert.equal(navigations, outcome === 'rotation' && entry === 'sidebar' ? 1 : 0);
          } else {
            assert.equal(auth.getAccessToken(), accountToken(22, 'bob'));
            assert.equal(auth.getRefreshToken(), 'refresh-B');
            assert.notEqual(auth.getAuthSnapshot().session, originatingSession);
            assert.equal(navigations, 0);
            assert.deepEqual(redirects, []);
          }
        } finally {
          gate.resolve();
          replacementGate.resolve();
          cleanupGate.resolve();
          globalThis.fetch = originalFetch;
          transport = originalAdapter;
        }
      }
    );
  }
}
it('rejects self-service dispatch after same-user re-login before the axios interceptor runs', async (context) => {
  const notifications: unknown[][] = [];
  const bus = require('@/lib/event-bus').eventBus as typeof import('@/lib/event-bus').eventBus;
  context.mock.method(bus, 'emit', (...args: unknown[]) => {
    notifications.push(args);
  });
  const auth = require('@/lib/auth-storage') as typeof import('@/lib/auth-storage');
  const token = accountToken(11, 'alice');
  await auth.setAuthTokens(token, 'R');
  const original = auth.getAuthSnapshot();
  const pending = request.put(
    '/v1/admin/users/11/password',
    {},
    { expectedUserId: 11, _auth: original }
  );
  const rejected = assert.rejects(pending, axios.isCancel);
  await auth.setAuthTokens(token, 'R');
  await rejected;
  assert.notEqual(auth.getAuthSnapshot().session, original.session);
  assert.equal(auth.getAccessToken(), token);
  assert.deepEqual(notifications, []);
});

function deferred() {
  let resolve!: () => void;
  const promise = new Promise<void>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

it('updates sidebar identity on shared sign-out while the window remains visible', async () => {
  const auth = require('@/lib/auth-storage') as typeof import('@/lib/auth-storage');
  await auth.setAuthTokens(accountToken(11, 'alice'), 'R');
  await render();
  assert.ok(host.textContent?.includes('alice'));
  window.localStorage.removeItem('token');
  window.localStorage.removeItem('refresh_token');
  window.localStorage.removeItem('xinference_auth_session');
  await act(async () =>
    window.dispatchEvent(
      new dom.window.StorageEvent('storage', { key: 'token', storageArea: window.localStorage })
    )
  );
  assert.equal(host.textContent?.includes('alice'), false);
  assert.equal(host.querySelector('[aria-label="common.loginOut"]') === null, true);
});
it('shows login persistence failures and preserves a replacement account', async (context) => {
  const auth = require('@/lib/auth-storage') as typeof import('@/lib/auth-storage');
  await auth.setAuthTokens(accountToken(22, 'bob'), 'refresh-B');
  const previous = auth.getAuthSnapshot(),
    errors: string[] = [];
  context.mock.method(require('sonner').toast, 'error', (message: unknown) => {
    errors.push(String(message));
    return 'test';
  });
  const originalAdapter = transport;
  transport = async (config) => ({
    config,
    status: 200,
    statusText: 'OK',
    headers: {},
    data:
      config.url === '/token'
        ? {
            access_token: accountToken(11, 'alice'),
            refresh_token: 'R',
            must_change_password: true,
          }
        : config.url === '/v1/sso/providers'
          ? { data: [] }
          : { auth_advanced: true },
  });
  const Login = require('@/components/pages/login').default as React.ComponentType;
  try {
    await act(async () => root.render(<Login />));
    context.mock.method(require('@/lib/auth-refresh-lock'), 'withAuthMutation', async () => {
      throw new Error('Browser storage unavailable');
    });
    await submitForm(host.querySelector('form')!);
    assert.ok(errors.some((message) => message.includes('Browser storage unavailable')));
    assert.deepEqual(auth.getAuthSnapshot(), previous);
    assert.equal(document.querySelector('[role="dialog"]') === null, true);
    assert.equal(host.querySelector<HTMLButtonElement>('button[type="submit"]')!.disabled, false);
  } finally {
    transport = originalAdapter;
  }
});
it('restores a forced-password login after a new page mount and completes safe re-login', async () => {
  const auth = require('@/lib/auth-storage') as typeof import('@/lib/auth-storage');
  const originalAdapter = transport,
    originalFetch = globalThis.fetch;
  let passwordCommitted = false;
  const sent: { url?: string; bearer: unknown }[] = [];
  globalThis.fetch = async () => new Response('{}');
  transport = async (config) => {
    if (config.url?.endsWith('/password')) {
      sent.push({ url: config.url, bearer: config.headers.Authorization });
      passwordCommitted = true;
    }
    return {
      config,
      status: 200,
      statusText: 'OK',
      headers: {},
      data:
        config.url === '/token'
          ? {
              access_token: accountToken(11, 'alice'),
              refresh_token: 'R',
              must_change_password: !passwordCommitted,
            }
          : config.url === '/v1/sso/providers'
            ? { data: [] }
            : { auth_advanced: true },
    };
  };
  const Login = require('@/components/pages/login').default as React.ComponentType;
  try {
    await act(async () => root.render(<Login key="original-tab" />));
    await submitForm(host.querySelector('form')!);
    const owner = auth.getAuthSnapshot().session;
    assert.equal(auth.isPasswordChangeRequired(), true);
    await act(async () => root.render(<Login key="fresh-tab" />));
    assert.equal(document.querySelector('[role="dialog"]') !== null, true);
    await submitPassword();
    assert.deepEqual(sent, [
      { url: '/v1/admin/users/11/password', bearer: 'Bearer ' + accountToken(11, 'alice') },
    ]);
    assert.equal(auth.getAccessToken(), undefined);
    assert.equal(auth.isPasswordChangeRequired(), false);
    assert.equal(document.querySelector('[role="dialog"]') === null, true);
    await submitForm(host.querySelector('form')!);
    assert.notEqual(auth.getAuthSnapshot().session, owner);
    assert.equal(auth.isPasswordChangeRequired(), false);
  } finally {
    transport = originalAdapter;
    globalThis.fetch = originalFetch;
  }
});

it('leaves room for chat on narrow model pages without changing the desktop preference', async () => {
  pathname = '/running-model/duplex-mini';
  compactMode = true;
  await render();
  assert.ok(host.querySelector('button[aria-label="common.unfold"]'));
  await act(async () => host.querySelector<HTMLButtonElement>('button')!.click());
  assert.ok(host.querySelector('button[aria-label="common.packUp"]'));
  await act(async () => host.querySelector<HTMLButtonElement>('button')!.click());
  pathname = '/running-model';
  await render();
  assert.ok(host.querySelector('button[aria-label="common.packUp"]'));
});
