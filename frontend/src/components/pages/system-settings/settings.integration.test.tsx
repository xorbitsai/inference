/* eslint-disable @typescript-eslint/no-require-imports -- Load the page after jsdom. */
import assert from 'node:assert/strict';
import { afterEach, beforeEach, it } from 'node:test';
import React, { act } from 'react';
// @ts-expect-error -- jsdom has no declarations in this dependency tree.
import { JSDOM } from 'jsdom';
import type { Root } from 'react-dom/client';

const dom = new JSDOM('<!doctype html><html><body></body></html>', { url: 'http://localhost' });
Object.assign(globalThis, {
  window: dom.window,
  document: dom.window.document,
  localStorage: dom.window.localStorage,
  HTMLElement: dom.window.HTMLElement,
  Element: dom.window.Element,
  Node: dom.window.Node,
  Event: dom.window.Event,
  CustomEvent: dom.window.CustomEvent,
  MutationObserver: dom.window.MutationObserver,
  getComputedStyle: dom.window.getComputedStyle,
  IS_REACT_ACT_ENVIRONMENT: true,
  requestAnimationFrame: (callback: FrameRequestCallback) => setTimeout(callback, 0),
  cancelAnimationFrame: (id: number) => clearTimeout(id),
  ResizeObserver: class {
    observe() {}
    unobserve() {}
    disconnect() {}
  },
});
Object.defineProperty(globalThis, 'navigator', { configurable: true, value: dom.window.navigator });
for (const key of Reflect.ownKeys(dom.window)) {
  if (!(key in globalThis))
    Object.defineProperty(globalThis, key, Object.getOwnPropertyDescriptor(dom.window, key)!);
}
const { createRoot } = require('react-dom/client') as typeof import('react-dom/client');
require('@/contexts/i18n-context');
require.cache[require.resolve('@/contexts/i18n-context')]!.exports = {
  useI18n: () => ({ t: (key: string) => key }),
};
require('@/contexts/global-context');
require.cache[require.resolve('@/contexts/global-context')]!.exports = {
  useGlobal: () => ({ clusterUIConfig: { auth_advanced: true } }),
};
require('@/hooks/use-menu-auth');
require.cache[require.resolve('@/hooks/use-menu-auth')]!.exports = {
  useMenuAuth: () => ({ canWriteSettings: true, isAdmin }),
};
const request = require('@/lib/request').default as typeof import('@/lib/request').default;
const { ASSISTANT_SETTINGS_CHANGED_EVENT } = require('@/constants') as typeof import('@/constants');
const Page = require('./index').default as React.ComponentType;
const originals = { get: request.get, put: request.put, post: request.post };
const observabilityPath = '/v1/cluster/observability_settings';
const savedOtlpApiKeyMask = 'plai********5678';
let root: Root, host: HTMLDivElement, isAdmin: boolean, failRestart: boolean;
let calls: string[], pending: Array<'api' | 'supervisor'>;
let otel: Record<string, string | number | boolean> & { otlp_api_key: string };
let submittedOtel: typeof otel | undefined;
function data() {
  return {
    opentelemetry: { ...otel },
    restart_required: pending.length > 0,
    restart_components: [...pending],
    restart_supported: true,
  };
}
beforeEach(() => {
  isAdmin = true;
  failRestart = false;
  calls = [];
  pending = [];
  submittedOtel = undefined;
  otel = {
    enable_otel: false,
    otlp_base_endpoint: 'http://localhost:4318',
    otlp_trace_endpoint: '',
    otlp_metric_endpoint: '',
    otlp_api_key: '',
    otel_exporter_otlp_protocol: 'http/protobuf',
    otel_sampling_rate: 0.1,
    otel_batch_export_schedule_delay: 5000,
    otel_max_queue_size: 2048,
    otel_max_export_batch_size: 512,
    otel_metric_export_interval: 60000,
    otel_batch_export_timeout: 10000,
    otel_metric_export_timeout: 30000,
  };
  host = document.createElement('div');
  document.body.appendChild(host);
  root = createRoot(host);
  request.get = (async (url: string) => {
    if (url === observabilityPath) return data();
    if (url.endsWith('-relaunches')) return [];
    return {
      download_source: 'auto',
      hf_endpoint: '',
      hf_token: '',
      pip_index_url: '',
      download_max_attempts: 3,
      hub_detect_timeout: 3,
      model_download_workers: 2,
    };
  }) as typeof request.get;
  request.put = (async (url: string, body: { opentelemetry: typeof otel }) => {
    calls.push(`PUT ${url}`);
    submittedOtel = body.opentelemetry;
    // Each case supplies the mask the server will return.
    otel = { ...submittedOtel, otlp_api_key: otel.otlp_api_key };
    pending = ['supervisor', 'api'];
    return data();
  }) as typeof request.put;
  request.post = (async (url: string) => {
    calls.push(`POST ${url}`);
    if (failRestart) throw new Error('OTEL SDK unavailable');
    pending = pending.filter((component) => !url.includes(`/${component}/`));
    return { operation_id: url, status: 'succeeded' };
  }) as typeof request.post;
});
afterEach(async () => {
  await act(async () => root.unmount());
  host.remove();
  Object.assign(request, originals);
});
async function render() {
  await act(async () => root.render(<Page />));
  await act(async () =>
    host
      .querySelector('[role="tab"][id$="observability"]')!
      .dispatchEvent(new dom.window.MouseEvent('mousedown', { bubbles: true, button: 0 }))
  );
}
async function toggle() {
  await act(async () => host.querySelector<HTMLButtonElement>('#enable-otel')!.click());
}
async function renderWithSavedOtlpApiKey() {
  otel.otlp_api_key = savedOtlpApiKeyMask;
  await render();
  return host.querySelector<HTMLInputElement>('#otlp-api-key')!;
}
async function editKey(input: HTMLInputElement, start: number, end: number, text: string) {
  await act(async () => {
    input.setRangeText(text, start, end, 'end');
    input.dispatchEvent(new dom.window.Event('input', { bubbles: true }));
  });
}
async function save() {
  const button = [...host.querySelectorAll<HTMLButtonElement>('button')].find(
    (button) => button.textContent === 'systemSettings.saveChanges'
  )!;
  await act(async () => button.click());
}
function restart() {
  return [...host.querySelectorAll<HTMLButtonElement>('button')].find((button) =>
    button.textContent?.includes('systemSettings.restartNow')
  );
}

it('lets an administrator reuse a running model from system settings', async () => {
  const assistantPath = '/v1/assistant/settings';
  let settings = {
    configured: true,
    enabled: true,
    default_model: { model_name: 'qwen3.5', size: '0_8' },
    model: { model_name: 'qwen3.5', status: 'ready' },
    can_select_model: true,
    reuse_model_uid: null as string | null,
    reusable_models: [{ model_uid: 'shared-qwen', model_name: 'qwen3.5' }],
    xagent_status: 'ready',
  };
  const originalGet = request.get;
  request.get = (async (url: string) =>
    url === assistantPath ? settings : originalGet(url)) as typeof request.get;
  const updates: unknown[] = [];
  request.put = (async (url: string, body: { enabled: boolean; reuse_model_uid: string }) => {
    assert.equal(url, assistantPath);
    updates.push(body);
    settings = {
      ...settings,
      enabled: body.enabled,
      reuse_model_uid: body.reuse_model_uid,
      model: { ...settings.model, status: 'ready' },
    };
    return settings;
  }) as typeof request.put;
  let changed = false;
  const markChanged = () => {
    changed = true;
  };
  window.addEventListener(ASSISTANT_SETTINGS_CHANGED_EVENT, markChanged);
  try {
    await act(async () => root.render(<Page />));
    await act(async () =>
      host
        .querySelector('[role="tab"][id$="assistant"]')!
        .dispatchEvent(new dom.window.MouseEvent('mousedown', { bubbles: true, button: 0 }))
    );
    const enabled = host.querySelector<HTMLButtonElement>('#assistant-enabled')!;
    const preset = host.querySelector<HTMLSelectElement>('#assistant-model')!;
    assert.equal(enabled.getAttribute('aria-checked'), 'true');
    assert.equal(preset.value, '');
    assert.match(preset.options[0].text, /qwen3\.5 0\.8B/);
    assert.deepEqual(
      [...preset.options].map((option) => option.value),
      ['', 'shared-qwen']
    );
    const save = [...host.querySelectorAll('button')].find((button) =>
      button.textContent?.includes('systemSettings.saveChanges')
    )!;
    assert.equal(save.disabled, true);
    await act(async () => enabled.click());
    await act(async () => {
      preset.value = 'shared-qwen';
      preset.dispatchEvent(new dom.window.Event('change', { bubbles: true }));
    });
    await act(async () => save.click());
    assert.deepEqual(updates, [{ enabled: false, reuse_model_uid: 'shared-qwen' }]);
    assert.ok(changed);
    assert.equal(preset.value, 'shared-qwen');
  } finally {
    window.removeEventListener(ASSISTANT_SETTINGS_CHANGED_EVENT, markChanged);
  }
});

it('keeps the assistant settings tab out of the non-administrator settings view', async () => {
  isAdmin = false;
  await act(async () => root.render(<Page />));
  assert.equal(host.querySelector('[role="tab"][id$="assistant"]'), null);
});

it('sets up the assistant with a running model on an ordinary startup', async () => {
  const assistantPath = '/v1/assistant/settings';
  const models = [{ model_uid: 'existing', model_name: 'qwen3.5' }];
  let settings = {
    configured: false,
    manual: true,
    can_setup: true,
    enabled: false,
    model: { status: 'unmanaged' },
    can_select_model: false,
    reuse_model_uid: null as string | null,
    reusable_models: [] as typeof models,
    xagent_status: 'not_configured',
  };
  const originalGet = request.get;
  request.get = (async (url: string) =>
    url === assistantPath ? settings : originalGet(url)) as typeof request.get;
  const calls: unknown[] = [];
  request.post = (async (url: string, payload: unknown) => {
    assert.equal(url, '/v1/assistant/setup');
    calls.push(payload);
    settings = {
      ...settings,
      configured: true,
      can_setup: false,
      can_select_model: true,
      enabled: true,
      reuse_model_uid: 'existing',
      model: { status: 'ready' },
      xagent_status: 'ready',
    };
    return settings;
  }) as typeof request.post;

  await act(async () => root.render(<Page />));
  await act(async () =>
    host
      .querySelector('[role="tab"][id$="assistant"]')!
      .dispatchEvent(new dom.window.MouseEvent('mousedown', { bubbles: true, button: 0 }))
  );
  assert.ok(host.querySelector('a[href="/launch-model"]'));
  settings = { ...settings, reusable_models: models };
  await act(async () =>
    host.querySelector<HTMLButtonElement>('[aria-label="assistant.settingsRefresh"]')!.click()
  );
  const setup = host.querySelector<HTMLFormElement>('form:has(#assistant-setup-model)')!;
  (setup.elements.namedItem('xagent_url') as HTMLInputElement).value = 'http://xagent:8000';
  (setup.elements.namedItem('username') as HTMLInputElement).value = 'admin';
  (setup.elements.namedItem('password') as HTMLInputElement).value = 'transient';
  (setup.elements.namedItem('model_uid') as HTMLSelectElement).value = 'existing';
  await act(async () => setup.dispatchEvent(new dom.window.Event('submit', { bubbles: true })));
  assert.deepEqual(calls, [
    {
      xagent_url: 'http://xagent:8000',
      widget_url: '',
      xinference_url: 'http://localhost',
      username: 'admin',
      password: 'transient',
      model_uid: 'existing',
    },
  ]);
  assert.equal(host.querySelector<HTMLSelectElement>('#assistant-model')!.value, 'existing');
  assert.equal(host.querySelector('#assistant-enabled')!.getAttribute('aria-checked'), 'true');
});

it('loads the default assistant model, shows progress, and retries a failed model list refresh', async () => {
  const preset = {
    model_uid: 'xinference-assistant-default',
    model_name: 'qwen3.5',
    model_size_in_billions: '0_8',
    quantization: 'Q4_K_M',
    n_ctx: 65536,
  };
  let launched = false;
  let launches = 0;
  let postLaunchRefreshes = 0;
  let finishLaunch: () => void = () => assert.fail('Launch was not requested');
  const originalGet = request.get;
  request.get = (async (url: string) => {
    if (url === `/v1/models/${preset.model_uid}/progress`) {
      return { stage: 'downloading', progress: 0.4 };
    }
    if (url === '/v1/assistant/settings') {
      if (launched && ++postLaunchRefreshes === 1) throw new Error('Settings unavailable');
      return {
        can_setup: true,
        model: { status: 'unmanaged' },
        setup_model_launch: launched ? undefined : preset,
        reusable_models: launched ? [preset] : [],
        xagent_status: 'not_configured',
      };
    }
    return originalGet(url);
  }) as typeof request.get;
  request.post = (async (url: string, payload: unknown) => {
    assert.equal(url, '/v1/models');
    assert.deepEqual(payload, preset);
    if (++launches === 1) throw new Error('Launch failed');
    return new Promise<{ model_uid: string }>((resolve) => {
      finishLaunch = () => {
        launched = true;
        resolve({ model_uid: preset.model_uid });
      };
    });
  }) as typeof request.post;

  await act(async () => root.render(<Page />));
  await act(async () =>
    host
      .querySelector('[role="tab"][id$="assistant"]')!
      .dispatchEvent(new dom.window.MouseEvent('mousedown', { bubbles: true, button: 0 }))
  );
  const loadButton = [...host.querySelectorAll('button')].find(
    (button) => button.textContent === 'assistant.setupLoadDefaultModel'
  )!;
  assert.match(host.textContent!, /qwen3\.5\s*0\.8B · Q4_K_M/);
  assert.equal(
    host.querySelector('a[href="/launch-model"]')?.textContent,
    'assistant.setupChooseOtherModel'
  );
  await act(async () => loadButton.click());
  assert.match(host.textContent!, /assistant\.setupLoadDefaultFailed/);
  assert.equal(loadButton.disabled, false);
  await act(async () => loadButton.click());
  assert.equal(loadButton.disabled, true);
  assert.match(host.querySelector('[role="status"]')!.textContent!, /stageDownloading/);
  assert.equal(host.querySelector('[role="progressbar"]')!.getAttribute('aria-valuenow'), '40');
  await act(async () => finishLaunch());
  assert.match(host.textContent!, /assistant\.setupModelRefreshFailed/);
  assert.doesNotMatch(host.textContent!, /assistant\.setupLoadDefaultFailed/);
  const refreshButton = [...host.querySelectorAll('button')].find(
    (button) => button.textContent === 'assistant.settingsRefresh'
  )!;
  await act(async () => refreshButton.click());
  assert.equal(postLaunchRefreshes, 2);
  assert.equal(
    host.querySelector<HTMLSelectElement>('#assistant-setup-model')!.value,
    preset.model_uid
  );
  assert.equal(launches, 2);
  assert.equal(host.querySelector('[role="alert"]'), null);
});

it('retries a failed default assistant reload under the saved UID after remounting', async () => {
  const preset = {
    model_uid: 'xinference-assistant-default',
    model_name: 'qwen3.5',
    model_size_in_billions: '0_8',
    quantization: 'Q4_K_M',
  };
  let running = false;
  const launches: unknown[] = [];
  const originalGet = request.get;
  request.get = (async (url: string) => {
    if (url === '/v1/assistant/settings') {
      return {
        configured: true,
        manual: true,
        can_setup: false,
        enabled: true,
        can_select_model: true,
        model: { status: running ? 'ready' : 'unavailable' },
        reuse_model_uid: preset.model_uid,
        reusable_models: running ? [preset] : [],
        setup_model_launch: running ? undefined : preset,
        xagent_status: 'ready',
      };
    }
    return originalGet(url);
  }) as typeof request.get;
  request.post = (async (url: string, payload: unknown) => {
    assert.equal(url, '/v1/models');
    launches.push(payload);
    if (launches.length === 1) throw new Error('Launch failed');
    running = true;
    return { model_uid: preset.model_uid };
  }) as typeof request.post;

  async function mountAssistantSettings() {
    await act(async () => root.render(<Page />));
    await act(async () =>
      host
        .querySelector('[role="tab"][id$="assistant"]')!
        .dispatchEvent(new dom.window.MouseEvent('mousedown', { bubbles: true, button: 0 }))
    );
    return [...host.querySelectorAll('button')].find(
      (button) => button.textContent === 'assistant.settingsReloadModel'
    )!;
  }

  const initialReload = await mountAssistantSettings();
  assert.match(host.textContent!, /assistant\.settingsStatus\.unavailable/);
  await act(async () => initialReload.click());
  assert.match(host.textContent!, /assistant\.setupLoadDefaultFailed/);

  await act(async () => root.unmount());
  root = createRoot(host);
  const reload = await mountAssistantSettings();
  await act(async () => reload.click());
  assert.deepEqual(launches, [preset, preset]);
  assert.equal(host.querySelector<HTMLSelectElement>('#assistant-model')!.value, preset.model_uid);
  assert.match(host.textContent!, /assistant\.settingsStatus\.ready/);
  assert.equal(reload.isConnected, false);
});

it('shows the saved OTLP key mask only as a placeholder', async () => {
  const input = await renderWithSavedOtlpApiKey();
  assert.deepEqual(
    { value: input.value, placeholder: input.placeholder },
    { value: '', placeholder: `systemSettings.otlpApiKeySaved ${savedOtlpApiKeyMask}` }
  );
});

it('keeps the saved OTLP key when backspacing at the mask position', async () => {
  const input = await renderWithSavedOtlpApiKey();
  input.focus();
  const maskEnd = savedOtlpApiKeyMask.length - 4;
  input.setSelectionRange(maskEnd, maskEnd);
  const caret = input.selectionStart!;
  await editKey(input, Math.max(0, caret - 1), caret, '');
  await save();
  assert.equal(submittedOtel?.otlp_api_key, savedOtlpApiKeyMask);
});

it('keeps the saved OTLP key when saving another setting after erasing a draft', async () => {
  const input = await renderWithSavedOtlpApiKey();
  await editKey(input, 0, input.value.length, 'draft');
  await editKey(input, 0, input.value.length, '');
  await toggle();
  await save();
  assert.deepEqual(
    { key: submittedOtel?.otlp_api_key, enableOtel: submittedOtel?.enable_otel },
    { key: savedOtlpApiKeyMask, enableOtel: true }
  );
});

it('keeps a key added after the page loaded without one', async () => {
  await render();
  otel.otlp_api_key = savedOtlpApiKeyMask;
  await toggle();
  await save();
  assert.equal(submittedOtel?.otlp_api_key, '********');
});

it('keeps the saved key when only whitespace is left in the draft', async () => {
  const input = await renderWithSavedOtlpApiKey();
  await editKey(input, 0, 0, '  ');
  await toggle();
  await save();
  assert.equal(submittedOtel?.otlp_api_key, savedOtlpApiKeyMask);
});

it('saves a literal asterisk in an OTLP key replacement and empties the input', async () => {
  const input = await renderWithSavedOtlpApiKey();
  input.focus();
  const end = input.value.length;
  await editKey(input, end, end, 'a*b');
  otel.otlp_api_key = '********';
  await save();
  assert.equal(input.placeholder, 'systemSettings.otlpApiKeySaved ********');
  assert.deepEqual(
    { key: submittedOtel?.otlp_api_key, value: input.value },
    { key: 'a*b', value: '' }
  );
});

it('sends an empty OTLP key when explicitly cleared', async () => {
  await renderWithSavedOtlpApiKey();
  await act(async () => host.querySelector<HTMLButtonElement>('#clear-otlp-api-key')?.click());
  otel.otlp_api_key = '';
  await save();
  assert.equal(submittedOtel?.otlp_api_key, '');
});

it('shows the action only when settings change and hides it when restored', async () => {
  await render();
  assert.equal(restart(), undefined);
  await toggle();
  assert.ok(restart());
  await toggle();
  assert.equal(restart(), undefined);
});
it('saves then restarts Supervisor and API and confirms the applied state', async () => {
  await render();
  await toggle();
  await act(async () => restart()!.click());
  assert.deepEqual(calls, [
    `PUT ${observabilityPath}`,
    'POST /v1/supervisor/relaunch',
    'POST /v1/api/relaunch',
  ]);
  assert.equal(restart(), undefined);
});
it('retains a retryable action and stops before API when Supervisor fails', async () => {
  failRestart = true;
  await render();
  await toggle();
  await act(async () => restart()!.click());
  assert.match(host.querySelector('[role="alert"]')!.textContent!, /OTEL SDK unavailable/);
  assert.equal(calls.includes('POST /v1/api/relaunch'), false);
  assert.equal(restart()!.disabled, false);
});
it('does not allow a settings writer to restart without administrator access', async () => {
  isAdmin = false;
  await render();
  await toggle();
  assert.equal(restart()!.disabled, true);
  assert.deepEqual(calls, []);
});
