/* eslint-disable @typescript-eslint/no-require-imports -- Load UI after jsdom. */
import assert from 'node:assert/strict';
import { beforeEach, afterEach, it } from 'node:test';
import React, { act } from 'react';
// @ts-expect-error -- jsdom has no declarations in this dependency tree.
import { JSDOM } from 'jsdom';
import type { Root } from 'react-dom/client';
import { ModelType } from '@/constants';
import type { FormInstance } from '@/types/form';
import type { RecommendationResponse } from './recommendation';
import type { CatalogModel, RequestModelType } from '../types';
import type { LaunchConfigHistoryItem } from './launch-history';

const dom = new JSDOM('<!doctype html><html><body></body></html>', { url: 'http://localhost' });
Object.assign(globalThis, {
  window: dom.window,
  document: dom.window.document,
  localStorage: dom.window.localStorage,
  Element: dom.window.Element,
  HTMLElement: dom.window.HTMLElement,
  Node: dom.window.Node,
  MutationObserver: dom.window.MutationObserver,
  Event: dom.window.Event,
  CustomEvent: dom.window.CustomEvent,
  getComputedStyle: dom.window.getComputedStyle,
  requestAnimationFrame: (callback: FrameRequestCallback) => setTimeout(callback, 0),
  cancelAnimationFrame: (id: number) => clearTimeout(id),
  IS_REACT_ACT_ENVIRONMENT: true,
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
const formModule = require('@/hooks/use-form') as typeof import('@/hooks/use-form');
let form: FormInstance;
require.cache[require.resolve('@/hooks/use-form')]!.exports = {
  ...formModule,
  useForm: () => [form],
};
require('next/navigation');
require.cache[require.resolve('next/navigation')]!.exports = { useRouter: () => ({ push() {} }) };
const request = require('@/lib/request').default as typeof import('@/lib/request').default;
const { I18nProvider } =
  require('@/contexts/i18n-context') as typeof import('@/contexts/i18n-context');
const { GlobalProvider } =
  require('@/contexts/global-context') as typeof import('@/contexts/global-context');
const historyModule = require('./launch-history') as typeof import('./launch-history');
let refreshHistory: typeof historyModule.refreshLaunchConfigHistory = async () => ({
  history: [],
  usedLocalFallback: false,
  syncFailed: false,
});
require.cache[require.resolve('./launch-history')]!.exports = {
  ...historyModule,
  refreshLaunchConfigHistory: (...args: Parameters<typeof refreshHistory>) =>
    refreshHistory(...args),
};
const launchDialogModule = require('./launch-dialog') as typeof import('./launch-dialog');
const LaunchDialog = launchDialogModule.default;
const { getNGpuOptions } = launchDialogModule;
const { recommendationRequest, recommendationUnavailable, recommendationPatch } =
  require('./recommendation') as typeof import('./recommendation');
const { transformFormToFetch, transformFetchToForm } =
  require('../utils') as typeof import('../utils');

const engines = {
  'llama.cpp': [{ model_format: 'ggufv2', model_size_in_billions: 7, quantizations: ['Q4_K_M'] }],
  Transformers: [
    { model_format: 'pytorch', model_size_in_billions: 7, quantizations: ['none', '4-bit'] },
  ],
  vLLM: [{ model_format: 'pytorch', model_size_in_billions: 7, quantizations: ['none', '8-bit'] }],
};
const recommended: RecommendationResponse = {
  status: 'recommended',
  config: {
    model_engine: 'vLLM',
    model_format: 'pytorch',
    model_size_in_billions: '7',
    quantization: '8-bit',
    worker_ip: 'pinned:9999',
    enable_virtual_env: false,
  },
  reasons: [{ code: 'fit', message: 'Fits available memory' }],
  warnings: [{ code: 'estimate', message: 'Memory is estimated' }],
};
const model = {
  model_name: 'demo',
  abilities: ['chat'],
  modelSpecs: [],
} as unknown as CatalogModel;
let root: Root;
let resolveResponse: (value: RecommendationResponse) => void;
let posts: { url: string; data: unknown }[];
let engineQueries: unknown[];
const originalGet = request.get;
const originalPost = request.post;

async function render(
  currentModel: CatalogModel | undefined = model,
  modelType = 'LLM',
  gpuAvailable = 4,
  allowCloudApi = true
) {
  await act(async () => {
    root.render(
      <GlobalProvider initClusterAuth={{ auth: false }}>
        <I18nProvider initialLocale="en">
          <LaunchDialog
            model={currentModel}
            modelType={modelType as RequestModelType}
            gpuAvailable={gpuAvailable}
            allowCloudApi={allowCloudApi}
            onOpenChange={() => {}}
          />
        </I18nProvider>
      </GlobalProvider>
    );
  });
}
function button() {
  return Array.from(document.querySelectorAll('button')).find((b) =>
    b.textContent?.includes('Recommend configuration')
  )!;
}
async function start() {
  await act(async () => {
    button().click();
  });
}
async function finish(response = recommended) {
  await act(async () => {
    resolveResponse(response);
  });
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 5));
  });
}
beforeEach(async () => {
  localStorage.clear();
  form = formModule.createForm();
  posts = [];
  engineQueries = [];
  refreshHistory = async () => ({ history: [], usedLocalFallback: false, syncFailed: false });
  request.get = (async (url: string, config?: { params?: unknown }) => {
    if (url.startsWith('/v1/engines/')) {
      engineQueries.push(config?.params);
      return engines;
    }
    if (url === '/v1/cluster/system_settings') return { download_source: 'auto' };
    if (url === '/v1/cluster/info') return [];
    return [];
  }) as typeof request.get;
  request.post = ((url: string, data: unknown) => {
    posts.push({ url, data });
    return new Promise<RecommendationResponse>((resolve) => {
      resolveResponse = resolve;
    });
  }) as typeof request.post;
  const container = document.createElement('div');
  document.body.append(container);
  root = createRoot(container);
  try {
    await render();
  } catch (error) {
    if (error instanceof AggregateError)
      throw new Error(error.errors.map((item) => item.stack || item).join('\n'));
    throw error;
  }
  await act(async () => {
    form.setFieldsValue({
      model_engine: 'Transformers',
      model_format: 'pytorch',
      model_size_in_billions: 7,
      quantization: 'none',
    });
  });
});
afterEach(async () => {
  await act(async () => {
    root.unmount();
  });
  document.body.innerHTML = '';
  request.get = originalGet;
  request.post = originalPost;
});

it('links to the exact hosted model and offers Cloud API when no deployment configuration fits', async () => {
  await render({ ...model, model_name: 'DeepSeek-V4.1-Flash-1017' });
  const cloud = () => document.querySelector<HTMLAnchorElement>('a[href*="hosted-models?"]');
  assert.equal(
    cloud()?.href,
    'https://cloud.xinference.co/en/hosted-models?model=deepseek-v4.1-flash'
  );
  assert.match(cloud()!.getAttribute('aria-label')!, /DeepSeek V4.1 Flash 1017/);
  assert.equal(cloud()!.target, '_blank');
  assert.equal(cloud()!.rel, 'noopener noreferrer');
  assert.match(document.body.textContent!, /Use this model via Model API without deploying it/);
  assert.equal(posts.length, 0);
  await start();
  await finish({ status: 'no_recommendation', config: null, reasons: [], warnings: [] });
  assert.match(document.body.textContent!, /No matching deployment configuration found/);
  assert.ok(cloud());
  assert.ok(document.querySelector('button[type="submit"][form]'));
});

it('hides Cloud API for unsupported models and custom launches', async () => {
  assert.equal(document.querySelector('a[href*="hosted-models?"]'), null);
  await render({ ...model, model_name: 'glm-5.3' }, 'LLM', 4, false);
  assert.equal(document.querySelector('a[href*="hosted-models?"]'), null);
});

for (const [type, name, id, label = name] of [
  [ModelType.Embedding, 'Qwen3-Embedding-0.6B', 'qwen3-embedding-0.6b'],
  [ModelType.Embedding, 'Qwen3-Embedding-8B', 'qwen3-embedding-8b'],
  [ModelType.Image, 'DeepDoc', 'deepdoc'],
  [ModelType.Video, 'MiniMax-H3', 'minimax-h3'],
  [ModelType.Decision, 'd3-flash', 'd3-flash', 'D3 Flash'],
]) {
  it(`offers the correct Cloud API in the ${name} dialog`, async () => {
    await render({ ...model, model_name: name }, type);
    const cloud = document.querySelector<HTMLAnchorElement>('a[href*="hosted-models?"]')!;
    assert.ok(cloud);
    assert.equal(new URL(cloud.href).searchParams.get('model'), id);
    assert.match(cloud.getAttribute('aria-label')!, new RegExp(label));
    assert.equal(cloud.target, '_blank');
    assert.equal(posts.length, 0);
    await render({ ...model, model_name: name }, type, 4, false);
    assert.equal(document.querySelector('a[href*="hosted-models?"]'), null);
  });
}

it('converts only supported constraints and rejects malformed GPU indexes', () => {
  assert.deepEqual(
    recommendationRequest('demo', {
      n_gpu: 'CPU',
      enable_virtual_env: false,
      worker_ip: ['host:1234'],
      gpu_idx: '0, 2',
      model_engine: 'ignored',
      quantization: 'ignored',
      model_format: 'ignored',
    }),
    {
      model_name: 'demo',
      model_type: 'LLM',
      constraints: {
        n_gpu: null,
        enable_virtual_env: false,
        worker_ip: 'host:1234',
        gpu_idx: [0, 2],
      },
    }
  );
  assert.deepEqual(recommendationRequest('demo', { enable_virtual_env: 'unset' }).constraints, {});
  for (const gpu_idx of ['1,,2', '1x', '-1', '1,', ' '])
    assert.throws(() => recommendationRequest('demo', { gpu_idx }));
  assert.throws(() => recommendationRequest('demo', { n_gpu: 0 }));
});

it('applies atomically in the actual dialog, retaining linked selections and unrelated values', async () => {
  await act(async () => {
    form.setFieldsValue({
      worker_ip: ['pinned'],
      n_gpu: 2,
      gpu_idx: '0,1',
      enable_virtual_env: false,
      download_hub: 'none',
      model_uid: 'mine',
      request_limits: 8,
      envs: [{ key: 'TEST', value: 'yes' }],
    });
  });
  await start();
  await finish();
  assert.equal(posts[0].url, '/v1/models/recommend');
  assert.deepEqual((posts[0].data as { constraints: unknown }).constraints, {
    model_size_in_billions: 7,
    worker_ip: 'pinned',
    enable_virtual_env: false,
    n_gpu: 2,
    gpu_idx: [0, 1],
  });
  assert.deepEqual(engineQueries.at(-1), { enable_virtual_env: false });
  assert.equal(form.getFieldValue('model_engine'), 'vLLM');
  assert.equal(form.getFieldValue('model_size_in_billions'), 7);
  assert.equal(form.getFieldValue('quantization'), '8-bit');
  assert.deepEqual(form.getFieldValue('worker_ip'), ['pinned:9999']);
  assert.equal(form.getFieldValue('download_hub'), 'none');
  assert.equal(form.getFieldValue('model_uid'), 'mine');
  assert.equal(form.getFieldValue('gpu_idx'), '0,1');
  assert.equal(form.getFieldValue('n_gpu'), 2);
  assert.equal(form.getFieldValue('enable_virtual_env'), false);
  assert.deepEqual(form.getFieldValue('envs'), [{ key: 'TEST', value: 'yes' }]);
});

it('shows MLX environment defaults and preserves the selected download hub', async () => {
  const variable = 'XINFERENCE_TRUST_REMOTE_CODE';
  const spec = {
    model_format: 'mlx',
    model_size_in_billions: 35,
    model_hub: 'modelscope',
    model_uri: '',
    quantization: 'oQ4e',
    environment_variables: { [variable]: '1' },
  };
  const get = request.get;
  request.get = ((url, config) =>
    url.startsWith('/v1/engines/')
      ? Promise.resolve({ MLX: [{ ...spec, quantizations: ['oQ4e'] }] })
      : get(url, config)) as typeof request.get;
  await render({
    ...model,
    model_name: 'qwen4-35b-a3b',
    modelSpecs: [spec, { ...spec, model_hub: 'huggingface' }],
  });
  await act(async () => {
    form.setFieldsValue({
      model_engine: 'MLX',
      model_format: 'mlx',
      model_size_in_billions: 35,
      quantization: 'oQ4e',
      download_hub: 'huggingface',
    });
  });
  assert.match(document.body.textContent || '', new RegExp(variable + '=1'));
  assert.equal(transformFormToFetch(form.getFieldsValue()).download_hub, 'huggingface');
  assert.equal(transformFormToFetch(form.getFieldsValue()).envs, undefined);

  await act(async () => {
    form.setFieldValue('model_path', '/custom/checkpoint');
  });
  assert.doesNotMatch(document.body.textContent || '', new RegExp(variable + '=1'));
});

it('does not apply a stale response after an edit, even when reverted', async () => {
  await start();
  await act(async () => {
    form.setFieldValue('model_uid', 'changed');
    form.setFieldValue('model_uid', undefined);
  });
  await finish();
  assert.equal(form.getFieldValue('model_engine'), 'Transformers');
});

it('uses the effective environment when unset and renders only localized concise feedback', async () => {
  assert.equal(form.getFieldValue('enable_virtual_env'), 'unset');
  const engineQueryCount = engineQueries.length;
  await start();
  await finish({
    ...recommended,
    config: { ...recommended.config!, enable_virtual_env: true },
    reasons: [{ code: 'selection_policy', message: 'Do not display this English policy' }],
    warnings: [
      { code: 'virtual_env_not_verified', message: 'Raw setup detail' },
      { code: 'memory_not_verified', message: 'Raw memory detail' },
    ],
  });
  assert.equal(form.getFieldValue('enable_virtual_env'), true);
  assert.deepEqual(engineQueries.at(-1), { enable_virtual_env: true });
  assert.equal(engineQueries.length, engineQueryCount + 1);
  assert.equal(form.getFieldValue('model_engine'), 'vLLM');
  assert.equal(form.getFieldValue('quantization'), '8-bit');
  assert.match(document.body.textContent!, /Environment setup may be required/);
  assert.match(document.body.textContent!, /Available memory has not been verified/);
  assert.match(document.body.textContent!, /Recommended configuration applied/);
  assert.doesNotMatch(document.body.textContent!, /English policy|Raw setup|Raw memory/);
});

it('lets users open worker options and remove a recommended worker independently', async () => {
  await start();
  await finish();
  assert.deepEqual(form.getFieldValue('worker_ip'), ['pinned:9999']);
  assert.equal(document.querySelectorAll('button button').length, 0);

  const trigger = document.querySelector<HTMLButtonElement>('button[aria-label="pinned:9999"]')!;
  const remove = document.querySelector<HTMLButtonElement>(
    'button[aria-label="Remove pinned:9999"]'
  )!;
  assert.ok(trigger);
  assert.ok(remove);

  await act(async () => trigger.click());
  assert.ok(document.querySelector('[data-slot="select-dropdown"]'));
  await act(async () => trigger.click());
  await act(async () => remove.click());
  assert.deepEqual(form.getFieldValue('worker_ip'), []);
  assert.equal(document.querySelector('[data-slot="select-dropdown"]'), null);
});

it('marks recommendation as user edited so delayed history cannot overwrite it', async () => {
  let resolveHistory!: (value: Awaited<ReturnType<typeof refreshHistory>>) => void;
  refreshHistory = () =>
    new Promise((resolve) => {
      resolveHistory = resolve;
    });
  await render({ ...model, model_name: 'history-demo' });
  await start();
  await finish();
  const history = {
    data: {
      model_name: 'history-demo',
      model_type: 'LLM',
      model_engine: 'Transformers',
      model_uid: 'old',
    },
    model_name: 'history-demo',
    model_uid: 'old',
    updated_at: Date.now(),
    created_by: '',
    autostart_enabled: false,
    source: 'local',
    pending_sync: false,
    is_owner: true,
  } as LaunchConfigHistoryItem;
  await act(async () => {
    resolveHistory({ history: [history], usedLocalFallback: false, syncFailed: false });
  });
  assert.equal(form.getFieldValue('model_engine'), 'vLLM');
  assert.notEqual(form.getFieldValue('model_uid'), 'old');
});

it('keeps explicit environment selection when a response violates it', async () => {
  await act(async () => {
    form.setFieldValue('enable_virtual_env', false);
  });
  await start();
  await finish({ ...recommended, config: { ...recommended.config!, enable_virtual_env: true } });
  assert.equal(form.getFieldValue('enable_virtual_env'), false);
  assert.equal(form.getFieldValue('model_engine'), 'Transformers');
});

it('handles request failure and allows retry', async () => {
  request.post = async () => {
    throw new Error('offline');
  };
  await start();
  assert.match(document.body.textContent!, /Could not apply/);
  assert.equal(button().disabled, false);
  assert.equal(form.getFieldValue('model_engine'), 'Transformers');
});

it('does not apply a stale response after a model switch or closing the dialog', async () => {
  await start();
  await render({ ...model, model_name: 'other' });
  await finish();
  assert.notEqual(form.getFieldValue('model_engine'), 'vLLM');
  await start();
  await act(async () => {
    Array.from(document.querySelectorAll('button'))
      .find((b) => b.textContent === 'Cancel')!
      .click();
  });
  await finish();
  assert.notEqual(form.getFieldValue('model_engine'), 'vLLM');
});

it('shows no recommendation and reasons without changing the form', async () => {
  await start();
  await finish({
    status: 'no_recommendation',
    config: null,
    reasons: [{ code: 'memory', message: 'Not enough memory' }],
    warnings: [],
  });
  assert.equal(form.getFieldValue('model_engine'), 'Transformers');
  assert.match(document.body.textContent!, /No suitable configuration/);
  assert.doesNotMatch(document.body.textContent!, /Not enough memory/);
});

it('applies the Strata launch config on the first recommendation before setup', async () => {
  const strata = { model_format: 'strata', model_size_in_billions: 35, quantizations: ['Compact'] };
  const available = {
    Transformers: [{ ...engines.Transformers[0], model_size_in_billions: 35 }],
    Strata: [strata],
  };
  request.get = (async (url: string) =>
    url.startsWith('/v1/engines/') ? available : []) as typeof request.get;
  await render({ ...model, model_name: 'qwen4-35b-a3b' });
  await act(async () => {
    form.setFieldsValue({ model_engine: 'Transformers', model_size_in_billions: 35 });
  });
  const config = {
    ...recommended.config!,
    model_engine: 'Strata',
    model_format: 'strata',
    model_size_in_billions: 35,
    quantization: 'Compact',
  };
  await start();
  await finish({
    ...recommended,
    config,
    reasons: [{ code: 'strata_memory_fit', message: 'Raw Strata estimate' }],
    warnings: [
      { code: 'memory_not_verified', message: 'Estimate only' },
      { code: 'strata_prepare_on_launch', message: 'Raw Strata setup detail' },
    ],
  });
  assert.equal(posts.filter(({ url }) => url === '/v1/models/recommend').length, 1);
  const payload = transformFormToFetch(form.getFieldsValue());
  for (const [key, value] of Object.entries(config)) assert.equal(payload[key], value, key);
  assert.match(document.body.textContent!, /Strata will prepare the model at launch/);
  assert.match(document.body.textContent!, /Strata can keep some experts in system RAM/);
  assert.doesNotMatch(
    document.body.textContent!,
    /Raw Strata|Available memory has not been verified/
  );
});

it('rejects results absent from refreshed engine options or violating selected size', async () => {
  await start();
  await finish({ ...recommended, config: { ...recommended.config!, model_engine: 'unknown' } });
  assert.equal(form.getFieldValue('model_engine'), 'Transformers');
  assert.match(document.body.textContent!, /Could not apply/);
  await start();
  await finish({ ...recommended, config: { ...recommended.config!, model_size_in_billions: 14 } });
  assert.equal(form.getFieldValue('model_size_in_billions'), 7);
});

for (const [engine, contextSettings] of [
  ['vLLM', { max_model_len: 2048 }],
  ['SGLang', { context_length: 4096 }],
  ['llama.cpp', { n_ctx: 8192, n_parallel: 2 }],
] as const) {
  it(`applies ${engine} context settings through the launch form`, async () => {
    const params = engines.vLLM;
    request.get = (async (url: string) =>
      url.startsWith('/v1/engines/') ? { ...engines, [engine]: params } : []) as typeof request.get;
    await start();
    await finish({
      ...recommended,
      config: { ...recommended.config!, model_engine: engine, ...contextSettings },
    });
    const payload = transformFormToFetch(form.getFieldsValue());
    const expected =
      'max_model_len' in contextSettings
        ? contextSettings.max_model_len
        : 'n_ctx' in contextSettings
          ? contextSettings.n_ctx / contextSettings.n_parallel
          : contextSettings.context_length;
    assert.equal(payload.context_length, expected);
    assert.equal(payload.max_model_len, undefined);
    assert.equal(payload.n_ctx, undefined);
    if ('n_parallel' in contextSettings)
      assert.equal(payload.n_parallel, contextSettings.n_parallel);
    assert.equal(payload.kwargs, undefined);
  });
}

it('blocks llama.cpp custom engine parameters without changing the form or requesting a recommendation', async () => {
  await act(async () => {
    form.setFieldsValue({
      model_engine: 'llama.cpp',
      model_format: 'ggufv2',
      model_size_in_billions: 7,
      quantization: 'Q4_K_M',
      kwargs: [{ key: 'n_ctx', value: '4096' }],
    });
  });
  const before = structuredClone(form.getFieldsValue());
  assert.equal(before.model_engine, 'llama.cpp');
  assert.deepEqual(before.kwargs, [{ key: 'n_ctx', value: '4096' }]);
  assert.equal(recommendationUnavailable(before), true);
  assert.equal(button().disabled, true);
  assert.match(document.body.textContent!, /custom engine parameters/);
  assert.throws(() => recommendationRequest('demo', before), /unsupported/);
  await start();
  assert.equal(posts.length, 0);
  assert.deepEqual(form.getFieldsValue(), before);

  // Empty rows do not add engine arguments; named falsy values still do.
  assert.equal(recommendationUnavailable({ kwargs: [{ key: '', value: '' }] }), false);
  for (const key of ['n_ctx', 'model_engine', 'worker_ip', 'n_gpu']) {
    assert.equal(recommendationUnavailable({ kwargs: [{ key, value: '' }] }), true);
    assert.equal(recommendationUnavailable({ kwargs: [{ key, value: 0 }] }), true);
  }
});

it('disables unsafe placement and custom paths, and is absent for unsupported model types', async () => {
  for (const values of [
    { model_path: '/custom' },
    { replica: 2 },
    { replica_placement_mode: 'custom' },
    { n_worker: 2 },
    { worker_ip: ['a', 'b'] },
  ])
    assert.equal(recommendationUnavailable(values), true);
  await act(async () => {
    form.setFieldValue('model_path', '/custom');
  });
  assert.equal(button().disabled, true);
  await render(model, 'image');
  assert.ok(!button());
});

for (const modelType of ['embedding', 'rerank', 'audio']) {
  it(`recommends ${modelType} without an LLM size and preserves unrelated fields`, async () => {
    const nonLLMEngines = {
      [modelType === 'audio' ? 'MLX' : 'sentence_transformers']: [
        { model_format: modelType === 'audio' ? 'mlx' : 'pytorch', quantization: 'none' },
      ],
    };
    const engine = Object.keys(nonLLMEngines)[0];
    const urls: string[] = [];
    request.get = (async (url: string) => {
      urls.push(url);
      return url.startsWith('/v1/engines/') ? nonLLMEngines : [];
    }) as typeof request.get;
    await render(
      {
        ...model,
        modelSpecs: [{ model_format: nonLLMEngines[engine][0].model_format, quantization: 'none' }],
      } as CatalogModel,
      modelType
    );
    await act(async () => {
      form.setFieldsValue({ model_uid: 'keep-me', n_gpu: 'CPU', enable_virtual_env: false });
    });
    assert.ok(button());
    await start();
    assert.equal((posts.at(-1)!.data as { model_type: string }).model_type, modelType);
    const constraints = (posts.at(-1)!.data as { constraints: Record<string, unknown> })
      .constraints;
    assert.equal(constraints.n_gpu, null);
    assert.ok(!('model_size_in_billions' in constraints));
    await finish({
      status: 'recommended',
      config: {
        model_engine: engine,
        ...nonLLMEngines[engine][0],
        worker_ip: 'worker:9999',
        enable_virtual_env: false,
      },
      reasons: [],
      warnings: [],
    });
    assert.equal(form.getFieldValue('model_engine'), engine);
    assert.equal(form.getFieldValue('quantization'), 'none');
    assert.equal(form.getFieldValue('model_uid'), 'keep-me');
    assert.deepEqual(form.getFieldValue('worker_ip'), ['worker:9999']);
    assert.ok(urls.includes(`/v1/engines/${modelType}/demo`));
  });
}

it('accepts audio without a format but rejects unknown audio quantization', () => {
  const response: RecommendationResponse = {
    status: 'recommended',
    config: { model_engine: 'PyTorch', worker_ip: 'host:1', enable_virtual_env: false },
    reasons: [],
    warnings: [],
  };
  const catalog = {
    PyTorch: [{ model_format: null }],
  } as unknown as import('@/types/services').ModelEngine;
  const patch = recommendationPatch(response, {}, catalog, 'audio');
  assert.equal(patch?.model_engine, 'PyTorch');
  assert.equal(patch?.model_format, undefined);
  assert.ok(!('model_size_in_billions' in patch!));
  assert.throws(() =>
    recommendationPatch(
      { ...response, config: { ...response.config!, quantization: 'unknown' } },
      {},
      catalog,
      'audio',
      ['none']
    )
  );
});

it('discards a pending recommendation when the model type changes', async () => {
  await start();
  await render(model, 'embedding');
  await finish();
  assert.notEqual(form.getFieldValue('model_engine'), 'vLLM');
  assert.notDeepEqual(form.getFieldValue('worker_ip'), ['pinned:9999']);
});

for (const modelType of ['embedding', 'rerank', 'audio']) {
  it(`defaults ${modelType} to auto when GPU count is zero and honors explicit CPU`, async () => {
    await act(async () => {
      root.render(null);
    });
    form = formModule.createForm();
    const engine = modelType === 'audio' ? 'MLX' : 'sentence_transformers';
    const format = modelType === 'audio' ? 'mlx' : 'pytorch';
    request.get = (async (url: string) =>
      url.startsWith('/v1/engines/')
        ? { [engine]: [{ model_format: format, quantization: 'none' }] }
        : []) as typeof request.get;
    await render(
      { ...model, modelSpecs: [{ model_format: format, quantization: 'none' }] } as CatalogModel,
      modelType,
      0
    );
    assert.equal(form.getFieldValue('n_gpu'), 'auto');
    await start();
    assert.equal(
      (posts.at(-1)!.data as { constraints: { n_gpu: unknown } }).constraints.n_gpu,
      'auto'
    );
    await finish({
      status: 'recommended',
      config: {
        model_engine: engine,
        model_format: format,
        quantization: 'none',
        worker_ip: 'mac:9999',
        enable_virtual_env: true,
      },
      reasons: [],
      warnings: [],
    });
    assert.equal(form.getFieldValue('model_engine'), engine);
    assert.equal(form.getFieldValue('n_gpu'), 'auto');
    await act(async () => {
      form.setFieldValue('n_gpu', 'CPU');
    });
    await start();
    assert.equal(
      (posts.at(-1)!.data as { constraints: { n_gpu: unknown } }).constraints.n_gpu,
      null
    );
    await finish({ status: 'no_recommendation', config: null, reasons: [], warnings: [] });
    assert.equal(form.getFieldValue('n_gpu'), 'CPU');
  });
}

it('exposes GPU device choices only when detected and preserves existing model-type rules', () => {
  for (const modelType of ['embedding', 'rerank', 'audio'] as RequestModelType[]) {
    assert.deepEqual(getNGpuOptions(modelType, 2, true), ['auto', 'GPU', 'CPU']);
    assert.deepEqual(getNGpuOptions(modelType, 0, true), ['auto', 'CPU']);
    assert.deepEqual(getNGpuOptions(modelType, -1, true), ['auto', 'CPU']);
  }

  for (const modelType of ['LLM', 'image'] as RequestModelType[]) {
    assert.deepEqual(getNGpuOptions(modelType, 2, modelType === 'LLM'), ['auto', 'CPU', 1, 2]);
    assert.deepEqual(getNGpuOptions(modelType, 0, modelType === 'LLM'), ['auto', 'CPU']);
  }

  for (const modelType of ['video', 'world'] as RequestModelType[]) {
    assert.deepEqual(getNGpuOptions(modelType, 2, false), ['GPU', 'CPU']);
    assert.deepEqual(getNGpuOptions(modelType, 0, false), ['CPU']);
    assert.deepEqual(getNGpuOptions(modelType, -1, false), ['CPU']);
  }
});

it('defaults 3D placement to auto and restores it from launch history', () => {
  assert.deepEqual(getNGpuOptions(ModelType.ThreeD, 2, false), ['auto', 'GPU', 'CPU']);
  assert.deepEqual(getNGpuOptions(ModelType.ThreeD, 0, false), ['auto', 'CPU']);
  assert.equal(transformFetchToForm({ model_type: ModelType.ThreeD, n_gpu: 'auto' }).n_gpu, 'auto');
});

it('shows the audio GPU index field only after selecting GPU', async () => {
  await render(model, 'audio', 2);
  assert.doesNotMatch(document.body.textContent!, /GPU Idx/);

  await act(async () => {
    form.setFieldValue('n_gpu', 'GPU');
  });
  assert.match(document.body.textContent!, /GPU Idx/);

  await act(async () => {
    form.setFieldValue('n_gpu', 'CPU');
  });
  assert.doesNotMatch(document.body.textContent!, /GPU Idx/);
});

it('restores explicit GPU and auto history according to model capabilities', () => {
  const { transformFetchToForm } = require('../utils') as typeof import('../utils');

  for (const model_type of ['embedding', 'rerank', 'audio']) {
    assert.equal(transformFetchToForm({ model_type, n_gpu: 'GPU' }).n_gpu, 'GPU');
    assert.equal(transformFetchToForm({ model_type, n_gpu: 'auto' }).n_gpu, 'auto');
    assert.equal(transformFetchToForm({ model_type, n_gpu: null }).n_gpu, 'CPU');
    assert.equal(transformFetchToForm({ model_type, n_gpu: 'CPU' }).n_gpu, 'CPU');
  }

  for (const model_type of ['LLM', 'image']) {
    assert.equal(transformFetchToForm({ model_type, n_gpu: 'auto' }).n_gpu, 'auto');
    assert.equal(transformFetchToForm({ model_type, n_gpu: 2 }).n_gpu, 2);
  }

  for (const model_type of ['world', 'video', 'flexible']) {
    assert.equal(transformFetchToForm({ model_type, n_gpu: 'GPU' }).n_gpu, 'GPU');
    assert.equal(transformFetchToForm({ model_type, n_gpu: 'auto' }).n_gpu, 'GPU');
    assert.equal(transformFetchToForm({ model_type, n_gpu: null }).n_gpu, 'CPU');
  }
});

it('does not submit a hidden fixed GPU index in automatic device mode', () => {
  const { transformFormToFetch } = require('../utils') as typeof import('../utils');

  for (const model_type of ['embedding', 'rerank', 'audio']) {
    const values = transformFormToFetch({ model_type, n_gpu: 'auto', gpu_idx: '0' });

    assert.equal(values.n_gpu, 'auto');
    assert.equal(Object.hasOwn(values, 'gpu_idx'), false);
  }

  assert.deepEqual(
    transformFormToFetch({ model_type: 'LLM', n_gpu: 'auto', gpu_idx: '0,1' }).gpu_idx,
    [0, 1]
  );
});

it('reconciles Workers without dropping compatible or manually entered addresses', () => {
  const { reconcileWorkerSelectionForDevice } = require('../utils') as typeof import('../utils');
  const workerOptions = [
    { label: 'gpu:9999', value: 'gpu:9999', gpuCount: 2 },
    { label: 'cpu:9999', value: 'cpu:9999', gpuCount: 0 },
  ];

  assert.deepEqual(reconcileWorkerSelectionForDevice(['gpu:9999'], 'GPU', workerOptions), [
    'gpu:9999',
  ]);
  assert.deepEqual(reconcileWorkerSelectionForDevice(['gpu:9999'], 'auto', workerOptions), [
    'gpu:9999',
  ]);
  assert.deepEqual(reconcileWorkerSelectionForDevice(['gpu:9999'], 1, workerOptions), ['gpu:9999']);
  assert.deepEqual(reconcileWorkerSelectionForDevice(['gpu:9999'], 'CPU', workerOptions), [
    'gpu:9999',
  ]);
  assert.deepEqual(
    reconcileWorkerSelectionForDevice(
      ['gpu:9999', 'cpu:9999', 'manual:9999'],
      'GPU',
      workerOptions
    ),
    ['gpu:9999', 'manual:9999']
  );
});

it('clears GPU indexes only when the target device makes them incompatible', () => {
  const { reconcileGpuIndexesForDevice } = require('../utils') as typeof import('../utils');

  assert.equal(reconcileGpuIndexesForDevice('0', 'GPU', 'CPU', ModelType.Embedding), undefined);
  assert.equal(reconcileGpuIndexesForDevice('0', 'auto', 'GPU', ModelType.Embedding), '0');
  assert.equal(reconcileGpuIndexesForDevice('0', 'GPU', 'auto', ModelType.Embedding), undefined);
  assert.equal(reconcileGpuIndexesForDevice('0,1', 2, 1, ModelType.LLM), undefined);
  assert.equal(reconcileGpuIndexesForDevice('0,1', 2, 2, ModelType.LLM), '0,1');
  assert.equal(reconcileGpuIndexesForDevice('invalid', 2, 1, ModelType.LLM), 'invalid');
});

it('uses the context slider as a recommendation constraint and preserves it for launch and history', async () => {
  await render({ ...model, context_length: 262144 });
  const slider = document.querySelector('input[type="range"]') as HTMLInputElement;
  assert.ok(slider);
  assert.equal(slider.max, '262144');
  assert.equal(slider.value, '262144');
  assert.equal(form.getFieldValue('context_length'), undefined);
  await act(async () => {
    Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value')!.set!.call(
      slider,
      '32768'
    );
    slider.dispatchEvent(new window.Event('input', { bubbles: true }));
    slider.dispatchEvent(new window.Event('change', { bubbles: true }));
  });
  assert.equal(form.getFieldValue('context_length'), 32768);
  assert.equal(button().disabled, false);
  await start();
  assert.equal(
    (posts.at(-1)!.data as { constraints: { context_length: number } }).constraints.context_length,
    32768
  );
  await finish({ ...recommended, config: { ...recommended.config!, context_length: 32768 } });
  const {
    transformFormToFetch,
    transformFetchToForm,
    parseXinferenceCommand,
    generateCommandLineStatement,
  } = require('../utils') as typeof import('../utils');
  const payload = transformFormToFetch(form.getFieldsValue());
  assert.equal(payload.context_length, 32768);
  const command = generateCommandLineStatement(payload);
  assert.match(command, /--context-length 32768/);
  assert.equal(parseXinferenceCommand(command).context_length, 32768);
  const restored = transformFetchToForm(payload);
  assert.equal(restored.context_length, 32768);
  assert.ok(!restored.kwargs?.some((entry: { key: string }) => entry.key === 'context_length'));
  assert.equal(button().disabled, false);
  const reset = Array.from(document.querySelectorAll('button')).find(
    (b) => b.textContent === 'Model default'
  )!;
  await act(async () => reset.click());
  assert.equal(transformFormToFetch(form.getFieldsValue()).context_length, undefined);
});

it('does not send LLM context for other model types and rejects a changed context recommendation', async () => {
  assert.ok(
    !(
      'context_length' in
      recommendationRequest('demo', { context_length: 32768 }, 'audio').constraints
    )
  );
  await act(async () => form.setFieldValue('context_length', 32768));
  await start();
  await finish({ ...recommended, config: { ...recommended.config!, context_length: 8192 } });
  assert.match(document.body.textContent!, /Could not apply/);
  assert.equal(form.getFieldValue('context_length'), 32768);
});

it('accepts legacy recommendation engine context fields without copying them into extra parameters', () => {
  const patch = recommendationPatch(
    { ...recommended, config: { ...recommended.config!, max_model_len: 32768 } },
    {},
    engines as unknown as import('@/types/services').ModelEngine
  )!;
  assert.equal(patch.context_length, 32768);
  assert.ok(!('max_model_len' in patch));
});

it('keeps native defaults, exposes declared YaRN limits, and explains them in the question-mark tooltip', async () => {
  const get = request.get;
  request.get = (async (url: string, config?: { params?: unknown }) => {
    if (url.startsWith('/v1/engines/')) {
      return {
        ...engines,
        SGLang: engines.vLLM,
        MLX: [{ model_format: 'mlx', model_size_in_billions: 7, quantizations: ['4bit'] }],
      };
    }
    return get(url, config);
  }) as typeof request.get;
  await render({
    ...model,
    model_name: 'qwen3.8',
    context_length: 262144,
    context_length_extension: {
      max_context_length: 1000000,
      engines: ['vllm', 'sglang', 'mlx', 'llama.cpp'],
    },
  });
  await act(async () => form.setFieldValue('model_engine', 'vLLM'));
  const slider = document.querySelector('input[type="range"]') as HTMLInputElement;
  assert.equal(slider.max, '1000000');
  assert.equal(slider.value, '262144');
  assert.equal(form.getFieldValue('context_length'), undefined);
  for (const engine of ['SGLang', 'MLX', 'llama.cpp', 'vLLM']) {
    await act(async () => form.setFieldValue('model_engine', engine));
    assert.equal(slider.max, '1000000');
    assert.equal(slider.value, '262144');
  }

  const label = Array.from(document.querySelectorAll('label')).find((element) =>
    element.textContent?.includes('Context length')
  )!;
  const trigger = label.querySelector('svg')!.parentElement!;
  await act(async () => {
    const event = new window.MouseEvent('pointermove', { bubbles: true });
    Object.defineProperty(event, 'pointerType', { value: 'mouse' });
    trigger.dispatchEvent(event);
  });
  await act(async () => new Promise((resolve) => setTimeout(resolve, 400)));
  const tip = document.querySelector('[role="tooltip"]');
  assert.ok(tip, 'hovering the question mark should show a tooltip');
  assert.match(tip.textContent || '', /Native context: 262,144/);
  assert.match(tip.textContent || '', /extended maximum: 1,000,000/);
  assert.match(tip.textContent || '', /automatically enables YaRN at model launch/);

  await act(async () => form.setFieldValue('context_length', 1000000));
  assert.equal(slider.value, '1000000');
  const { transformFormToFetch } = require('../utils') as typeof import('../utils');
  const payload = transformFormToFetch(form.getFieldsValue());
  assert.equal(payload.context_length, 1000000);
  assert.equal(payload.hf_overrides, undefined);

  await act(async () => form.setFieldValue('model_engine', 'Transformers'));
  assert.equal(slider.max, '262144');
  await act(async () => {
    document
      .querySelector('form')!
      .dispatchEvent(new window.Event('submit', { bubbles: true, cancelable: true }));
  });
  assert.match(document.body.textContent || '', /Enter a whole number between 1 and 262144/);
  assert.match(document.querySelector('[role="tooltip"]')?.textContent || '', /not declared/);
});

function stubClipboardProperty(target: object, name: string, value: unknown) {
  const original = Object.getOwnPropertyDescriptor(target, name);
  Object.defineProperty(target, name, { configurable: true, writable: true, value });
  return () => {
    if (original) Object.defineProperty(target, name, original);
    else Reflect.deleteProperty(target, name);
  };
}

for (const clipboardState of ['unavailable', 'denied'] as const) {
  it(`copies the launch command inside the modal when the Clipboard API is ${clipboardState}`, async (t) => {
    t.after(
      stubClipboardProperty(
        navigator,
        'clipboard',
        clipboardState === 'unavailable'
          ? undefined
          : {
              writeText: async () => {
                throw new Error('Clipboard access denied');
              },
            }
      )
    );
    const dialog = document.querySelector('[role="dialog"]')!;
    let copied = '';
    t.after(
      stubClipboardProperty(document, 'execCommand', (command: string) => {
        assert.equal(command, 'copy');
        const active = document.activeElement;
        if (!(active instanceof window.HTMLTextAreaElement) || !dialog.contains(active))
          return false;
        copied = active.value.slice(active.selectionStart, active.selectionEnd);
        return true;
      })
    );
    const copyButton = document.querySelector(
      'button[aria-label="Copy as Command Line Command"]'
    ) as HTMLButtonElement;
    assert.ok(copyButton);
    copyButton.focus();
    await act(async () => copyButton.click());
    const { parseXinferenceCommand } = require('../utils') as typeof import('../utils');
    assert.match(copied, /^xinference launch /);
    assert.equal(parseXinferenceCommand(copied).model_engine, 'Transformers');
    assert.equal(parseXinferenceCommand(copied).model_name, 'demo');
    assert.equal(document.activeElement, copyButton);
    assert.equal(dialog.querySelector('textarea'), null);
    assert.equal(document.body.querySelector(':scope > textarea'), null);
  });
}

it('uses the Clipboard API when available without invoking the fallback', async (t) => {
  let copied = '';
  t.after(
    stubClipboardProperty(navigator, 'clipboard', {
      writeText: async (value: string) => {
        copied = value;
      },
    })
  );
  t.after(
    stubClipboardProperty(document, 'execCommand', () => {
      throw new Error('The legacy fallback should not run');
    })
  );
  const { copyToClipboard } = require('@/lib/utils') as typeof import('@/lib/utils');
  await copyToClipboard('modern clipboard');
  assert.equal(copied, 'modern clipboard');
});

for (const failure of ['rejected', 'throws', 'unsupported'] as const) {
  it(`reports a ${failure} fallback without leaving a textarea or losing focus`, async (t) => {
    t.after(stubClipboardProperty(navigator, 'clipboard', undefined));
    t.after(
      stubClipboardProperty(
        document,
        'execCommand',
        failure === 'unsupported'
          ? undefined
          : () => {
              if (failure === 'throws') throw new Error('Copy is blocked');
              return false;
            }
      )
    );
    const { toast } = require('sonner') as typeof import('sonner');
    const errors: unknown[] = [];
    const successes: unknown[] = [];
    t.mock.method(toast, 'error', (message: unknown) => {
      errors.push(message);
      return 1;
    });
    t.mock.method(toast, 'success', (message: unknown) => {
      successes.push(message);
      return 1;
    });
    const { copyToClipboard } = require('@/lib/utils') as typeof import('@/lib/utils');
    const focused = document.activeElement;
    await assert.doesNotReject(copyToClipboard('blocked clipboard'));
    assert.deepEqual(errors, ['Failed to copy']);
    assert.deepEqual(successes, []);
    assert.equal(document.activeElement, focused);
    assert.equal(document.querySelector('textarea'), null);
  });
}

it('copies outside a modal and restores the original input selection', async (t) => {
  await act(async () => root.render(<div />));
  const input = document.createElement('input');
  input.value = 'preserve selection';
  document.body.append(input);
  input.focus();
  input.setSelectionRange(2, 8, 'backward');
  t.after(stubClipboardProperty(navigator, 'clipboard', undefined));
  let copied = '';
  t.after(
    stubClipboardProperty(document, 'execCommand', () => {
      const active = document.activeElement;
      if (!(active instanceof window.HTMLTextAreaElement)) return false;
      copied = active.value.slice(active.selectionStart, active.selectionEnd);
      return true;
    })
  );
  const { copyToClipboard } = require('@/lib/utils') as typeof import('@/lib/utils');
  await copyToClipboard('outside modal');
  assert.equal(copied, 'outside modal');
  assert.equal(document.activeElement, input);
  assert.equal(input.selectionStart, 2);
  assert.equal(input.selectionEnd, 8);
  assert.equal(input.selectionDirection, 'backward');
  assert.equal(document.querySelector('textarea'), null);
});
