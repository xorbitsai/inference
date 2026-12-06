/* eslint-disable @typescript-eslint/no-require-imports -- UI modules must load after jsdom setup. */
import assert from 'node:assert/strict';
import { afterEach, beforeEach, describe, it } from 'node:test';
import React, { act } from 'react';
// @ts-expect-error -- jsdom does not publish declarations in this dependency tree.
import { JSDOM } from 'jsdom';
import type { Root } from 'react-dom/client';
import { ModelType } from '@/constants';
import type { FormInstance, FormValues } from '@/types/form';
import type { LaunchConfigHistoryItem } from './launch-history';

declare global {
  var IS_REACT_ACT_ENVIRONMENT: boolean | undefined;
}

const dom = new JSDOM('<!doctype html><html><body></body></html>', {
  url: 'http://localhost',
});
Object.assign(globalThis, {
  window: dom.window,
  document: dom.window.document,
  localStorage: dom.window.localStorage,
  Element: dom.window.Element,
  HTMLElement: dom.window.HTMLElement,
  Node: dom.window.Node,
  MutationObserver: dom.window.MutationObserver,
  Event: dom.window.Event,
  EventTarget: dom.window.EventTarget,
  CustomEvent: dom.window.CustomEvent,
  MouseEvent: dom.window.MouseEvent,
  KeyboardEvent: dom.window.KeyboardEvent,
  FocusEvent: dom.window.FocusEvent,
  getComputedStyle: dom.window.getComputedStyle,
  requestAnimationFrame: (callback: FrameRequestCallback) => setTimeout(callback, 0),
  cancelAnimationFrame: (id: number) => clearTimeout(id),
});
Object.defineProperty(globalThis, 'navigator', {
  configurable: true,
  value: dom.window.navigator,
});
for (const key of Reflect.ownKeys(dom.window)) {
  if (!(key in globalThis)) {
    Object.defineProperty(globalThis, key, Object.getOwnPropertyDescriptor(dom.window, key)!);
  }
}

const { createRoot } = require('react-dom/client') as typeof import('react-dom/client');
const { I18nProvider } =
  require('@/contexts/i18n-context') as typeof import('@/contexts/i18n-context');
const { GlobalProvider } =
  require('@/contexts/global-context') as typeof import('@/contexts/global-context');
const { createForm } = require('@/hooks/use-form') as typeof import('@/hooks/use-form');
const { Form } = require('@/components/ui/form') as typeof import('@/components/ui/form');
const { FormField } =
  require('@/components/ui/form-field') as typeof import('@/components/ui/form-field');
const { Input } = require('@/components/ui/input') as typeof import('@/components/ui/input');
const { Select } = require('@/components/ui/select') as typeof import('@/components/ui/select');
const { buildLaunchHistoryValues, transformFormToFetch } =
  require('../utils') as typeof import('../utils');

let readHistory: () => LaunchConfigHistoryItem[] = () => [];
let refreshHistory: () => Promise<{
  history: LaunchConfigHistoryItem[];
  usedLocalFallback: boolean;
  syncFailed: boolean;
}> = async () => ({ history: [], usedLocalFallback: false, syncFailed: false });

const historyModulePath = require.resolve('./launch-history');
const actualHistoryModule = require(historyModulePath) as typeof import('./launch-history');
require.cache[historyModulePath]!.exports = {
  ...actualHistoryModule,
  readLaunchConfigHistory: () => readHistory(),
  refreshLaunchConfigHistory: () => refreshHistory(),
};

const ConfigCache = require('./config-cache').default as typeof import('./config-cache').default;
const { replaceLaunchHistoryFormSnapshot, useLaunchHistoryForm } =
  require('./use-launch-history-form') as typeof import('./use-launch-history-form');

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((promiseResolve) => {
    resolve = promiseResolve;
  });

  return { promise, resolve };
}

function historyItem(
  modelUid: string,
  updatedAt: number,
  data: FormValues,
  options: { modelName?: string; modelType?: string } = {}
): LaunchConfigHistoryItem {
  const modelName = options.modelName ?? 'demo';
  const modelType = options.modelType ?? ModelType.LLM;
  return {
    data: {
      ...data,
      model_name: modelName,
      model_type: modelType,
      model_uid: modelUid,
    },
    model_name: modelName,
    model_uid: modelUid,
    created_by: '',
    updated_at: updatedAt,
    autostart_enabled: false,
    source: 'local',
    pending_sync: false,
    is_owner: true,
  };
}

interface HarnessProps {
  form: FormInstance;
  initialItem?: LaunchConfigHistoryItem;
  onSubmit?: (values: FormValues) => void;
}

function Harness({ form, initialItem, onSubmit }: HarnessProps) {
  const { markFormEdited, handleHistoryRefreshed } = useLaunchHistoryForm(form, true, 'demo');

  React.useLayoutEffect(() => {
    replaceLaunchHistoryFormSnapshot(form, initialItem);
  }, [form, initialItem]);

  return (
    <GlobalProvider initClusterAuth={{ auth: false }}>
      <I18nProvider initialLocale="en">
        <ConfigCache
          form={form}
          modelName="demo"
          modelType={ModelType.LLM}
          onHistoryRefreshed={handleHistoryRefreshed}
          onUserChange={markFormEdited}
        />
        <Form
          form={form}
          initialValues={{
            model_name: 'demo',
            model_type: 'LLM',
            model_engine: 'Transformers',
          }}
          onUserChange={markFormEdited}
          onFinish={(values) => onSubmit?.(transformFormToFetch(values))}
        >
          <FormField hidden name="model_name" />
          <FormField hidden name="model_type" />
          <FormField name="model_uid">
            <Input />
          </FormField>
          <FormField name="model_engine">
            <Select
              className="engine-select"
              allowClear={false}
              options={[
                { label: 'Transformers', value: 'Transformers' },
                { label: 'vLLM', value: 'vLLM' },
              ]}
            />
          </FormField>
          <FormField name="model_path">
            <Input />
          </FormField>
          <button type="submit">Launch</button>
        </Form>
      </I18nProvider>
    </GlobalProvider>
  );
}

async function click(element: Element | null) {
  if (!(element instanceof HTMLElement)) {
    throw new Error(`Element was not found: ${document.body.textContent}`);
  }

  try {
    await act(async () => {
      element.click();
    });
  } catch (error) {
    if (error instanceof AggregateError) {
      throw new Error(error.errors.map((item) => String(item?.stack ?? item)).join('\n'));
    }
    throw error;
  }
}

async function flush() {
  await act(async () => {
    await Promise.resolve();
  });
}

describe('launch history form integration', () => {
  it('keeps the UI device choice in history while preserving launch payload fields', () => {
    const cases: Array<
      [
        FormValues['model_type'],
        FormValues['n_gpu'],
        FormValues['n_gpu'],
        FormValues['n_gpu'],
        boolean,
      ]
    > = [
      [ModelType.Embedding, 'GPU', 'auto', 'GPU', true],
      [ModelType.Embedding, 'auto', 'auto', 'auto', false],
      [ModelType.Embedding, 'CPU', null, 'CPU', false],
      [ModelType.LLM, 2, 2, 2, true],
    ];

    for (const [modelType, nGpu, expectedLaunchNGpu, expectedHistoryNGpu, expectsGpuIdx] of cases) {
      const formValues: FormValues = {
        model_name: 'demo',
        model_type: modelType,
        model_uid: 'requested-uid',
        replica_placement_mode: 'auto',
        n_gpu: nGpu,
        worker_ip: ['gpu-worker:9999'],
        gpu_idx: '0',
      };
      const launchRequestValues = transformFormToFetch(formValues);
      const launchedValues: FormValues = {
        ...launchRequestValues,
        model_uid: 'server-uid',
      };
      const historyValues = buildLaunchHistoryValues(formValues, launchedValues);

      assert.equal(launchRequestValues.n_gpu, expectedLaunchNGpu);
      assert.equal(launchedValues.n_gpu, expectedLaunchNGpu);
      assert.equal(historyValues.data.n_gpu, expectedLaunchNGpu);
      assert.equal(historyValues.uiData.n_gpu, expectedHistoryNGpu);
      assert.equal(historyValues.data.worker_ip, 'gpu-worker:9999');
      if (expectsGpuIdx) {
        assert.deepEqual(historyValues.data.gpu_idx, [0]);
      } else {
        assert.equal(Object.hasOwn(historyValues.data, 'gpu_idx'), false);
      }
      assert.equal(historyValues.data.model_uid, 'server-uid');
    }
  });

  it('does not restore global placement fields into custom replica history', () => {
    const formValues = {
      model_name: 'demo',
      model_type: ModelType.Embedding,
      replica_placement_mode: 'custom',
      n_worker: 1,
      n_gpu: 'GPU',
      worker_ip: ['global-worker:9999'],
      gpu_idx: '0',
      replica_config: [
        {
          replica_uid: 'replica-0',
          worker_ip: 'replica-worker:9999',
          gpu_idx: '1',
        },
      ],
    };
    const launchedValues = {
      ...transformFormToFetch(formValues),
      n_worker: 1,
      n_gpu: 'auto',
      worker_ip: 'global-worker:9999',
      gpu_idx: [0],
    };
    const historyValues = buildLaunchHistoryValues(formValues, launchedValues);

    for (const key of ['n_worker', 'n_gpu', 'worker_ip', 'gpu_idx']) {
      assert.equal(Object.hasOwn(historyValues.data, key), false);
    }
    assert.deepEqual(historyValues.uiData, {});
    assert.deepEqual(historyValues.data.replica_config, [
      {
        role: 'hybrid',
        replica_uid: 'replica-0',
        devices: [
          {
            worker_ip: 'replica-worker:9999',
            n_gpu: 1,
            gpu_idx: [1],
          },
        ],
      },
    ]);
  });

  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    globalThis.IS_REACT_ACT_ENVIRONMENT = true;
    window.localStorage.clear();
    container = document.createElement('div');
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    document.body.innerHTML = '';
    readHistory = () => [];
    refreshHistory = async () => ({
      history: [],
      usedLocalFallback: false,
      syncFailed: false,
    });
  });

  it('keeps a custom Select choice made before history refresh completes', async () => {
    const local = historyItem('local', 1, {
      model_engine: 'Transformers',
      model_path: '/local/path',
    });
    const server = historyItem('server', 2, {
      model_engine: 'Transformers',
      model_path: '/server/path',
    });
    const refresh = deferred<{
      history: LaunchConfigHistoryItem[];
      usedLocalFallback: boolean;
      syncFailed: boolean;
    }>();
    readHistory = () => [local];
    refreshHistory = () => refresh.promise;
    const form = createForm();

    await act(async () => {
      root.render(<Harness form={form} initialItem={local} />);
    });

    await click(container.querySelector('.engine-select > div'));
    await click(document.querySelector('[data-slot="select-option"]:last-of-type'));
    assert.equal(form.getFieldValue('model_engine'), 'vLLM');

    await act(async () => {
      refresh.resolve({ history: [server], usedLocalFallback: false, syncFailed: false });
      await refresh.promise;
    });

    assert.equal(form.getFieldValue('model_engine'), 'vLLM');
  });

  it('keeps an explicitly selected older history item before refresh completes', async () => {
    const older = historyItem('older', 1, {
      model_engine: 'vLLM',
      model_path: '/older/path',
    });
    const server = historyItem('server', 3, {
      model_engine: 'Transformers',
      model_path: '/server/path',
    });
    const refresh = deferred<{
      history: LaunchConfigHistoryItem[];
      usedLocalFallback: boolean;
      syncFailed: boolean;
    }>();
    readHistory = () => [older];
    refreshHistory = () => refresh.promise;
    const form = createForm();

    await act(async () => {
      root.render(<Harness form={form} />);
    });

    await click(
      Array.from(container.querySelectorAll('button')).find((item) =>
        item.textContent?.includes('Config Cache')
      ) ?? null
    );
    await flush();
    await click(
      Array.from(document.querySelectorAll('button')).find((item) => item.textContent === 'Use') ??
        null
    );

    assert.equal(form.getFieldValue('model_uid'), 'older');
    assert.equal(form.getFieldValue('model_path'), '/older/path');

    await act(async () => {
      refresh.resolve({ history: [server], usedLocalFallback: false, syncFailed: false });
      await refresh.promise;
    });

    assert.equal(form.getFieldValue('model_uid'), 'older');
    assert.equal(form.getFieldValue('model_path'), '/older/path');
  });

  it('keeps a new configuration started before refresh completes', async () => {
    const local = historyItem('local', 1, {
      model_engine: 'vLLM',
      model_path: '/local/path',
    });
    const server = historyItem('server', 2, {
      model_engine: 'vLLM',
      model_path: '/server/path',
    });
    const refresh = deferred<{
      history: LaunchConfigHistoryItem[];
      usedLocalFallback: boolean;
      syncFailed: boolean;
    }>();
    readHistory = () => [local];
    refreshHistory = () => refresh.promise;
    const form = createForm();

    await act(async () => {
      root.render(<Harness form={form} initialItem={local} />);
    });

    await click(
      Array.from(container.querySelectorAll('button')).find((item) =>
        item.textContent?.includes('Config Cache')
      ) ?? null
    );
    await flush();
    await click(
      Array.from(document.querySelectorAll('button')).find(
        (item) => item.textContent === 'New Cache'
      ) ?? null
    );

    assert.equal(form.getFieldValue('model_uid'), undefined);
    assert.equal(form.getFieldValue('model_path'), undefined);

    await act(async () => {
      refresh.resolve({ history: [server], usedLocalFallback: false, syncFailed: false });
      await refresh.promise;
    });

    assert.equal(form.getFieldValue('model_uid'), undefined);
    assert.equal(form.getFieldValue('model_path'), undefined);
  });

  it('keeps a confirmed same-type template when history refresh completes later', async () => {
    const template = historyItem(
      'other-uid',
      1,
      {
        model_engine: 'vLLM',
        model_path: '/other/path',
      },
      { modelName: 'other-model' }
    );
    const server = historyItem('server', 2, {
      model_engine: 'Transformers',
      model_path: '/server/path',
    });
    const refresh = deferred<{
      history: LaunchConfigHistoryItem[];
      usedLocalFallback: boolean;
      syncFailed: boolean;
    }>();
    readHistory = () => [template];
    refreshHistory = () => refresh.promise;
    const form = createForm();
    const submitted: FormValues[] = [];

    await act(async () => {
      root.render(<Harness form={form} onSubmit={(values) => submitted.push(values)} />);
    });

    await click(
      Array.from(container.querySelectorAll('button')).find((item) =>
        item.textContent?.includes('Config Cache')
      ) ?? null
    );
    await flush();
    await click(
      Array.from(document.querySelectorAll('button')).find(
        (item) => item.textContent === 'Use as Template'
      ) ?? null
    );
    await flush();
    await click(
      Array.from(document.querySelectorAll('button'))
        .filter((item) => item.textContent === 'Use as Template')
        .at(-1) ?? null
    );

    assert.equal(form.getFieldValue('model_name'), 'demo');
    assert.equal(form.getFieldValue('model_type'), ModelType.LLM);
    assert.equal(form.getFieldValue('model_uid'), undefined);
    assert.equal(form.getFieldValue('model_path'), '/other/path');

    await act(async () => {
      refresh.resolve({ history: [server], usedLocalFallback: false, syncFailed: false });
      await refresh.promise;
    });

    assert.equal(form.getFieldValue('model_path'), '/other/path');

    await click(
      Array.from(container.querySelectorAll('button')).find(
        (item) => item.textContent === 'Launch'
      ) ?? null
    );
    assert.equal(submitted.length, 1);
    assert.equal(submitted[0].model_name, 'demo');
    assert.equal(submitted[0].model_type, ModelType.LLM);
    assert.equal(submitted[0].model_path, '/other/path');
  });

  it('does not offer a different-type history as a launch template', async () => {
    const audioHistory = historyItem(
      'audio-uid',
      1,
      { model_path: '/audio/path' },
      { modelName: 'whisper', modelType: ModelType.Audio }
    );
    const refresh = deferred<{
      history: LaunchConfigHistoryItem[];
      usedLocalFallback: boolean;
      syncFailed: boolean;
    }>();
    readHistory = () => [audioHistory];
    refreshHistory = () => refresh.promise;
    const form = createForm();
    const submitted: FormValues[] = [];

    await act(async () => {
      root.render(<Harness form={form} onSubmit={(values) => submitted.push(values)} />);
    });

    await click(
      Array.from(container.querySelectorAll('button')).find((item) =>
        item.textContent?.includes('Config Cache')
      ) ?? null
    );
    await flush();

    assert.equal(
      Array.from(document.querySelectorAll('button')).some(
        (item) => item.textContent === 'Use as Template'
      ),
      false
    );
    assert.equal(form.getFieldValue('model_type'), ModelType.LLM);
    assert.equal(form.getFieldValue('model_path'), undefined);

    await click(
      Array.from(container.querySelectorAll('button')).find(
        (item) => item.textContent === 'Launch'
      ) ?? null
    );
    assert.equal(submitted.length, 1);
    assert.equal(submitted[0].model_type, ModelType.LLM);
    assert.equal(Object.hasOwn(submitted[0], 'model_path'), false);
  });

  it('replaces a cached snapshot and excludes stale optional fields from launch payload', async () => {
    const local = historyItem('same', 1, {
      model_engine: 'Transformers',
      model_path: '/stale/path',
    });
    const server = historyItem('same', 2, {
      model_engine: 'vLLM',
    });
    const refresh = deferred<{
      history: LaunchConfigHistoryItem[];
      usedLocalFallback: boolean;
      syncFailed: boolean;
    }>();
    readHistory = () => [local];
    refreshHistory = () => refresh.promise;
    const form = createForm();
    const submitted: FormValues[] = [];
    const onSubmit = (values: FormValues) => submitted.push(values);

    await act(async () => {
      root.render(<Harness form={form} initialItem={local} onSubmit={onSubmit} />);
    });

    assert.equal(form.getFieldValue('model_path'), '/stale/path');

    await act(async () => {
      refresh.resolve({ history: [server], usedLocalFallback: false, syncFailed: false });
      await refresh.promise;
    });

    assert.equal(form.getFieldValue('model_engine'), 'vLLM');
    assert.equal(form.getFieldValue('model_path'), undefined);

    await click(
      Array.from(container.querySelectorAll('button')).find(
        (item) => item.textContent === 'Launch'
      ) ?? null
    );

    assert.equal(submitted.length, 1);
    assert.equal(Object.hasOwn(submitted[0], 'model_path'), false);
  });
});

for (const transition of ['replacement', 'rotation'] as const) {
  it(
    'keeps launch-history batches and cache writes with their starting login: ' + transition,
    async (context) => {
      const auth = (id: number) =>
        'header.' +
        Buffer.from(JSON.stringify({ user_id: id, sub: 'user-' + id })).toString('base64url') +
        '.signature';
      window.localStorage.clear();
      window.localStorage.setItem('token', auth(1));
      window.localStorage.setItem('xinference_auth_session', 'history-A');
      const request = require('@/lib/request').default as typeof import('@/lib/request').default;
      const { storageKey: keyA } = actualHistoryModule.getLaunchHistoryContext(true);
      const pending = ['one', 'two'].map((uid) => ({
        ...historyItem(uid, 100, {}),
        pending_sync: true,
      }));
      actualHistoryModule.writeLaunchConfigHistory(pending, true);
      let posts = 0;
      context.mock.method(
        request,
        'post',
        async <T,>(_url: string, _body: unknown, config?: import('axios').AxiosRequestConfig) => {
          assert.equal(config?._auth?.session, 'history-A');
          posts++;
          window.localStorage.setItem(
            'token',
            transition === 'rotation' ? auth(1) + '-rotated' : auth(2)
          );
          if (transition === 'replacement')
            window.localStorage.setItem('xinference_auth_session', 'history-B');
          return {} as T;
        }
      );
      context.mock.method(request, 'get', async <T,>() => [] as T);
      const result = await actualHistoryModule.refreshLaunchConfigHistory('demo', true);
      assert.equal(posts, transition === 'replacement' ? 1 : 2);
      if (transition === 'replacement') {
        const { storageKey: keyB } = actualHistoryModule.getLaunchHistoryContext(true);
        assert.equal(
          window.localStorage.getItem(keyB!),
          null,
          'A history must not be copied into B cache'
        );
        assert.equal(JSON.parse(window.localStorage.getItem(keyA!)!)[0].pending_sync, true);
        assert.deepEqual(result.history, []);
        assert.equal(result.syncFailed, true);
      } else {
        assert.equal(
          actualHistoryModule.readLaunchConfigHistory(true).every((item) => !item.pending_sync),
          true
        );
        assert.equal(result.syncFailed, false);
      }
      window.localStorage.clear();
    }
  );
}

it('rejects a replaced launch owner before staging its completed configuration', async (context) => {
  const token = (id: number) =>
    'header.' +
    Buffer.from(JSON.stringify({ user_id: id, sub: 'user-' + id })).toString('base64url') +
    '.signature';
  window.localStorage.clear();
  window.localStorage.setItem('token', token(1));
  window.localStorage.setItem('xinference_auth_session', 'launch-A');
  const owner = actualHistoryModule.getLaunchHistoryContext(true);
  window.localStorage.setItem('token', token(2));
  window.localStorage.setItem('xinference_auth_session', 'login-B');
  const keyB = actualHistoryModule.getLaunchHistoryContext(true).storageKey!;
  const request = require('@/lib/request').default as typeof import('@/lib/request').default;
  let writes = 0;
  context.mock.method(request, 'post', async <T,>() => {
    writes++;
    return {} as T;
  });
  assert.equal(
    await actualHistoryModule.saveLaunchConfigHistory(
      { model_name: 'demo', model_uid: 'private-A' },
      true,
      {},
      owner
    ),
    false
  );
  assert.equal(writes, 0);
  assert.equal(window.localStorage.getItem(keyB), null);
  window.localStorage.clear();
});
