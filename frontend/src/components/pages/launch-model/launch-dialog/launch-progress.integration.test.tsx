/* eslint-disable @typescript-eslint/no-require-imports -- Load UI modules after jsdom. */
import assert from 'node:assert/strict';
import { afterEach, beforeEach, it } from 'node:test';
import React, { act } from 'react';
import { ModelType } from '@/constants';
// @ts-expect-error -- jsdom has no declarations in this dependency tree.
import { JSDOM } from 'jsdom';
import type { Root } from 'react-dom/client';
import type { FormInstance } from '@/types/form';
import type { DownloadProgressFile } from '@/types/services';
import type { Locale } from '@/types/common';
import type { CatalogModel, RequestModelType } from '../types';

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
let navigations: string[] = [];
require('next/navigation');
require.cache[require.resolve('next/navigation')]!.exports = {
  useRouter: () => ({ push: (url: string) => navigations.push(url) }),
};
const request = require('@/lib/request').default as typeof import('@/lib/request').default;
const { I18nProvider } =
  require('@/contexts/i18n-context') as typeof import('@/contexts/i18n-context');
const { GlobalProvider } =
  require('@/contexts/global-context') as typeof import('@/contexts/global-context');
const { translations } = require('@/i18n/translations') as typeof import('@/i18n/translations');
const LaunchDialog = require('./launch-dialog').default as typeof import('./launch-dialog').default;

const originalGet = request.get;
const originalPost = request.post;
const originalSetInterval = globalThis.setInterval;
const originalClearInterval = globalThis.clearInterval;
const originalDateNow = Date.now;
const model: CatalogModel = {
  model_name: 'demo',
  model_description: '',
  abilities: ['chat'],
  languages: [],
  modelSpecs: [],
};
let root: Root;
let polling = false;
let intervals: Map<number, () => void | Promise<void>>;
let nextIntervalId: number;
let now: number;
type ReplicaProgress = {
  replica_id: number;
  replica_model_uid: string;
  progress: number;
  stage: string;
  info: null;
  updated_at: null;
  download_files: DownloadProgressFile[];
  dependency_install_completed?: number;
  dependency_install_total?: number;
  dependency_install_plan?: string[];
  dependency_install_status?: 'performed' | 'skipped';
};
let progress: {
  progress: number;
  stage: string;
  download_files?: DownloadProgressFile[];
  replicas?: ReplicaProgress[];
};
let replicaStatuses: unknown[];
let failProgressOnce = false;
let failReplicasOnce = false;
let resolveLaunch!: (value: { model_uid: string }) => void;
let rejectLaunch!: (reason: Error) => void;
let resolveAutostart!: () => void;
let resolveDownload!: () => void;
let cancelRequest: Promise<unknown> | undefined;
let closed = false;

function rethrowWithDetails(error: unknown): never {
  if (error instanceof AggregateError) {
    throw new Error(error.errors.map((item) => item.stack || item).join('\n'));
  }
  throw error;
}

async function tick() {
  await act(async () => {
    for (const callback of [...intervals.values()]) await callback();
  });
}

async function renderDialog(
  visibleModel: CatalogModel | null = model,
  locale: Locale = 'en',
  modelType: RequestModelType = ModelType.LLM,
  authenticated = false,
  gpuAvailable = 1
) {
  localStorage.setItem('app_locale', locale);
  await act(async () => {
    root.render(
      <GlobalProvider key={String(authenticated)} initClusterAuth={{ auth: authenticated }}>
        <I18nProvider key={locale} initialLocale={locale}>
          <LaunchDialog
            model={visibleModel ?? undefined}
            modelType={modelType}
            gpuAvailable={gpuAvailable}
            onOpenChange={(open) => {
              closed = !open;
            }}
          />
        </I18nProvider>
      </GlobalProvider>
    );
  });
}

async function stop() {
  await act(async () => {
    Array.from(document.querySelectorAll('button'))
      .find((button) => button.textContent?.includes('Stop'))!
      .click();
  });
}

async function deploy() {
  await act(async () => {
    form.setFieldsValue({
      model_engine: 'Transformers',
      model_format: 'pytorch',
      model_size_in_billions: 7,
      quantization: 'none',
    });
  });
  try {
    await act(async () => {
      document
        .querySelector('form')!
        .dispatchEvent(new dom.window.Event('submit', { bubbles: true, cancelable: true }));
    });
  } catch (error) {
    rethrowWithDetails(error);
  }
  assert.equal(polling, true);
}

beforeEach(async () => {
  localStorage.clear();
  navigations = [];
  form = formModule.createForm();
  progress = { progress: 0, stage: 'pending' };
  replicaStatuses = [];
  failProgressOnce = false;
  failReplicasOnce = false;
  polling = false;
  intervals = new Map();
  nextIntervalId = 0;
  now = 1_000_000;
  Date.now = () => now;
  cancelRequest = undefined;
  closed = false;
  globalThis.setInterval = ((callback: () => void | Promise<void>) => {
    const id = ++nextIntervalId;
    intervals.set(id, callback);
    polling = true;
    return id as unknown as ReturnType<typeof setInterval>;
  }) as typeof setInterval;
  globalThis.clearInterval = ((id: number) => {
    intervals.delete(id);
    polling = intervals.size > 0;
  }) as typeof clearInterval;
  request.get = (async (url: string) => {
    if (url === '/v1/models/demo/progress') {
      if (failProgressOnce) {
        failProgressOnce = false;
        throw new Error('temporary progress error');
      }
      return progress;
    }
    if (url === '/v1/models/demo/replicas') {
      if (failReplicasOnce) {
        failReplicasOnce = false;
        throw new Error('temporary replica error');
      }
      return replicaStatuses;
    }
    if (url.startsWith('/v1/cache/models/') && url.endsWith('/progress')) return progress;
    if (url.startsWith('/v1/engines/')) {
      return {
        Transformers: [
          { model_format: 'pytorch', model_size_in_billions: 7, quantizations: ['none'] },
        ],
      };
    }
    if (url === '/v1/cluster/system_settings') return { download_source: 'auto' };
    return [];
  }) as typeof request.get;
  request.post = ((url: string) => {
    if (url === '/v1/models') {
      return new Promise<{ model_uid: string }>((resolve, reject) => {
        resolveLaunch = resolve;
        rejectLaunch = reject;
      });
    }
    if (url === '/v1/autostart/models') {
      return new Promise<void>((resolve) => {
        resolveAutostart = resolve;
      });
    }
    if (url === '/v1/cache/models') {
      return new Promise<void>((resolve) => {
        resolveDownload = resolve;
      });
    }
    if (url.endsWith('/cancel')) return cancelRequest ?? Promise.resolve({});
    return Promise.resolve({});
  }) as typeof request.post;
  const container = document.createElement('div');
  document.body.append(container);
  root = createRoot(container);
  try {
    await renderDialog();
  } catch (error) {
    rethrowWithDetails(error);
  }
});

afterEach(async () => {
  await act(async () => root.unmount());
  assert.equal(intervals.size, 0, 'unmount must clear both polling and elapsed-time intervals');
  document.body.innerHTML = '';
  request.get = originalGet;
  request.post = originalPost;
  globalThis.setInterval = originalSetInterval;
  globalThis.clearInterval = originalClearInterval;
  Date.now = originalDateNow;
});

for (const [uid, instancePath, query] of [
  ['qwen3.5#1', '/v1/models/qwen3.5%231', ''],
  ['team/qwen3.5#1', '/v1/model-instances', '?model_uid=team%2Fqwen3.5%231'],
]) {
  it(`uses the submitted UID ${uid} for launch polling and cancellation`, async () => {
    const paths: string[] = [];
    let submittedUid: string | undefined;
    const get = request.get;
    const post = request.post;
    request.get = ((url, ...args) => {
      if (url.startsWith(instancePath)) paths.push(url);
      return get(url, ...args);
    }) as typeof request.get;
    request.post = ((url, ...args) => {
      if (url === '/v1/models') submittedUid = (args[0] as { model_uid?: string }).model_uid;
      if (url.split('?')[0].endsWith('/cancel')) paths.push(url);
      return post(url, ...args);
    }) as typeof request.post;

    await act(async () => form.setFieldsValue({ model_uid: uid }));
    await deploy();
    assert.equal(submittedUid, uid);
    await act(async () => form.setFieldsValue({ model_uid: 'edited-after-submit' }));
    assert.equal(form.getFieldValue('model_uid'), 'edited-after-submit');
    await tick();
    await stop();

    assert.deepEqual(paths, [
      `${instancePath}/progress${query}`,
      `${instancePath}/replicas${query}`,
      `${instancePath}/cancel${query}`,
    ]);
  });
}

it('shows replica progress without an overall launch bar', async () => {
  await act(async () => {
    Array.from(document.querySelectorAll('label'))
      .find((label) => label.textContent?.includes('Autostart after successful launch'))!
      .querySelector<HTMLButtonElement>('[role="switch"]')!
      .click();
  });
  await deploy();
  assert.match(document.body.textContent!, /Waiting for replica status/);
  assert.equal(document.querySelector('[aria-label="Overall progress"]'), null);
  assert.doesNotMatch(document.body.textContent!, /launchModel\.noReplicaStatus/);

  failProgressOnce = true;
  replicaStatuses = [{ replica_id: 0, worker_address: 'worker:1234', status: 'CREATING' }];
  await tick();
  assert.equal(polling, true);
  assert.match(document.body.textContent!, /CREATING/);

  const replicaProgress: ReplicaProgress = {
    replica_id: 0,
    replica_model_uid: 'demo-0',
    progress: 0.4,
    stage: 'downloading',
    info: null,
    updated_at: null,
    download_files: [],
  };
  progress = { progress: 0.4, stage: 'downloading', replicas: [replicaProgress] };
  failReplicasOnce = true;
  await tick();
  assert.equal(polling, true);
  assert.match(document.body.textContent!, /Downloading model files/);
  assert.match(document.body.textContent!, /40%/);

  replicaProgress.progress = 0.8;
  replicaProgress.stage = 'loading';
  progress = { progress: 0.8, stage: 'loading', replicas: [replicaProgress] };
  await tick();
  assert.match(document.body.textContent!, /Preparing the runtime and loading the model/);
  assert.match(document.body.textContent!, /80%/);

  replicaProgress.progress = 1;
  progress = { progress: 1, stage: 'loading', replicas: [replicaProgress] };
  await tick();
  assert.match(document.body.textContent!, /99%/);
  assert.equal(polling, true);
  assert.equal(closed, false);

  replicaStatuses = [{ replica_id: 0, worker_address: 'worker:1234', status: 'READY' }];
  await tick();
  assert.match(document.body.textContent!, /Deploying model, waiting for replicas to be ready/);
  assert.equal(closed, false);
  await act(async () => resolveLaunch({ model_uid: 'demo' }));
  assert.equal(polling, false);
  assert.match(document.body.textContent!, /100%/);
  assert.match(document.body.textContent!, /Model is ready/);
  assert.match(document.body.textContent!, /Model is ready, finishing deployment/);
  assert.doesNotMatch(document.body.textContent!, /Waited \d+ seconds/);
  assert.equal(
    Array.from(document.querySelectorAll('button')).find((button) => button.textContent === 'Stop')!
      .disabled,
    true
  );
  assert.equal(closed, false);
  await act(async () => resolveAutostart());
  assert.equal(closed, true);
});

it('stops polling and clears progress when deployment fails', async () => {
  await deploy();
  progress = { progress: 0.8, stage: 'loading' };
  await tick();
  await act(async () => rejectLaunch(new Error('load failed')));
  assert.equal(polling, false);
  assert.equal(intervals.size, 0);
  assert.doesNotMatch(document.body.textContent!, /Waited \d+ seconds/);
  assert.doesNotMatch(document.body.textContent!, /Preparing the runtime and loading the model/);
});

it('shows the stage and progress for each replica independently', async () => {
  await deploy();
  replicaStatuses = [
    { replica_id: 0, worker_address: 'worker-a:1234', status: 'CREATING' },
    { replica_id: 1, worker_address: 'worker-b:1234', status: 'CREATING' },
  ];
  progress = {
    progress: 0.55,
    stage: 'downloading',
    replicas: [
      {
        replica_id: 0,
        replica_model_uid: 'demo-0',
        progress: 0.3,
        stage: 'downloading',
        info: null,
        updated_at: null,
        download_files: [],
      },
      {
        replica_id: 1,
        replica_model_uid: 'demo-1',
        progress: 0.8,
        stage: 'waiting_for_dependencies',
        info: null,
        updated_at: null,
        download_files: [],
      },
    ],
  };
  await tick();

  assert.equal(document.querySelector('[aria-label="Overall progress"]'), null);
  const replicaBar = (id: number) =>
    document.querySelector<HTMLElement>(`[role="progressbar"][aria-label^="Replica ${id}:"]`);
  assert.equal(replicaBar(0)?.getAttribute('aria-valuenow'), '30');
  assert.match(replicaBar(0)?.getAttribute('aria-label') ?? '', /Downloading model files/);
  assert.equal(replicaBar(1)?.getAttribute('aria-valuenow'), '80');
  assert.match(
    replicaBar(1)?.getAttribute('aria-label') ?? '',
    /Waiting to prepare model dependencies/
  );

  const downloadFile = (name: string): DownloadProgressFile => ({
    name,
    downloaded_bytes: 50,
    total_bytes: 100,
    progress: 0.5,
    speed_bytes_per_second: 10,
    elapsed_seconds: 5,
    eta_seconds: 5,
    status: 'downloading',
  });
  progress.replicas![0].download_files = [downloadFile('worker-a-model.bin')];
  progress.replicas![1].stage = 'downloading';
  progress.replicas![1].download_files = [downloadFile('worker-b-model.bin')];
  await tick();
  const replicaCard = (id: number) =>
    document.querySelector<HTMLElement>(`article[aria-label="Replica ${id}"]`);
  assert.match(replicaCard(0)?.textContent ?? '', /worker-a-model\.bin/);
  assert.doesNotMatch(replicaCard(0)?.textContent ?? '', /worker-b-model\.bin/);
  assert.match(replicaCard(1)?.textContent ?? '', /worker-b-model\.bin/);
  assert.doesNotMatch(replicaCard(1)?.textContent ?? '', /worker-a-model\.bin/);
  assert.equal(replicaCard(0)?.querySelectorAll('[data-slot="collapsible-trigger"]').length, 1);
  assert.equal(replicaCard(1)?.querySelectorAll('[data-slot="collapsible-trigger"]').length, 1);

  progress.replicas![1].download_files = [];
  progress.replicas![1].stage = 'installing_dependencies';
  progress.replicas![1].dependency_install_completed = 2;
  progress.replicas![1].dependency_install_total = 5;
  progress.replicas![1].dependency_install_plan = ['example==2.0', 'child-pkg==3.0'];
  await tick();
  assert.match(replicaBar(1)?.getAttribute('aria-label') ?? '', /Installing model dependencies/);
  assert.match(replicaCard(1)?.textContent ?? '', /Dependencies installed: 2 \/ 5/);
  assert.match(replicaCard(1)?.textContent ?? '', /Installation plan/);
  assert.match(replicaCard(1)?.textContent ?? '', /child-pkg==3\.0/);
  assert.doesNotMatch(replicaCard(0)?.textContent ?? '', /Dependencies installed/);
  progress.replicas![1].stage = 'loading';
  await tick();
  assert.match(replicaBar(1)?.getAttribute('aria-label') ?? '', /loading the model/);
  assert.match(replicaCard(1)?.textContent ?? '', /Dependencies installed: 2 \/ 5/);

  replicaStatuses = [
    { replica_id: 0, worker_address: 'worker-a:1234', status: 'READY' },
    { replica_id: 1, worker_address: 'worker-b:1234', status: 'ERROR' },
  ];
  progress.replicas![0].progress = 1;
  progress.replicas![1].progress = 1;
  await tick();
  assert.equal(replicaBar(0)?.getAttribute('aria-valuenow'), '100');
  assert.match(replicaBar(0)?.getAttribute('aria-label') ?? '', /Model is ready/);
  assert.equal(replicaBar(1)?.getAttribute('aria-valuenow'), '99');
  assert.match(replicaBar(1)?.getAttribute('aria-label') ?? '', /Replica failed to start/);
  await act(async () => rejectLaunch(new Error('replica failed')));
});

it('shows the dependency result when installation finishes between polls', async () => {
  await deploy();
  replicaStatuses = [{ replica_id: 0, worker_address: 'worker-a:1234', status: 'CREATING' }];
  progress = {
    progress: 0.82,
    stage: 'loading',
    replicas: [
      {
        replica_id: 0,
        replica_model_uid: 'demo-0',
        progress: 0.82,
        stage: 'loading',
        info: null,
        updated_at: null,
        download_files: [],
        dependency_install_completed: 2,
        dependency_install_total: 2,
        dependency_install_plan: ['example==2.0', 'child-pkg==3.0'],
      },
    ],
  };
  await tick();

  const replicaCard = document.querySelector<HTMLElement>('article[aria-label="Replica 0"]');
  assert.match(replicaCard?.textContent ?? '', /Dependencies installed: 2 \/ 2/);
});

it('explains when a replica reuses prepared dependencies', async () => {
  await deploy();
  replicaStatuses = [{ replica_id: 0, worker_address: 'worker-a:1234', status: 'CREATING' }];
  progress = {
    progress: 0.82,
    stage: 'loading',
    replicas: [
      {
        replica_id: 0,
        replica_model_uid: 'demo-0',
        progress: 0.82,
        stage: 'loading',
        info: null,
        updated_at: null,
        download_files: [],
        dependency_install_status: 'skipped',
      },
    ],
  };
  await tick();

  const replicaCard = document.querySelector<HTMLElement>('article[aria-label="Replica 0"]');
  assert.match(replicaCard?.textContent ?? '', /No dependency installation needed/);
});

it('stops polling and clears progress when deployment is cancelled', async () => {
  await deploy();
  progress = { progress: 0.8, stage: 'loading' };
  await tick();
  await act(async () => {
    Array.from(document.querySelectorAll('button'))
      .find((button) => button.textContent?.includes('Stop'))!
      .click();
  });
  assert.equal(polling, false);
  assert.equal(intervals.size, 0);
  assert.doesNotMatch(document.body.textContent!, /Preparing the runtime and loading the model/);
  await act(async () => rejectLaunch(new Error('cancelled')));
});

it('provides the deployment stage and empty replica labels in every locale', () => {
  for (const locale of ['zh', 'zh-TW', 'en', 'ja', 'ko'] as const) {
    const labels = translations[locale].launchModel;
    for (const key of [
      'noReplicaStatus',
      'launchWaiting',
      'launchElapsed',
      'launchWaitHint',
      'launchCanceling',
      'launchFinishing',
      'overallProgress',
      'stagePreparing',
      'stageDownloading',
      'stageWaitingDependencies',
      'stageInstallingDependencies',
      'dependencyInstallCount',
      'dependencyInstallPlan',
      'dependencyInstallSkipped',
      'stageLoading',
      'stageReady',
      'stageFailed',
    ] as const) {
      assert.ok(labels[key]);
      assert.doesNotMatch(labels[key], /^launchModel\./);
    }
  }
});

it('does not navigate or close another page when a launch completes after unmount', async () => {
  await deploy();
  await act(async () => root.unmount());
  await act(async () => resolveLaunch({ model_uid: 'demo' }));
  assert.deepEqual(navigations, []);
  assert.equal(closed, false);
  assert.equal(polling, false);
});

it('does not navigate when a background launch completes after closing its dialog', async () => {
  await deploy();
  const close = document.querySelector<HTMLButtonElement>('[data-slot="dialog-close"]')!;
  assert.ok(close);
  await act(async () => close.click());
  assert.equal(closed, true);
  assert.equal(polling, false);
  await act(async () => resolveLaunch({ model_uid: 'demo' }));
  assert.deepEqual(navigations, []);
});

it('shows waiting immediately and measures elapsed wall time independently of polling', async () => {
  assert.doesNotMatch(document.body.textContent!, /Deploying model, waiting/);
  await deploy();
  assert.match(document.body.textContent!, /Deploying model, waiting for replicas to be ready/);
  assert.match(document.body.textContent!, /Waited 0 seconds/);
  assert.match(document.body.textContent!, /Model preparation, downloading, and loading may take/);
  assert.match(document.body.textContent!, /Waiting for replica status/);

  // One refresh after a long gap must use elapsed time, not the number of callbacks.
  now += 181_900;
  failProgressOnce = true;
  failReplicasOnce = true;
  await tick();
  assert.match(document.body.textContent!, /Waited 181 seconds/);
  const elapsed = Array.from(document.querySelectorAll('span')).find((span) =>
    span.textContent?.includes('Waited 181 seconds')
  )!;
  assert.equal(elapsed.getAttribute('aria-live'), 'off');
  assert.equal(elapsed.closest('[role="status"], [aria-live="polite"]'), null);

  replicaStatuses = [{ replica_id: 0, worker_address: 'worker:1234', status: 'READY' }];
  progress = { progress: 1, stage: 'completed' };
  now += 3000;
  await tick();
  assert.match(document.body.textContent!, /Waited 184 seconds/);
  assert.match(document.body.textContent!, /Deploying model, waiting/);
  assert.equal(closed, false);
  await act(async () => resolveLaunch({ model_uid: 'demo' }));
  assert.equal(intervals.size, 0);
  assert.equal(closed, true);
});

it('resets the elapsed time when retrying after failure', async () => {
  await deploy();
  now += 60_000;
  await tick();
  assert.match(document.body.textContent!, /Waited 60 seconds/);
  await act(async () => rejectLaunch(new Error('failed')));
  assert.equal(intervals.size, 0);
  await deploy();
  assert.match(document.body.textContent!, /Waited 0 seconds/);
  now += 2500;
  await tick();
  assert.match(document.body.textContent!, /Waited 2 seconds/);
});

it('keeps the original elapsed time when cancellation fails', async () => {
  await deploy();
  let rejectCancel!: (error: Error) => void;
  cancelRequest = new Promise((_, reject) => {
    rejectCancel = reject;
  });
  now += 5000;
  await tick();
  await stop();
  assert.match(document.body.textContent!, /Canceling deployment, please wait/);
  now += 10_000;
  await tick();
  assert.match(document.body.textContent!, /Waited 15 seconds/);
  await act(async () => rejectCancel(new Error('cancel failed')));
  assert.match(document.body.textContent!, /Deploying model, waiting/);
  assert.match(document.body.textContent!, /Waited 15 seconds/);
  assert.equal(closed, false);
  assert.equal(intervals.size, 2);
});

it('ignores a canceled launch completing during the next deployment', async () => {
  await deploy();
  const oldResolve = resolveLaunch;
  await stop();
  assert.equal(intervals.size, 0);
  await deploy();
  now += 7000;
  await tick();
  await act(async () => oldResolve({ model_uid: 'demo' }));
  assert.match(document.body.textContent!, /Deploying model, waiting/);
  assert.match(document.body.textContent!, /Waited 7 seconds/);
  assert.equal(intervals.size, 2);
  assert.equal(closed, false);
  assert.deepEqual(navigations, []);
});

it('cleans up on external close and isolates old requests and timers after reopening', async () => {
  await deploy();
  const oldResolve = resolveLaunch;
  const oldTimer = [...intervals.values()][1];
  const get = request.get;
  let resolveOldProgress!: (value: unknown) => void;
  request.get = ((url: string) =>
    url === '/v1/models/demo/progress'
      ? new Promise<unknown>((resolve) => {
          resolveOldProgress = resolve;
        })
      : get(url)) as typeof request.get;
  let inFlight!: Promise<void>;
  await act(async () => {
    inFlight = Promise.resolve([...intervals.values()][0]());
  });
  await renderDialog(null);
  assert.equal(intervals.size, 0);
  request.get = get;
  now += 100_000;
  await renderDialog();
  await deploy();
  now += 4000;
  await tick();
  await act(async () => {
    await oldTimer();
    resolveOldProgress({ progress: 0.9, stage: 'failed' });
    await inFlight;
    oldResolve({ model_uid: 'demo' });
  });
  assert.match(document.body.textContent!, /Waited 4 seconds/);
  assert.match(document.body.textContent!, /Deploying model, waiting/);
  assert.match(document.body.textContent!, /Waiting for replica status/);
  assert.equal(intervals.size, 2);
  assert.equal(closed, false);
  assert.deepEqual(navigations, []);
});

it('shows only download progress for download-only operations', async () => {
  await act(async () => {
    form.setFieldsValue({
      model_engine: 'Transformers',
      model_format: 'pytorch',
      model_size_in_billions: 7,
      quantization: 'none',
    });
  });
  await act(async () => {
    Array.from(document.querySelectorAll('button'))
      .find((button) => button.textContent === translations.en.launchModel.downloadOnly)!
      .click();
  });
  progress = { progress: 0.4, stage: 'downloading' };
  now += 30_000;
  await tick();
  assert.equal(intervals.size, 1);
  assert.ok(document.querySelector('[aria-label="Overall progress"]'));
  assert.match(document.body.textContent!, /40%/);
  assert.doesNotMatch(document.body.textContent!, /Deploying model, waiting|Waited \d+ seconds/);
  await act(async () => resolveDownload());
  assert.equal(intervals.size, 0);
  assert.equal(closed, true);
});

const mlxHubCases = [
  [ModelType.LLM, 'qwen4-35b-a3b', 35, '3bit', ['huggingface', 'modelscope'], undefined],
  [ModelType.Decision, 'clef-flash', 9, '8bit', ['huggingface'], 'huggingface'],
  [ModelType.LLM, 'glm-5.1', 744, '4bit', ['modelscope'], 'auto', '8bit-MXFP8'],
  [ModelType.Audio, 'Kokoro-82M', '', 'none', ['huggingface', 'modelscope'], undefined],
] as const;
const mlxHubRequests = mlxHubCases.flatMap((scenario) =>
  (['/v1/models', '/v1/cache/models'] as const).map((endpoint) => [endpoint, ...scenario] as const)
);
for (const [
  endpoint,
  modelType,
  modelName,
  size,
  quantization,
  hubs,
  expectedHub,
  initialQuantization,
] of mlxHubRequests) {
  it(`posts the ${modelName} MLX download hub ${expectedHub ?? 'default'} to ${endpoint}`, async () => {
    const get = request.get;
    const post = request.post;
    let payload: Record<string, unknown> | undefined;
    let settingsRequests = 0;
    request.get = (async (url: string) => {
      if (url.startsWith('/v1/engines/')) {
        return {
          MLX: [
            {
              model_format: 'mlx',
              model_size_in_billions: size,
              quantizations: initialQuantization
                ? [initialQuantization, quantization]
                : [quantization],
            },
          ],
        };
      }
      if (url === '/v1/cluster/system_settings') settingsRequests += 1;
      return get(url);
    }) as typeof request.get;
    request.post = ((url, data, config) => {
      if (url === endpoint) payload = JSON.parse(JSON.stringify(data));
      return post(url, data, config);
    }) as typeof request.post;
    await renderDialog(
      {
        ...model,
        model_name: modelName,
        abilities: modelType === ModelType.Audio ? ['text2audio'] : model.abilities,
        modelSpecs: [
          ...hubs.map((hub) => ({ quantization, model_hub: hub })),
          ...(initialQuantization
            ? ['huggingface', 'modelscope'].map((hub) => ({
                quantization: initialQuantization,
                model_hub: hub,
              }))
            : []),
        ].map((spec) => ({
          engines: ['MLX'],
          model_engine: 'MLX',
          model_format: 'mlx',
          model_size_in_billions: size,
          model_uri: '',
          ...spec,
        })),
      },
      'en',
      modelType,
      true
    );
    await act(async () => {
      form.setFieldsValue({
        model_engine: 'MLX',
        model_format: 'mlx',
        model_size_in_billions: size,
        quantization: initialQuantization ?? quantization,
      });
    });
    if (initialQuantization) {
      const hubLabel = Array.from(document.querySelectorAll('label')).find((label) =>
        label.textContent?.startsWith(translations.en.launchModel.downloadHub)
      );
      const trigger = hubLabel?.parentElement?.querySelector<HTMLElement>('.h-9');
      assert.ok(trigger);
      await act(async () => trigger.click());
      const auto = Array.from(
        document.querySelectorAll<HTMLButtonElement>('[data-slot="select-option"]')
      ).find((option) => option.textContent === 'auto');
      assert.ok(auto && !auto.disabled);
      await act(async () => auto.click());
      await act(async () => form.setFieldValue('quantization', quantization));
    }

    await act(async () => {
      if (endpoint === '/v1/models') {
        document
          .querySelector('form')!
          .dispatchEvent(new dom.window.Event('submit', { bubbles: true, cancelable: true }));
      } else {
        Array.from(document.querySelectorAll('button'))
          .find((button) => button.textContent === translations.en.launchModel.downloadOnly)!
          .click();
      }
    });
    assert.equal(settingsRequests, 0);
    assert.ok(payload);
    assert.equal(payload.model_engine, 'MLX');
    assert.equal(payload.quantization, quantization);
    assert.equal(payload.download_hub, expectedHub);
    assert.equal(Object.hasOwn(payload, 'download_hub'), expectedHub !== undefined);
  });
}

for (const locale of ['en', 'zh', 'zh-TW', 'ja', 'ko'] as const) {
  it(`renders the deployment waiting notice and elapsed time in ${locale}`, async () => {
    await renderDialog(model, locale);
    await deploy();
    const labels = translations[locale].launchModel;
    assert.ok(document.body.textContent!.includes(labels.launchWaiting));
    assert.ok(document.body.textContent!.includes(labels.launchWaitHint));
    assert.ok(
      document.body.textContent!.includes(labels.launchElapsed.replace('{{seconds}}', '0'))
    );
    assert.doesNotMatch(document.body.textContent!, /launchModel\.launch/);
  });
}

for (const transition of ['replacement', 'same-user-login', 'rotation'] as const) {
  it(
    'keeps a dispatched launch completion with its originating account: ' + transition,
    async () => {
      const token = (id: number) =>
        'header.' +
        Buffer.from(JSON.stringify({ user_id: id, sub: 'user-' + id, scopes: ['admin'] })).toString(
          'base64url'
        ) +
        '.signature';
      window.localStorage.setItem('token', token(1));
      window.localStorage.setItem('xinference_auth_session', 'launch-A');
      await renderDialog(model, 'en', ModelType.LLM, true);
      const history = require('./launch-history') as typeof import('./launch-history');
      const keyA = history.getLaunchHistoryContext(true).storageKey!;
      const rows: Record<string, unknown>[] = [];
      const get = request.get;
      request.get = ((url: string, config?: import('axios').AxiosRequestConfig) =>
        url === '/v1/launch_history'
          ? Promise.resolve(rows)
          : get(url, config)) as typeof request.get;
      const writes: { url: string; bearer: unknown; owner?: string }[] = [];
      request.post = <T,>(
        url: string,
        data?: unknown,
        config?: import('axios').AxiosRequestConfig
      ) =>
        originalPost<T>(url, data, {
          ...config,
          adapter: async (config) => {
            if (url === '/v1/models') {
              writes.push({
                url,
                bearer: config.headers.Authorization,
                owner: config._auth?.session,
              });
              const response = await new Promise<{ model_uid: string }>((resolve) => {
                resolveLaunch = resolve;
              });
              return { config, data: response, status: 200, statusText: 'OK', headers: {} };
            }
            writes.push({
              url,
              bearer: config.headers.Authorization,
              owner: config._auth?.session,
            });
            if (url === '/v1/launch_history')
              rows.push({
                ...JSON.parse(config.data),
                created_by: 'user-1',
                updated_at: Date.now(),
                is_owner: true,
              });
            return { config, data: {}, status: 200, statusText: 'OK', headers: {} };
          },
        });
      await deploy();
      assert.equal(writes[0]?.url, '/v1/models');
      assert.equal(writes[0]?.owner, 'launch-A');
      window.localStorage.setItem(
        'token',
        transition === 'replacement' ? token(2) : token(1) + '-rotated'
      );
      if (transition !== 'rotation')
        window.localStorage.setItem('xinference_auth_session', 'replacement-session');
      const currentKey = history.getLaunchHistoryContext(true).storageKey!;
      const before = window.localStorage.getItem(currentKey);
      await act(async () => resolveLaunch({ model_uid: 'demo' }));
      if (transition === 'rotation') {
        assert.ok(writes.some((item) => item.url === '/v1/launch_history'));
        assert.ok(window.localStorage.getItem(keyA)?.includes('demo'));
        for (const item of writes.slice(1)) {
          assert.equal(item.bearer, 'Bearer ' + token(1) + '-rotated');
          assert.equal(item.owner, 'launch-A');
        }
        assert.deepEqual(navigations, ['/running-model']);
      } else {
        assert.deepEqual(
          writes.map((item) => item.url),
          ['/v1/models']
        );
        assert.equal(
          window.localStorage.getItem(currentKey),
          before,
          'replacement cache must remain unchanged'
        );
        assert.deepEqual(navigations, []);
      }
    }
  );
}

it('shows the full reason when a Decision engine is unavailable', async () => {
  const get = request.get;
  const reason = 'The mlx-decision backend requires Python 3.12 or newer.';
  request.get = (async (url: string) => {
    if (url.startsWith('/v1/engines/decision/')) {
      return { MLX: reason };
    }
    return get(url);
  }) as typeof request.get;
  await renderDialog(
    { ...model, model_name: 'd3-nano', abilities: ['decision'] },
    'en',
    ModelType.Decision
  );
  const label = Array.from(document.querySelectorAll('label')).find((node) =>
    node.textContent?.startsWith('Model Engine')
  );
  const trigger = label?.parentElement?.querySelector<HTMLElement>('.h-9');
  assert.ok(trigger);
  await act(async () => trigger.click());
  const option = document.querySelector<HTMLButtonElement>('[data-slot="select-option"]');
  assert.ok(option?.disabled);
  assert.equal(option.querySelector('span.font-medium')?.textContent, 'MLX');
  assert.equal(option.querySelector('.whitespace-normal')?.textContent, reason);
});

it('defaults ACE-Music to PyTorch and removes vLLM-only quantizations when cleared', async () => {
  const get = request.get;
  const name = 'ACE-Music-V1-Flash';
  const engines = { PyTorch: ['bf16'], vLLM: ['bf16', 'fp8', 'int8', 'int4', 'mxfp8'] };
  request.get = (async (url: string) => {
    if (url === `/v1/engines/audio/${name}`) {
      return Object.fromEntries(
        Object.entries(engines).map(([engine, quantizations]) => [
          engine,
          [{ model_format: 'pytorch', quantizations }],
        ])
      );
    }
    return get(url);
  }) as typeof request.get;
  const modelSpecs = Object.entries(engines).flatMap(([model_engine, options]) =>
    options.map((quantization) => ({
      model_engine,
      quantization,
      model_uri: '',
      model_format: 'pytorch',
      model_size_in_billions: '',
    }))
  );
  await renderDialog(
    { ...model, model_name: name, abilities: ['text2music'], modelSpecs },
    'en',
    ModelType.Audio
  );
  assert.equal(form.getFieldValue('model_engine'), 'PyTorch');
  assert.equal(form.getFieldValue('quantization'), 'bf16');
  await act(async () => form.setFieldsValue({ model_engine: 'vLLM', quantization: 'fp8' }));
  assert.equal(form.getFieldValue('quantization'), 'fp8');
  await act(async () => form.setFieldValue('model_engine', undefined));
  assert.equal(form.getFieldValue('model_engine'), 'PyTorch');
  assert.equal(form.getFieldValue('quantization'), 'bf16');
});

it('selects Transformers for a Decision model on a CPU-only worker', async () => {
  const get = request.get;
  const post = request.post;
  let payload: Record<string, unknown> | undefined;
  request.get = (async (url: string) => {
    if (url.startsWith('/v1/engines/decision/')) {
      return {
        vLLM: 'The vLLM decision backend requires a visible GPU.',
        MLX: 'The MLX decision backend requires Apple Silicon.',
        Transformers: [
          { model_format: 'pytorch', model_size_in_billions: 0.6, quantizations: ['none'] },
        ],
      };
    }
    return get(url);
  }) as typeof request.get;
  request.post = ((url: string, data: Record<string, unknown>) => {
    if (url === '/v1/models') payload = data;
    return post(url, data);
  }) as typeof request.post;
  await renderDialog(
    { ...model, model_name: 'd3-edge', abilities: ['decision'] },
    'en',
    ModelType.Decision,
    false,
    0
  );
  assert.equal(form.getFieldValue('model_engine'), 'Transformers');
  const device = Array.from(document.querySelectorAll('label')).find((label) =>
    label.textContent?.startsWith('Device')
  );
  const trigger = device?.parentElement?.querySelector<HTMLElement>('.h-9');
  assert.ok(trigger);
  await act(async () => trigger.click());
  const cpu = Array.from(
    document.querySelectorAll<HTMLButtonElement>('[data-slot="select-option"]')
  ).find((option) => option.textContent === 'CPU');
  assert.ok(cpu && !cpu.disabled);
  await act(async () => cpu.click());
  await act(async () =>
    document
      .querySelector('form')!
      .dispatchEvent(new dom.window.Event('submit', { bubbles: true, cancelable: true }))
  );
  assert.equal(payload?.model_engine, 'Transformers');
  assert.equal(payload?.model_format, 'pytorch');
  assert.equal(payload?.quantization, 'none');
  assert.equal(payload?.n_gpu, null);
});

it('launches a Decision checkpoint with the selected quantization', async () => {
  const get = request.get;
  const post = request.post;
  let payload: Record<string, unknown> | undefined;
  request.get = (async (url: string) => {
    if (url.startsWith('/v1/engines/decision/')) {
      return {
        vLLM: [
          { model_format: 'pytorch', model_size_in_billions: 0.6, quantizations: ['none'] },
          { model_format: 'pytorch', model_size_in_billions: 0.6, quantizations: ['fp8-online'] },
        ],
      };
    }
    return get(url);
  }) as typeof request.get;
  request.post = ((url: string, data: Record<string, unknown>) => {
    if (url === '/v1/models') payload = data;
    return post(url, data);
  }) as typeof request.post;
  await renderDialog(
    { ...model, model_name: 'd3-edge', abilities: ['decision'] },
    'en',
    ModelType.Decision
  );
  await act(async () => form.setFieldValue('model_engine', 'vLLM'));
  assert.equal(form.getFieldValue('model_format'), 'pytorch');
  assert.equal(form.getFieldValue('quantization'), 'none');
  const field = Array.from(document.querySelectorAll('label')).find((label) =>
    label.textContent?.startsWith('Quantization')
  );
  const trigger = field?.parentElement?.querySelector<HTMLElement>('.h-9');
  assert.ok(trigger, 'Decision launch must show a quantization selector');
  await act(async () => trigger.click());
  const fp8 = Array.from(
    document.querySelectorAll<HTMLButtonElement>('[data-slot="select-option"]')
  ).find((option) => option.textContent === 'fp8-online');
  assert.ok(fp8);
  await act(async () => fp8.click());
  await act(async () =>
    document
      .querySelector('form')!
      .dispatchEvent(new dom.window.Event('submit', { bubbles: true, cancelable: true }))
  );
  assert.equal(payload?.model_type, 'decision');
  assert.equal(payload?.model_format, 'pytorch');
  assert.equal(payload?.quantization, 'fp8-online');
});

it('uses the available hub when the selected Decision quantization has a single source', async () => {
  const get = request.get;
  request.get = (async (url: string) => {
    if (url.startsWith('/v1/engines/decision/')) {
      return {
        vLLM: [{ model_format: 'pytorch', quantizations: ['none'] }],
        'llama.cpp': [{ model_format: 'gguf', quantizations: ['Q4_K_M'] }],
      };
    }
    return get(url);
  }) as typeof request.get;
  await renderDialog(
    {
      ...model,
      model_name: 'clef-flash',
      abilities: ['decision'],
      download_hubs: ['modelscope', 'huggingface'],
      modelSpecs: [
        {
          model_format: 'pytorch',
          model_size_in_billions: 9,
          model_uri: '',
          quantization: 'none',
          engines: ['vLLM'],
          model_hub: 'modelscope',
        },
        {
          model_format: 'gguf',
          model_size_in_billions: 9,
          model_uri: '',
          quantization: 'Q4_K_M',
          engines: ['llama.cpp'],
          model_hub: 'huggingface',
        },
      ],
    },
    'en',
    ModelType.Decision
  );
  await act(async () => form.setFieldValue('model_engine', 'vLLM'));
  assert.equal(form.getFieldValue('download_hub'), 'modelscope');
  await act(async () => form.setFieldValue('model_engine', 'llama.cpp'));
  assert.equal(form.getFieldValue('model_format'), 'gguf');
  assert.equal(form.getFieldValue('quantization'), 'Q4_K_M');
  assert.equal(form.getFieldValue('download_hub'), 'huggingface');
});

it('shows the BF16 dependency error while allowing native Image quantizations', async () => {
  const get = request.get;
  const modelName = 'Ideogram-4.6-dev';
  const reason = 'Ideogram-4.6-dev BF16 requires diffusers==0.43.0.';
  request.get = (async (url: string) => {
    if (url === `/v1/engines/image/${modelName}`) {
      return {
        diffusers: [
          {
            model_format: 'diffusers',
            quantization: 'FP8',
            unavailable_quantizations: { BF16: reason },
          },
          { model_format: 'diffusers', quantization: 'NF4' },
        ],
      };
    }
    return get(url);
  }) as typeof request.get;
  await renderDialog(
    { ...model, model_name: modelName, abilities: ['text2image', 'image2image'] },
    'en',
    ModelType.Image
  );
  await act(async () => form.setFieldValue('quantization', 'BF16'));
  assert.equal(form.getFieldValue('quantization'), undefined);
  const label = Array.from(document.querySelectorAll('label')).find((node) =>
    node.textContent?.startsWith('Quantization')
  );
  const trigger = label?.parentElement?.querySelector<HTMLElement>('.h-9');
  assert.ok(trigger);
  await act(async () => trigger.click());
  const options = Array.from(
    document.querySelectorAll<HTMLButtonElement>('[data-slot="select-option"]')
  );
  const bf16 = options.find((option) => option.textContent?.startsWith('BF16'));
  assert.ok(bf16?.disabled);
  assert.equal(bf16.querySelector('.whitespace-normal')?.textContent, reason);
  assert.deepEqual(
    options.filter((option) => !option.disabled).map((option) => option.textContent?.trim()),
    ['FP8', 'NF4']
  );
  const fp8 = options.find((option) => option.textContent?.startsWith('FP8'));
  assert.ok(fp8);
  await act(async () => fp8.click());
  assert.equal(form.getFieldValue('quantization'), 'FP8');
});

for (const cachedHub of ['huggingface', 'modelscope']) {
  it(`shows the native image cache badge for ${cachedHub} and auto`, async () => {
    const get = request.get;
    const modelName = 'MiniMax-H3-Image';
    request.get = (async (url: string) => {
      if (url === `/v1/engines/image/${modelName}`) {
        return { SGLang: [{ model_format: 'diffusers', quantizations: ['none'] }] };
      }
      return get(url);
    }) as typeof request.get;
    const modelSpecs = [
      ['huggingface', 'main'],
      ['modelscope', 'master'],
    ].map(([hub, revision]) => ({
      model_engine: 'SGLang',
      model_format: 'diffusers',
      model_size_in_billions: '',
      model_uri: '',
      model_hub: hub,
      model_revision: revision,
      cache_name: `${modelName}-sglang--${hub}--${revision}`,
      cache_status: hub === cachedHub,
    }));
    await renderDialog(
      { ...model, model_name: modelName, abilities: ['text2image'], modelSpecs },
      'en',
      ModelType.Image
    );
    const label = Array.from(document.querySelectorAll('label')).find((item) =>
      item.textContent?.startsWith('Model Engine')
    );
    const trigger = label?.parentElement?.querySelector<HTMLElement>('.h-9');
    assert.ok(trigger);
    await act(async () => trigger.click());
    for (const hub of ['huggingface', 'modelscope', 'auto']) {
      await act(async () => form.setFieldValue('download_hub', hub));
      const option = Array.from(document.querySelectorAll('[data-slot="select-option"]')).find(
        (item) => item.textContent?.startsWith('SGLang')
      );
      assert.ok(option);
      assert.equal(option.textContent?.includes('Cached'), hub === cachedHub || hub === 'auto');
    }
  });
}
