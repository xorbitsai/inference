/* eslint-disable @typescript-eslint/no-require-imports -- Load UI after jsdom. */
import assert from 'node:assert/strict';
import { beforeEach, afterEach, it } from 'node:test';
import React, { act } from 'react';
import { AxiosError } from 'axios';
// @ts-expect-error -- jsdom has no declarations in this dependency tree.
import { JSDOM } from 'jsdom';
import type { Root } from 'react-dom/client';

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
require.extensions['.css'] = () => {};

const translate = (key: string) => key;
require('@/contexts/i18n-context');
require.cache[require.resolve('@/contexts/i18n-context')]!.exports = {
  useI18n: () => ({ t: translate }),
};
const globalContext = {
  clusterAuth: { auth: false },
  clusterUIConfig: { auth_advanced: true, token_router_enabled: true },
  globalReady: true,
};
const menuAuth = {
  permissionsReady: true,
  isAdmin: false,
  hasRouterRead: false,
  hasModelsRead: true,
  hasPageAccess: () => true,
  hasModelsList: true,
  hasRouterList: false,
  canWriteRouters: false,
  canOperateRouters: false,
  canWriteModels: false,
};
require('@/contexts/global-context');
require.cache[require.resolve('@/contexts/global-context')]!.exports = {
  useGlobal: () => globalContext,
};
require('@/hooks/use-menu-auth');
require.cache[require.resolve('@/hooks/use-menu-auth')]!.exports = {
  useMenuAuth: () => menuAuth,
};
require('next/navigation');
const navigations: string[] = [];
const router = {
  push: (path: string) => navigations.push(path),
  replace: (path: string) => navigations.push(path),
};
require.cache[require.resolve('next/navigation')]!.exports = { useRouter: () => router };
const ModelServices = require('../model-services')
  .default as typeof import('../model-services').default;

const request = require('@/lib/request').default as typeof import('@/lib/request').default;
const RunningModel = require('./index').default as typeof import('./index').default;
const { translations } = require('@/i18n/translations') as typeof import('@/i18n/translations');
const originalGet = request.get;
const originalPost = request.post;
const originalDelete = request.delete;
const { toast } = require('sonner') as typeof import('sonner');
const originalSuccess = toast.success;
const originalWarning = toast.warning;
let root: Root;
let host: HTMLDivElement;
let models: Record<string, unknown>[];
let instances: Record<string, unknown>[];
let routeConfigs: Record<string, unknown>[];
let progress: Record<string, unknown>;
let reads: string[];
let posts: string[];
let deletes: string[];
let failDelete: boolean;
let failReads: Set<string>;
let successes: string[];
let warnings: string[];

const uid = 'model/one';
const progressUrl = '/v1/model-instances/progress?model_uid=model%2Fone';
function instance(status = 'LOADING', created = 1) {
  return {
    model_uid: uid,
    model_name: 'demo',
    model_ability: ['chat'],
    replica: 2,
    status,
    can_cancel_launch: status === 'CREATING' || status === 'LOADING',
    instance_created_ts: created,
    replica_statuses: [
      {
        replica_id: 0,
        replica_model_uid: 'one-rep0',
        worker_address: 'worker-a:1234',
        status,
        created_ts: 1,
      },
      {
        replica_id: 1,
        replica_model_uid: 'one-rep1',
        worker_address: 'worker-b:1234',
        status,
        created_ts: 1,
      },
    ],
  };
}
function running() {
  return {
    id: uid,
    model_name: 'demo',
    model_type: 'LLM',
    model_engine: 'vLLM',
    model_format: 'pytorch',
    quantization: 'none',
    model_size_in_billions: 7,
    model_ability: ['chat'],
    replica: 2,
    n_worker: 1,
    accelerators: ['0'],
  };
}
function replicaProgress(id: number, stage: string, value: number) {
  return {
    replica_id: id,
    replica_model_uid: `one-rep${id}`,
    stage,
    progress: value,
    download_files: [],
  };
}
function button(label: string) {
  return [...document.querySelectorAll<HTMLButtonElement>('button')].find(
    (item) => item.textContent === label || item.getAttribute('aria-label') === label
  );
}
async function renderPage(page: React.ReactNode) {
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  await act(async () => root.render(page));
}

function mount(modelUid?: string, services = false) {
  return renderPage(services ? <ModelServices /> : <RunningModel modelUid={modelUid} />);
}

beforeEach(async () => {
  localStorage.clear();
  menuAuth.hasModelsRead = true;
  menuAuth.isAdmin = false;
  navigations.length = 0;
  globalContext.clusterAuth.auth = false;
  globalContext.clusterUIConfig = { auth_advanced: true, token_router_enabled: true };
  menuAuth.hasModelsList = true;
  menuAuth.hasRouterList = false;
  menuAuth.canWriteRouters = false;
  menuAuth.canOperateRouters = false;
  routeConfigs = [];
  window.history.replaceState(null, '', '/');
  menuAuth.canWriteModels = false;
  models = [];
  instances = [instance()];
  progress = {
    stage: 'loading',
    replicas: [replicaProgress(0, 'loading', 0.8), replicaProgress(1, 'loading', 0.5)],
  };
  reads = [];
  posts = [];
  deletes = [];
  failDelete = false;
  failReads = new Set();
  successes = [];
  warnings = [];
  toast.success = ((message: unknown) => {
    successes.push(String(message));
    return 1;
  }) as typeof toast.success;
  toast.warning = ((message: unknown) => {
    warnings.push(String(message));
    return 1;
  }) as typeof toast.warning;
  request.get = async <T,>(url: string) => {
    reads.push(url);
    if (failReads.has(url)) throw new Error('temporary failure');
    if (url === '/v1/routed_models') return structuredClone({ data: routeConfigs }) as T;
    if (url === '/v1/token_routers') return structuredClone(routeConfigs) as T;
    if (url === '/v1/models') return structuredClone({ data: models }) as T;
    if (url === '/v1/models/instances') return structuredClone(instances) as T;
    if (url.split('?')[0].endsWith('/progress')) return structuredClone(progress) as T;
    if (url === '/v1/cluster/info') return { workers: [] } as T;
    if (url === '/v1/autostart/models/summary') return { models: [] } as T;
    return [] as T;
  };
  request.post = async <T,>(url: string) => {
    posts.push(url);
    if (url.split('?')[0].endsWith('/cancel')) instances = [];
    return {} as T;
  };
  request.delete = async <T,>(url: string) => {
    deletes.push(url);
    if (failDelete) throw new Error('delete failed');
    instances = instances.filter(
      (item) =>
        String(item.model_uid) !== new URL(url, 'http://localhost').searchParams.get('model_uid')
    );
    return null as T;
  };
});

afterEach(async () => {
  if (root) await act(async () => root.unmount());
  document.body.innerHTML = '';
  request.get = originalGet;
  request.post = originalPost;
  request.delete = originalDelete;
  toast.success = originalSuccess;
  toast.warning = originalWarning;
});

it('discovers a loading instance with independent replica progress and no inference controls', async () => {
  progress = {
    replicas: [
      replicaProgress(0, 'downloading', 0.3),
      {
        ...replicaProgress(1, 'installing_dependencies', 0.8),
        dependency_install_completed: 2,
        dependency_install_total: 5,
        dependency_install_plan: ['example==2.0'],
      },
    ],
  };
  await mount();
  assert.match(host.textContent!, /model\/one/);
  assert.match(host.textContent!, /runningModels.statuses.LOADING/);
  assert.match(host.textContent!, /worker-a:1234/);
  assert.match(host.textContent!, /worker-b:1234/);
  assert.match(host.textContent!, /launchModel.stageDownloading/);
  assert.match(host.textContent!, /launchModel.stageInstallingDependencies/);
  assert.match(host.textContent!, /30%/);
  assert.match(host.textContent!, /80%/);
  assert.match(host.textContent!, /example==2.0/);
  assert.equal(button('runningModels.tryApi'), undefined);
  assert.equal(button('runningModels.addReplica'), undefined);
  assert.equal(button('runningModels.detail.modelDetails'), undefined);
  assert.ok(button('runningModels.cancelLaunch'));
  assert.ok(reads.includes(progressUrl));
  assert.deepEqual(posts, []);
});

it('restores an unfinished launch after leaving and returning without browser storage', async () => {
  await mount();
  assert.match(host.textContent!, /80%/);
  await act(async () => root.unmount());
  host.remove();
  localStorage.clear();
  await mount();
  assert.match(host.textContent!, /80%/);
  assert.match(host.textContent!, /runningModels.statuses.LOADING/);
  assert.equal(reads.filter((url) => url === '/v1/models/instances').length, 2);
  assert.deepEqual(posts, []);
});

it('follows stage changes and replaces the pending card with the ready model exactly once', async (context) => {
  context.mock.timers.enable({ apis: ['setTimeout'] });
  await mount();
  progress = { replicas: [replicaProgress(0, 'installing_dependencies', 0.9)] };
  await act(async () => context.mock.timers.tick(1000));
  assert.match(host.textContent!, /launchModel.stageInstallingDependencies/);
  progress = { replicas: [replicaProgress(0, 'loading', 1)] };
  await act(async () => context.mock.timers.tick(1000));
  assert.match(host.textContent!, /99%/);
  assert.equal(button('runningModels.tryApi'), undefined);
  instances = [instance('READY')];
  models = [running()];
  await act(async () => context.mock.timers.tick(2000));
  assert.match(host.textContent!, /runningModels.statuses.READY/);
  assert.equal(host.querySelectorAll('h4').length, 2); // one list card and its detail heading
  assert.ok(button('runningModels.tryApi'));
  assert.ok(button('runningModels.addReplica'));
  assert.ok(button('runningModels.detail.modelDetails'));
  assert.equal(button('runningModels.cancelLaunch'), undefined);
  assert.equal(host.querySelector('[role="progressbar"]'), null);
  const count = reads.filter((url) => url === progressUrl).length;
  await act(async () => context.mock.timers.tick(4000));
  assert.equal(reads.filter((url) => url === progressUrl).length, count);
});

it('retains failed instances and server replica errors across remounts', async (context) => {
  context.mock.timers.enable({ apis: ['setTimeout'] });
  const failed = instance('ERROR');
  failed.replica_statuses[1] = {
    ...failed.replica_statuses[1],
    error_message: 'GPU out of memory',
  } as (typeof failed.replica_statuses)[number];
  instances = [failed];
  await mount();
  assert.match(host.textContent!, /GPU out of memory/);
  assert.match(host.textContent!, /runningModels.launchFailed/);
  assert.equal(button('runningModels.tryApi'), undefined);
  await act(async () => context.mock.timers.tick(4000));
  assert.equal(reads.filter((url) => url === progressUrl).length, 0);
  await act(async () => root.unmount());
  host.remove();
  await mount();
  assert.match(host.textContent!, /GPU out of memory/);
});

it('stops launch polling on failure even if a replica still reports an earlier loading state', async (context) => {
  context.mock.timers.enable({ apis: ['setTimeout'] });
  await mount();
  instances = [{ ...instance(), status: 'ERROR', can_cancel_launch: false }];
  await act(async () => context.mock.timers.tick(2000));
  const count = reads.filter((url) => url === progressUrl).length;
  await act(async () => context.mock.timers.tick(4000));
  assert.equal(reads.filter((url) => url === progressUrl).length, count);
  assert.match(host.textContent!, /runningModels.launchFailed/);
  assert.equal(button('runningModels.cancelLaunch'), undefined);
});

it('preserves progress through transient failures and keeps polling', async (context) => {
  context.mock.timers.enable({ apis: ['setTimeout'] });
  await mount();
  failReads = new Set(['/v1/models', '/v1/models/instances', progressUrl]);
  await act(async () => context.mock.timers.tick(2000));
  assert.match(host.textContent!, /80%/);
  assert.match(host.textContent!, /runningModels.statuses.LOADING/);
  assert.match(host.textContent!, /runningModels.statusUnavailable/);
  failReads.clear();
  instances = [instance('ERROR')];
  await act(async () => context.mock.timers.tick(2000));
  assert.match(host.textContent!, /runningModels.launchFailed/);
});

it('discovers launches started elsewhere while the model list is already open', async (context) => {
  context.mock.timers.enable({ apis: ['setTimeout'] });
  instances = [];
  await mount();
  assert.match(host.textContent!, /runningModels.noRunningModels/);
  instances = [instance('CREATING')];
  await act(async () => context.mock.timers.tick(2000));
  assert.match(host.textContent!, /runningModels.statuses.CREATING/);
  assert.match(host.textContent!, /80%/);
});

it('ignores late progress from a previously selected instance', async () => {
  instances = [instance(), { ...instance(), model_uid: 'model-two', model_name: 'second' }];
  const get = request.get;
  let resolveOld!: (value: unknown) => void;
  request.get = (<T,>(url: string) =>
    url === progressUrl
      ? new Promise<unknown>((resolve) => {
          resolveOld = resolve;
        })
      : get<T>(url)) as typeof request.get;
  await mount();
  const card = [...host.querySelectorAll('h4')].find((item) => item.textContent === 'model-two')!;
  await act(async () => card.click());
  assert.match(host.textContent!, /80%/);
  await act(async () => resolveOld({ replicas: [replicaProgress(0, 'loading', 0.73)] }));
  assert.doesNotMatch(host.textContent!, /73%/);
});

it('clears old progress when a model UID is reused for a new launch', async (context) => {
  context.mock.timers.enable({ apis: ['setTimeout'] });
  await mount();
  const get = request.get;
  request.get = (<T,>(url: string) =>
    url === progressUrl
      ? Promise.reject(new Error('new progress record not ready'))
      : get<T>(url)) as typeof request.get;
  instances = [instance('CREATING', 2)];
  await act(async () => context.mock.timers.tick(2000));
  assert.doesNotMatch(host.textContent!, /80%/);
  assert.match(host.textContent!, /runningModels.statuses.CREATING/);
});

it('keeps local models when the instance API is unavailable and excludes virtual models', async () => {
  models = [
    running(),
    {
      id: 'router',
      model_name: 'router',
      model_engine: 'token_router',
      model_kind: 'virtual',
      router_status: 'ready',
    },
    {
      id: 'hidden-router',
      model_name: 'hidden',
      model_engine: 'token_router',
      router_status: 'disabled',
    },
  ];
  failReads.add('/v1/models/instances');
  await mount();
  assert.match(host.textContent!, /demo/);
  assert.doesNotMatch(host.textContent!, /router|Token Router/);
  assert.doesNotMatch(host.textContent!, /hidden-router/);
  assert.ok(button('runningModels.tryApi'));
});

it('cancels the selected launch using its encoded UID', async () => {
  await mount();
  await act(async () => button('runningModels.cancelLaunch')!.click());
  const confirm = [
    ...document.querySelectorAll<HTMLButtonElement>('[role="alertdialog"] button'),
  ].find((item) => item.textContent === 'runningModels.cancelLaunch')!;
  assert.ok(confirm);
  await act(async () => confirm.click());
  assert.deepEqual(posts, ['/v1/model-instances/cancel?model_uid=model%2Fone']);
  assert.match(host.textContent!, /runningModels.noRunningModels/);
});

it('can cancel an initial launch with both ready and loading replicas', async () => {
  const mixed = instance('READY');
  mixed.can_cancel_launch = true;
  mixed.replica_statuses[1].status = 'LOADING';
  instances = [{ ...mixed, launch_id: 'launch-one' }];
  models = [running()];
  await mount();
  assert.ok(button('runningModels.cancelLaunch'));
  assert.ok(button('runningModels.terminateConfirmOk'));
  assert.equal(button('runningModels.addReplica'), undefined);
  await act(async () => button('runningModels.cancelLaunch')!.click());
  const confirm = [
    ...document.querySelectorAll<HTMLButtonElement>('[role="alertdialog"] button'),
  ].find((item) => item.textContent === 'runningModels.cancelLaunch')!;
  await act(async () => confirm.click());
  assert.deepEqual(posts, ['/v1/model-instances/cancel?model_uid=model%2Fone']);
});

it('keeps an established model usable during scale-up without offering initial-launch cancellation', async () => {
  const scaling = instance('READY');
  scaling.replica_statuses[1].status = 'CREATING';
  instances = [scaling];
  models = [running()];
  await mount();
  assert.equal(button('runningModels.cancelLaunch'), undefined);
  assert.equal(button('runningModels.terminateConfirmOk'), undefined);
  assert.ok(button('runningModels.tryApi'));
  assert.deepEqual(posts, []);
});

it('does not infer cancellation safety when an older server omits the capability', async () => {
  const legacy: Partial<ReturnType<typeof instance>> = instance();
  delete legacy.can_cancel_launch;
  instances = [legacy];
  await mount();
  assert.equal(button('runningModels.cancelLaunch'), undefined);
});

it('keeps cancel available without offering delete when the server omits launch_id', async () => {
  instances = [instance()];
  await mount();
  assert.ok(button('runningModels.cancelLaunch'));
  assert.equal(button('runningModels.terminateConfirmOk'), undefined);
  assert.deepEqual(deletes, []);
});

it('can delete an instance while its initial launch is in progress', async () => {
  instances = [{ ...instance(), launch_id: 'launch-one' }];
  await mount();
  await act(async () => button('runningModels.terminateConfirmOk')!.click());
  const confirm = [
    ...document.querySelectorAll<HTMLButtonElement>('[role="alertdialog"] button'),
  ].find((item) => item.textContent === 'runningModels.terminateConfirmOk')!;
  assert.ok(confirm);
  await act(async () => confirm.click());
  assert.deepEqual(deletes, ['/v1/model-instances?model_uid=model%2Fone&launch_id=launch-one']);
});

it('refreshes a stale delete confirmation without deleting the replacement', async () => {
  instances = [{ ...instance(), launch_id: 'old' }];
  await mount();
  await act(async () => button('runningModels.terminateConfirmOk')!.click());
  const readCount = reads.length;
  request.delete = async (url: string) => {
    deletes.push(url);
    instances = [{ ...instance(), launch_id: 'replacement' }];
    throw Object.assign(new AxiosError('stale launch'), { response: { status: 412 } });
  };
  const confirm = [
    ...document.querySelectorAll<HTMLButtonElement>('[role="alertdialog"] button'),
  ].find((item) => item.textContent === 'runningModels.terminateConfirmOk')!;
  await act(async () => confirm.click());
  assert.equal(document.querySelector('[role="alertdialog"]'), null);
  assert.ok(reads.length > readCount);
  assert.deepEqual(deletes, ['/v1/model-instances?model_uid=model%2Fone&launch_id=old']);
});

it('uses termination wording while a failed launch is still cleaning up', async () => {
  instances = [{ ...instance('ERROR'), can_cancel_launch: true, launch_id: 'stopping' }];
  await mount();
  await act(async () => button('runningModels.terminateConfirmOk')!.click());
  const dialog = document.querySelector('[role="alertdialog"]');
  const confirm = [...dialog!.querySelectorAll<HTMLButtonElement>('button')].find(
    (item) => item.textContent === 'runningModels.terminateConfirmOk'
  );
  assert.ok(confirm);
  assert.ok(dialog!.textContent?.includes('runningModels.terminateConfirmBody'));
  await act(async () => confirm.click());
  assert.deepEqual(deletes, ['/v1/model-instances?model_uid=model%2Fone&launch_id=stopping']);
});

it('clears a failed launch without a running model and keeps it removed after remount', async () => {
  instances = [instance('ERROR')];
  await mount();
  await act(async () => button('runningModels.clearFailedRecord')!.click());
  const confirm = document.querySelector<HTMLElement>('[role="alertdialog"]')!;
  assert.match(confirm.textContent!, /runningModels.clearFailedRecordConfirm/);
  const clear = [...confirm.querySelectorAll('button')].find(
    (item) => item.textContent === 'runningModels.clearFailedRecord'
  )!;
  await act(async () => clear.click());
  assert.deepEqual(deletes, ['/v1/model-instances?model_uid=model%2Fone']);
  assert.match(host.textContent!, /runningModels.noRunningModels/);
  await act(async () => root.unmount());
  host.remove();
  await mount();
  assert.match(host.textContent!, /runningModels.noRunningModels/);
});

it('retains the failed record when deletion fails and allows retry', async () => {
  instances = [instance('ERROR')];
  failDelete = true;
  await mount();
  await act(async () => button('runningModels.clearFailedRecord')!.click());
  const clear = [
    ...document.querySelectorAll<HTMLButtonElement>('[role="alertdialog"] button'),
  ].find((item) => item.textContent === 'runningModels.clearFailedRecord')!;
  await act(async () => clear.click());
  assert.match(host.textContent!, /runningModels.launchFailed/);
  assert.ok(document.querySelector('[role="alertdialog"]'));
  failDelete = false;
  await act(async () => clear.click());
  assert.match(host.textContent!, /runningModels.noRunningModels/);
});

it('requires model write permission to clear failed records', async () => {
  globalContext.clusterAuth.auth = true;
  instances = [instance('ERROR')];
  await mount();
  assert.equal(button('runningModels.clearFailedRecord'), undefined);
  menuAuth.canWriteModels = true;
  await act(async () => root.render(<RunningModel />));
  assert.ok(button('runningModels.clearFailedRecord'));
});

it('keeps the confirmed deletion target when the selected model changes', async (context) => {
  context.mock.timers.enable({ apis: ['setTimeout'] });
  instances = [instance('ERROR'), { ...instance('ERROR'), model_uid: 'second' }];
  await mount();
  await act(async () => button('runningModels.clearFailedRecord')!.click());
  // The first row may disappear in another browser while its dialog is open.
  instances = instances.slice(1);
  await act(async () => context.mock.timers.tick(2000));
  const clear = [
    ...document.querySelectorAll<HTMLButtonElement>('[role="alertdialog"] button'),
  ].find((item) => item.textContent === 'runningModels.clearFailedRecord')!;
  await act(async () => clear.click());
  assert.deepEqual(deletes, ['/v1/model-instances?model_uid=model%2Fone']);
  assert.match(host.textContent!, /second/);
});

it('waits for each list poll to finish and stops scheduling after unmount', async (context) => {
  context.mock.timers.enable({ apis: ['setTimeout'] });
  const get = request.get;
  let resolveInstances!: (value: unknown) => void;
  request.get = (<T,>(url: string) =>
    url === '/v1/models/instances'
      ? new Promise<unknown>((resolve) => {
          reads.push(url);
          resolveInstances = resolve;
        })
      : get<T>(url)) as typeof request.get;
  await mount();
  await act(async () => context.mock.timers.tick(10000));
  assert.equal(reads.filter((url) => url === '/v1/models/instances').length, 1);
  await act(async () => root.unmount());
  const count = reads.length;
  await act(async () => resolveInstances([instance()]));
  await act(async () => context.mock.timers.tick(10000));
  assert.equal(reads.length, count);
});

it('provides lifecycle labels in every maintained UI language', () => {
  for (const locale of Object.values(translations)) {
    const labels = locale.runningModels;
    for (const label of Object.values(labels.statuses)) assert.ok(label.length);
    assert.ok(labels.cancelLaunch);
    assert.ok(labels.cancelLaunchConfirm.includes('{{modelUid}}'));
    assert.ok(labels.clearFailedRecord);
    assert.ok(labels.clearFailedRecordConfirm.includes('{{modelUid}}'));
    assert.ok(labels.launchFailed);
    assert.ok(labels.addReplicaState_pending);
    assert.ok(labels.addReplicaState_unknown);
    assert.ok(labels.addReplicaUnknown);
    assert.ok(labels.addReplicaAcknowledge);
    assert.ok(labels.addReplicaSuccessRefreshFailed);
    assert.ok(labels.addReplicaElapsed.includes('{{seconds}}'));
    assert.ok(labels.addReplicaWaitingCount.includes('{{count}}'));
  }
});

it('selects the requested second model after asynchronous discovery and preserves manual selection on refresh', async (context) => {
  context.mock.timers.enable({ apis: ['setTimeout'] });
  const first = { ...instance('READY'), model_uid: 'deepseek' };
  const second = { ...instance('READY'), model_uid: 'qwen' };
  instances = [first, second, { ...instance('READY'), model_uid: 'llama' }];
  models = [];
  await mount('qwen');
  assert.equal(host.querySelectorAll('h4')[3]?.textContent, 'qwen');
  const firstCard = [...host.querySelectorAll('h4')].find(
    (node) => node.textContent === 'deepseek'
  )!;
  await act(async () => firstCard.click());
  assert.equal(host.querySelectorAll('h4')[3]?.textContent, 'deepseek');
  await act(async () => context.mock.timers.tick(2000));
  assert.equal(host.querySelectorAll('h4')[3]?.textContent, 'deepseek');
  // Both the previous prop (qwen) and manual selection (deepseek) differ.
  await act(async () => root.render(<RunningModel modelUid="llama" />));
  assert.equal(host.querySelectorAll('h4')[3]?.textContent, 'llama');
});

it('falls back to the first model for a missing query target', async () => {
  instances = [
    { ...instance('READY'), model_uid: 'deepseek' },
    { ...instance('READY'), model_uid: 'qwen' },
  ];
  await mount('removed-model');
  assert.equal(host.querySelectorAll('h4')[2]?.textContent, 'deepseek');
});

it('keeps an add-replica request and dialog bound to the selected model snapshot', async (context) => {
  context.mock.timers.enable({ apis: ['setTimeout'] });
  models = [running()];
  instances = [instance('READY')];
  const get = request.get;
  request.get = (<T,>(url: string) => {
    if (url.split('?')[0].endsWith('/replicas'))
      return Promise.resolve(instance('READY').replica_statuses as T);
    return get<T>(url);
  }) as typeof request.get;
  let finish!: () => void;
  request.post = <T,>(url: string) => {
    posts.push(url);
    return new Promise<T>((resolve) => {
      finish = () => resolve({} as T);
    });
  };
  await mount();
  await act(async () => button('runningModels.addReplica')!.click());
  const dialog = document.querySelector('[role="dialog"]')!;
  assert.ok(dialog.textContent?.includes('demo'));
  const confirm = [...dialog.querySelectorAll<HTMLButtonElement>('button')].find(
    (b) => b.textContent === 'runningModels.addReplica'
  )!;
  await act(async () => confirm.click());
  assert.deepEqual(posts, ['/v1/model-instances/replicas?model_uid=model%2Fone']);
  models = [{ ...running(), id: 'second', model_name: 'another' }];
  instances = [{ ...instance('READY'), model_uid: 'second', model_name: 'another' }];
  await act(async () => context.mock.timers.tick(2000));
  assert.equal(document.querySelector('[role="dialog"] input')?.getAttribute('value'), uid);
  await act(async () => finish());
  assert.equal(document.querySelector('[role="dialog"]'), null);
  assert.deepEqual(successes, ['runningModels.addReplicaSuccess']);
  assert.equal(posts.length, 1);
  assert.ok(reads.includes('/v1/model-instances/progress?model_uid=model%2Fone'));
  await act(async () => button('runningModels.addReplica')!.click());
  assert.equal(document.querySelector('[role="dialog"] input')?.getAttribute('value'), 'second');
  assert.ok(document.querySelector('[role="dialog"]'));
});

function deferReplicaPost() {
  let resolve!: (value?: unknown) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<unknown>((yes, no) => {
    resolve = yes;
    reject = no;
  });
  request.post = <T,>(url: string) => {
    posts.push(url);
    return promise as Promise<T>;
  };
  return { resolve, reject };
}

async function startReplicaAddition() {
  models = [running()];
  instances = [instance('READY')];
  await mount();
  await act(async () => button('runningModels.addReplica')!.click());
  const confirm = [...document.querySelectorAll<HTMLButtonElement>('[role="dialog"] button')].find(
    (b) => b.textContent === 'runningModels.addReplica'
  )!;
  await act(async () => confirm.click());
}

it('keeps waiting for 181 seconds despite READY replicas, then closes before a slow final refresh', async (context) => {
  context.mock.timers.enable({ apis: ['setTimeout', 'setInterval', 'Date'] });
  const post = deferReplicaPost();
  const get = request.get;
  let slow = false;
  let currentReplicas = instance('READY').replica_statuses.slice(0, 1);
  let finishRefresh!: (value: unknown) => void;
  let finalSignal: AbortSignal | undefined;
  const refresh = new Promise<unknown>((resolve) => {
    finishRefresh = resolve;
  });
  request.get = (<T,>(url: string, config?: { signal?: AbortSignal }) => {
    if (url.split('?')[0].endsWith('/replicas')) {
      reads.push(url);
      if (slow) {
        finalSignal = config?.signal;
        return refresh;
      }
      return Promise.resolve(currentReplicas);
    }
    return get<T>(url);
  }) as typeof request.get;
  await startReplicaAddition();
  currentReplicas = instance('READY').replica_statuses;
  await act(async () => context.mock.timers.tick(181000));
  assert.ok(document.querySelector('[role="dialog"]'));
  assert.ok(document.querySelector('[role="dialog"] article')?.textContent?.includes('READY'));
  assert.deepEqual(successes, []);
  slow = true;
  await act(async () => post.resolve({}));
  assert.equal(document.querySelector('[role="dialog"]'), null);
  assert.deepEqual(successes, ['runningModels.addReplicaSuccess']);
  assert.equal(finalSignal?.aborted, false);
  const newReplica = {
    ...instance('READY').replica_statuses[1],
    replica_model_uid: 'new-replica-after-success',
  };
  await act(async () => finishRefresh([newReplica]));
  assert.ok(host.textContent?.includes('new-replica-after-success'));
  assert.deepEqual(warnings, []);
});

for (const failedQuery of ['replicas', 'progress']) {
  it(`closes on success and warns outside the dialog when final ${failedQuery} refresh fails`, async (context) => {
    context.mock.timers.enable({ apis: ['setTimeout', 'setInterval'] });
    const post = deferReplicaPost();
    await startReplicaAddition();
    failReads.add(`/v1/model-instances/${failedQuery}?model_uid=model%2Fone`);
    await act(async () => post.resolve({}));
    assert.equal(document.querySelector('[role="dialog"]'), null);
    assert.deepEqual(successes, ['runningModels.addReplicaSuccess']);
    assert.deepEqual(warnings, ['runningModels.addReplicaSuccessRefreshFailed']);
    await act(async () => context.mock.timers.tick(10000));
    assert.equal(warnings.length, 1);
    assert.equal(posts.length, 1);
  });
}

for (const status of [500, 504]) {
  it(`keeps the dialog open after ${status === 500 ? 'a backend failure' : 'an uncertain gateway result'}`, async () => {
    const post = deferReplicaPost();
    await startReplicaAddition();
    const error = new AxiosError('request failed');
    error.response = {
      status,
      data: { detail: 'load failed' },
      headers: {},
      statusText: '',
      config: { headers: {} },
    } as NonNullable<typeof error.response>;
    await act(async () => post.reject(error));
    assert.ok(document.querySelector('[role="dialog"]'));
    assert.ok(
      document.body.textContent?.includes(
        `runningModels.addReplicaState_${status === 500 ? 'failed' : 'unknown'}`
      )
    );
    assert.deepEqual(successes, []);
    assert.equal(posts.length, 1);
  });
}

it('keeps success and the dialog closed when the model list refresh fails', async () => {
  const post = deferReplicaPost();
  await startReplicaAddition();
  failReads.add('/v1/models');
  await act(async () => post.resolve({}));
  assert.equal(document.querySelector('[role="dialog"]'), null);
  assert.ok(host.textContent?.includes('runningModels.statusUnavailable'));
  assert.deepEqual(successes, ['runningModels.addReplicaSuccess']);
});

it('keeps enabled external aliases distinct from Token Routers and local replicas', async () => {
  models = [
    {
      id: 'external:fast',
      model_name: 'external:fast',
      model_engine: 'openai_compatible',
      model_type: 'LLM',
      model_ability: ['chat'],
      model_kind: 'virtual',
      virtual_model_type: 'external',
    },
  ];
  instances = [];
  await mount(undefined, true);
  assert.match(host.querySelector('article')!.textContent!, /providers.external/);
  assert.match(host.textContent!, /providers.privacy/);
  assert.doesNotMatch(
    host.textContent!,
    /Token Router|runningModels.routerStatus|runningModels.addReplica/
  );
  assert.ok(button('runningModels.tryApi'));
  assert.equal(button('benchmarks.title'), undefined);
});

it('shows and searches the provider separately from the model brand without admin access', async () => {
  globalContext.clusterAuth.auth = true;
  const external = virtualModels()[0];
  models = [
    {
      ...external,
      id: 'external:deepseek-v4.1-flash',
      model_name: 'external:deepseek-v4.1-flash',
      provider_name: 'Xinference Model API',
    },
    { ...external, provider_name: 'Research cluster' },
  ];
  instances = [];
  await mount(undefined, true);
  const first = host.querySelector('article')!;
  assert.ok(first.querySelector('img[src="/model-logos/deepseek.svg"]'));
  assert.match(first.textContent!, /Xinference Model API/);
  assert.doesNotMatch(first.textContent!, /providers.external/);
  assert.equal(button('Xinference Model API'), undefined);
  assert.ok(!reads.some((url) => url.includes('/v1/providers')));

  const search = host.querySelector<HTMLInputElement>('input[type="search"]')!;
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(
      search,
      'RESEARCH'
    );
    search.dispatchEvent(new Event('input', { bubbles: true }));
  });
  assert.equal(host.querySelectorAll('article').length, 1);
  assert.match(host.querySelector('article')!.textContent!, /Research cluster/);
});

function virtualModels() {
  return [
    {
      id: 'external:fast',
      model_name: 'external:fast',
      model_kind: 'virtual',
      virtual_model_type: 'external',
      model_engine: 'openai_compatible',
    },
    {
      id: 'routed',
      model_name: 'router',
      router_uid: 'route-a',
      model_engine: 'token_router',
      router_status: 'degraded',
    },
    {
      id: 'disabled',
      model_name: 'disabled',
      model_engine: 'token_router',
      router_status: 'disabled',
    },
    { id: 'offline', model_name: 'offline', model_kind: 'virtual', router_status: 'unavailable' },
  ];
}

it('shows only local deployments, including failed and loading launches', async () => {
  models = [...virtualModels(), running()];
  instances = [instance(), { ...instance('ERROR'), model_uid: 'failed-launch' }];
  await mount();
  assert.match(host.textContent!, /model\/one/);
  assert.match(host.textContent!, /failed-launch/);
  assert.doesNotMatch(host.textContent!, /external:fast|routed|route-a|disabled|offline/);
  assert.ok(!reads.some((url) => url.includes('token_routers')));
});

it('lists callable services by source, keeping launch and replica management out of the gateway', async () => {
  models = [
    { ...running(), model_name: 'Qwen3-32B' },
    ...virtualModels(),
    { ...running(), id: 'loading-model' },
  ];
  instances = [
    instance('READY'),
    { ...instance(), model_uid: 'loading-model' },
    { ...instance('ERROR'), model_uid: 'failed-launch' },
  ];
  await mount(undefined, true);
  const ids = () =>
    [...host.querySelectorAll('article')].map((item) => item.getAttribute('aria-label'));
  assert.deepEqual(ids(), [uid, 'external:fast', 'routed']);
  assert.ok(host.querySelector('article img[src="/model-logos/qwen.svg"]'));
  assert.equal(host.querySelector('article[aria-label="external:fast"] img'), null);
  assert.equal(host.querySelector('button[aria-pressed=true] span')?.textContent, '3');
  assert.equal(button('runningModels.terminateConfirmOk'), undefined);
  assert.equal(button('runningModels.addReplica'), undefined);
  assert.equal(button('runningModels.reload.title'), undefined);
  assert.ok(
    !reads.some(
      (url) =>
        url.includes('replicas') ||
        url.includes('autostart') ||
        url.includes('cluster/info') ||
        url.includes('token_routers')
    )
  );
  const filter = (key: string) =>
    [...host.querySelectorAll<HTMLButtonElement>('button[aria-pressed]')].find(
      (item) => item.getAttribute('aria-label') === key
    )!;
  await act(async () => filter('modelServices.local').click());
  assert.deepEqual(ids(), [uid]);
  await act(async () => button('launchModel.chat')!.click());
  assert.deepEqual(navigations, ['/model-services?model_uid=model%2Fone']);
  await act(async () => filter('providers.external').click());
  assert.deepEqual(ids(), ['external:fast']);
  await act(async () => filter('modelServices.routed').click());
  assert.deepEqual(ids(), ['routed']);
  await act(async () => button('route-a')!.click());
  assert.ok(reads.includes('/v1/token_routers/route-a/instances'));
  assert.match(host.textContent!, /runningModels.routerRuntimeSummary/);
  await act(async () => button('runningModels.refresh')!.click());
  assert.equal(reads.filter((url) => url === '/v1/token_routers/route-a/instances').length, 2);
});

it('preserves links to external services from the original model list', async () => {
  models = virtualModels();
  instances = [];
  await mount('external:fast');
  assert.deepEqual(navigations, ['/model-services?model_uid=external%3Afast']);
});

it('falls back to all services without router access or live routes', async () => {
  globalContext.clusterAuth.auth = true;
  models = [running()];
  instances = [];
  await renderPage(<ModelServices initialRouted />);
  assert.equal(button('modelServices.routed'), undefined);
  assert.equal(button('modelServices.all')?.getAttribute('aria-pressed'), 'true');
  assert.doesNotMatch(host.textContent!, /modelServices.noRoutes/);
  assert.ok(!reads.includes('/v1/token_routers'));
});

it('only redirects legacy bookmarks to router management with list access', async () => {
  const Legacy = require('@/app/token-router/page').default;
  globalContext.clusterAuth.auth = true;
  await renderPage(<Legacy />);
  assert.deepEqual(navigations, ['/model-services']);
  menuAuth.hasRouterList = true;
  await act(async () => root.render(<Legacy />));
  assert.deepEqual(navigations, ['/model-services', '/model-services?tab=routed']);
  assert.deepEqual(reads, []);
});

it('marks only enabled provider bindings that collide with startup aliases', async () => {
  const Providers = require('../providers').default;
  request.get = async <T,>() =>
    ({
      data: [
        {
          id: 'test',
          name: 'Example',
          base_url: 'https://provider.example/v1',
          models: [
            { model: 'a', alias: 'conflict', enabled: true },
            { model: 'b', alias: 'disabled', enabled: false },
            { model: 'c', alias: 'ordinary', enabled: true },
          ],
        },
      ],
      file_models: ['external:conflict', 'external:disabled'],
    }) as T;
  await renderPage(<Providers />);
  const warnings = [...host.querySelectorAll('p')].filter(
    (el) => el.textContent === 'providers.fileConflict'
  );
  assert.equal(warnings.length, 1);
  assert.match(warnings[0].parentElement!.textContent!, /external:conflict/);
});

it('shows service IDs without offering API, chat or router details without read permissions', async () => {
  globalContext.clusterAuth.auth = true;
  menuAuth.hasModelsRead = false;
  models = virtualModels();
  instances = [];
  await mount(undefined, true);
  assert.match(host.textContent!, /external:fast/);
  assert.equal(button('launchModel.chat'), undefined);
  assert.equal(button('runningModels.tryApi'), undefined);
  await act(async () => button('modelServices.routed')!.click());
  assert.equal(host.querySelectorAll('article').length, 1);
  await act(async () => button('route-a')!.click());
  assert.match(host.textContent!, /runningModels.routerRuntimePermissionRequired/);
  assert.ok(!reads.some((url) => url.includes('token_routers')));
});

it('merges route configs with live services once and keeps inactive routes manageable', async () => {
  globalContext.clusterAuth.auth = true;
  menuAuth.hasRouterList = true;
  menuAuth.canWriteRouters = true;
  models = virtualModels();
  instances = [];
  routeConfigs = [
    { router_uid: 'route-a', virtual_model_uid: 'routed', enabled: true, status: 'degraded' },
    { router_uid: 'route-b', virtual_model_uid: 'disabled', enabled: false, status: 'disabled' },
    { router_uid: 'route-c', virtual_model_uid: 'failed', enabled: true, status: 'unavailable' },
  ];
  await mount(undefined, true);
  assert.ok(button('modelServices.createRouted'));
  assert.equal(host.querySelectorAll('article').length, 4);
  assert.equal(host.querySelectorAll('article[aria-label="routed"]').length, 1);
  assert.ok(
    host
      .querySelector('article[aria-label="routed"]')!
      .textContent!.includes('runningModels.tryApi')
  );
  for (const id of ['disabled', 'failed']) {
    const card = host.querySelector('article[aria-label="' + id + '"]')!;
    assert.ok(button('common.operation ' + id));
    assert.doesNotMatch(card.textContent!, /runningModels.tryApi|modelServices.try/);
  }
  assert.ok(
    !reads.some((url) => url.includes('tokenizer_assets') || url.includes('token_router_nodes'))
  );
  await act(async () => button('modelServices.routed')!.click());
  assert.equal(host.querySelectorAll('article').length, 3);
  assert.equal(window.location.search, '?tab=routed');
  assert.ok(!host.querySelector('article[aria-label="external:fast"]'));
});

it('keeps conflicting routes manageable separately from the live model', async () => {
  globalContext.clusterAuth.auth = true;
  menuAuth.hasRouterList = true;
  menuAuth.canWriteRouters = true;
  models = [running(), ...virtualModels()];
  instances = [instance('READY')];
  routeConfigs = [uid, 'external:fast'].map((id, i) => ({
    router_uid: 'conflict-' + i,
    virtual_model_uid: id,
    enabled: false,
    status: 'disabled',
  }));
  await mount(undefined, true);
  for (const id of [uid, 'external:fast']) {
    const cards = host.querySelectorAll('article[aria-label="' + id + '"]');
    assert.equal(cards.length, 2);
    assert.match(cards[0].textContent!, /runningModels.tryApi/);
  }
  await act(async () => button('modelServices.routed')!.click());
  for (const id of [uid, 'external:fast']) {
    const card = host.querySelector('article[aria-label="' + id + '"]')!;
    assert.match(card.textContent!, /modelServices.uidConflict/);
    assert.ok(button('common.operation ' + id));
    assert.doesNotMatch(card.textContent!, /runningModels.tryApi|modelServices.try/);
  }
});

it('keeps route-only users out of the model and instance APIs', async () => {
  globalContext.clusterAuth.auth = true;
  menuAuth.hasModelsList = false;
  menuAuth.hasModelsRead = false;
  menuAuth.hasRouterList = true;
  routeConfigs = [
    { router_uid: 'route-a', virtual_model_uid: 'routed', enabled: true, status: 'ready' },
  ];
  await mount(undefined, true);
  assert.deepEqual(reads, ['/v1/token_routers']);
  assert.match(host.textContent!, /routed/);
  assert.equal(button('modelServices.createRouted'), undefined);
  assert.equal(button('runningModels.tryApi'), undefined);
  assert.equal(button('common.operation routed'), undefined);
  assert.equal(button('modelServices.local'), undefined);
});

it('does not expose route management when the cluster feature is disabled', async () => {
  globalContext.clusterUIConfig.token_router_enabled = false;
  menuAuth.hasRouterList = true;
  menuAuth.canWriteRouters = true;
  models = [running()];
  instances = [];
  await mount(undefined, true);
  assert.equal(button('modelServices.routed'), undefined);
  assert.equal(button('modelServices.createRouted'), undefined);
  assert.ok(!reads.some((url) => url.includes('token_routers')));
  assert.ok(host.querySelector('article'));
});

const liveChatRoute = {
  id: 'routed:chat',
  model_name: 'routed:chat',
  model_kind: 'virtual',
  virtual_model_type: 'routed',
  strategy: 'local_first',
  model_type: 'LLM',
  model_ability: ['chat'],
};

it('keeps public chat routes usable without access to management or Token Router', async () => {
  globalContext.clusterAuth.auth = true;
  globalContext.clusterUIConfig.token_router_enabled = false;
  models = [liveChatRoute];
  instances = [];
  await renderPage(<ModelServices initialRouted />);
  assert.equal(button('modelServices.routed')?.getAttribute('aria-pressed'), 'true');
  assert.match(host.textContent!, /routing.local_first/);
  assert.ok(button('runningModels.tryApi'));
  assert.ok(button('launchModel.chat'));
  assert.equal(button('modelServices.createRouted'), undefined);
  assert.equal(button('routing.test'), undefined);
  assert.equal(button('common.operation routed:chat'), undefined);
  assert.doesNotMatch(host.textContent!, /routerRuntimeSummary/);
  assert.ok(!reads.some((url) => url.includes('token_routers') || url.includes('routed_models')));
});

it('manages local-first and fallback independently of the Token Router feature', async () => {
  globalContext.clusterAuth.auth = true;
  globalContext.clusterUIConfig.token_router_enabled = false;
  menuAuth.isAdmin = true;
  models = [liveChatRoute];
  instances = [];
  routeConfigs = [
    {
      id: 'chat',
      strategy: 'local_first',
      primary: 'primary',
      fallback: 'external:backup',
      enabled: true,
      revision: 'v1',
    },
    {
      id: 'off',
      strategy: 'fallback',
      targets: [{ model: 'a' }, { model: 'b' }],
      enabled: false,
      revision: 'v2',
    },
  ];
  await renderPage(<ModelServices initialRouted />);
  assert.ok(reads.includes('/v1/routed_models'));
  assert.ok(!reads.some((url) => url.includes('token_routers')));
  assert.equal(host.querySelectorAll('article').length, 2);
  assert.match(host.textContent!, /external:backup/);
  assert.ok(button('routing.test'));
  assert.ok(button('common.operation routed:off'));
  assert.doesNotMatch(
    host.querySelector('article[aria-label="routed:off"]')!.textContent!,
    /routing.test|runningModels.tryApi|routerRuntimeSummary/
  );
  await act(async () => button('modelServices.createRouted')!.click());
  const dialog = document.querySelector('[role="dialog"]')!;
  assert.match(dialog.textContent!, /routing.local_first/);
  assert.match(dialog.textContent!, /routing.fallback/);
  assert.doesNotMatch(dialog.textContent!, /tokenRouter.title/);
  assert.deepEqual(posts, []);
});
