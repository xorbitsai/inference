/* eslint-disable @typescript-eslint/no-require-imports -- Initialize jsdom before React. */
import assert from 'node:assert/strict';
import { afterEach, beforeEach, it } from 'node:test';
import React, { act } from 'react';
// @ts-expect-error -- jsdom declarations are not installed.
import { JSDOM } from 'jsdom';
import type { Root } from 'react-dom/client';

const dom = new JSDOM('<!doctype html><html><body></body></html>', {
  url: 'http://localhost/benchmarks?model=model-two',
});
Object.assign(globalThis, {
  window: dom.window,
  document: dom.window.document,
  localStorage: dom.window.localStorage,
  sessionStorage: dom.window.sessionStorage,
  Event: dom.window.Event,
  IS_REACT_ACT_ENVIRONMENT: true,
  ResizeObserver: class {
    constructor(
      private callback: (entries: { contentRect: { width: number; height: number } }[]) => void
    ) {}
    observe() {
      this.callback([{ contentRect: { width: 720, height: 256 } }]);
    }
    unobserve() {}
    disconnect() {}
  },
});
dom.window.HTMLElement.prototype.getBoundingClientRect = () => ({
  width: 720,
  height: 256,
  x: 0,
  y: 0,
  top: 0,
  left: 0,
  right: 720,
  bottom: 256,
  toJSON: () => ({}),
});
Object.defineProperty(globalThis, 'navigator', { configurable: true, value: dom.window.navigator });
const { createRoot } = require('react-dom/client') as typeof import('react-dom/client');
require('@/contexts/i18n-context');
const en = require('@/i18n/locales/en').default;
require.cache[require.resolve('@/contexts/i18n-context')]!.exports = {
  useI18n: () => ({
    t: (key: string, values: Record<string, number> = {}) =>
      (key.split('.').reduce((value, part) => value?.[part], en) ?? key).replace(
        /{{(\w+)}}/g,
        (_: string, name: string) => values[name] ?? ''
      ),
  }),
};
let allowed = true;
require('@/hooks/use-menu-auth');
require.cache[require.resolve('@/hooks/use-menu-auth')]!.exports = {
  useMenuAuth: () => ({ canWriteModels: allowed, hasModelsRead: true }),
};
const request = require('@/lib/request').default as typeof import('@/lib/request').default;
const Benchmarks = require('./index').default;
const originalGet = request.get;
const originalPost = request.post;
let host: HTMLDivElement;
let root: Root;
let calls: string[];
let posts: { url: string; data: unknown }[];
const metric = { mean: 20, p50: 18, p95: 30, p99: 35 };
const stage = {
  concurrency: 4,
  successful: 9,
  failed: 1,
  request_throughput: 3,
  input_throughput: 120,
  output_throughput: null as number | null,
  latency_ms: metric,
  ttft_ms: metric,
  tpot_ms: null as typeof metric | null,
  itl_ms: metric,
  prompt_tokens: metric,
  output_tokens: null,
};
const record = (id: string, state = 'completed') => ({
  id,
  name: `test-${id}`,
  created_at: '2026-10-29T01:00:00Z',
  state,
  progress: 20,
  config: {
    model_uid: 'model-two',
    input_tokens: 256,
    output_tokens: 128,
    requests: 100,
    warmup: 3,
    seed: 42,
  },
  snapshot: { hardware: [{ gpu_count: 1 }] },
  runner: { name: 'xinference', version: '1', metrics_version: '1' },
  results: [stage],
  logs: ['stage complete'],
  error: null,
});
let records = [record('one'), record('two')];
beforeEach(() => {
  allowed = true;
  calls = [];
  posts = [];
  records = [record('one'), record('two')];
  request.get = async <T,>(url: string) => {
    calls.push(url);
    if (url === '/v1/models')
      return {
        data: [
          { id: 'model-one', model_type: 'LLM', model_ability: ['chat'] },
          { id: 'model-two', model_type: 'LLM', model_ability: ['chat'] },
          { id: 'embedding', model_type: 'embedding' },
        ],
      } as T;
    return records as T;
  };
  request.post = async <T,>(url: string, data: unknown) => {
    posts.push({ url, data });
    if (url === '/v1/benchmarks') {
      const next = record('new', 'queued');
      records = [...records, next];
      return next as T;
    }
    records = records.map((row) => (row.id === 'new' ? { ...row, state: 'stopped' } : row));
    return records[2] as T;
  };
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});
afterEach(async () => {
  await act(async () => root.unmount());
  host.remove();
  request.get = originalGet;
  request.post = originalPost;
});

it('creates a server job from the model entry and compares saved measurements', async () => {
  await act(async () => root.render(<Benchmarks />));
  assert.equal(host.querySelector('select')?.value, 'model-two');
  assert.equal(host.querySelectorAll('option').length, 3);
  await act(async () => {
    for (const checkbox of host.querySelectorAll<HTMLInputElement>('input[type=checkbox]'))
      checkbox.click();
  });
  assert.ok(host.textContent?.includes('Compare (2)'));
  const tables = host.querySelectorAll('table');
  assert.equal(tables.length, 2);
  assert.ok(tables[1].textContent?.includes('9 / 1'));
  assert.ok(tables[1].textContent?.includes('20.00 / 30.00 / 35.00'));
  assert.ok(tables[1].textContent?.includes('—'));
  assert.ok(host.textContent?.includes('gpu_count'));
  await act(async () => {
    host
      .querySelector('form')!
      .dispatchEvent(new dom.window.Event('submit', { bubbles: true, cancelable: true }));
  });
  assert.deepEqual(posts[0], {
    url: '/v1/benchmarks',
    data: {
      model_uid: 'model-two',
      name: '',
      runner: 'xinference',
      input_tokens: 256,
      output_tokens: 128,
      concurrency: [1, 4, 16],
      requests: 100,
      warmup: 3,
      seed: 42,
    },
  });
  await act(async () =>
    (host.querySelector('button[aria-label="Stop"]') as HTMLButtonElement).click()
  );
  assert.equal(posts[1].url, '/v1/benchmarks/new/stop');
});

it('keeps KV Retrace history and logs available outside performance comparisons', async () => {
  const check = {
    ...record('check'),
    runner: { name: 'kvretrace', version: '1', metrics_version: '1' },
    results: [{ concurrency: 2, comparisons: 2, matched: 1, changed: 1 }],
    logs: ['1 of 2 replies changed'],
  };
  request.get = async <T,>(url: string) =>
    (url === '/v1/models' ? { data: [] } : [record('one'), check]) as T;
  await act(async () => root.render(<Benchmarks />));
  const row = host.querySelectorAll('tbody tr')[1];
  assert.match(row.textContent!, /kvretrace/);
  assert.equal(row.querySelector('input[type=checkbox]:enabled'), null);
  assert.ok(row.querySelector('button[aria-label="Export JSON"]'));
  assert.ok(row.querySelector('button[aria-label="Delete"]'));
  await act(async () => row.querySelector('button')!.click());
  assert.match(host.textContent!, /1 of 2 replies changed/);
  assert.match(host.querySelector('details')!.textContent!, /gpu_count/);
  assert.equal(host.querySelector('[data-testid="benchmark-charts"]'), null);
  assert.equal(host.querySelectorAll('table').length, 1);
  await act(async () => {
    for (const box of host.querySelectorAll<HTMLInputElement>('input[type=checkbox]')) box.click();
  });
  assert.match(host.textContent!, /Compare \(1\)/);
  const charts = host.querySelector('[data-testid="benchmark-charts"]')!;
  assert.doesNotMatch(charts.textContent!, /test-check/);
  assert.equal(host.querySelectorAll('table')[1].querySelectorAll('tbody tr').length, 1);
});

it('keeps a late performance log out of the selected consistency check', async () => {
  let finish!: () => void;
  const pending = new Promise<void>((resolve) => {
    finish = resolve;
  });
  const check = {
    ...record('check'),
    runner: { name: 'kvretrace', version: '1', metrics_version: '1' },
    results: [],
  };
  request.get = async <T,>(url: string) => {
    if (url === '/v1/benchmarks/one/logs') {
      await pending;
      return { logs: 'performance log' } as T;
    }
    if (url === '/v1/benchmarks/check/logs') return { logs: 'consistency log' } as T;
    return (url === '/v1/models' ? { data: [] } : [record('one'), check]) as T;
  };
  await act(async () => root.render(<Benchmarks />));
  const rows = host.querySelectorAll('tbody tr');
  const showLog = () =>
    Array.from(host.querySelectorAll('button'))
      .find((b) => b.textContent === 'Runner log')!
      .click();
  await act(async () => rows[0].querySelector('button')!.click());
  await act(async () => showLog());
  await act(async () => rows[1].querySelector('button')!.click());
  await act(async () => showLog());
  await act(async () => finish());
  assert.match(host.textContent!, /consistency log/);
  assert.doesNotMatch(host.textContent!, /performance log/);
});

it('does not expose history or start requests without model-management permission', async () => {
  allowed = false;
  await act(async () => root.render(<Benchmarks />));
  assert.equal(host.querySelector('form'), null);
  assert.deepEqual(calls, []);
});

async function clickButton(text: string) {
  const target = Array.from(host.querySelectorAll('button')).find((b) => b.textContent === text);
  assert.ok(target, 'Expected a button for ' + text);
  await act(async () => target.click());
}

async function setValue(element: HTMLSelectElement | HTMLInputElement, value: string) {
  const setter = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(element), 'value')!.set!;
  await act(async () => {
    setter.call(element, value);
    element.dispatchEvent(
      new dom.window.Event(element.tagName === 'INPUT' ? 'input' : 'change', { bubbles: true })
    );
  });
}

it('keeps limits and payloads separate when switching workloads', async () => {
  await act(async () => root.render(<Benchmarks />));
  await clickButton('Output consistency');
  const form = host.querySelector('form')!;
  assert.match(form.textContent!, /Up to 10 requests/);
  assert.match(form.textContent!, /Python environment.*Xinference API/);
  assert.match(form.textContent!, /0\.4\.0/);
  const levels = Array.from(form.querySelectorAll('input')).find(
    (field) => field.value === '2, 4'
  )!;
  for (const invalid of ['1', '2,2', '65', '2,', '2,3,4,5,6,7,8,9,10,11,12']) {
    await setValue(levels, invalid);
    assert.ok(form.querySelector<HTMLButtonElement>('[type=submit]')!.disabled);
  }
  await setValue(levels, '4，2');
  await setValue(form.querySelectorAll('select')[1], 'all');
  assert.match(form.textContent!, /Up to 60 requests/);
  await clickButton('Throughput and latency');
  assert.ok(Array.from(form.querySelectorAll('input')).some((field) => field.value === '1, 4, 16'));
  await clickButton('Output consistency');
  await clickButton('Check consistency');
  assert.deepEqual(posts, [
    {
      url: '/v1/benchmarks',
      data: {
        model_uid: 'model-two',
        name: '',
        runner: 'kvretrace',
        case_ids: ['water', 'bicycle', 'addition', 'zh-summary', 'extract', 'sequence'],
        output_tokens: 64,
        concurrency: [4, 2],
      },
    },
  ]);
});

it('keeps a newly created check visible when a stale list arrives', async () => {
  let release!: (value: unknown[]) => void;
  const previous = new Promise<unknown[]>((resolve) => {
    release = resolve;
  });
  request.get = async <T,>(url: string) =>
    (url === '/v1/benchmarks'
      ? await previous
      : { data: [{ id: 'model-two', model_type: 'LLM', model_ability: ['chat'] }] }) as T;
  request.post = async <T,>() =>
    ({
      ...record('pending', 'queued'),
      runner: { name: 'kvretrace', version: '1', metrics_version: '1' },
      results: [],
    }) as T;
  await act(async () => root.render(<Benchmarks />));
  await clickButton('Output consistency');
  await clickButton('Check consistency');
  await act(async () => release([]));
  assert.match(
    host.querySelector('#consistency-result')!.textContent!,
    /Waiting for the first completed level/
  );
  assert.ok(host.querySelector('#consistency-result button'));
});

it('keeps a completed check visible when an older running list returns late', async () => {
  const job = {
    ...record('check'),
    runner: { name: 'kvretrace', version: '1', metrics_version: '1' },
    results: [],
  };
  let release!: (rows: unknown[]) => void;
  const previous = new Promise<unknown[]>((resolve) => {
    release = resolve;
  });
  let reads = 0;
  request.get = async <T,>(url: string) => {
    if (url === '/v1/models') return { data: [] } as T;
    return (++reads === 1 ? await previous : [job]) as T;
  };
  await act(async () => root.render(<Benchmarks />));
  await clickButton('Refresh');
  await clickButton('test-check');
  await act(async () => release([{ ...job, state: 'running' }]));
  assert.match(host.querySelector('#consistency-result [role=status]')!.textContent!, /Completed/);
});

it('uses the stop response even when the next poll fails', async () => {
  const job = {
    ...record('check', 'running'),
    runner: { name: 'kvretrace', version: '1', metrics_version: '1' },
    results: [],
  };
  request.get = async <T,>(url: string) => (url === '/v1/models' ? { data: [] } : [job]) as T;
  await act(async () => root.render(<Benchmarks />));
  await clickButton('test-check');
  request.post = async <T,>() => ({ ...job, state: 'stopped' }) as T;
  request.get = async () => {
    throw new Error('Network unavailable');
  };
  await clickButton('Stop');
  assert.match(host.querySelector('#consistency-result [role=status]')!.textContent!, /Stopped/);
  assert.equal(host.querySelector('[aria-label="Stop"]'), null);
});

it('only suggests installing KV Retrace when the optional runner is unavailable', async () => {
  await act(async () => root.render(<Benchmarks />));
  await clickButton('Output consistency');
  const hint = 'Install a compatible KV Retrace build on the benchmark host (tested with 0.4.0)';
  const legacy = 'Install KV Retrace with cancellation support on the benchmark host';
  const unavailable = { 'x-xinference-error-code': 'kvretrace_unavailable' };
  for (const [headers, detail, needsSetup] of [
    [unavailable, 'Unavailable', true],
    [{}, hint, true],
    [{}, [{ msg: 'Value error, ' + hint }], true],
    [{}, legacy, true],
    [{}, [{ msg: 'Value error, ' + legacy }], true],
    [{ 'x-xinference-error-code': 'invalid_model' }, hint, false],
    [{}, [{ msg: 'Value error, Invalid KV Retrace concurrency' }], false],
    [{}, 'Input and output exceed the model context length', false],
  ] as const) {
    request.post = async () => {
      throw { isAxiosError: true, response: { status: 422, headers, data: { detail } } };
    };
    await clickButton('Check consistency');
    const alert = host.querySelector('form [role=alert]')?.textContent;
    assert.equal(Boolean(alert?.includes('KV Retrace')), needsSetup);
    if (needsSetup) {
      assert.match(alert!, /Python environment.*Xinference API/);
      assert.match(alert!, /0\.4\.0/);
      assert.doesNotMatch(alert!, /cancellation|PyPI/);
    }
  }
});

const consistencyFixture = {
  concurrency: 2,
  comparisons: 2,
  matched: 1,
  changed: 1,
  failed: 0,
  inconclusive: 0,
  partial_overlap: 0,
  capped_pairs: 1,
  cases: [
    {
      case_id: 'water',
      baseline: 'matched',
      comparisons: 2,
      changed: 1,
      first_char: 172,
      first_token: null,
    },
  ],
};

async function showCheck(result: object, replies?: object[]) {
  const diagnostic = {
    ...record('check'),
    runner: { name: 'kvretrace', version: '1', metrics_version: '1' },
    results: [result],
  };
  request.get = async <T,>(url: string) => {
    calls.push(url);
    if (url === '/v1/models') return { data: [] } as T;
    if (url.endsWith('/export'))
      return {
        results: [
          {
            ...result,
            raw_requests: replies ?? [
              {
                case_id: 'water',
                slot: 1,
                status: 'matched',
                first_char: null,
                first_token: null,
                reference_finish: 'length',
                finish_reason: 'length',
              },
              {
                case_id: 'water',
                slot: 2,
                status: 'changed',
                first_char: 172,
                first_token: null,
                reference_finish: 'length',
                finish_reason: 'stop',
              },
            ],
          },
        ],
      } as T;
    return [diagnostic, ...records] as T;
  };
  await act(async () => root.render(<Benchmarks />));
  await clickButton('test-check');
  return host.querySelector<HTMLElement>('#consistency-result')!;
}

it('excludes checks from performance curves and loads only requested details', async () => {
  const panel = await showCheck(consistencyFixture);
  assert.equal(host.querySelectorAll('input[type=checkbox]').length, 2);
  assert.equal(host.querySelector('[data-testid=benchmark-charts]'), null);
  assert.match(panel.textContent!, /Earliest change at character 172/);
  assert.match(panel.textContent!, /1 of 2 replies changed/);
  assert.match(panel.textContent!, /First 171 characters match/);
  assert.doesNotMatch(panel.textContent!, /Earliest token change/);
  assert.match(panel.textContent!, /generation limit/);
  assert.ok(!calls.some((url) => url.endsWith('/export')));
  await clickButton('Reply details');
  assert.equal(calls.at(-1), '/v1/benchmarks/check/export');
  assert.equal(panel.querySelectorAll('tbody tr').length, 2);
  assert.match(panel.textContent!, /Limit reached/);
  assert.match(panel.textContent!, /Limit reached → Stopped normally/);
  assert.match(panel.textContent!, /Token position unavailable/);
  await clickButton('test-one');
  assert.equal(host.querySelector('#consistency-result'), null);
  assert.ok(host.querySelector('[data-testid=benchmark-charts]'));
});

it('uses the earliest character for the question and actual positions for individual replies', async () => {
  const panel = await showCheck(
    {
      ...consistencyFixture,
      changed: 2,
      matched: 0,
      capped_pairs: 2,
      cases: [{ ...consistencyFixture.cases[0], case_id: 'bicycle', changed: 2, first_char: 76 }],
    },
    [76, 104].map((position, slot) => ({
      case_id: 'bicycle',
      slot: slot + 1,
      status: 'changed',
      scope: 'text',
      first_char: position,
      first_token: null,
      reference_finish: 'length',
      finish_reason: 'length',
    }))
  );
  assert.match(panel.textContent!, /All 2 replies changed/);
  assert.match(panel.textContent!, /Earliest change at character 76/);
  assert.doesNotMatch(panel.textContent!, /104|0 matched/);
  assert.ok(!calls.some((url) => url.endsWith('/export')));
  await clickButton('Reply details');
  const rows = panel.querySelectorAll('tbody tr');
  assert.match(rows[0].textContent!, /First 75 characters match.*First difference at character 76/);
  assert.match(
    rows[1].textContent!,
    /First 103 characters match.*First difference at character 104/
  );
  assert.doesNotMatch(rows[1].textContent!, /character 76/);
  await clickButton('Reply details');
  await clickButton('Reply details');
  assert.equal(calls.filter((url) => url.endsWith('/export')).length, 1);
});

it('keeps character and token evidence separate, including a difference at the first character', async () => {
  const panel = await showCheck(
    {
      ...consistencyFixture,
      changed: 2,
      matched: 0,
      cases: [{ ...consistencyFixture.cases[0], changed: 2, first_char: 1, first_token: 42 }],
    },
    [
      { slot: 1, first_char: 1, first_token: null },
      { slot: 2, first_char: null, first_token: 42 },
    ].map((row) => ({
      ...row,
      case_id: 'water',
      status: 'changed',
      scope: 'token_ids',
      reference_finish: 'stop',
      finish_reason: 'stop',
    }))
  );
  assert.doesNotMatch(panel.textContent!, /First 0 characters/);
  await clickButton('Reply details');
  const rows = panel.querySelectorAll('tbody tr');
  assert.match(rows[0].textContent!, /First difference at character 1/);
  assert.match(rows[0].textContent!, /Token IDs match/);
  assert.doesNotMatch(rows[0].textContent!, /42|First 0/);
  assert.match(rows[1].textContent!, /Text matches/);
  assert.match(rows[1].textContent!, /First token difference at position 42/);
  assert.doesNotMatch(rows[1].textContent!, /character 1/);
});

it('never paints failed or inconclusive replies as a text difference', async () => {
  const panel = await showCheck(
    {
      ...consistencyFixture,
      comparisons: 0,
      matched: 0,
      changed: 0,
      capped_pairs: 0,
      failed: 1,
      inconclusive: 1,
      cases: [{ ...consistencyFixture.cases[0], comparisons: 0, changed: 0, first_char: null }],
    },
    ['error', 'inconclusive'].map((status, index) => ({
      case_id: 'water',
      slot: index + 1,
      status,
      first_char: 3,
      first_token: null,
      reference_finish: 'stop',
      finish_reason: null,
    }))
  );
  await clickButton('Reply details');
  const table = panel.querySelector('tbody')!;
  assert.match(table.textContent!, /Failed/);
  assert.match(table.textContent!, /Inconclusive/);
  assert.doesNotMatch(table.textContent!, /First difference|characters match|Text matches/);
});

it('uses only comparable replies and never claims all clients changed after a partial result', async () => {
  const panel = await showCheck({
    ...consistencyFixture,
    comparisons: 1,
    matched: 0,
    inconclusive: 1,
    cases: [{ ...consistencyFixture.cases[0], comparisons: 1, first_char: 2 }],
  });
  assert.match(panel.textContent!, /1 changed/);
  assert.match(panel.textContent!, /First character matches/);
  assert.doesNotMatch(
    panel.textContent!,
    /All .* replies changed|1 of 2 replies changed|0 matched/
  );
});

it('does not count uncomparable or skipped replies as matches', async () => {
  const panel = await showCheck({
    ...consistencyFixture,
    comparisons: 0,
    matched: 0,
    changed: 0,
    failed: 1,
    inconclusive: 1,
    partial_overlap: 1,
    capped_pairs: 0,
    cases: [
      { case_id: 'bicycle', baseline: 'unstable', comparisons: 0, changed: 0 },
      { case_id: 'water', baseline: 'matched', comparisons: 0, changed: 0 },
    ],
  });
  assert.match(panel.textContent!, /No comparable replies/);
  assert.match(panel.textContent!, /Serial replies differed/);
  assert.match(panel.textContent!, /Inconclusive replies 1/);
  assert.match(panel.textContent!, /Failed requests 1/);
  assert.match(panel.textContent!, /Groups without full client overlap 1/);
  assert.doesNotMatch(panel.textContent!, /Matched 0/);
});

it('shows measured token positions and lets a failed detail request be retried', async () => {
  const panel = await showCheck({
    ...consistencyFixture,
    cases: [{ ...consistencyFixture.cases[0], first_token: 42 }],
  });
  assert.match(panel.textContent!, /Earliest token change at position 42/);
  const get = request.get;
  request.get = async () => {
    throw new Error('unavailable');
  };
  await clickButton('Reply details');
  assert.match(panel.querySelector('[role=alert]')!.textContent!, /Try again/);
  request.get = get;
  await clickButton('Reply details');
  assert.ok(panel.querySelector('tbody tr'));
  assert.equal(panel.querySelector('[role=alert]'), null);
});

it('aligns numeric concurrency points and keeps missing metrics separate from zero', () => {
  const { buildChartData } = require('./chart-data') as typeof import('./chart-data');
  const first = {
    ...record('a'),
    results: [
      { ...stage, concurrency: 16, output_throughput: 0 },
      { ...stage, concurrency: 1, output_throughput: 10 },
    ],
  };
  const second = {
    ...record('b'),
    results: [
      { ...stage, concurrency: 4, output_throughput: 30 },
      { ...stage, concurrency: 16, output_throughput: Number.NaN },
    ],
  };
  assert.deepEqual(buildChartData([first, second], 'output_throughput', 'mean'), [
    { concurrency: 1, run0: 10, run1: null },
    { concurrency: 4, run0: null, run1: 30 },
    { concurrency: 16, run0: 0, run1: null },
  ]);
  assert.deepEqual(
    first.results.map((p) => p.concurrency),
    [16, 1]
  );
  assert.equal(buildChartData([first], 'ttft_ms', 'p99')[0].run0, 35);
  assert.equal(buildChartData([first], 'tpot_ms', 'mean')[0].run0, null);
});

it('overlays saved runs, switches latency percentiles, and flags different workloads', async () => {
  records = [
    {
      ...record('one'),
      results: [
        {
          ...stage,
          concurrency: 1,
          output_throughput: 10,
          ttft_ms: { ...metric, mean: 10, p99: 20 },
        },
        {
          ...stage,
          concurrency: 4,
          output_throughput: 30,
          ttft_ms: { ...metric, mean: 20, p99: 80 },
        },
      ],
    },
    {
      ...record('two'),
      config: { ...record('two').config, input_tokens: 1024 },
      results: [
        {
          ...stage,
          concurrency: 1,
          output_throughput: 15,
          ttft_ms: { ...metric, mean: 30, p99: 40 },
        },
        {
          ...stage,
          concurrency: 4,
          output_throughput: 40,
          ttft_ms: { ...metric, mean: 40, p99: 100 },
        },
      ],
    },
  ];
  await act(async () => root.render(<Benchmarks />));
  await act(async () => {
    for (const checkbox of host.querySelectorAll<HTMLInputElement>('input[type=checkbox]'))
      checkbox.click();
  });
  const charts = host.querySelector('[data-testid="benchmark-charts"]')!;
  const figures = charts.querySelectorAll('figure');
  assert.equal(figures.length, 3);
  assert.equal(figures[0].querySelectorAll('.recharts-line-curve').length, 2);
  const lines = figures[0].querySelectorAll('.recharts-line-curve');
  assert.notEqual(lines[0].getAttribute('stroke'), lines[1].getAttribute('stroke'));
  assert.ok(charts.querySelector('[role=status]')?.textContent?.includes('different workloads'));
  assert.equal(figures[2].querySelector('svg'), null);
  const before = figures[1].querySelector('.recharts-line-curve')!.getAttribute('d');
  await act(async () => {
    const select = charts.querySelector('select')!;
    select.value = 'p99';
    select.dispatchEvent(new dom.window.Event('change', { bubbles: true }));
  });
  assert.notEqual(figures[1].querySelector('.recharts-line-curve')!.getAttribute('d'), before);
  const { haveDifferentWorkloads } = require('./chart-data') as typeof import('./chart-data');
  assert.equal(haveDifferentWorkloads([record('one'), record('two')]), false);
  assert.equal(
    haveDifferentWorkloads([
      record('one'),
      { ...record('two'), runner: { name: 'other', version: '1', metrics_version: '2' } },
    ]),
    true
  );
});
