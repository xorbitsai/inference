import assert from 'node:assert/strict';
import { it } from 'node:test';
import type { AxiosRequestConfig } from 'axios';
import { ModelAbility } from '@/constants';
import request from '@/lib/request';
import {
  chatTarget,
  moveTarget,
  routeConfig,
  saveRoute,
  targetIds,
  testRoute,
} from './chat-routes';

it('offers only chat-capable local models and external aliases as targets', () => {
  const model = {
    id: 'm',
    model_name: 'm',
    model_type: 'LLM',
    model_ability: [ModelAbility.Chat],
    runtimeAvailable: true,
  };
  assert.ok(chatTarget(model));
  assert.ok(chatTarget({ ...model, virtual_model_type: 'external' }));
  assert.ok(!chatTarget({ ...model, model_type: 'embedding' }));
  assert.ok(!chatTarget({ ...model, model_ability: [ModelAbility.Generate] }));
  assert.ok(!chatTarget({ ...model, virtual_model_type: 'routed' }));
  assert.ok(!chatTarget({ ...model, model_engine: 'token_router' }));
});

it('preserves local-first fields and sends the original revision only on update', async (t) => {
  const post = t.mock.method(request, 'post', async () => ({}));
  const put = t.mock.method(request, 'put', async () => ({}));
  const targets = ['offline', 'external:fast'];
  const config = routeConfig('fast', 'local_first', targets, false, true);
  assert.deepEqual(targetIds(config), targets);
  await saveRoute(config);
  assert.deepEqual(post.mock.calls[0].arguments.slice(0, 2), [
    '/v1/routed_models',
    {
      id: 'fast',
      strategy: 'local_first',
      primary: 'offline',
      fallback: 'external:fast',
      enabled: true,
      allow_external: true,
      fallback_on_overload: false,
    },
  ]);
  await saveRoute({ ...config, enabled: false }, 'v1');
  assert.deepEqual(put.mock.calls[0].arguments.slice(0, 2), [
    '/v1/routed_models/fast',
    { ...config, enabled: false, revision: 'v1' },
  ]);
});

it('round trips fallback order and clears external access for local-only targets', () => {
  const original = ['one', 'two', 'external:fast'];
  const reordered = moveTarget(original, 2, 0);
  assert.deepEqual(reordered, ['external:fast', 'one', 'two']);
  assert.deepEqual(moveTarget(reordered, 0, 2), original);
  const config = routeConfig('chat', 'fallback', reordered, true, true);
  assert.deepEqual(config, {
    strategy: 'fallback',
    id: 'chat',
    targets: reordered.map((model) => ({ model })),
    enabled: true,
    allow_external: true,
    fallback_on_overload: true,
  });
  assert.deepEqual(targetIds(config), reordered);
  assert.equal(
    routeConfig('chat', 'fallback', reordered.slice(1), true, true).allow_external,
    false
  );
});

it('uses the routed UID and only reports routing metadata returned for this request', async (t) => {
  const signal = new AbortController().signal;
  let first = true;
  t.mock.method(
    request,
    'post',
    async (url: string, data: unknown, options: AxiosRequestConfig) => {
      assert.equal(url, '/v1/chat/completions');
      assert.deepEqual(data, {
        model: 'routed:chat',
        messages: [{ role: 'user', content: 'hello' }],
        stream: false,
        max_tokens: 128,
      });
      assert.equal(options.signal, signal);
      if (first)
        options.onResponseHeaders?.({
          'x-xinference-router-backend': 'external:fast',
          'x-xinference-router-provider': encodeURIComponent('云 API'),
          'x-xinference-router-reason': 'not_ready',
          'x-xinference-router-attempts': '2',
          'x-request-id': 'request-1',
        });
      first = false;
      return { choices: [{ message: { content: 'ok' } }] };
    }
  );
  const { decision, text } = await testRoute('routed:chat', 'hello', signal);
  assert.equal(text, 'ok');
  assert.equal(decision.provider, '云 API');
  assert.equal(decision.backend, 'external:fast');
  assert.equal(decision.attempts, '2');
  assert.equal(decision.requestId, 'request-1');
  assert.equal(decision.reason, 'not_ready');
  assert.equal((await testRoute('routed:chat', 'hello', signal)).decision.backend, undefined);
});
