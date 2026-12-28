import assert from 'node:assert/strict';
import { it } from 'node:test';
import { existsSync } from 'node:fs';
import { modelBrand, providerBrand } from '../gateway/brand';
import request from '@/lib/request';
import { discover, presets, saveProvider, suggestAlias, validAlias } from './provider';

const provider = {
  id: 'stored',
  name: 'Example',
  revision: 'revision',
  base_url: 'https://provider.example/v1',
  models: [{ model: 'vendor/chat', alias: 'vendor-chat', enabled: true }],
};

it('suggests a usable unique alias for namespaced provider models', () => {
  const used = new Set(['vendor-chat', 'vendor-chat-2']);
  assert.equal(suggestAlias('vendor/chat', used), 'vendor-chat-3');
  assert.equal(suggestAlias('///', used), '');
  assert.equal(validAlias.test(suggestAlias('.vendor/' + 'm'.repeat(130), used)), true);
  assert.equal(validAlias.test('vendor/chat'), false);
});

it('tests an existing connection by reference and omits the key when unchanged', async (t) => {
  const post = t.mock.method(request, 'post', async () => ({ models: [] }));
  const put = t.mock.method(request, 'put', async () => provider);
  await discover(provider.base_url, '', provider);
  assert.deepEqual(post.mock.calls[0].arguments.slice(0, 2), [
    '/v1/providers/discover',
    { id: provider.id, revision: provider.revision, base_url: provider.base_url },
  ]);
  await discover(provider.base_url, 'replacement', provider);
  assert.deepEqual(post.mock.calls[1].arguments.slice(0, 2), [
    '/v1/providers/discover',
    { base_url: provider.base_url, api_key: 'replacement' },
  ]);
  await saveProvider(provider, provider.name, provider.base_url, '', provider.models);
  assert.deepEqual(put.mock.calls[0].arguments.slice(0, 2), [
    '/v1/providers/stored',
    {
      name: provider.name,
      revision: provider.revision,
      base_url: provider.base_url,
      models: provider.models,
    },
  ]);
});

it('sends a newly entered key on creation', async (t) => {
  const post = t.mock.method(request, 'post', async () => provider);
  await saveProvider(undefined, provider.name, provider.base_url, 'new-key', provider.models);
  assert.deepEqual(post.mock.calls[0].arguments.slice(0, 2), [
    '/v1/providers',
    {
      name: provider.name,
      base_url: provider.base_url,
      api_key: 'new-key',
      models: provider.models,
    },
  ]);
});

it('discovers Xinference Model API models using the cloud endpoint and the provided key', async (t) => {
  const cloud = presets[0];
  assert.equal(cloud.name, 'Xinference Model API');
  assert.deepEqual(
    presets.filter((item) => item.featured),
    [cloud]
  );
  assert.equal(cloud.url, 'https://cloud.xinference.co/v1');
  const post = t.mock.method(request, 'post', async () => ({ models: ['glm-5.3'] }));
  assert.deepEqual(await discover(cloud.url, 'cloud-key'), { models: ['glm-5.3'] });
  assert.deepEqual(post.mock.calls[0].arguments.slice(0, 2), [
    '/v1/providers/discover',
    { base_url: cloud.url, api_key: 'cloud-key' },
  ]);
  assert.equal(providerBrand('https://cloud.xinference.co.example/v1'), undefined);
  assert.equal(providerBrand('http://localhost:9997/v1'), undefined);
  assert.ok(existsSync('public/logo.png'));
});

it('uses bundled provider logos for known endpoints only', () => {
  assert.deepEqual(
    presets.map(({ url }) => providerBrand(url)),
    ['xinference', 'deepseek', 'openai', 'openrouter', undefined]
  );
  assert.equal(providerBrand('https://API.DEEPSEEK.com/'), 'deepseek');
  for (const url of [
    'https://api.openai.com.example.org/v1',
    'https://api.openai.com@my.example',
    'https://user@api.openai.com',
    'http://localhost:9997/v1',
    'https://',
  ]) {
    assert.equal(providerBrand(url), undefined);
  }
});

it('matches model families without treating arbitrary IDs as image URLs', () => {
  const models = {
    'external:deepseek-chat': 'deepseek',
    'external:gpt-4o': 'openai',
    'Qwen/Qwen3-32B': 'qwen',
    'meta-llama/Llama-3.3-70B-Instruct': 'meta',
    'llama3:8b': 'meta',
    'GLM-4.5': 'zhipu',
    'BAAI/bge-m3': 'baai',
    'external:claude-sonnet-4': 'claude',
    'external:openrouter': 'openrouter',
    'Mistral-Small': 'mistral',
    'Kimi-K2': 'kimi',
    'Gemma-3': 'gemma',
    'Gemini-Flash': 'gemini',
    'minimax-m2': 'minimax',
    'grok-4': 'grok',
    ollama: 'ollama',
  };
  for (const [id, brand] of Object.entries(models)) {
    assert.equal(modelBrand(id), brand);
    assert.ok(existsSync(`public/model-logos/${brand}.svg`));
  }
  assert.equal(modelBrand('external:fast'), undefined);
  assert.equal(modelBrand('https://example.com/image.svg'), undefined);
  assert.equal(modelBrand(), undefined);
});
