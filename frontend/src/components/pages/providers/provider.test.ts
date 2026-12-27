import assert from 'node:assert/strict';
import { it } from 'node:test';
import request from '@/lib/request';
import { discover, saveProvider, suggestAlias, validAlias } from './provider';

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
