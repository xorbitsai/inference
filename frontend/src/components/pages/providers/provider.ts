import { XINFERENCE_MODEL_API_BASE_URL } from '@/constants';
import request from '@/lib/request';

export type Binding = { model: string; alias: string; enabled: boolean };
export type Provider = {
  id: string;
  revision: string;
  name: string;
  base_url: string;
  models: Binding[];
};

export type Catalog = { data: Provider[]; file_models: string[] };

export const presets = [
  {
    name: 'Xinference Model API',
    shortName: 'Xinference',
    url: XINFERENCE_MODEL_API_BASE_URL,
    featured: true,
  },
  { name: 'DeepSeek', url: 'https://api.deepseek.com/v1' },
  { name: 'OpenAI', url: 'https://api.openai.com/v1' },
  { name: 'OpenRouter', url: 'https://openrouter.ai/api/v1' },
  { name: '', url: '' },
];

export const validAlias = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,90}$/;

export function suggestAlias(model: string, used: Set<string>) {
  const base = model
    .replace(/[^a-zA-Z0-9._-]+/g, '-')
    .replace(/^[._-]+/, '')
    .slice(0, 86);
  if (!base) return '';
  let alias = base;
  for (let n = 2; used.has(alias); n++) alias = base + '-' + n;
  return alias;
}

export function discover(base_url: string, key: string, provider?: Provider) {
  return request.post<{ models: string[] }>(
    '/v1/providers/discover',
    {
      base_url,
      ...(provider && !key && { id: provider.id, revision: provider.revision }),
      ...(key && { api_key: key }),
    },
    { timeout: 25000, suppressGlobalError: true }
  );
}

export function saveProvider(
  provider: Provider | undefined,
  name: string,
  base_url: string,
  key: string,
  models: Binding[]
) {
  const body = { name, base_url, models, ...(key && { api_key: key }) };
  const config = { suppressGlobalError: true };
  return provider
    ? request.put<Provider>(
        '/v1/providers/' + provider.id,
        { ...body, revision: provider.revision },
        config
      )
    : request.post<Provider>('/v1/providers', body, config);
}

export function errorMessage(error: unknown, fallback: string) {
  const detail = (error as { response?: { data?: { detail?: unknown } } })?.response?.data?.detail;
  return typeof detail === 'string' ? detail : fallback;
}
