import { XINFERENCE_MODEL_API_BASE_URL } from '@/constants';

// Only local, bundled artwork. Do not send model IDs or private endpoint URLs
// to a favicon service, and never treat an arbitrary hostname as a known brand.
const endpoints = [
  [new URL(XINFERENCE_MODEL_API_BASE_URL).hostname, 'xinference'],
  ['api.deepseek.com', 'deepseek'],
  ['api.openai.com', 'openai'],
  ['openrouter.ai', 'openrouter'],
  ['api.moonshot.cn', 'kimi'],
  ['api.moonshot.ai', 'kimi'],
  ['open.bigmodel.cn', 'zhipu'],
  ['api.z.ai', 'zhipu'],
  ['api.mistral.ai', 'mistral'],
  ['api.x.ai', 'grok'],
  ['generativelanguage.googleapis.com', 'gemini'],
  ['api.minimax.io', 'minimax'],
  ['api.minimaxi.com', 'minimax'],
] as const;

const hosts = new Map<string, (typeof endpoints)[number][1]>(endpoints);

export function providerBrand(url: string) {
  try {
    const endpoint = new URL(url);
    if (endpoint.protocol !== 'https:' || endpoint.username || endpoint.password) return;
    return hosts.get(endpoint.hostname);
  } catch {
    // The endpoint may still be incomplete in the provider editor.
    return undefined;
  }
}

const families = [
  [/^deepseek/, 'deepseek'],
  [/^(?:qwen|qwq)/, 'qwen'],
  [/^(?:gpt|openai|o[134])(?=[0-9._-]|$)/, 'openai'],
  [/^openrouter/, 'openrouter'],
  [/^claude/, 'claude'],
  [/^gemini/, 'gemini'],
  [/^gemma/, 'gemma'],
  [/^(?:meta-)?llama/, 'meta'],
  [/^(?:mistral|mixtral|codestral)/, 'mistral'],
  [/^(?:kimi|moonshot)/, 'kimi'],
  [/^(?:(?:chat)?glm|zhipu)/, 'zhipu'],
  [/^minimax/, 'minimax'],
  [/^bge/, 'baai'],
  [/^grok/, 'grok'],
  [/^ollama/, 'ollama'],
] as const;

export function modelBrand(modelId?: string) {
  // Examples include external:deepseek-chat, Qwen/Qwen3-32B and llama3:8b.
  const name = modelId
    ?.toLowerCase()
    .replace(/^external:/, '')
    .split('/')
    .pop();
  if (!name) return;
  return families.find(([pattern]) => pattern.test(name))?.[1];
}

export type Brand = (typeof endpoints)[number][1] | (typeof families)[number][1];
