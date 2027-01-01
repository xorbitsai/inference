import { isAxiosError } from 'axios';
import { ModelAbility } from '@/constants';
import request from '@/lib/request';
import type { ModelListItem } from '../running-model/use-model-instances';
import { isExternalModel, isVirtualModel } from '../running-model-detail/utils';

export const routesPath = '/v1/routed_models';

export type RouteConfig = {
  id: string;
  enabled: boolean;
  allow_external: boolean;
  fallback_on_overload: boolean;
} & (
  | { strategy: 'local_first'; primary: string; fallback: string }
  | { strategy: 'fallback'; targets: { model: string }[] }
);

export type ChatRoute = RouteConfig & { revision: string };
export type Strategy = ChatRoute['strategy'];

export function targetIds(route: RouteConfig) {
  return route.strategy === 'local_first'
    ? [route.primary, route.fallback]
    : route.targets.map((target) => target.model);
}

export function external(id: string) {
  return id.startsWith('external:');
}

export function chatTarget(model: ModelListItem) {
  return (
    model.model_type === 'LLM' &&
    model.model_ability?.includes(ModelAbility.Chat) &&
    (isExternalModel(model) || !isVirtualModel(model))
  );
}

export function moveTarget(ids: string[], from: number, to: number) {
  if (from < 0 || from >= ids.length || to < 0 || to >= ids.length || from === to) return ids;
  const next = [...ids];
  next.splice(to, 0, ...next.splice(from, 1));
  return next;
}

export function routeConfig(
  id: string,
  strategy: Strategy,
  targets: string[],
  overload: boolean,
  enabled: boolean
): RouteConfig {
  const base = {
    id,
    enabled,
    allow_external: targets.some(external),
    fallback_on_overload: overload,
  };
  return strategy === 'local_first'
    ? { ...base, strategy, primary: targets[0], fallback: targets[1] }
    : { ...base, strategy, targets: targets.map((model) => ({ model })) };
}

export async function saveRoute(config: RouteConfig, revision?: string) {
  const options = { suppressGlobalError: true };
  if (revision) {
    await request.put(
      routesPath + '/' + encodeURIComponent(config.id),
      { ...config, revision },
      options
    );
  } else {
    await request.post(routesPath, config, options);
  }
}

export function routeError(error: unknown) {
  if (isAxiosError(error)) {
    if (error.response?.status === 409) return 'routing.conflict';
    if (error.response?.status === 422) return 'routing.invalid';
  }
  return 'routing.failed';
}

function decodeHeader(value: unknown) {
  if (typeof value !== 'string') return '';
  try {
    return decodeURIComponent(value);
  } catch {
    return value;
  }
}

export async function testRoute(model: string, prompt: string, signal: AbortSignal) {
  const start = performance.now();
  const decision: Record<string, string> = {};
  const data = await request.post<{
    choices?: { message?: { content?: string; reasoning_content?: string } }[];
  }>(
    '/v1/chat/completions',
    {
      model,
      messages: [{ role: 'user', content: prompt }],
      stream: false,
      max_tokens: 128,
    },
    {
      signal,
      noTimeout: true,
      suppressGlobalError: true,
      onResponseHeaders(headers) {
        for (const key of ['backend', 'provider', 'reason', 'attempts', 'strategy']) {
          decision[key] = decodeHeader(headers['x-xinference-router-' + key]);
        }
        decision.requestId = decodeHeader(headers['x-request-id']);
      },
    }
  );
  const message = data?.choices?.[0]?.message;
  const text = message?.content || message?.reasoning_content;
  return {
    decision,
    text: typeof text === 'string' ? text : '',
    elapsed: Math.round(performance.now() - start),
  };
}
