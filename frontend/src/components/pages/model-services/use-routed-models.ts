import { useEffect, useState } from 'react';
import { ModelAbility } from '@/constants';
import { useGlobal } from '@/contexts/global-context';
import { useMenuAuth } from '@/hooks/use-menu-auth';
import request from '@/lib/request';
import type { TokenRouterItem } from '@/types/services';
import type { ModelListItem } from '../running-model/use-model-instances';
import { isRoutedModel, isTokenRouterModel } from '../running-model-detail/utils';
import { resolveRouterCapabilities } from '../token-router/router-capabilities.mjs';
import {
  normalizeTokenRouterList,
  routerBackendList,
} from '../token-router/router-config-normalizer';
import { routesPath, type ChatRoute } from './chat-routes';

export function useRouterAccess() {
  const auth = useMenuAuth();
  const { clusterUIConfig, globalReady } = useGlobal();
  const enabled = clusterUIConfig?.token_router_enabled !== false;
  const canList = Boolean(
    globalReady &&
    enabled &&
    auth.hasPageAccess('/token-router') &&
    (clusterUIConfig?.auth_advanced === false || auth.hasRouterList)
  );
  return { auth, clusterUIConfig, canList, ready: globalReady && auth.permissionsReady };
}

export function useRoutedModels(revision: number) {
  const { auth, clusterUIConfig, canList, ready } = useRouterAccess();
  const { canWriteRouters, canOperateRouters } = resolveRouterCapabilities({
    globalReady: canList,
    authAdvanced: clusterUIConfig?.auth_advanced,
    canWriteRouters: auth.canWriteRouters,
    canOperateRouters: auth.canOperateRouters,
  });
  const canManageChat = Boolean(ready && clusterUIConfig?.auth_advanced && auth.isAdmin);
  const token = useRouteList(canList, revision, loadTokenRoutes);
  const chat = useRouteList(canManageChat, revision, loadChatRoutes);
  return {
    canList,
    canRead: canList && (clusterUIConfig?.auth_advanced === false || auth.hasRouterRead),
    canWrite: canWriteRouters,
    canOperate: canOperateRouters,
    items: token.items,
    chat: chat.items,
    canManageChat,
    failed: token.failed || chat.failed,
    loading: token.loading || chat.loading,
  };
}

async function loadTokenRoutes() {
  return normalizeTokenRouterList(
    await request.get<TokenRouterItem[]>('/v1/token_routers', { suppressGlobalError: true })
  );
}

async function loadChatRoutes() {
  const result = await request.get<{ data: ChatRoute[] }>(routesPath, {
    suppressGlobalError: true,
  });
  if (!Array.isArray(result.data)) throw new Error('Invalid routed model list');
  return result.data;
}

function useRouteList<T>(canList: boolean, revision: number, load: () => Promise<T[]>) {
  const [items, setItems] = useState<T[]>([]);
  const [failed, setFailed] = useState(false);
  const [loading, setLoading] = useState(canList);
  useEffect(() => {
    if (!canList) {
      setItems([]);
      return;
    }
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const rows = await load();
        if (!cancelled) {
          setItems(rows);
          setFailed(false);
        }
      } catch {
        if (!cancelled) setFailed(true);
      } finally {
        if (!cancelled) {
          setLoading(false);
          timer = setTimeout(poll, 10000);
        }
      }
    }
    setLoading(true);
    void poll();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [canList, revision, load]);
  return {
    items: canList ? items : [],
    failed: canList && failed,
    loading: canList && loading,
  };
}

// The management catalog includes disabled and unhealthy routes that are absent
// from /v1/models. A configuration alone never grants access to inference.
export function serviceCatalog(
  services: ModelListItem[],
  routers: TokenRouterItem[],
  chat: ChatRoute[]
) {
  const catalog = new Map(services.map((model) => [model.id, model]));
  const conflicts: ModelListItem[] = [];
  for (const item of chat) {
    const id = 'routed:' + item.id;
    const active = catalog.get(id);
    const route: ModelListItem = {
      id,
      model_name: id,
      model_type: 'LLM',
      model_ability: [ModelAbility.Chat],
      model_kind: 'virtual',
      virtual_model_type: 'routed',
      strategy: item.strategy,
      runtimeAvailable: Boolean(item.enabled && active && isRoutedModel(active)),
    };
    if (active && !isRoutedModel(active)) conflicts.push(route);
    else {
      // Use configuration order so enabling a route doesn't move its card.
      catalog.delete(id);
      catalog.set(id, route);
    }
  }
  for (const item of routers) {
    const id = item.virtual_model_uid;
    if (!id || !item.router_uid) continue;
    const active = catalog.get(id);
    if (active && isTokenRouterModel(active) && active.router_uid === item.router_uid) {
      // Keep the server's live descriptor unless management reports a newer outage.
      if (!item.enabled || !['ready', 'degraded'].includes(item.status)) {
        catalog.set(id, { ...active, router_status: item.status, runtimeAvailable: false });
      }
      continue;
    }
    const route: ModelListItem = {
      id,
      model_name: id,
      model_type: 'LLM',
      model_ability: [ModelAbility.Chat],
      model_engine: 'token_router',
      model_kind: 'virtual',
      virtual_model_type: 'token_router',
      router_uid: item.router_uid,
      route_profile: item.route_profile,
      backend_count: routerBackendList(item).length,
      runtime_instances: item.runtime_instances,
      online_instances: item.online_instances,
      ready_instances: item.deployment.effective_ready_runtimes,
      deployment: item.deployment,
      router_status: item.status,
      runtimeAvailable: false,
    };
    if (active) conflicts.push(route);
    else catalog.set(id, route);
  }
  return [...catalog.values(), ...conflicts.map((route) => ({ ...route, uidConflict: true }))];
}
