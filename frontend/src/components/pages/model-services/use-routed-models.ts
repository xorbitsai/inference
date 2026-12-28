import { useEffect, useState } from 'react';
import { ModelAbility } from '@/constants';
import { useGlobal } from '@/contexts/global-context';
import { useMenuAuth } from '@/hooks/use-menu-auth';
import request from '@/lib/request';
import type { TokenRouterItem } from '@/types/services';
import type { ModelListItem } from '../running-model/use-model-instances';
import { isTokenRouterModel } from '../running-model-detail/utils';
import { resolveRouterCapabilities } from '../token-router/router-capabilities.mjs';
import {
  normalizeTokenRouterList,
  routerBackendList,
} from '../token-router/router-config-normalizer';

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
  return { auth, clusterUIConfig, enabled, canList, ready: globalReady && auth.permissionsReady };
}

export function useRoutedModels(revision: number) {
  const { auth, clusterUIConfig, enabled, canList } = useRouterAccess();
  const { canWriteRouters, canOperateRouters } = resolveRouterCapabilities({
    globalReady: canList,
    authAdvanced: clusterUIConfig?.auth_advanced,
    canWriteRouters: auth.canWriteRouters,
    canOperateRouters: auth.canOperateRouters,
  });
  const [items, setItems] = useState<TokenRouterItem[]>([]);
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
        const rows = await request.get<TokenRouterItem[]>('/v1/token_routers', {
          suppressGlobalError: true,
        });
        if (!cancelled) {
          setItems(normalizeTokenRouterList(rows));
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
  }, [canList, revision]);
  return {
    enabled,
    canList,
    canRead: canList && (clusterUIConfig?.auth_advanced === false || auth.hasRouterRead),
    canWrite: canWriteRouters,
    canOperate: canOperateRouters,
    items: canList ? items : [],
    failed: canList && failed,
    loading: canList && loading,
  };
}

// The management catalog includes disabled and unhealthy routes that are absent
// from /v1/models. A configuration alone never grants access to inference.
export function serviceCatalog(services: ModelListItem[], routers: TokenRouterItem[]) {
  const catalog = new Map(services.map((model) => [model.id, model]));
  const conflicts: ModelListItem[] = [];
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
