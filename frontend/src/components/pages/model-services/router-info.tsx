'use client';

import { useEffect, useState } from 'react';
import { Activity, ExternalLink, Loader2, Route } from 'lucide-react';
import { useRouter } from 'next/navigation';
import { ModelAbility } from '@/constants';
import { Button } from '@/components/ui/button';
import { useI18n } from '@/contexts/i18n-context';
import { useGlobal } from '@/contexts/global-context';
import { useMenuAuth } from '@/hooks/use-menu-auth';
import request from '@/lib/request';
import type { TokenRouterRuntimeInstance } from '@/types/services';
import { RouterStatusBadge } from '../token-router/router-status-badge';
import { ContentItemInfo } from '../running-model/content-item-info';
import type { ModelListItem } from '../running-model/use-model-instances';

export function RouterInfo({ activeModel }: { activeModel: ModelListItem }) {
  const { t } = useI18n();
  const router = useRouter();
  const { clusterAuth, clusterUIConfig } = useGlobal();
  const { hasRouterRead, canAccessRouterPage, canWriteModels, hasModelsRead, hasPageAccess } =
    useMenuAuth();
  const canReadRouterRuntime = clusterAuth?.auth === false || hasRouterRead;
  const canManageRouter =
    clusterUIConfig?.token_router_enabled !== false &&
    (clusterAuth?.auth === false || canAccessRouterPage) &&
    hasPageAccess('/token-router');
  const [routerInstances, setRouterInstances] = useState<TokenRouterRuntimeInstance[]>([]);
  const [routerInstancesLoading, setLoading] = useState(false);
  const [failed, setFailed] = useState(false);
  const uid = activeModel.router_uid;
  useEffect(() => {
    if (!canReadRouterRuntime || !uid) return;
    let cancelled = false;
    setLoading(true);
    setFailed(false);
    request
      .get<TokenRouterRuntimeInstance[]>(`/v1/token_routers/${encodeURIComponent(uid)}/instances`, {
        suppressGlobalError: true,
      })
      .then((rows) => {
        if (!cancelled) setRouterInstances(Array.isArray(rows) ? rows : []);
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [canReadRouterRuntime, uid]);
  return (
    <div className="space-y-4 border-t bg-muted/20 p-4">
      <h3 className="font-medium">{t('runningModels.virtualModelInfo')}</h3>
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        <ContentItemInfo
          title={t('runningModels.modelType')}
          value={activeModel.model_type || '-'}
        />
        <ContentItemInfo
          title={t('runningModels.modelEngine')}
          value={activeModel.model_engine || 'token_router'}
        />
        <ContentItemInfo title={t('runningModels.modelKind')} value="Virtual" />
        <ContentItemInfo
          title={t('runningModels.virtualModelType')}
          value={activeModel.virtual_model_type || 'token_router'}
        />
        <ContentItemInfo
          title={t('runningModels.modelAbility')}
          value={(activeModel.model_ability || []).join(', ') || 'chat'}
        />
        <ContentItemInfo
          title={t('runningModels.routerUid')}
          value={activeModel.router_uid || '-'}
        />
        <ContentItemInfo
          title={t('runningModels.routerStatus')}
          value={
            activeModel.router_status ? (
              <RouterStatusBadge status={activeModel.router_status} />
            ) : (
              '-'
            )
          }
        />
        <ContentItemInfo
          title={t('runningModels.routeProfile')}
          value={activeModel.route_profile || '-'}
        />
        <ContentItemInfo
          title={t('runningModels.managementMode')}
          value={activeModel.deployment?.management_mode || '-'}
        />
        <ContentItemInfo
          title={t('runningModels.backendCount')}
          value={activeModel.backend_count ?? 0}
        />
      </div>

      <h3 className="font-medium">{t('runningModels.routerRuntimeSummary')}</h3>
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 lg:grid-cols-3">
        <ContentItemInfo
          title={t('runningModels.runtimeInstances')}
          value={activeModel.runtime_instances ?? 0}
        />
        <ContentItemInfo
          title={t('runningModels.onlineInstances')}
          value={activeModel.online_instances ?? 0}
        />
        <ContentItemInfo
          title={t('runningModels.readyInstances')}
          value={activeModel.ready_instances ?? 0}
        />
        <ContentItemInfo
          title={t('runningModels.desiredReplicas')}
          value={activeModel.deployment?.desired_replicas ?? '-'}
        />
        <ContentItemInfo
          title={t('runningModels.readyReplicas')}
          value={activeModel.deployment?.ready_replicas ?? 0}
        />
        <ContentItemInfo
          title={t('runningModels.pendingReplicas')}
          value={activeModel.deployment?.pending_replicas ?? 0}
        />
      </div>

      <div className="flex flex-wrap items-center gap-3">
        <h3 className="mr-auto font-medium">{t('runningModels.routerRuntimeInstances')}</h3>
        {canWriteModels &&
          hasModelsRead &&
          activeModel.model_type === 'LLM' &&
          activeModel.model_ability?.includes(ModelAbility.Chat) &&
          hasPageAccess('/benchmarks') && (
            <Button
              variant="outline"
              size="sm"
              onClick={() => router.push(`/benchmarks?model=${encodeURIComponent(activeModel.id)}`)}
            >
              <Activity />
              {t('benchmarks.title')}
            </Button>
          )}
        {canManageRouter && (
          <Button variant="outline" size="sm" onClick={() => router.push('/token-router')}>
            <ExternalLink className="mr-1 size-3.5" />
            {t('runningModels.manageTokenRouter')}
          </Button>
        )}
      </div>
      {!canReadRouterRuntime ? (
        <div className="rounded-lg border border-dashed p-4 text-sm text-muted-foreground">
          {t('runningModels.routerRuntimePermissionRequired')}
        </div>
      ) : routerInstancesLoading ? (
        <div className="flex items-center gap-2 rounded-lg border p-4 text-sm text-muted-foreground">
          <Loader2 className="size-4 animate-spin" />
          {t('runningModels.loadingRouterRuntimeInstances')}
        </div>
      ) : failed ? (
        <p role="status" className="text-sm text-muted-foreground">
          {t('runningModels.statusUnavailable')}
        </p>
      ) : routerInstances.length === 0 ? (
        <div className="rounded-lg border border-dashed p-4 text-sm text-muted-foreground">
          {t('runningModels.noRouterRuntimeInstances')}
        </div>
      ) : (
        <div className="space-y-3">
          {routerInstances.map((instance) => (
            <div key={instance.instance_id} className="rounded-lg border p-3">
              <div className="flex items-center justify-between gap-3">
                <div className="flex min-w-0 items-center gap-2">
                  <Route className="size-4 shrink-0 text-muted-foreground" />
                  <div className="min-w-0">
                    <div
                      className="truncate font-mono text-sm"
                      title={instance.node_address || instance.node_id || instance.endpoint || '-'}
                    >
                      {instance.node_address || instance.node_id || instance.endpoint || '-'}
                    </div>
                    <div
                      className="truncate text-xs text-muted-foreground"
                      title={instance.instance_id}
                    >
                      {t('runningModels.runtimeInstanceId')}: {instance.instance_id}
                    </div>
                  </div>
                </div>
                <RouterStatusBadge
                  status={instance.status || (instance.online ? 'ready' : 'offline')}
                />
              </div>
              <div className="mt-2 grid gap-1 text-xs text-muted-foreground sm:grid-cols-2">
                <span>
                  {t('runningModels.runtimeNodeAddress')}:{' '}
                  {instance.node_address || instance.node_id || instance.endpoint || '-'}
                </span>
                <span>
                  {t('runningModels.runtimeNode')}: {instance.node_id || '-'}
                </span>
                <span>
                  {t('runningModels.runtimeOnline')}: {instance.online ? 'Yes' : 'No'}
                </span>
                <span>
                  {t('runningModels.runtimeRevision')}: {instance.acked_revision ?? '-'}
                </span>
                <span>
                  {t('runningModels.runtimeHeartbeatAge')}
                  {': '}
                  {Number.isFinite(instance.heartbeat_age_seconds)
                    ? `${instance.heartbeat_age_seconds.toFixed(1)}s`
                    : '-'}
                </span>
              </div>
              {instance.config_error && (
                <div className="mt-2 rounded-md bg-destructive/10 px-2 py-1 text-xs text-destructive">
                  {instance.config_error}
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
