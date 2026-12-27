'use client';

import { useState } from 'react';
import { useRouter } from 'next/navigation';
import {
  ArrowUpRight,
  ChevronDown,
  Cloud,
  Code,
  Copy,
  Layers,
  MessageCircleMore,
  Network,
  Play,
  RefreshCw,
  Route,
  Search,
  SearchX,
} from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import PageContainer from '@/components/ui/page-container';
import { ModelAbility } from '@/constants';
import { useGlobal } from '@/contexts/global-context';
import { useI18n } from '@/contexts/i18n-context';
import { useMenuAuth } from '@/hooks/use-menu-auth';
import { modelServiceHref } from '@/lib/model-instance-url';
import { cn, copyToClipboard } from '@/lib/utils';
import { type ModelListItem, useModelInstances } from '../running-model/use-model-instances';
import { getTryApiAbility, TryApiDrawer } from '../running-model-detail/components/try-api-drawer';
import { isExternalModel, isTokenRouterModel } from '../running-model-detail/utils';
import { RouterStatusBadge } from '../token-router/router-status-badge';
import { RouterInfo } from './router-info';

const sources = ['all', 'local', 'external', 'router'] as const;
type Source = (typeof sources)[number];

function sourceOf(model: ModelListItem) {
  if (isExternalModel(model)) return 'external';
  if (isTokenRouterModel(model)) return 'router';
  return 'local';
}

export default function ModelServices() {
  const { t } = useI18n();
  const router = useRouter();
  const { clusterAuth, clusterUIConfig } = useGlobal();
  const { isAdmin, hasModelsRead, canWriteModels, hasPageAccess } = useMenuAuth();
  const { services, loading, refreshFailed, refresh, revision } = useModelInstances();
  const [query, setQuery] = useState('');
  const [selectedSource, setSource] = useState<Source>('all');
  const routerEnabled = clusterUIConfig?.token_router_enabled !== false;
  const source = selectedSource === 'router' && !routerEnabled ? 'all' : selectedSource;
  const [expanded, setExpanded] = useState<string>();
  const [apiUid, setApiUid] = useState<string>();
  const apiModel = services.find((model) => model.id === apiUid);
  const canManageProviders =
    clusterUIConfig?.auth_advanced && isAdmin && hasPageAccess('/providers');
  const canLaunch =
    (clusterAuth?.auth === false || canWriteModels) && hasPageAccess('/launch-model');
  const labels = {
    all: t('modelServices.all'),
    local: t('modelServices.local'),
    external: t('providers.external'),
    router: t('tokenRouter.title'),
  };
  const keyword = query.trim().toLowerCase();
  const visible = services.filter(
    (model) =>
      (source === 'all' || sourceOf(model) === source) &&
      (!keyword ||
        [model.id, model.model_name, model.router_uid].some((name) =>
          name?.toLowerCase().includes(keyword)
        ))
  );

  return (
    <PageContainer
      title={t('menu.modelServices')}
      subTitle={t('modelServices.description')}
      extraContent={
        <Button
          variant="outline"
          size="icon"
          aria-label={t('runningModels.refresh')}
          loading={loading}
          onClick={refresh}
        >
          {!loading && <RefreshCw />}
        </Button>
      }
      contentClassName="min-w-0 space-y-4"
    >
      {refreshFailed && (
        <p role="status" className="text-sm text-muted-foreground">
          {t('runningModels.statusUnavailable')}
        </p>
      )}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap gap-1" role="group" aria-label={t('modelServices.source')}>
          {sources
            .filter((key) => key !== 'router' || routerEnabled)
            .map((key) => (
              <Button
                key={key}
                size="sm"
                variant="ghost"
                aria-pressed={key === source}
                className="px-2 text-xs aria-pressed:bg-primary/10 aria-pressed:text-primary sm:px-3 sm:text-sm"
                onClick={() => setSource(key)}
              >
                {labels[key]}
              </Button>
            ))}
        </div>
        <label className="relative w-full sm:w-72">
          <Search className="absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" />
          <Input
            type="search"
            className="pl-9"
            value={query}
            aria-label={t('runningModels.searchPlaceholder')}
            placeholder={t('runningModels.searchPlaceholder')}
            onChange={(event) => setQuery(event.target.value)}
          />
        </label>
      </div>
      <div className="divide-y overflow-hidden rounded-xl border bg-card shadow-sm">
        {!visible.length && (
          <div className="flex min-h-64 flex-col items-center justify-center gap-3 px-4 text-center">
            {loading ? (
              <RefreshCw className="size-6 animate-spin text-muted-foreground" />
            ) : services.length ? (
              <SearchX className="size-8 text-muted-foreground" />
            ) : (
              <Network className="size-8 text-muted-foreground" />
            )}
            <p className="font-medium">
              {t(
                loading
                  ? 'runningModels.loadingModels'
                  : services.length
                    ? 'runningModels.noModelsFound'
                    : 'modelServices.empty'
              )}
            </p>
            {!loading && !services.length && (
              <div className="flex flex-wrap justify-center gap-2">
                {canLaunch && (
                  <Button variant="outline" size="sm" onClick={() => router.push('/launch-model')}>
                    {t('menu.launchModel')}
                  </Button>
                )}
                {canManageProviders && (
                  <Button size="sm" onClick={() => router.push('/providers')}>
                    {t('providers.title')}
                    <ArrowUpRight />
                  </Button>
                )}
              </div>
            )}
          </div>
        )}
        {visible.map((model) => {
          const kind = sourceOf(model);
          const Icon = { local: Layers, external: Cloud, router: Route }[kind];
          const chat = model.model_ability?.includes(ModelAbility.Chat);
          const destination =
            kind === 'local' && hasPageAccess('/running-model')
              ? `/running-model?model_uid=${encodeURIComponent(model.id)}`
              : kind === 'external' && canManageProviders
                ? '/providers'
                : undefined;
          return (
            <article key={model.id} aria-label={model.id}>
              <div className="flex flex-wrap items-center gap-x-5 gap-y-3 p-4 sm:p-5">
                <div className="flex min-w-0 flex-[1_1_15rem] items-center gap-3">
                  <span
                    className={cn(
                      'flex size-10 shrink-0 items-center justify-center rounded-xl',
                      kind === 'local' && 'bg-blue-500/10 text-blue-600 dark:text-blue-400',
                      kind === 'external' && 'bg-teal-500/10 text-teal-600 dark:text-teal-400',
                      kind === 'router' && 'bg-violet-500/10 text-violet-600 dark:text-violet-400'
                    )}
                  >
                    <Icon className="size-5" />
                  </span>
                  <div className="min-w-0">
                    <div className="flex min-w-0 items-center gap-1">
                      <h2 className="truncate font-semibold" title={model.id}>
                        {model.id}
                      </h2>
                      <Button
                        variant="ghost"
                        size="icon"
                        className="size-7 text-muted-foreground"
                        aria-label={t('modelServices.copy')}
                        title={t('modelServices.copy')}
                        onClick={() => void copyToClipboard(model.id)}
                      >
                        <Copy className="size-3.5" />
                      </Button>
                    </div>
                    <div className="flex flex-wrap items-center gap-x-2 text-xs text-muted-foreground">
                      {destination ? (
                        <button
                          className="inline-flex items-center gap-0.5 hover:text-primary hover:underline"
                          onClick={() => router.push(destination)}
                        >
                          {labels[kind]}
                          <ArrowUpRight className="size-3.5" />
                        </button>
                      ) : (
                        <span>{labels[kind]}</span>
                      )}
                      {kind === 'router' && model.router_status && (
                        <RouterStatusBadge status={model.router_status} />
                      )}
                      {kind === 'local' && model.model_name !== model.id && (
                        <span className="truncate">{model.model_name}</span>
                      )}
                      {kind === 'router' && (
                        <button
                          className="inline-flex max-w-full items-center gap-1 hover:text-primary"
                          aria-expanded={expanded === model.id}
                          onClick={() => setExpanded(expanded === model.id ? undefined : model.id)}
                        >
                          <span className="truncate">
                            {model.router_uid || t('runningModels.routerRuntimeSummary')}
                          </span>
                          <ChevronDown
                            className={cn('size-3.5', expanded === model.id && 'rotate-180')}
                          />
                        </button>
                      )}
                    </div>
                  </div>
                </div>
                <div className="flex min-w-0 flex-wrap items-center gap-1.5 text-xs text-muted-foreground sm:flex-1">
                  {model.model_type && (
                    <span className="rounded-md bg-muted px-2 py-1">{model.model_type}</span>
                  )}
                  {model.model_ability?.map((ability) => (
                    <span key={ability} className="rounded-md border px-2 py-1">
                      {ability}
                    </span>
                  ))}
                </div>
                <div className="flex flex-wrap gap-2">
                  <Button size="sm" variant="outline" onClick={() => setApiUid(model.id)}>
                    <Code />
                    {t('runningModels.tryApi')}
                  </Button>
                  {(clusterAuth?.auth === false || hasModelsRead) && (
                    <Button size="sm" onClick={() => router.push(modelServiceHref(model.id))}>
                      {chat ? <MessageCircleMore /> : <Play />}
                      {t(chat ? 'launchModel.chat' : 'modelServices.try')}
                    </Button>
                  )}
                </div>
              </div>
              {kind === 'router' && expanded === model.id && (
                <RouterInfo key={`${model.router_uid}:${revision}`} activeModel={model} />
              )}
            </article>
          );
        })}
      </div>
      {visible.some(isExternalModel) && (
        <p className="text-sm text-muted-foreground">{t('providers.privacy')}</p>
      )}
      {apiModel && (
        <TryApiDrawer
          key={apiModel.id}
          open
          onOpenChange={(open) => {
            if (!open) setApiUid(undefined);
          }}
          modelUid={apiModel.id}
          modelName={apiModel.model_name}
          ability={getTryApiAbility(apiModel.model_ability ?? [])}
        />
      )}
    </PageContainer>
  );
}
