'use client';

import { useState } from 'react';
import { useRouter } from 'next/navigation';
import { Info, Plug, RefreshCw, Rocket, Search, SearchX } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import PageContainer from '@/components/ui/page-container';
import { useGlobal } from '@/contexts/global-context';
import { useI18n } from '@/contexts/i18n-context';
import { useMenuAuth } from '@/hooks/use-menu-auth';
import { BrandMark } from '../gateway/brand-mark';
import { useModelInstances } from '../running-model/use-model-instances';
import { getTryApiAbility, TryApiDrawer } from '../running-model-detail/components/try-api-drawer';
import { isExternalModel } from '../running-model-detail/utils';
import { ServiceCard, sourceOf } from './service-card';

const sources = ['all', 'local', 'external', 'router'] as const;
type Source = (typeof sources)[number];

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
  const counts = { all: services.length, local: 0, external: 0, router: 0 };
  for (const model of services) counts[sourceOf(model)]++;
  const keyword = query.trim().toLowerCase();
  const visible = services.filter(
    (model) =>
      (source === 'all' || sourceOf(model) === source) &&
      (!keyword ||
        [model.id, model.model_name, model.router_uid, model.provider_name].some((name) =>
          name?.toLowerCase().includes(keyword)
        ))
  );

  return (
    <PageContainer
      title={t('menu.modelServices')}
      subTitle={services.length > 0 && t('modelServices.description')}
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
      contentClassName="min-w-0 space-y-5"
    >
      {refreshFailed && (
        <p role="status" className="text-sm text-muted-foreground">
          {t('runningModels.statusUnavailable')}
        </p>
      )}
      {services.length > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-1" role="group" aria-label={t('modelServices.source')}>
            {sources
              .filter((key) => key !== 'router' || routerEnabled)
              .map((key) => (
                <Button
                  key={key}
                  size="sm"
                  variant="ghost"
                  aria-label={labels[key]}
                  aria-pressed={key === source}
                  className="h-9 gap-1.5 rounded-lg border border-transparent px-2 text-xs font-normal text-muted-foreground aria-pressed:border-primary/35 aria-pressed:bg-primary/5 aria-pressed:font-medium aria-pressed:text-primary sm:px-3 sm:text-sm"
                  onClick={() => setSource(key)}
                >
                  {labels[key]}
                  <span className="hidden rounded-md bg-muted px-1.5 text-xs tabular-nums text-muted-foreground sm:inline">
                    {counts[key]}
                  </span>
                </Button>
              ))}
          </div>
          <label className="relative w-full sm:w-64">
            <Search className="absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" />
            <Input
              type="search"
              className="rounded-lg pl-9"
              value={query}
              aria-label={t('runningModels.searchPlaceholder')}
              placeholder={t('runningModels.searchPlaceholder')}
              onChange={(event) => setQuery(event.target.value)}
            />
          </label>
        </div>
      )}
      {services.length === 0 ? (
        <div className="flex min-h-80 flex-col items-center justify-center rounded-2xl border bg-gradient-to-b from-muted/30 to-card px-5 py-14 text-center">
          {loading ? (
            <RefreshCw className="size-6 animate-spin text-muted-foreground" />
          ) : (
            <div className="mb-7 flex items-center justify-center -space-x-1" aria-hidden="true">
              <BrandMark brand="deepseek" className="size-14 -rotate-12 rounded-2xl shadow-sm" />
              <BrandMark
                fallback="local"
                className="z-10 size-[4.25rem] -translate-y-2 rounded-2xl shadow-md"
              />
              <BrandMark brand="openai" className="size-14 rotate-12 rounded-2xl shadow-sm" />
            </div>
          )}
          <h2 className="text-lg font-semibold">
            {t(loading ? 'runningModels.loadingModels' : 'modelServices.empty')}
          </h2>
          {!loading && (canLaunch || canManageProviders) && (
            <div className="mt-5 flex flex-wrap justify-center gap-3">
              {canLaunch && (
                <Button variant="outline" onClick={() => router.push('/launch-model')}>
                  <Rocket />
                  {t('menu.launchModel')}
                </Button>
              )}
              {canManageProviders && (
                <Button onClick={() => router.push('/providers')}>
                  <Plug />
                  {t('providers.add')}
                </Button>
              )}
            </div>
          )}
        </div>
      ) : !visible.length ? (
        <div className="flex min-h-52 flex-col items-center justify-center gap-3 rounded-xl border border-dashed text-muted-foreground">
          <SearchX className="size-7" />
          {t('runningModels.noModelsFound')}
        </div>
      ) : (
        <div className="grid grid-cols-[repeat(auto-fill,minmax(min(100%,19rem),1fr))] gap-5">
          {visible.map((model) => {
            const kind = sourceOf(model);
            const destination =
              kind === 'local' && hasPageAccess('/running-model')
                ? `/running-model?model_uid=${encodeURIComponent(model.id)}`
                : kind === 'external' && canManageProviders
                  ? '/providers'
                  : undefined;
            return (
              <ServiceCard
                key={model.id}
                model={model}
                sourceLabel={(kind === 'external' && model.provider_name) || labels[kind]}
                destination={destination}
                expanded={kind === 'router' && expanded === model.id}
                onExpand={() => setExpanded(expanded === model.id ? undefined : model.id)}
                revision={revision}
                canTry={clusterAuth?.auth === false || hasModelsRead}
                onApi={() => setApiUid(model.id)}
              />
            );
          })}
        </div>
      )}
      {visible.some(isExternalModel) && (
        <p className="flex items-start gap-2 text-sm text-muted-foreground">
          <Info className="mt-0.5 size-4 shrink-0" />
          {t('providers.privacy')}
        </p>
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
