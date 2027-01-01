'use client';

import { useState } from 'react';
import dynamic from 'next/dynamic';
import { useRouter } from 'next/navigation';
import type { TokenRouterItem } from '@/types/services';
import { Info, Plug, Plus, RefreshCw, Rocket, Route, Search, SearchX } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import PageContainer from '@/components/ui/page-container';
import { useGlobal } from '@/contexts/global-context';
import { useI18n } from '@/contexts/i18n-context';
import { useMenuAuth } from '@/hooks/use-menu-auth';
import { BrandMark } from '../gateway/brand-mark';
import { useModelInstances } from '../running-model/use-model-instances';
import { getTryApiAbility, TryApiDrawer } from '../running-model-detail/components/try-api-drawer';
import { isExternalModel, isRoutedModel } from '../running-model-detail/utils';
import { ServiceCard, sourceOf } from './service-card';
import { ChatRouteActions } from './chat-route-actions';
import { targetIds, type ChatRoute, type Strategy } from './chat-routes';
import { RouteEditor, StrategyPicker } from './route-editor';
import { RouteTest } from './route-test';
import { RouteActions } from './route-actions';
import { serviceCatalog, useRoutedModels } from './use-routed-models';

const RouterFormDialog = dynamic(() =>
  import('../token-router/router-form-dialog').then((mod) => mod.RouterFormDialog)
);
const RouterResources = dynamic(() => import('../token-router').then((mod) => mod.RouterResources));

const sources = ['all', 'local', 'external', 'router'] as const;
type Source = (typeof sources)[number];

export default function ModelServices({ initialRouted = false }: { initialRouted?: boolean }) {
  const { t } = useI18n();
  const router = useRouter();
  const { clusterAuth, clusterUIConfig } = useGlobal();
  const { isAdmin, hasModelsList, hasModelsRead, canWriteModels, hasPageAccess } = useMenuAuth();
  const canListModels = !clusterUIConfig?.auth_advanced || hasModelsList;
  const catalog = useModelInstances(canListModels);
  const { refresh, revision } = catalog;
  const routes = useRoutedModels(revision);
  const services = serviceCatalog(canListModels ? catalog.services : [], routes.items, routes.chat);
  const byChat = new Map(routes.chat.map((item) => ['routed:' + item.id, item]));
  const byRouter = new Map(routes.items.map((item) => [item.router_uid, item]));
  const loading = catalog.loading || routes.loading;
  const [query, setQuery] = useState('');
  const [selectedSource, setSource] = useState<Source>(initialRouted ? 'router' : 'all');
  const counts = { all: services.length, local: 0, external: 0, router: 0 };
  for (const model of services) counts[sourceOf(model)]++;
  // Users with only models:list can filter live routes, but not browse the management catalog.
  const showRouted = routes.canList || routes.canManageChat || counts.router > 0;
  const source =
    !canListModels && routes.canList
      ? 'router'
      : selectedSource === 'router' && !showRouted
        ? 'all'
        : selectedSource;
  const [editor, setEditor] = useState<TokenRouterItem | null>();
  const [choose, setChoose] = useState(false);
  const [chatEditor, setChatEditor] = useState<{ strategy: Strategy; route?: ChatRoute }>();
  const [testUid, setTestUid] = useState<string>();
  const changeSource = (next: Source) => {
    setSource(next);
    if (next === 'router' || source === 'router') {
      const url = new URL(window.location.href);
      if (next === 'router') url.searchParams.set('tab', 'routed');
      else url.searchParams.delete('tab');
      window.history.replaceState(null, '', url);
    }
  };
  const onSaved = () => {
    if (!chatEditor?.route) {
      setQuery('');
      changeSource('router');
    }
    setChatEditor(undefined);
    refresh();
  };
  const [expanded, setExpanded] = useState<string>();
  const [apiUid, setApiUid] = useState<string>();
  const canTry = clusterAuth?.auth === false || hasModelsRead;
  const apiModel =
    canTry && services.find((model) => model.id === apiUid && model.runtimeAvailable);
  const canManageProviders =
    clusterUIConfig?.auth_advanced && isAdmin && hasPageAccess('/providers');
  const canLaunch =
    (clusterAuth?.auth === false || canWriteModels) && hasPageAccess('/launch-model');
  const labels = {
    all: t('modelServices.all'),
    local: t('modelServices.local'),
    external: t('providers.external'),
    router: t('modelServices.routed'),
  };
  const keyword = query.trim().toLowerCase();
  const visible = services.filter((model) => {
    if (source !== 'all' && sourceOf(model) !== source) return false;
    if (!keyword) return true;
    const route = isRoutedModel(model) ? byChat.get(model.id) : undefined;
    return [
      model.id,
      model.model_name,
      model.router_uid,
      model.provider_name,
      model.strategy && t('routing.' + model.strategy),
      ...(route ? targetIds(route) : []),
    ].some((name) => name?.toLowerCase().includes(keyword));
  });

  return (
    <PageContainer
      title={t('menu.modelServices')}
      subTitle={t('modelServices.description')}
      headerClassName="flex-col items-start gap-3 md:flex-row md:items-center"
      extraContent={
        <div className="flex shrink-0 items-center gap-2">
          {(routes.canManageChat || routes.canWrite) && (
            <Button onClick={() => (routes.canManageChat ? setChoose(true) : setEditor(null))}>
              <Plus />
              {t('modelServices.createRouted')}
            </Button>
          )}
          <Button
            variant="outline"
            size="icon"
            aria-label={t('runningModels.refresh')}
            loading={loading}
            onClick={refresh}
          >
            {!loading && <RefreshCw />}
          </Button>
        </div>
      }
      contentClassName="min-w-0 space-y-5"
    >
      {(catalog.refreshFailed || routes.failed) && (
        <p role="status" className="text-sm text-muted-foreground">
          {t('runningModels.statusUnavailable')}
        </p>
      )}
      {(services.length > 0 || showRouted) && (
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-1" role="group" aria-label={t('modelServices.source')}>
            {sources
              .filter((key) => (key === 'router' ? showRouted : canListModels))
              .map((key) => (
                <Button
                  key={key}
                  size="sm"
                  variant="ghost"
                  aria-label={labels[key]}
                  aria-pressed={key === source}
                  className="h-9 gap-1.5 rounded-lg border border-transparent px-2 text-xs font-normal text-muted-foreground aria-pressed:border-primary/35 aria-pressed:bg-primary/5 aria-pressed:font-medium aria-pressed:text-primary sm:px-3 sm:text-sm"
                  onClick={() => changeSource(key)}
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
              aria-label={t('modelServices.search')}
              placeholder={t('modelServices.search')}
              onChange={(event) => setQuery(event.target.value)}
            />
          </label>
        </div>
      )}
      {source === 'router' && !counts.router && !keyword ? (
        <div className="flex min-h-56 flex-col items-center justify-center gap-3 rounded-2xl border border-dashed p-6 text-center">
          {loading ? (
            <RefreshCw className="size-5 animate-spin text-muted-foreground" />
          ) : (
            <>
              <div className="rounded-2xl bg-primary/10 p-3 text-primary">
                <Route className="size-6" />
              </div>
              <h2 className="text-lg font-semibold">{t('modelServices.noRoutes')}</h2>
              <p className="max-w-md text-sm text-muted-foreground">
                {t('modelServices.routeHint')}
              </p>
            </>
          )}
        </div>
      ) : services.length === 0 ? (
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
            const chatRoute = isRoutedModel(model) ? byChat.get(model.id) : undefined;
            const cardKey = isRoutedModel(model)
              ? 'chat:' + model.id
              : kind === 'router'
                ? 'router:' + (model.router_uid || model.id)
                : 'model:' + model.id;
            const route =
              kind === 'router' && model.router_uid ? byRouter.get(model.router_uid) : undefined;
            const destination =
              kind === 'local' && hasPageAccess('/running-model')
                ? `/running-model?model_uid=${encodeURIComponent(model.id)}`
                : kind === 'external' && canManageProviders
                  ? '/providers'
                  : undefined;
            return (
              <ServiceCard
                key={cardKey}
                model={model}
                sourceLabel={
                  isRoutedModel(model) && model.strategy
                    ? t('routing.' + model.strategy)
                    : (kind === 'external' && model.provider_name) || labels[kind]
                }
                chatRoute={chatRoute}
                onTest={
                  chatRoute?.enabled && canTry && model.runtimeAvailable
                    ? () => setTestUid(model.id)
                    : undefined
                }
                destination={destination}
                route={route}
                actions={
                  chatRoute ? (
                    <ChatRouteActions
                      route={chatRoute}
                      refresh={refresh}
                      onEdit={() =>
                        setChatEditor({ strategy: chatRoute.strategy, route: chatRoute })
                      }
                    />
                  ) : (
                    route && (
                      <RouteActions
                        item={route}
                        canRead={routes.canRead}
                        canWrite={routes.canWrite}
                        canOperate={routes.canOperate}
                        onEdit={() => setEditor(route)}
                        refresh={refresh}
                      />
                    )
                  )
                }
                expanded={expanded === cardKey}
                onExpand={() => setExpanded(expanded === cardKey ? undefined : cardKey)}
                revision={revision}
                onApi={canTry ? () => setApiUid(model.id) : undefined}
              />
            );
          })}
        </div>
      )}
      {visible.some((model) => isExternalModel(model) || isRoutedModel(model)) && (
        <p className="flex items-start gap-2 text-sm text-muted-foreground">
          <Info className="mt-0.5 size-4 shrink-0" />
          {t('providers.privacy')}
        </p>
      )}
      {source === 'router' && routes.canList && (
        <RouterResources
          canWrite={routes.canWrite}
          canOperate={routes.canOperate}
          revision={revision}
        />
      )}
      {routes.canManageChat && choose && (
        <StrategyPicker
          token={routes.canWrite}
          onClose={() => setChoose(false)}
          onSelect={(strategy) => {
            setChoose(false);
            if (strategy === 'token') setEditor(null);
            else setChatEditor({ strategy });
          }}
        />
      )}
      {routes.canManageChat && chatEditor && (
        <RouteEditor
          {...chatEditor}
          models={catalog.services}
          onClose={() => setChatEditor(undefined)}
          onSaved={onSaved}
          refresh={refresh}
        />
      )}
      {routes.canManageChat && canTry && testUid && byChat.get(testUid)?.enabled && (
        <RouteTest uid={testUid} onClose={() => setTestUid(undefined)} />
      )}
      {routes.canWrite && editor !== undefined && (
        <RouterFormDialog
          open
          router={editor}
          onOpenChange={(open) => {
            if (!open) setEditor(undefined);
          }}
          onSaved={() => {
            if (!editor) {
              setQuery('');
              changeSource('router');
            }
            refresh();
          }}
        />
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
