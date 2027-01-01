'use client';

import { toast } from 'sonner';
import { useGenerationTasks } from '@/components/layout/generation-context';
import {
  generationReuseEvent,
  takeGeneration,
  matchesGenerationModel,
  isActive,
  type GenerationInput,
} from '@/lib/generation-tasks';
import { modelInstanceUrl } from '@/lib/model-instance-url';
import { type FC, type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ArrowLeft, Info, WandSparkles, Code } from 'lucide-react';
import { useRouter } from 'next/navigation';

import { Button } from '@/components/ui/button';
import { CollapsiblePanel } from '@/components/ui/collapsible';
import PageContainer from '@/components/ui/page-container';
import { ModelAbility } from '@/constants';
import request from '@/lib/request';
import { SHELL_ROUTE_PARAM } from '@/lib/route-params';
import type { RunningModelDetail as RunningModelDetailType } from '@/types/services';

import { CAPABILITY_CONFIGS } from './capability-config';
import CapabilityTaskPanel, { CapabilityTaskPanelMethod } from './panels/capability-task-panel';
import { DuplexPanel } from './panels/duplex-panel';
import { ChatPanel } from './panels/chat-panel';
import { Select } from '@/components/ui/select';
import { useI18n } from '@/contexts/i18n-context';
import { ReloadDialog } from './components/reload-dialog';
import { type ModelRuntime, RuntimeContext, useModelRuntime } from './components/runtime-context';
import { RealtimeSessionGuide } from './components/realtime-session-guide';
import { TryApiDrawer } from './components/try-api-drawer';
import { RouterStatusBadge } from '@/components/pages/token-router/router-status-badge';
import {
  getDefaultModelAbility,
  getPrimaryModelAbilities,
  isExternalModel,
  isRoutedModel,
  isTokenRouterModel,
  isVirtualModel,
  transformRunningModelDetail,
} from './utils';

interface RunningModelDetailProps {
  service?: boolean;
  modelUid: string;
}

function DetailItem({ label, value }: { label: string; value?: ReactNode }) {
  const content = value === undefined || value === null || value === '' ? '-' : value;
  return (
    <div className="min-w-0 rounded-2xl bg-muted/40 px-4 py-3">
      <div className="text-xs font-medium tracking-wide text-muted-foreground">{label}</div>
      <div className="mt-1 truncate text-sm font-medium text-foreground">{content}</div>
    </div>
  );
}

function ModelDetails({
  model,
  modelUid,
  runtime,
}: {
  model: RunningModelDetailType;
  modelUid: string;
  runtime: ModelRuntime | null;
}) {
  const { t } = useI18n();
  const tokenRouterModel = isTokenRouterModel(model);
  const deployment = model.deployment;

  return (
    <CollapsiblePanel
      defaultOpen={false}
      title={
        tokenRouterModel
          ? t('runningModels.detail.tokenRouterDetails')
          : t('runningModels.detail.modelDetails')
      }
      description={
        <span className="hidden sm:inline">
          {tokenRouterModel
            ? t('runningModels.detail.tokenRouterDescription')
            : t('runningModels.detail.modelDetailsDescription')}
        </span>
      }
      icon={<Info className="size-5 text-primary" />}
      className="shrink-0 rounded-xl"
      contentClassName="p-5"
    >
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <DetailItem label={t('runningModels.detail.modelUid')} value={modelUid} />
        <DetailItem label={t('runningModels.detail.modelName')} value={model.model_name} />
        <DetailItem label={t('runningModels.modelType')} value={model.model_type} />
        <DetailItem
          label={t('runningModels.modelEngine')}
          value={model.model_engine || model.model_hub}
        />
        {isExternalModel(model) ? (
          <>
            <DetailItem label={t('runningModels.modelKind')} value={t('providers.external')} />
            {model.provider_name && (
              <DetailItem label={t('providers.name')} value={model.provider_name} />
            )}
          </>
        ) : isRoutedModel(model) ? (
          <>
            <DetailItem label={t('runningModels.modelKind')} value={t('modelServices.routed')} />
            {model.strategy && (
              <DetailItem label={t('routing.strategy')} value={t('routing.' + model.strategy)} />
            )}
          </>
        ) : tokenRouterModel ? (
          <>
            <DetailItem
              label={t('runningModels.modelKind')}
              value={t('runningModels.detail.virtual')}
            />
            <DetailItem
              label={t('runningModels.virtualModelType')}
              value={model.virtual_model_type}
            />
            <DetailItem
              label={t('runningModels.modelAbility')}
              value={model.model_ability.join(', ')}
            />
            <DetailItem label={t('runningModels.routerUid')} value={model.router_uid} />
            <DetailItem
              label={t('runningModels.routerStatus')}
              value={
                model.router_status ? <RouterStatusBadge status={model.router_status} /> : undefined
              }
            />
            <DetailItem label={t('runningModels.routeProfile')} value={model.route_profile} />
            <DetailItem
              label={t('runningModels.managementMode')}
              value={deployment?.management_mode}
            />
            <DetailItem label={t('runningModels.backendCount')} value={model.backend_count} />
            <DetailItem
              label={t('runningModels.runtimeInstances')}
              value={model.runtime_instances}
            />
            <DetailItem label={t('runningModels.onlineInstances')} value={model.online_instances} />
            <DetailItem label={t('runningModels.readyInstances')} value={model.ready_instances} />
            <DetailItem
              label={t('runningModels.desiredReplicas')}
              value={deployment?.desired_replicas}
            />
            <DetailItem
              label={t('runningModels.readyReplicas')}
              value={deployment?.ready_replicas}
            />
            <DetailItem
              label={t('runningModels.pendingReplicas')}
              value={deployment?.pending_replicas}
            />
          </>
        ) : (
          <>
            <DetailItem label={t('runningModels.modelFormat')} value={model.model_format} />
            <DetailItem label={t('runningModels.modelSize')} value={model.model_size_in_billions} />
            <DetailItem label={t('runningModels.quantization')} value={model.quantization} />
            {model.model_type === 'LLM' ? (
              <RuntimeContext runtime={runtime} registeredContextLength={model.context_length} />
            ) : (
              <DetailItem
                label={t('runningModels.detail.contextLength')}
                value={model.context_length}
              />
            )}
            <DetailItem label={t('runningModels.detail.replica')} value={model.replica} />
            <DetailItem label={t('runningModels.detail.address')} value={model.address} />
          </>
        )}
      </div>
      {!!model.model_description && (
        <div className="mt-4 rounded-2xl bg-muted/40 px-4 py-3 text-sm leading-6 text-muted-foreground">
          {model.model_description}
        </div>
      )}
    </CollapsiblePanel>
  );
}
const EmptyForAbility = () => {
  const { t } = useI18n();
  return (
    <div className="flex min-h-64 flex-1 flex-col items-center justify-center rounded-3xl border bg-card text-center">
      <WandSparkles className="mb-4 size-10 text-muted-foreground" />
      <h2 className="text-lg font-semibold">{t('runningModels.detail.noInteractiveCapability')}</h2>
      <p className="mt-2 text-sm text-muted-foreground">
        {t('runningModels.detail.noInteractiveCapabilityDescription')}
      </p>
    </div>
  );
};
const RunningModelDetail: FC<RunningModelDetailProps> = ({ modelUid, service = false }) => {
  const router = useRouter();
  const { t } = useI18n();
  const [model, setModel] = useState<RunningModelDetailType | null>(null);
  const [loading, setLoading] = useState(true);
  const tokenRouterModel = isTokenRouterModel(model);
  const runtime = useModelRuntime(
    modelUid,
    model?.model_type === 'LLM' && !isVirtualModel(model) ? model : null
  );
  const routerCanServe =
    !tokenRouterModel || ['ready', 'degraded'].includes(model?.router_status || '');
  const [selectAbility, setSelectAbility] = useState<ModelAbility | undefined>(undefined);
  const [reuse, setReuse] = useState<GenerationInput>();
  const tasks = useGenerationTasks()?.tasks;
  const chosenUid = useRef<string | undefined>(undefined);
  useEffect(() => {
    if (!model || loading || !tasks || chosenUid.current === modelUid) return;
    chosenUid.current = modelUid;
    const task = tasks.find(
      (item) =>
        item.model_uid === modelUid && item.model_name === model.model_name && isActive(item)
    );
    if (!task) return;
    const ability =
      task.type === 'text_to_image' ? ModelAbility.Text2image : ModelAbility.Text2video;
    if (model.model_ability.includes(ability)) setSelectAbility(ability);
  }, [model, modelUid, loading, tasks]);
  useEffect(() => {
    if (!model || loading) return;
    const receive = () => {
      const input = takeGeneration(modelUid);
      if (!input) return;
      if (!matchesGenerationModel(input, modelUid, model.model_name || modelUid)) {
        toast.error(t('generations.modelMismatch'));
        return;
      }
      const ability =
        input.type === 'text_to_image' ? ModelAbility.Text2image : ModelAbility.Text2video;
      if (!model.model_ability.includes(ability)) {
        toast.error(t('generations.modelMismatch'));
        return;
      }
      setSelectAbility(ability);
      chosenUid.current = modelUid;
      setReuse(input);
    };
    receive();
    window.addEventListener(generationReuseEvent, receive);
    return () => window.removeEventListener(generationReuseEvent, receive);
  }, [model, modelUid, loading, t]);
  const [tryApiOpen, setTryApiOpen] = useState(false);
  const [reloadOpen, setReloadOpen] = useState(false);
  const capabilityTaskPanelRef = useRef<CapabilityTaskPanelMethod>(null);

  const fetchModel = useCallback(() => {
    // modelUid is derived from usePathname(), so this only trips if the shell
    // HTML itself is opened directly (e.g. crawler/prefetch hitting
    // running-model/__shell__ before any real uid is in the URL).
    if (modelUid === SHELL_ROUTE_PARAM) return;

    setLoading(true);
    request
      .get<RunningModelDetailType>(modelInstanceUrl(modelUid))
      .then((res) => {
        const newModelDetail = transformRunningModelDetail(res) as RunningModelDetailType;
        setSelectAbility(getDefaultModelAbility(newModelDetail.model_ability));
        setModel(newModelDetail);
      })
      .finally(() => setLoading(false));
  }, [modelUid]);

  const abilityOptions = useMemo(() => {
    const abilities = model?.model_ability || [];
    // Chat already handles the LLM's generation and multimodal abilities.
    const selectable = abilities.includes(ModelAbility.Chat)
      ? abilities.filter(
          (ability) => ability === ModelAbility.Chat || ability === ModelAbility.Decision
        )
      : getPrimaryModelAbilities(abilities).filter(
          (ability) => ability !== ModelAbility.Vision || !abilities.includes(ModelAbility.Decision)
        );
    return selectable.map((item) => {
      const Icon = CAPABILITY_CONFIGS[item]?.icon;
      return {
        value: item,
        prefix: Icon ? <Icon className="size-4" /> : undefined,
        label: t(`launchModel.${item}`),
      };
    });
  }, [model, t]);

  const handleAbility = (value?: ModelAbility) => {
    if (!value) return;
    chosenUid.current = modelUid;
    setReuse(undefined);
    setSelectAbility(value as ModelAbility);
    capabilityTaskPanelRef.current?.reset?.();
  };
  const renderCapability = () => {
    if (!model) return null;

    if (selectAbility === ModelAbility.Chat) {
      return (
        <ChatPanel
          model={model}
          modelUid={modelUid}
          runtimeContextLength={runtime?.runtime_context_length}
        />
      );
    }

    if (selectAbility === ModelAbility.FullDuplex) {
      return (
        <DuplexPanel key={modelUid} modelUid={modelUid} modelName={model.model_name || modelUid} />
      );
    }
    if (selectAbility === ModelAbility.Audio2textStreamingOnly) {
      return <RealtimeSessionGuide modelUid={modelUid} duplex={false} />;
    }

    if (!selectAbility || !CAPABILITY_CONFIGS[selectAbility]) {
      return <EmptyForAbility />;
    }

    return (
      <CapabilityTaskPanel
        key={modelUid + selectAbility}
        reuse={reuse}
        config={CAPABILITY_CONFIGS[selectAbility]}
        model={model}
        modelUid={modelUid}
        ref={capabilityTaskPanelRef}
      />
    );
  };

  useEffect(() => {
    fetchModel();
  }, [fetchModel]);
  return (
    <PageContainer
      title={
        <div className="flex min-w-0 items-center gap-2">
          <Button
            variant="ghost"
            size="icon"
            className="size-8 shrink-0 rounded-full"
            aria-label={t(
              service ? 'modelServices.back' : 'runningModels.detail.backToRunningModels'
            )}
            onClick={() => (service ? router.push('/model-services') : router.back())}
          >
            <ArrowLeft className="size-5" />
          </Button>
          <span className="truncate">{modelUid}</span>
        </div>
      }
      loading={loading}
      className="h-full min-h-0 gap-5"
      contentClassName="min-h-0 flex-1"
      headerClassName="flex-col items-stretch gap-3 sm:flex-row sm:items-center"
      extraContent={
        <div className="flex min-w-0 items-center gap-2">
          {abilityOptions.length > 1 && (
            <Select
              aria-label={t('launchModel.modelAbility')}
              className="min-w-0 flex-1 sm:w-40 sm:flex-none"
              allowClear={false}
              options={abilityOptions}
              value={selectAbility}
              onChange={handleAbility}
            />
          )}
          {!service &&
            ['vllm', 'sglang'].includes((model?.model_engine || '').toLowerCase()) &&
            (model?.model_type || 'LLM') === 'LLM' &&
            (model?.n_worker || 1) === 1 && (
              <Button variant="outline" onClick={() => setReloadOpen(true)}>
                {t('runningModels.reload.title')}
              </Button>
            )}
          <Button type="button" className="shrink-0" onClick={() => setTryApiOpen(true)}>
            <Code />
            {t('runningModels.tryApi')}
          </Button>
        </div>
      }
    >
      {model && (
        <div className="flex h-full flex-col gap-5">
          <ModelDetails model={model} modelUid={modelUid} runtime={runtime} />
          {(isExternalModel(model) || isRoutedModel(model)) && (
            <p className="text-sm text-muted-foreground">{t('providers.privacy')}</p>
          )}
          {!routerCanServe && (
            <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-sm text-amber-800 dark:text-amber-200">
              {t('runningModels.routerRequestUnavailable', {
                status: model.router_status || 'unavailable',
              })}
            </div>
          )}
          {renderCapability()}
        </div>
      )}
      <ReloadDialog
        open={reloadOpen}
        onOpenChange={setReloadOpen}
        modelUid={modelUid}
        onReady={fetchModel}
      />
      <TryApiDrawer
        open={tryApiOpen}
        onOpenChange={setTryApiOpen}
        modelUid={modelUid}
        modelName={model?.model_name}
        ability={selectAbility}
      />
    </PageContainer>
  );
};

export default RunningModelDetail;
