'use client';

import { modelInstanceUrl } from '@/lib/model-instance-url';
import { type FormEvent, useEffect, useState } from 'react';
import { isAxiosError } from 'axios';
import { ChevronRight, Cpu, Loader2, RefreshCw, Sparkles } from 'lucide-react';
import Link from 'next/link';

import { normalizeProgress } from '@/components/pages/launch-model/utils';
import { Badge } from '@/components/ui/badge';
import { Button, buttonVariants } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Progress } from '@/components/ui/progress';
import { Switch } from '@/components/ui/switch';
import { ASSISTANT_SETTINGS_CHANGED_EVENT } from '@/constants';
import { useI18n } from '@/contexts/i18n-context';
import request from '@/lib/request';
import type { LaunchProgressResponse } from '@/types/services';

const settingsPath = '/v1/assistant/settings';

interface Settings {
  configured: boolean;
  manual?: boolean;
  can_setup?: boolean;
  enabled: boolean;
  can_select_model: boolean;
  reuse_model_uid: string | null;
  reusable_models: { model_uid: string; model_name: string }[];
  default_model?: { model_name?: string; size?: string | number };
  setup_model_launch?: {
    model_uid: string;
    model_name: string;
    model_size_in_billions: string | number;
    quantization: string;
  };
  model: {
    model_name?: string;
    model_uid?: string;
    status: 'unmanaged' | 'starting' | 'ready' | 'error' | 'unavailable';
    detail?: string | null;
  };
  xagent_status: 'not_configured' | 'setup_failed' | 'unreachable' | 'starting' | 'ready';
}

function DefaultAssistantModelCard({
  launch,
  onModelLaunched,
  onModelSelected,
  reload = false,
  disabled = false,
}: {
  launch: NonNullable<Settings['setup_model_launch']>;
  onModelLaunched: (updated: Settings) => void;
  onModelSelected?: (modelUid: string) => void;
  reload?: boolean;
  disabled?: boolean;
}) {
  const { t } = useI18n();
  const [error, setError] = useState('');
  const [loadingModel, setLoadingModel] = useState(false);
  const [launchedModelUid, setLaunchedModelUid] = useState<string>();
  const [progress, setProgress] = useState<LaunchProgressResponse>();
  const launchingUid = loadingModel && !launchedModelUid ? launch?.model_uid : undefined;

  useEffect(() => {
    if (!launchingUid) return;
    const path = modelInstanceUrl(launchingUid, '/progress');
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const current = await request.get<LaunchProgressResponse>(path, {
          signal: controller.signal,
          suppressGlobalError: true,
        });
        if (!controller.signal.aborted) setProgress(current);
      } catch {
        // The launch request reports terminal errors.
      }
      if (!controller.signal.aborted) timer = setTimeout(poll, 1500);
    }
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [launchingUid]);

  async function loadDefaultModel() {
    if (disabled || loadingModel) return;
    setError('');
    setProgress(undefined);
    setLoadingModel(true);
    let modelUid = launchedModelUid;
    try {
      if (!modelUid) {
        const launched = await request.post<{ model_uid: string }>('/v1/models', launch, {
          noTimeout: true,
          suppressGlobalError: true,
        });
        modelUid = launched.model_uid;
        // A failed settings refresh must not cause a second launch.
        setLaunchedModelUid(modelUid);
        onModelSelected?.(modelUid);
      }
      const updated = await request.get<Settings>(settingsPath, { suppressGlobalError: true });
      onModelLaunched(updated);
      if (updated.reusable_models.some((model) => model.model_uid === modelUid)) {
        setLaunchedModelUid(undefined);
      }
    } catch (cause) {
      if (!modelUid) {
        const detail = isAxiosError(cause) ? cause.response?.data?.detail : undefined;
        setError(typeof detail === 'string' ? detail : t('assistant.setupLoadDefaultFailed'));
      }
    } finally {
      setLoadingModel(false);
    }
  }

  const modelError =
    launchedModelUid && !loadingModel ? t('assistant.setupModelRefreshFailed') : error;
  const actionLabel = launchedModelUid
    ? 'assistant.settingsRefresh'
    : reload
      ? 'assistant.settingsReloadModel'
      : 'assistant.setupLoadDefaultModel';

  return (
    <div className="rounded-lg border bg-muted/25">
      <div className="flex flex-wrap items-center justify-between gap-4 p-4">
        <div className="flex min-w-0 items-center gap-3">
          <span className="grid size-10 shrink-0 place-items-center rounded-lg border bg-background text-muted-foreground">
            <Cpu className="size-5" aria-hidden="true" />
          </span>
          <div className="min-w-0">
            <p className="break-words font-semibold text-foreground">{launch.model_name}</p>
            <p className="mt-0.5 text-xs text-muted-foreground">
              {String(launch.model_size_in_billions).replace('_', '.')}B · {launch.quantization}
            </p>
          </div>
        </div>
        <div className="flex max-w-full flex-wrap items-center gap-2">
          <Button type="button" onClick={loadDefaultModel} disabled={loadingModel || disabled}>
            {loadingModel && <Loader2 className="size-4 animate-spin" aria-hidden="true" />}
            {t(actionLabel)}
          </Button>
          {!reload && !loadingModel && (
            <Link
              href="/launch-model"
              className={buttonVariants({
                variant: 'ghost',
                className: 'text-muted-foreground',
              })}
            >
              {t('assistant.setupChooseOtherModel')}
              <ChevronRight className="size-4" aria-hidden="true" />
            </Link>
          )}
        </div>
      </div>
      {launchingUid && (
        <div className="space-y-2 border-t px-4 py-3" role="status">
          <p className="text-xs text-muted-foreground">
            {t(
              progress?.stage === 'downloading'
                ? 'launchModel.stageDownloading'
                : progress?.stage === 'installing_dependencies'
                  ? 'launchModel.stageInstallingDependencies'
                  : progress?.stage === 'loading'
                    ? 'launchModel.stageLoading'
                    : 'launchModel.stagePreparing'
            )}
          </p>
          <Progress
            className="h-1.5"
            aria-label={t('launchModel.overallProgress')}
            value={Math.min(normalizeProgress(progress?.progress), 99)}
          />
        </div>
      )}
      {modelError && (
        <p role="alert" className="border-t px-4 py-3 text-destructive">
          {modelError}
        </p>
      )}
    </div>
  );
}

function AssistantSetupForm({
  settings,
  onSaved,
  onModelLaunched,
}: {
  settings: Settings;
  onSaved: (saved: Settings) => void;
  onModelLaunched: (updated: Settings) => void;
}) {
  const { t } = useI18n();
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const [selectedModel, setSelectedModel] = useState('');
  const launch = settings.setup_model_launch;

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (saving) return;
    const fields = new window.FormData(event.currentTarget);
    const form = event.currentTarget;
    setSaving(true);
    setError('');
    try {
      const saved = await request.post<Settings>(
        '/v1/assistant/setup',
        Object.fromEntries(fields),
        { suppressGlobalError: true, timeout: 120_000 }
      );
      onSaved(saved);
    } catch (cause) {
      const detail = isAxiosError(cause) ? cause.response?.data?.detail : undefined;
      if (detail?.code === 'assistant_model_context_too_small') {
        setError(
          t('assistant.settingsContextTooSmall', {
            current: detail.context_window,
            minimum: detail.minimum_context_window,
          })
        );
      } else {
        setError(typeof detail === 'string' ? detail : t('assistant.setupFailed'));
      }
      const password = form.elements.namedItem('password');
      if (password instanceof HTMLInputElement) password.value = '';
    } finally {
      setSaving(false);
    }
  }

  if (settings.reusable_models.length === 0) {
    return (
      <div className="max-w-3xl space-y-3 text-sm">
        {launch ? (
          <DefaultAssistantModelCard
            launch={launch}
            onModelLaunched={onModelLaunched}
            onModelSelected={setSelectedModel}
          />
        ) : (
          <div className="space-y-2">
            <p className="text-muted-foreground">{t('assistant.setupNoModel')}</p>
            <Link href="/launch-model" className="text-primary underline underline-offset-4">
              {t('assistant.setupLaunchModel')}
            </Link>
          </div>
        )}
      </div>
    );
  }

  return (
    <form onSubmit={submit} className="space-y-4">
      <fieldset disabled={saving} className="grid gap-4 sm:grid-cols-2">
        <div className="space-y-2">
          <Label htmlFor="assistant-setup-xagent">{t('assistant.setupXagentUrl')}</Label>
          <Input id="assistant-setup-xagent" name="xagent_url" type="url" required />
        </div>
        <div className="space-y-2">
          <Label htmlFor="assistant-setup-widget">{t('assistant.setupWidgetUrl')}</Label>
          <Input id="assistant-setup-widget" name="widget_url" type="url" />
        </div>
        <div className="space-y-2 sm:col-span-2">
          <Label htmlFor="assistant-setup-xinference">{t('assistant.setupXinferenceUrl')}</Label>
          <Input
            id="assistant-setup-xinference"
            name="xinference_url"
            type="url"
            defaultValue={window.location.origin}
            required
          />
        </div>
        <div className="space-y-2">
          <Label htmlFor="assistant-setup-user">{t('assistant.setupUsername')}</Label>
          <Input id="assistant-setup-user" name="username" autoComplete="off" required />
        </div>
        <div className="space-y-2">
          <Label htmlFor="assistant-setup-password">{t('assistant.setupPassword')}</Label>
          <Input
            id="assistant-setup-password"
            name="password"
            type="password"
            autoComplete="off"
            required
          />
        </div>
        <div className="space-y-2 sm:col-span-2">
          <Label htmlFor="assistant-setup-model">{t('assistant.settingsModel')}</Label>
          <select
            id="assistant-setup-model"
            name="model_uid"
            className="block h-10 w-full max-w-xs rounded-md border bg-background px-3 text-sm"
            value={
              settings.reusable_models.some((model) => model.model_uid === selectedModel)
                ? selectedModel
                : ''
            }
            onChange={(event) => setSelectedModel(event.target.value)}
            required
          >
            <option value="" disabled>
              {t('assistant.settingsReuseModel')}
            </option>
            {settings.reusable_models.map(({ model_uid, model_name }) => (
              <option value={model_uid} key={model_uid}>
                {model_name === model_uid ? model_uid : `${model_name} · ${model_uid}`}
              </option>
            ))}
          </select>
        </div>
      </fieldset>
      {error && (
        <p role="alert" className="text-sm text-destructive">
          {error}
        </p>
      )}
      <Button type="submit" disabled={saving}>
        {saving && <Loader2 className="size-4 animate-spin" />}
        {t('assistant.setupEnable')}
      </Button>
    </form>
  );
}

export function AssistantSettingsPanel({ canEdit }: { canEdit: boolean }) {
  const { t } = useI18n();
  const [settings, setSettings] = useState<Settings>();
  const [enabled, setEnabled] = useState<boolean>();
  const [selection, setSelection] = useState<string>();
  const [statusRequest, requestStatus] = useState(0);
  const [saving, setSaving] = useState(false);
  const [loadFailed, setLoadFailed] = useState(false);
  const [saveError, setSaveError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    async function load() {
      try {
        const current = await request.get<Settings>(settingsPath, {
          signal: controller.signal,
          suppressGlobalError: true,
        });
        if (controller.signal.aborted) return;
        setSettings(current);
        setLoadFailed(false);
        if (current.model.status === 'starting' || current.xagent_status === 'starting') {
          timer = setTimeout(load, 3000);
        }
      } catch {
        if (!controller.signal.aborted) setLoadFailed(true);
      }
    }
    if (!saving) void load();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [statusRequest, saving]);

  const defaultModel = settings?.default_model;
  const defaultModelSize = defaultModel?.size;
  const defaultModelName = [
    defaultModel?.model_name,
    defaultModelSize == null ? null : `${String(defaultModelSize).replace('_', '.')}B`,
  ]
    .filter(Boolean)
    .join(' ');
  const defaultModelLabel = [t('assistant.settingsDefaultModel'), defaultModelName]
    .filter(Boolean)
    .join(' · ');
  const savedSelection = settings?.reuse_model_uid ?? '';
  const edited =
    (enabled !== undefined && enabled !== settings?.enabled) ||
    (selection !== undefined && selection !== savedSelection);

  async function save() {
    if (!settings?.configured || !canEdit || saving || !edited) return;
    setSaving(true);
    setSaveError('');
    try {
      const saved = await request.put<Settings>(
        settingsPath,
        {
          ...(enabled !== undefined && enabled !== settings.enabled ? { enabled } : {}),
          ...(selection !== undefined && selection !== savedSelection
            ? { reuse_model_uid: selection || null }
            : {}),
        },
        { suppressGlobalError: true }
      );
      setSettings(saved);
      setEnabled(undefined);
      setSelection(undefined);
      window.dispatchEvent(new Event(ASSISTANT_SETTINGS_CHANGED_EVENT));
    } catch (error) {
      const detail = isAxiosError(error) ? error.response?.data?.detail : undefined;
      if (detail?.code === 'assistant_model_context_too_small') {
        setSaveError(
          t('assistant.settingsContextTooSmall', {
            current: detail.context_window,
            minimum: detail.minimum_context_window,
          })
        );
      } else {
        setSaveError(typeof detail === 'string' ? detail : t('assistant.settingsSaveFailed'));
      }
    } finally {
      setSaving(false);
    }
  }

  return (
    <Card className="gap-0 overflow-hidden rounded-xl py-0 shadow-none">
      <CardHeader className="flex flex-row items-center justify-between gap-4 border-b bg-muted/20 py-5">
        <div className="flex items-center gap-3">
          <span className="flex size-10 shrink-0 items-center justify-center rounded-lg bg-primary/10 text-primary">
            <Sparkles className="size-5" aria-hidden="true" />
          </span>
          <CardTitle className="text-base">{t('assistant.settingsTitle')}</CardTitle>
        </div>
        <Button
          variant="outline"
          size="icon"
          disabled={saving}
          onClick={() => requestStatus((n) => n + 1)}
          aria-label={t('assistant.settingsRefresh')}
        >
          <RefreshCw className="size-4" aria-hidden="true" />
        </Button>
      </CardHeader>
      <CardContent className="space-y-6 py-6">
        {loadFailed && <p role="alert">{t('assistant.settingsLoadFailed')}</p>}
        {!settings && !loadFailed && (
          <div role="status" aria-label={t('assistant.settingsTitle')}>
            <Loader2 className="size-5 animate-spin text-muted-foreground" />
          </div>
        )}
        {settings?.can_setup && canEdit ? (
          <AssistantSetupForm
            settings={settings}
            onModelLaunched={setSettings}
            onSaved={(saved) => {
              setSettings(saved);
              window.dispatchEvent(new Event(ASSISTANT_SETTINGS_CHANGED_EVENT));
            }}
          />
        ) : settings ? (
          <>
            {!settings.configured && (
              <p className="text-sm text-muted-foreground">
                {t('assistant.settingsNotConfigured')}
              </p>
            )}
            <div className="flex items-center justify-between gap-4">
              <Label htmlFor="assistant-enabled">{t('assistant.settingsEnable')}</Label>
              <Switch
                id="assistant-enabled"
                checked={enabled ?? settings.enabled}
                disabled={!settings.configured || !canEdit || saving}
                onChange={setEnabled}
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="assistant-model">{t('assistant.settingsModel')}</Label>
              {settings.can_select_model ? (
                <select
                  id="assistant-model"
                  className="block h-10 w-full max-w-xs rounded-md border bg-background px-3 text-sm disabled:opacity-50"
                  value={selection ?? savedSelection}
                  onChange={(event) => setSelection(event.target.value)}
                  disabled={!canEdit || saving}
                >
                  {!settings.manual && <option value="">{defaultModelLabel}</option>}
                  {(settings.reusable_models.length > 0 || savedSelection) && (
                    <optgroup label={t('assistant.settingsReuseModel')}>
                      {savedSelection &&
                        !settings.reusable_models.some(
                          (item) => item.model_uid === savedSelection
                        ) && (
                          <option value={savedSelection} disabled>
                            {savedSelection}
                          </option>
                        )}
                      {settings.reusable_models.map(({ model_uid, model_name }) => (
                        <option value={model_uid} key={model_uid}>
                          {model_name === model_uid ? model_uid : `${model_name} · ${model_uid}`}
                        </option>
                      ))}
                    </optgroup>
                  )}
                </select>
              ) : (
                <p id="assistant-model" className="text-sm text-muted-foreground">
                  {settings.model.model_name || t('assistant.settingsModelUnmanaged')}
                </p>
              )}
            </div>
            <dl className="grid gap-4 rounded-lg border p-4 sm:grid-cols-2" aria-live="polite">
              <div className="space-y-1">
                <dt className="text-sm font-medium">{t('assistant.settingsModel')}</dt>
                <dd>
                  <Badge
                    variant={
                      settings.model.status === 'error' || settings.model.status === 'unavailable'
                        ? 'destructive'
                        : 'secondary'
                    }
                  >
                    {t(`assistant.settingsStatus.${settings.model.status}`)}
                  </Badge>
                </dd>
                {settings.model.status !== 'ready' && settings.model.detail && (
                  <dd className="break-words text-sm text-muted-foreground">
                    {settings.model.detail}
                  </dd>
                )}
              </div>
              <div className="space-y-1">
                <dt className="text-sm font-medium">Xagent</dt>
                <dd>
                  <Badge
                    variant={
                      settings.xagent_status === 'unreachable' ||
                      settings.xagent_status === 'setup_failed'
                        ? 'destructive'
                        : 'secondary'
                    }
                  >
                    {t(`assistant.settingsStatus.${settings.xagent_status}`)}
                  </Badge>
                </dd>
              </div>
            </dl>
            {canEdit && settings.setup_model_launch && (
              <div className="max-w-3xl">
                <DefaultAssistantModelCard
                  launch={settings.setup_model_launch}
                  reload
                  disabled={saving}
                  onModelLaunched={(updated) => {
                    setSettings(updated);
                    window.dispatchEvent(new Event(ASSISTANT_SETTINGS_CHANGED_EVENT));
                  }}
                />
              </div>
            )}
            {saveError && (
              <p role="alert" className="text-sm text-destructive">
                {saveError}
              </p>
            )}
            <Button onClick={save} disabled={!settings.configured || !canEdit || saving || !edited}>
              {saving && <Loader2 className="size-4 animate-spin" />}
              {t('systemSettings.saveChanges')}
            </Button>
          </>
        ) : null}
      </CardContent>
    </Card>
  );
}
