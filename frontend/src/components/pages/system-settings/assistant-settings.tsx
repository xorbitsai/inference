'use client';

import { useEffect, useState } from 'react';
import { isAxiosError } from 'axios';
import { Loader2, RefreshCw, Sparkles } from 'lucide-react';

import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Label } from '@/components/ui/label';
import { Switch } from '@/components/ui/switch';
import { ASSISTANT_SETTINGS_CHANGED_EVENT } from '@/constants';
import { useI18n } from '@/contexts/i18n-context';
import request from '@/lib/request';

const settingsPath = '/v1/assistant/settings';

interface Settings {
  configured: boolean;
  enabled: boolean;
  can_select_model: boolean;
  reuse_model_uid: string | null;
  reusable_models: { model_uid: string; model_name: string }[];
  default_model?: { model_name?: string; size?: string | number };
  model: {
    model_name?: string;
    model_uid?: string;
    status: 'unmanaged' | 'starting' | 'ready' | 'error' | 'unavailable';
    detail?: string | null;
  };
  xagent_status: 'not_configured' | 'setup_failed' | 'unreachable' | 'starting' | 'ready';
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
        {settings && (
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
                  <option value="">{defaultModelLabel}</option>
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
        )}
      </CardContent>
    </Card>
  );
}
