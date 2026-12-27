'use client';

import { useCallback, useEffect, useState } from 'react';
import {
  CheckCircle2,
  Cloud,
  Copy,
  FileJson,
  Pencil,
  Plug,
  Plus,
  RefreshCw,
  Trash2,
  XCircle,
} from 'lucide-react';
import { toast } from 'sonner';

import { Button } from '@/components/ui/button';
import { ConfirmDialog } from '@/components/ui/confirm-dialog';
import PageContainer from '@/components/ui/page-container';
import { Switch } from '@/components/ui/switch';
import { useI18n } from '@/contexts/i18n-context';
import request from '@/lib/request';
import { copyToClipboard } from '@/lib/utils';
import {
  discover,
  errorMessage,
  presets,
  saveProvider,
  type Catalog,
  type Provider,
} from './provider';
import ProviderEditor from './provider-editor';

export default function ProvidersPage() {
  const { t } = useI18n();
  const [catalog, setCatalog] = useState<Catalog>();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [editing, setEditing] = useState<{ provider?: Provider; preset: number }>();
  const [deleting, setDeleting] = useState<Provider>();
  const [busy, setBusy] = useState('');
  const [checks, setChecks] = useState<Record<string, boolean>>({});
  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      setCatalog(await request.get<Catalog>('/v1/providers', { suppressGlobalError: true }));
      setError('');
    } catch (err) {
      setError(errorMessage(err, t('providers.failed')));
    } finally {
      setLoading(false);
    }
  }, [t]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  function saved(item: Provider, tested: boolean) {
    setCatalog(
      (old) => old && { ...old, data: [...old.data.filter((p) => p.id !== item.id), item] }
    );
    if (tested) setChecks((old) => ({ ...old, [item.revision]: true }));
    setEditing(undefined);
    toast.success(t('providers.saved'));
  }

  async function manage(item: Provider, action: 'test' | 'delete' | number) {
    setBusy(item.id);
    try {
      if (action === 'test') {
        const { models } = await discover(item.base_url, '', item);
        setChecks((old) => ({ ...old, [item.revision]: true }));
        toast.success(t('providers.found', { count: models.length }));
      } else if (action === 'delete') {
        await request.delete('/v1/providers/' + item.id, {
          params: { revision: item.revision },
          suppressGlobalError: true,
        });
        setCatalog((old) => old && { ...old, data: old.data.filter((p) => p.id !== item.id) });
        setDeleting(undefined);
        toast.success(t('common.deleteSuccess'));
      } else {
        const models = item.models.map((row, index) =>
          index === action ? { ...row, enabled: !row.enabled } : row
        );
        const updated = await saveProvider(item, item.name, item.base_url, '', models);
        setCatalog(
          (old) => old && { ...old, data: old.data.map((p) => (p.id === item.id ? updated : p)) }
        );
      }
    } catch (err) {
      if (action === 'test') setChecks((old) => ({ ...old, [item.revision]: false }));
      toast.error(errorMessage(err, t('providers.failed')));
      if (action !== 'test') {
        setDeleting(undefined);
        await refresh();
      }
    } finally {
      setBusy('');
    }
  }

  const pending = Boolean(busy) || loading;
  const reserved = new Set(catalog?.file_models.map((uid) => uid.slice('external:'.length)));
  catalog?.data.forEach((item) => {
    if (item.id !== editing?.provider?.id) item.models.forEach((row) => reserved.add(row.alias));
  });

  return (
    <PageContainer
      title={t('providers.title')}
      subTitle={t('providers.subtitle')}
      loading={!catalog && loading}
      headerClassName="flex-col items-start gap-3 md:flex-row md:items-center"
      contentClassName="space-y-5"
      extraContent={
        <div className="flex items-center gap-2">
          <Button
            size="icon"
            variant="outline"
            aria-label={t('common.refresh')}
            disabled={pending}
            onClick={() => void refresh()}
          >
            <RefreshCw className={loading ? 'animate-spin' : ''} />
          </Button>
          <Button disabled={pending || !catalog} onClick={() => setEditing({ preset: 0 })}>
            <Plus />
            {t('providers.add')}
          </Button>
        </div>
      }
    >
      {error && (
        <p role="alert" className="text-sm text-destructive">
          {error}
        </p>
      )}
      {catalog && !catalog.data.length && (
        <section className="rounded-xl border p-6 sm:p-8">
          <div className="mb-6 flex items-start gap-4">
            <div className="rounded-xl bg-primary/10 p-3 text-primary">
              <Plug className="size-6" />
            </div>
            <div>
              <h2 className="text-lg font-semibold">{t('providers.start')}</h2>
              <p className="mt-1 text-sm text-muted-foreground">{t('providers.privacy')}</p>
            </div>
          </div>
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            {presets.map(({ url, name }, preset) => (
              <button
                key={url}
                disabled={pending}
                onClick={() => setEditing({ preset })}
                className="flex items-center justify-between gap-3 rounded-lg border bg-background p-4 text-left transition-colors hover:border-primary hover:bg-primary/5"
              >
                <div className="min-w-0">
                  <p className="font-medium">{name || t('providers.custom')}</p>
                  <p className="mt-1 truncate text-xs text-muted-foreground">
                    {url ? new URL(url).host : t('providers.compatible')}
                  </p>
                </div>
                <Plus className="size-4 shrink-0 text-primary" />
              </button>
            ))}
          </div>
        </section>
      )}
      {catalog?.data.map((item) => (
        <section key={item.id} className="overflow-hidden rounded-xl border">
          <div className="flex flex-wrap items-center justify-between gap-3 bg-muted/35 p-4">
            <div className="flex min-w-0 items-center gap-3">
              <Cloud className="size-6 shrink-0 text-primary" />
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="break-all font-semibold">{item.name}</h2>
                  <span className="rounded-full bg-muted px-2 py-0.5 text-xs text-muted-foreground">
                    {t('providers.count', {
                      count: item.models.filter((m) => m.enabled).length,
                      total: item.models.length,
                    })}
                  </span>
                  {checks[item.revision] !== undefined &&
                    (checks[item.revision] ? (
                      <span className="flex items-center gap-1 text-xs text-emerald-600">
                        <CheckCircle2 className="size-3.5" />
                        {t('providers.connected')}
                      </span>
                    ) : (
                      <span className="flex items-center gap-1 text-xs text-destructive">
                        <XCircle className="size-3.5" />
                        {t('providers.failed')}
                      </span>
                    ))}
                </div>
                <p className="mt-1 break-all text-sm text-muted-foreground">{item.base_url}</p>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              <Button
                variant="outline"
                size="sm"
                disabled={pending}
                onClick={() => void manage(item, 'test')}
              >
                {t('providers.test')}
              </Button>
              <Button
                variant="ghost"
                size="icon"
                disabled={pending}
                aria-label={t('common.edit') + ' ' + item.name}
                onClick={() => setEditing({ provider: item, preset: 0 })}
              >
                <Pencil />
              </Button>
              <Button
                variant="ghost"
                size="icon"
                disabled={pending}
                aria-label={t('common.delete') + ' ' + item.name}
                className="text-destructive"
                onClick={() => setDeleting(item)}
              >
                <Trash2 />
              </Button>
            </div>
          </div>
          {item.models.length === 0 && (
            <Button
              variant="link"
              className="m-2"
              disabled={pending}
              onClick={() => setEditing({ provider: item, preset: 0 })}
            >
              <Plus />
              {t('providers.models')}
            </Button>
          )}
          {item.models.map((row, index) => (
            <div key={row.alias} className="flex items-center gap-4 border-t px-5 py-3">
              <div className="grid min-w-0 flex-1 gap-2 text-sm sm:grid-cols-2 sm:items-center">
                <span className="break-all">{row.model}</span>
                <button
                  className="flex min-w-0 items-center gap-2 text-left font-mono text-xs text-muted-foreground hover:text-foreground"
                  title={t('providers.copy')}
                  onClick={() => void copyToClipboard('external:' + row.alias)}
                >
                  <span className="break-all">external:{row.alias}</span>
                  <Copy className="size-3.5 shrink-0" />
                </button>
              </div>
              <Switch
                aria-label={t('providers.enabled') + ' ' + row.alias}
                disabled={pending}
                checked={row.enabled}
                onChange={() => void manage(item, index)}
              />
            </div>
          ))}
        </section>
      ))}
      {Boolean(catalog?.file_models.length) && (
        <section className="rounded-xl border p-5 text-sm">
          <h2 className="mb-3 flex items-center gap-2 break-words font-medium [overflow-wrap:anywhere]">
            <FileJson className="size-4" />
            {t('providers.file')}
          </h2>
          <div className="flex flex-wrap gap-2">
            {catalog?.file_models.map((uid) => (
              <code className="break-all rounded bg-muted px-2 py-1 text-xs" key={uid}>
                {uid}
              </code>
            ))}
          </div>
        </section>
      )}
      {editing && (
        <ProviderEditor
          {...editing}
          reserved={reserved}
          onClose={() => setEditing(undefined)}
          onSaved={saved}
        />
      )}
      <ConfirmDialog
        isOpen={Boolean(deleting)}
        onOpenChange={(open) => {
          if (!open && !busy) setDeleting(undefined);
        }}
        onConfirm={() => {
          if (deleting) void manage(deleting, 'delete');
        }}
        isLoading={Boolean(busy)}
        confirmText={t('common.delete')}
        title={t('providers.delete', { name: deleting?.name ?? '' })}
        description={t('providers.deleteHint')}
      />
    </PageContainer>
  );
}
