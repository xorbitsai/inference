'use client';

import { useCallback, useEffect, useState } from 'react';
import {
  ArrowRight,
  Cable,
  CheckCircle2,
  Copy,
  FileJson,
  Info,
  Pencil,
  Plus,
  RefreshCw,
  Sparkles,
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
import { cn, copyToClipboard } from '@/lib/utils';
import {
  discover,
  errorMessage,
  presets,
  saveProvider,
  type Catalog,
  type Provider,
} from './provider';
import { providerBrand } from '../gateway/brand';
import { BrandMark, ModelMark } from '../gateway/brand-mark';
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
  const fileAliases = new Set(catalog?.file_models.map((uid) => uid.slice('external:'.length)));
  const reserved = new Set(fileAliases);
  catalog?.data.forEach((item) => {
    if (item.id !== editing?.provider?.id) item.models.forEach((row) => reserved.add(row.alias));
  });

  return (
    <PageContainer
      title={t('providers.title')}
      subTitle={t('providers.subtitle')}
      loading={!catalog && loading}
      headerClassName="flex-col items-start gap-3 md:flex-row md:items-center"
      contentClassName="space-y-8"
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
          {Boolean(catalog?.data.length) && (
            <Button disabled={pending} onClick={() => setEditing({ preset: 0 })}>
              <Plus />
              {t('providers.add')}
            </Button>
          )}
        </div>
      }
    >
      {error && (
        <p role="alert" className="text-sm text-destructive">
          {error}
        </p>
      )}
      {catalog && catalog.data.length > 0 && (
        <section className="space-y-4">
          <h2 className="flex items-center gap-2 text-lg font-semibold tracking-tight">
            {t('providers.configured')}
            <span className="rounded-md bg-muted px-2 py-0.5 text-xs font-medium text-muted-foreground">
              {catalog.data.length}
            </span>
          </h2>
          {catalog.data.map((item) => (
            <article key={item.id} className="overflow-hidden rounded-2xl border bg-card shadow-sm">
              <div className="flex flex-wrap items-center justify-between gap-x-5 gap-y-3 px-5 py-4">
                <div className="flex min-w-0 flex-1 basis-64 items-center gap-3">
                  <BrandMark brand={providerBrand(item.base_url)} />
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="break-all font-semibold">{item.name}</h3>
                      <span className="rounded-md bg-muted/80 px-2 py-0.5 text-xs text-muted-foreground">
                        {t('providers.count', {
                          count: item.models.filter((m) => m.enabled).length,
                          total: item.models.length,
                        })}
                      </span>
                      {checks[item.revision] !== undefined &&
                        (checks[item.revision] ? (
                          <span className="flex items-center gap-1 text-xs text-emerald-600 dark:text-emerald-400">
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
                    <p
                      className="mt-1 truncate text-xs text-muted-foreground"
                      title={item.base_url}
                    >
                      {item.base_url}
                    </p>
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={pending}
                    onClick={() => void manage(item, 'test')}
                  >
                    <Cable />
                    {t('providers.test')}
                  </Button>
                  <Button
                    variant="ghost"
                    size="icon"
                    disabled={pending}
                    aria-label={t('common.edit') + ' ' + item.name}
                    title={t('common.edit')}
                    onClick={() => setEditing({ provider: item, preset: 0 })}
                  >
                    <Pencil />
                  </Button>
                  <Button
                    variant="ghost"
                    size="icon"
                    disabled={pending}
                    aria-label={t('common.delete') + ' ' + item.name}
                    className="text-muted-foreground hover:bg-destructive/10 hover:text-destructive"
                    title={t('common.delete')}
                    onClick={() => setDeleting(item)}
                  >
                    <Trash2 />
                  </Button>
                </div>
              </div>
              {item.models.length === 0 ? (
                <Button
                  variant="link"
                  className="mb-2 ml-1"
                  disabled={pending}
                  onClick={() => setEditing({ provider: item, preset: 0 })}
                >
                  <Plus />
                  {t('providers.models')}
                </Button>
              ) : (
                <div className="border-t">
                  <div className="hidden grid-cols-[1fr_1.2fr_2.75rem] gap-5 bg-muted/40 px-5 py-2 text-xs text-muted-foreground md:grid">
                    <span>{t('providers.upstream')}</span>
                    <span>{t('providers.alias')}</span>
                  </div>
                  <div className="max-h-80 divide-y overflow-y-auto">
                    {item.models.map((row, index) => (
                      <div key={row.alias} className="flex items-center gap-5 px-5 py-3">
                        <div className="grid min-w-0 flex-1 gap-2 text-sm md:grid-cols-[1fr_1.2fr] md:items-center md:gap-5">
                          <span className="flex min-w-0 items-center gap-2 break-all">
                            <ModelMark id={row.model} />
                            {row.model}
                          </span>
                          <div className="min-w-0">
                            <button
                              className="flex min-w-0 items-center gap-2 text-left font-mono text-xs text-muted-foreground hover:text-primary"
                              title={t('providers.copy')}
                              onClick={() => void copyToClipboard('external:' + row.alias)}
                            >
                              <span className="break-all">external:{row.alias}</span>
                              <Copy className="size-3.5 shrink-0" />
                            </button>
                            {row.enabled && fileAliases.has(row.alias) && (
                              <p className="mt-1 text-xs text-destructive">
                                {t('providers.fileConflict')}
                              </p>
                            )}
                          </div>
                        </div>
                        <Switch
                          aria-label={t('providers.enabled') + ' ' + row.alias}
                          disabled={pending}
                          checked={row.enabled}
                          onChange={() => void manage(item, index)}
                        />
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </article>
          ))}
        </section>
      )}
      {catalog && (
        <section className="space-y-4">
          <h2 className="text-lg font-semibold tracking-tight">{t('providers.start')}</h2>
          <div className="grid gap-4 min-[720px]:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">
            {presets.map(({ url, name, featured }, preset) => (
              <button
                key={url}
                disabled={pending}
                onClick={() => setEditing({ preset })}
                className="group flex min-w-0 items-center gap-3 rounded-2xl border bg-card p-4 text-left shadow-sm transition-[box-shadow,border-color] hover:border-primary/40 hover:shadow-md focus-visible:outline-primary sm:flex-col sm:items-start sm:gap-4"
              >
                <div className="contents sm:flex sm:w-full sm:items-center sm:justify-between sm:gap-1">
                  <BrandMark brand={providerBrand(url)} />
                  {featured && (
                    <span className="order-last inline-flex shrink-0 items-center gap-1 rounded-full border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 text-xs font-medium text-amber-700 dark:text-amber-300">
                      <Sparkles className="size-3" aria-hidden="true" />
                      {t('launchModel.featuredModel')}
                    </span>
                  )}
                </div>
                <div className="min-w-0 flex-1 sm:w-full">
                  <h3 className="font-semibold tracking-tight">{name || t('providers.custom')}</h3>
                  <p className="mt-1 text-xs text-muted-foreground [overflow-wrap:anywhere]">
                    {url ? new URL(url).hostname : t('providers.compatible')}
                  </p>
                </div>
                <span
                  className={cn(
                    'flex shrink-0 items-center justify-between text-sm font-medium text-primary sm:w-full sm:border-t sm:pt-3',
                    featured && 'hidden sm:flex'
                  )}
                >
                  <span className="hidden sm:inline">{t('providers.connect')}</span>
                  <ArrowRight className="size-4 transition-transform group-hover:translate-x-1" />
                </span>
              </button>
            ))}
          </div>
          <p className="flex items-start gap-2 text-sm text-muted-foreground">
            <Info className="mt-0.5 size-4 shrink-0" />
            {t('providers.privacy')}
          </p>
        </section>
      )}
      {Boolean(catalog?.file_models.length) && (
        <section className="rounded-xl border border-dashed bg-muted/25 p-4 text-sm">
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
