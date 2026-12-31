'use client';

import { useState } from 'react';
import { ArrowUpRight, CheckCircle2, Plus, Unplug, X } from 'lucide-react';
import { Button } from '@/components/ui/button';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Input } from '@/components/ui/input';
import { Switch } from '@/components/ui/switch';
import { XINFERENCE_CLOUD_KEYS_URL, XINFERENCE_MODEL_API_BASE_URL } from '@/constants';
import { useI18n } from '@/contexts/i18n-context';
import { providerBrand } from '../gateway/brand';
import { BrandMark, ModelMark } from '../gateway/brand-mark';
import {
  discover,
  errorMessage,
  presets,
  saveProvider,
  suggestAlias,
  validAlias,
  type Binding,
  type Provider,
} from './provider';

interface Props {
  provider?: Provider;
  preset: number;
  reserved: Set<string>;
  onClose: () => void;
  onSaved: (item: Provider, tested: boolean) => void;
}

export default function ProviderEditor({ provider, preset, reserved, onClose, onSaved }: Props) {
  const { t } = useI18n();
  const [name, setName] = useState(provider?.name ?? presets[preset].name);
  const [url, setUrl] = useState(provider?.base_url ?? presets[preset].url);
  const [apiKey, setApiKey] = useState('');
  const [models, setModels] = useState<Binding[]>(provider?.models ?? []);
  const [catalog, setCatalog] = useState<string[] | null>(null);
  const [query, setQuery] = useState('');
  const [busy, setBusy] = useState<'test' | 'save' | null>(null);
  const [error, setError] = useState('');
  const [probeError, setProbeError] = useState('');
  const endpoint = url.trim().replace(/\/+$/, '');
  const activePreset = presets.find((item) => item.url === endpoint);
  const isCloud = endpoint === XINFERENCE_MODEL_API_BASE_URL;
  const keepKey = provider && endpoint === provider.base_url;
  const ready = Boolean(endpoint && (apiKey.trim() || keepKey));
  const previous = new Map(provider?.models.map((row) => [row.alias, row]));
  const used = new Set<string>();
  const invalid = models.map(({ alias, model, enabled }) => {
    const prior = previous.get(alias);
    const retained = prior?.model === model && (!enabled || prior.enabled);
    const conflict = used.has(alias) || (reserved.has(alias) && !retained);
    used.add(alias);
    return !validAlias.test(alias)
      ? t('providers.format')
      : conflict
        ? t('providers.duplicate')
        : '';
  });
  const selected = new Set(models.map((item) => item.model));
  const matches =
    catalog?.filter(
      (id) => !selected.has(id) && id.toLowerCase().includes(query.trim().toLowerCase())
    ) ?? [];

  function resetProbe() {
    setProbeError('');
    setError('');
    setCatalog(null);
  }

  async function probe() {
    resetProbe();
    setBusy('test');
    try {
      const result = await discover(endpoint, apiKey.trim(), provider);
      setCatalog(result.models);
    } catch (err) {
      setProbeError(errorMessage(err, t('providers.failed')));
    } finally {
      setBusy(null);
    }
  }

  async function save() {
    setBusy('save');
    setError('');
    try {
      const item = await saveProvider(provider, name.trim(), endpoint, apiKey.trim(), models);
      onSaved(item, catalog !== null);
    } catch (err) {
      setError(errorMessage(err, t('providers.failed')));
    } finally {
      setBusy(null);
    }
  }

  function add(id: string) {
    const model = id.trim();
    if (!model || selected.has(model)) return;
    setModels([
      ...models,
      { model, alias: suggestAlias(model, new Set([...reserved, ...used])), enabled: true },
    ]);
    setQuery('');
  }

  function update(index: number, changes: Partial<Binding>) {
    setModels(models.map((item, i) => (i === index ? { ...item, ...changes } : item)));
    setError('');
  }

  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open && !busy) onClose();
      }}
    >
      <DialogContent
        maskClosable={false}
        className="max-w-[calc(100%-1rem)] max-h-[92dvh] rounded-2xl p-4 sm:max-w-2xl sm:p-6"
      >
        <DialogHeader className="flex-row items-center gap-3 pr-6 text-left">
          <BrandMark brand={providerBrand(endpoint)} />
          <div className="min-w-0 space-y-1">
            <DialogTitle>{t(provider ? 'providers.edit' : 'providers.add')}</DialogTitle>
            <DialogDescription>{t('providers.privacy')}</DialogDescription>
          </div>
        </DialogHeader>
        <fieldset disabled={Boolean(busy)} className="min-w-0 space-y-4 text-sm">
          {!provider && (
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
              {presets.map((item) => (
                <Button
                  key={item.url}
                  size="sm"
                  variant="outline"
                  aria-pressed={item.url === (activePreset?.url ?? '')}
                  aria-label={item.name || t('providers.custom')}
                  className="h-11 min-w-0 rounded-lg px-1 text-xs aria-pressed:border-primary aria-pressed:bg-primary/5 aria-pressed:text-primary sm:h-[4.5rem] sm:flex-col"
                  onClick={() => {
                    if (endpoint !== item.url) {
                      resetProbe();
                      setName(item.name);
                      setUrl(item.url);
                      setApiKey('');
                      setModels([]);
                      setQuery('');
                    }
                  }}
                >
                  <BrandMark brand={providerBrand(item.url)} className="size-7 rounded-md ring-0" />
                  {item.shortName || item.name || t('providers.custom')}
                </Button>
              ))}
            </div>
          )}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-[1fr_1.6fr]">
            <label className="space-y-1.5">
              <span>{t('providers.name')}</span>
              <Input
                value={name}
                onChange={(e) => setName(e.target.value)}
                maxLength={80}
                placeholder={activePreset?.name || t('providers.name')}
              />
            </label>
            <label className="space-y-1.5">
              <span>{t('providers.baseUrl')}</span>
              <Input
                type="url"
                value={url}
                placeholder="https://api.example.com/v1"
                onChange={(e) => {
                  setUrl(e.target.value);
                  resetProbe();
                }}
              />
            </label>
          </div>
          <div className="flex flex-wrap items-end gap-2">
            <div className="min-w-40 flex-1 space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-x-2">
                <label htmlFor="provider-api-key">{t('providers.apiKey')}</label>
                {isCloud && (
                  <a
                    href={XINFERENCE_CLOUD_KEYS_URL}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-0.5 text-xs font-medium text-primary hover:underline"
                  >
                    {t('runningModels.detail.getApiKey')}
                    <ArrowUpRight className="size-3.5" />
                  </a>
                )}
              </div>
              <Input
                id="provider-api-key"
                type="password"
                autoComplete="new-password"
                maxLength={8192}
                value={apiKey}
                placeholder={keepKey ? t('providers.keep') : isCloud ? 'xi-sk-…' : 'sk-…'}
                onChange={(e) => {
                  setApiKey(e.target.value);
                  resetProbe();
                }}
              />
            </div>
            <Button
              variant="outline"
              onClick={probe}
              disabled={!ready || Boolean(busy)}
              loading={busy === 'test'}
            >
              {t('providers.test')}
            </Button>
          </div>
          {provider && !keepKey && (
            <p className="text-xs text-amber-600">{t('providers.newKey')}</p>
          )}
          {probeError && (
            <p role="alert" className="flex items-start gap-2 text-destructive">
              <Unplug className="mt-0.5 size-4 shrink-0" />
              {probeError}
            </p>
          )}
          {catalog && (
            <p role="status" className="flex items-center gap-2 text-emerald-600">
              <CheckCircle2 className="size-4" />
              {t('providers.found', { count: catalog.length })}
            </p>
          )}
          <div className="space-y-2 border-t pt-4">
            <h3 className="font-semibold">{t('providers.models')}</h3>
            <div className="flex gap-2">
              <Input
                value={query}
                placeholder={t('providers.search')}
                maxLength={512}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.nativeEvent.isComposing) {
                    e.preventDefault();
                    add(query);
                  }
                }}
                onChange={(e) => setQuery(e.target.value)}
              />
              <Button
                variant="outline"
                disabled={!query.trim() || selected.has(query.trim())}
                onClick={() => add(query)}
              >
                <Plus />
                {t('common.add')}
              </Button>
            </div>
            {matches.length > 0 && (
              <div className="max-h-36 overflow-y-auto rounded-md border">
                {matches.map((id) => (
                  <button
                    type="button"
                    key={id}
                    onClick={() => add(id)}
                    className="flex w-full items-center justify-between gap-2 px-3 py-1.5 text-left font-mono text-xs hover:bg-muted"
                  >
                    <span className="flex min-w-0 items-center gap-2 break-all">
                      <ModelMark id={id} />
                      {id}
                    </span>
                    <Plus className="size-4 shrink-0 text-muted-foreground" />
                  </button>
                ))}
              </div>
            )}
            {models.length > 0 && (
              <div className="space-y-2 pt-1">
                <div className="flex justify-between text-xs text-muted-foreground">
                  <span>{t('providers.upstream')}</span>
                  <span>{t('providers.alias')}</span>
                </div>
                {models.map((row, index) => (
                  <div key={index} className="space-y-1">
                    <div className="grid items-center gap-2 sm:grid-cols-[minmax(0,1fr)_minmax(0,1.8fr)]">
                      <span className="break-all font-mono text-xs">{row.model}</span>
                      <div className="flex items-center gap-2">
                        <div className="flex min-w-0 flex-1 items-center rounded-md border pl-2 font-mono text-xs focus-within:ring-1 focus-within:ring-ring">
                          <span className="text-muted-foreground">external:</span>
                          <Input
                            value={row.alias}
                            maxLength={91}
                            aria-label={t('providers.alias') + ' ' + row.model}
                            className="h-8 border-none px-0.5 text-xs focus-visible:ring-0"
                            placeholder={t('providers.aliasPlaceholder')}
                            onChange={(e) => update(index, { alias: e.target.value })}
                          />
                        </div>
                        <Switch
                          aria-label={t('providers.enabled') + ' ' + row.model}
                          checked={row.enabled}
                          onChange={(enabled) => update(index, { enabled })}
                        />
                        <Button
                          variant="ghost"
                          size="icon"
                          aria-label={t('common.removeSelection', { label: row.model })}
                          onClick={() => setModels(models.filter((_, i) => i !== index))}
                        >
                          <X />
                        </Button>
                      </div>
                    </div>
                    {invalid[index] && <p className="text-xs text-destructive">{invalid[index]}</p>}
                  </div>
                ))}
              </div>
            )}
          </div>
        </fieldset>
        <DialogFooter className="flex-wrap items-center">
          {error && (
            <p role="alert" className="mr-auto text-sm text-destructive">
              {error}
            </p>
          )}
          <Button variant="outline" disabled={Boolean(busy)} onClick={onClose}>
            {t('common.cancel')}
          </Button>
          <Button
            loading={busy === 'save'}
            disabled={Boolean(busy) || !name.trim() || !ready || invalid.some(Boolean)}
            onClick={save}
          >
            {t('common.save')}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
