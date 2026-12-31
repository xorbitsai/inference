import { useState } from 'react';
import {
  ArrowDown,
  ArrowUp,
  ChevronDown,
  ChevronRight,
  GripVertical,
  ListOrdered,
  Plus,
  Server,
  Split,
  X,
} from 'lucide-react';
import { toast } from 'sonner';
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
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover';
import { useI18n } from '@/contexts/i18n-context';
import { modelBrand } from '../gateway/brand';
import { BrandMark } from '../gateway/brand-mark';
import { validAlias } from '../providers/provider';
import type { ModelListItem } from '../running-model/use-model-instances';
import {
  chatTarget,
  external,
  moveTarget,
  routeConfig,
  routeError,
  saveRoute,
  targetIds,
  type ChatRoute,
  type Strategy,
} from './chat-routes';

export function StrategyPicker({
  token,
  onSelect,
  onClose,
}: {
  token: boolean;
  onSelect: (strategy: Strategy | 'token') => void;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const strategies = [
    {
      id: 'local_first',
      Icon: Server,
      title: t('routing.local_first'),
      style: 'bg-primary/10 text-primary',
    },
    {
      id: 'fallback',
      Icon: ListOrdered,
      title: t('routing.fallback'),
      style: 'bg-teal-500/10 text-teal-600 dark:text-teal-400',
    },
    {
      id: 'token',
      Icon: Split,
      title: t('tokenRouter.title'),
      style: 'bg-violet-500/10 text-violet-600 dark:text-violet-400',
    },
  ] as const;
  return (
    <Dialog open onOpenChange={onClose}>
      <DialogContent className="max-h-[92dvh] max-w-[94vw] rounded-2xl p-5 sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>{t('modelServices.createRouted')}</DialogTitle>
          <DialogDescription>{t('modelServices.routeHint')}</DialogDescription>
        </DialogHeader>
        <div className="space-y-3">
          {strategies
            .filter(({ id }) => id !== 'token' || token)
            .map(({ id, title, Icon, style }) => (
              <button
                type="button"
                key={id}
                onClick={() => onSelect(id)}
                className="flex w-full items-center gap-3 rounded-xl border bg-card p-4 text-left transition-colors hover:border-primary/50 hover:bg-primary/[0.03]"
              >
                <span className={'shrink-0 rounded-xl p-3 ' + style}>
                  <Icon className="size-5" />
                </span>
                <span className="flex-1">
                  <strong className="text-[15px] font-semibold">{title}</strong>
                  <span className="mt-1 block text-sm text-muted-foreground">
                    {t('routing.' + id + 'Hint')}
                  </span>
                </span>
                <ChevronRight className="size-4 shrink-0 text-muted-foreground" />
              </button>
            ))}
        </div>
      </DialogContent>
    </Dialog>
  );
}

type TargetKind = 'local' | 'external' | 'any';

function TargetPicker({
  models,
  kind,
  id,
  selected,
  onChange,
}: {
  models: ModelListItem[];
  kind: TargetKind;
  id: string;
  selected: string[];
  onChange: (uid: string) => void;
}) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState('');
  const uid = query.trim();
  const keyword = uid.toLowerCase();
  const options = models.filter(
    (model) =>
      chatTarget(model) &&
      (kind === 'any' || external(model.id) === (kind === 'external')) &&
      [model.id, model.model_name, model.provider_name].some((name) =>
        name?.toLowerCase().includes(keyword)
      )
  );
  const manual =
    kind !== 'external' &&
    uid &&
    !external(uid) &&
    !uid.startsWith('routed:') &&
    !models.some((model) => model.id === uid) &&
    !selected.includes(uid);
  const select = (value: string) => {
    onChange(value);
    setOpen(false);
  };
  const placeholder = t('routing.' + kind);
  return (
    <Popover
      open={open}
      onOpenChange={(value) => {
        setOpen(value);
        setQuery('');
      }}
      modal
    >
      <PopoverTrigger asChild>
        <Button
          variant="outline"
          className="h-11 min-w-0 flex-1 justify-start rounded-lg px-2 font-normal"
        >
          {id && (
            <BrandMark
              brand={modelBrand(id)}
              fallback={external(id) ? 'external' : 'local'}
              className="size-7 rounded-lg"
            />
          )}
          <span className="flex-1 truncate text-left" title={id}>
            {id || placeholder}
          </span>
          <ChevronDown className="size-4 shrink-0 text-muted-foreground" />
        </Button>
      </PopoverTrigger>
      <PopoverContent
        align="start"
        collisionPadding={12}
        className="w-[max(17rem,var(--radix-popover-trigger-width))] max-w-[92vw] rounded-xl p-2"
      >
        <Input
          type="search"
          maxLength={512}
          aria-label={placeholder}
          placeholder={t(kind === 'external' ? 'modelServices.search' : 'routing.search')}
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
        <div className="mt-2 max-h-[min(15rem,38dvh)] space-y-1 overflow-y-auto">
          {options.map((model) => (
            <button
              type="button"
              key={model.id}
              disabled={selected.includes(model.id) && model.id !== id}
              className="flex w-full items-center gap-2 rounded-lg p-2 text-left text-sm hover:bg-muted disabled:opacity-40"
              onClick={() => select(model.id)}
            >
              <BrandMark
                brand={modelBrand(model.id)}
                fallback={external(model.id) ? 'external' : 'local'}
                className="size-8 rounded-lg"
              />
              <span className="min-w-0">
                <span className="block truncate" title={model.id}>
                  {model.id}
                </span>
                <span className="block truncate text-xs text-muted-foreground">
                  {external(model.id)
                    ? model.provider_name || t('providers.external')
                    : t('modelServices.local')}
                </span>
              </span>
            </button>
          ))}
          {manual && (
            <button
              type="button"
              className="flex w-full items-center gap-1 rounded-lg p-2 text-left text-sm text-primary hover:bg-muted [overflow-wrap:anywhere]"
              onClick={() => select(uid)}
            >
              <Plus className="size-4 shrink-0" />
              {t('routing.useLocal', { uid })}
            </button>
          )}
          {!options.length && !manual && (
            <p className="p-2 text-sm text-muted-foreground">
              {t(
                kind === 'external' && !keyword
                  ? 'routing.noExternal'
                  : 'runningModels.noModelsFound'
              )}
            </p>
          )}
        </div>
      </PopoverContent>
    </Popover>
  );
}

export function RouteEditor({
  strategy,
  route,
  models,
  onClose,
  onSaved,
  refresh,
}: {
  strategy: Strategy;
  route?: ChatRoute;
  models: ModelListItem[];
  onClose: () => void;
  onSaved: () => void;
  refresh: () => void;
}) {
  const { t } = useI18n();
  const [id, setId] = useState(route?.id ?? '');
  const [targets, setTargets] = useState(() => (route ? targetIds(route) : ['', '']));
  const [overload, setOverload] = useState(route?.fallback_on_overload ?? false);
  const [consent, setConsent] = useState(route?.allow_external ?? false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [drag, setDrag] = useState<number>();
  const ordered = strategy === 'fallback';
  const hasExternal = targets.some(external);
  const validId = validAlias.test(id);
  const valid =
    validId &&
    targets.every(Boolean) &&
    new Set(targets).size === targets.length &&
    (!hasExternal || consent);
  async function save() {
    if (!valid || busy) return;
    setBusy(true);
    setError('');
    try {
      await saveRoute(
        routeConfig(id, strategy, targets, overload, route?.enabled ?? true),
        route?.revision
      );
      toast.success(t('routing.saved'));
      onSaved();
    } catch (err) {
      const message = routeError(err);
      setError(message);
      if (message === 'routing.conflict') refresh();
    } finally {
      setBusy(false);
    }
  }
  return (
    <Dialog
      open
      onOpenChange={() => {
        if (!busy) onClose();
      }}
    >
      <DialogContent
        maskClosable={false}
        className="max-h-[94dvh] max-w-[96vw] rounded-2xl p-4 sm:max-w-xl sm:p-6"
      >
        <DialogHeader>
          <DialogTitle className="pr-7">
            {t(route ? 'modelServices.editRouted' : 'modelServices.createRouted')} ·{' '}
            {t('routing.' + strategy)}
          </DialogTitle>
          <DialogDescription>{t('routing.' + strategy + 'Hint')}</DialogDescription>
        </DialogHeader>
        <fieldset disabled={busy} className="min-w-0 space-y-5 text-sm">
          <label className="block space-y-2 font-medium">
            <span>{t('routing.id')}</span>
            <span className="flex items-center overflow-hidden rounded-lg border focus-within:ring-1 focus-within:ring-primary">
              <span className="self-stretch border-r bg-muted/60 px-3 py-2 font-mono text-muted-foreground">
                routed:
              </span>
              <Input
                className="border-0 font-mono shadow-none focus-visible:ring-0"
                value={id}
                maxLength={91}
                disabled={!!route}
                placeholder="my-chat"
                onChange={(event) => setId(event.target.value)}
              />
            </span>
            {id && !validId && (
              <span className="block text-xs text-destructive">{t('providers.format')}</span>
            )}
          </label>
          <div className="space-y-2">
            {ordered && (
              <p className="font-medium">
                {t('routing.order')}{' '}
                <span className="font-normal text-muted-foreground">· {targets.length}/8</span>
              </p>
            )}
            {targets.map((target, index) => (
              <div
                key={index}
                onDragOver={(event) => {
                  if (drag !== undefined) event.preventDefault();
                }}
                onDrop={(event) => {
                  event.preventDefault();
                  if (drag !== undefined) setTargets(moveTarget(targets, drag, index));
                  setDrag(undefined);
                }}
                className="space-y-2"
              >
                {!ordered && (
                  <p className="font-medium">{t(index ? 'routing.backup' : 'routing.primary')}</p>
                )}
                <div className="flex items-center gap-1">
                  {ordered && (
                    <span
                      draggable
                      onDragStart={(event) => {
                        event.dataTransfer.setData('text/plain', String(index));
                        setDrag(index);
                      }}
                      onDragEnd={() => setDrag(undefined)}
                      className="flex cursor-grab items-center gap-1 pr-1 text-xs tabular-nums text-muted-foreground active:cursor-grabbing"
                    >
                      <GripVertical className="hidden size-4 sm:block" />
                      {index + 1}
                    </span>
                  )}
                  <TargetPicker
                    kind={ordered ? 'any' : index ? 'external' : 'local'}
                    selected={targets}
                    models={models}
                    id={target}
                    onChange={(value) => {
                      if (external(value) && target !== value) setConsent(false);
                      setTargets(targets.map((v, i) => (i === index ? value : v)));
                    }}
                  />
                  {ordered && (
                    <>
                      {[-1, 1].map((offset) => {
                        const Icon = offset === -1 ? ArrowUp : ArrowDown;
                        const to = index + offset;
                        return (
                          <Button
                            key={offset}
                            variant="ghost"
                            size="icon"
                            className="size-7"
                            aria-label={
                              t(offset === -1 ? 'routing.up' : 'routing.down') + ' ' + (index + 1)
                            }
                            disabled={to < 0 || to >= targets.length}
                            onClick={() => setTargets(moveTarget(targets, index, to))}
                          >
                            <Icon />
                          </Button>
                        );
                      })}
                      <Button
                        variant="ghost"
                        size="icon"
                        className="size-7"
                        disabled={targets.length <= 2}
                        aria-label={t('common.delete') + ' ' + (index + 1)}
                        onClick={() => setTargets(targets.filter((_, i) => i !== index))}
                      >
                        <X />
                      </Button>
                    </>
                  )}
                </div>
              </div>
            ))}
            {ordered && targets.length < 8 && (
              <Button
                variant="outline"
                className="w-full border-dashed text-primary"
                onClick={() => setTargets([...targets, ''])}
              >
                <Plus />
                {t('routing.add')}
              </Button>
            )}
          </div>
          <label className="flex items-start gap-2">
            <input
              type="checkbox"
              className="mt-1 accent-primary"
              checked={overload}
              onChange={(event) => setOverload(event.target.checked)}
            />
            {t('routing.overload')}
          </label>
          {hasExternal && (
            <label className="flex items-start gap-2 rounded-xl bg-amber-500/[0.08] p-3 text-amber-900 dark:text-amber-200">
              <input
                type="checkbox"
                className="mt-1 shrink-0 accent-primary"
                checked={consent}
                onChange={(event) => setConsent(event.target.checked)}
              />
              {t('routing.consent')}
            </label>
          )}
          {error && (
            <p role="alert" className="text-destructive">
              {t(error)}
            </p>
          )}
        </fieldset>
        <DialogFooter>
          <Button variant="outline" disabled={busy} onClick={onClose}>
            {t('common.cancel')}
          </Button>
          <Button disabled={!valid} loading={busy} onClick={save}>
            {t('common.save')}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
