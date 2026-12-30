import type { ReactNode } from 'react';
import { isTypedTokenRouter, type TokenRouterItem } from '@/types/services';
import { useRouter } from 'next/navigation';
import {
  type LucideIcon,
  ArrowUpRight,
  AudioLines,
  Brain,
  ChevronDown,
  Code,
  Copy,
  Eye,
  Image as ImageIcon,
  MessageCircleMore,
  Play,
  Sparkles,
  Wrench,
} from 'lucide-react';
import { Button } from '@/components/ui/button';
import { ModelAbility } from '@/constants';
import { useI18n } from '@/contexts/i18n-context';
import { modelServiceHref } from '@/lib/model-instance-url';
import { cn, copyToClipboard } from '@/lib/utils';
import { modelBrand } from '../gateway/brand';
import { BrandMark } from '../gateway/brand-mark';
import type { ModelListItem } from '../running-model/use-model-instances';
import { isExternalModel, isRoutedModel, isTokenRouterModel } from '../running-model-detail/utils';
import { routerBackendList } from '../token-router/router-config-normalizer';
import { RouterStatusBadge } from '../token-router/router-status-badge';
import { targetIds, external, type ChatRoute } from './chat-routes';
import { RouterInfo } from './router-info';

export function sourceOf(model: ModelListItem) {
  if (isExternalModel(model)) return 'external';
  if (isRoutedModel(model) || isTokenRouterModel(model)) return 'router';
  return 'local';
}

const abilityIcons = new Map<ModelAbility, LucideIcon>([
  [ModelAbility.Chat, MessageCircleMore],
  [ModelAbility.Tools, Wrench],
  [ModelAbility.Vision, Eye],
  [ModelAbility.Reasoning, Brain],
  [ModelAbility.Audio, AudioLines],
  [ModelAbility.Text2image, ImageIcon],
  [ModelAbility.Generate, Sparkles],
]);

interface ServiceCardProps {
  model: ModelListItem & { uidConflict?: boolean };
  sourceLabel: string;
  route?: TokenRouterItem;
  chatRoute?: ChatRoute;
  onTest?: () => void;
  actions?: ReactNode;
  destination?: string;
  expanded: boolean;
  onExpand: () => void;
  revision: number;
  onApi?: () => void;
}

export function ServiceCard({
  model,
  sourceLabel,
  route,
  chatRoute,
  onTest,
  actions,
  destination,
  expanded,
  onExpand,
  revision,
  onApi,
}: ServiceCardProps) {
  const { t } = useI18n();
  const router = useRouter();
  const kind = sourceOf(model);
  const chat = model.model_ability?.includes(ModelAbility.Chat);
  const brand =
    kind === 'router' ? undefined : (modelBrand(model.model_name) ?? modelBrand(model.id));
  const abilities = [...new Set(model.model_ability)];
  const backends = route ? routerBackendList(route) : [];
  const localName =
    model.model_name && model.model_name !== model.id ? model.model_name : model.model_engine;

  return (
    <article
      aria-label={model.id}
      className={cn(
        'flex min-w-0 flex-col overflow-hidden rounded-2xl border bg-card shadow-sm transition-[border-color,box-shadow] hover:border-primary/30 hover:shadow-md',
        expanded && 'col-span-full'
      )}
    >
      <div className="flex flex-1 flex-col gap-5 p-4 sm:px-5 sm:pt-5">
        <div className="flex items-start gap-3">
          <BrandMark brand={brand} fallback={kind} className="size-10 sm:size-11" />
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-1">
              <h2
                className="line-clamp-2 text-[15px] font-semibold tracking-tight [overflow-wrap:anywhere] sm:text-base"
                title={model.id}
              >
                {model.id}
              </h2>
              <Button
                variant="ghost"
                size="icon"
                className="size-6 text-muted-foreground hover:text-primary"
                aria-label={t('modelServices.copy')}
                title={t('modelServices.copy')}
                onClick={() => void copyToClipboard(model.id)}
              >
                <Copy className="size-3.5" />
              </Button>
            </div>
            <div className="mt-1 flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground">
              {destination ? (
                <button
                  type="button"
                  className="inline-flex min-w-0 max-w-full items-center gap-0.5 hover:text-primary hover:underline"
                  title={sourceLabel}
                  onClick={() => router.push(destination)}
                >
                  <span className="truncate">{sourceLabel}</span>
                  <ArrowUpRight className="size-3 shrink-0" />
                </button>
              ) : (
                <span className="truncate" title={sourceLabel}>
                  {sourceLabel}
                </span>
              )}
              {kind === 'local' && localName && (
                <span className="truncate" title={localName}>
                  · {localName}
                </span>
              )}
              {model.uidConflict && (
                <span className="text-destructive">{t('modelServices.uidConflict')}</span>
              )}
              {chatRoute && (
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className={cn(
                      'size-1.5 rounded-full',
                      chatRoute.enabled ? 'bg-emerald-500' : 'bg-muted-foreground'
                    )}
                  />
                  {t(chatRoute.enabled ? 'routing.enabled' : 'routing.disabled')}
                </span>
              )}
              {isTokenRouterModel(model) && model.router_status && (
                <RouterStatusBadge status={model.router_status} />
              )}
            </div>
          </div>
          {actions}
        </div>
        {chatRoute && (
          <ol className="mb-auto space-y-1 rounded-xl bg-muted/50 p-2">
            {targetIds(chatRoute).map((id, index) => (
              <li key={id} className="flex items-center gap-2 text-xs">
                <span className="w-4 text-center tabular-nums text-muted-foreground">
                  {index + 1}
                </span>
                <BrandMark
                  brand={modelBrand(id)}
                  fallback={external(id) ? 'external' : 'local'}
                  className="size-6 rounded-md"
                />
                <span className="truncate font-mono" title={id}>
                  {id}
                </span>
              </li>
            ))}
          </ol>
        )}
        {route && (
          <div className="min-w-0 space-y-1 text-xs text-muted-foreground">
            <p>
              {t('tokenRouter.title')} ·{' '}
              {isTypedTokenRouter(route)
                ? t('tokenRouter.typedRulesSummary', { count: route.routing.rules.length })
                : t('tokenRouter.tokenBudgetSummary', {
                    threshold: route.routing.short_threshold_tokens.toLocaleString(),
                  })}
            </p>
            {backends.slice(0, 3).map((backend) => (
              <p key={backend.id} className="truncate" title={backend.model_uid}>
                {backend.id} · {backend.model_uid}
              </p>
            ))}
            {backends.length > 3 && <p>+{backends.length - 3}</p>}
          </div>
        )}
        <div className="flex flex-wrap items-center gap-1">
          {model.model_type && (
            <span className="rounded-md bg-primary/[0.07] px-1.5 py-1 text-xs font-medium text-primary">
              {model.model_type}
            </span>
          )}
          {abilities.map((ability) => {
            const Icon = abilityIcons.get(ability);
            const key =
              ability === ModelAbility.Reasoning || ability === ModelAbility.Tools
                ? 'modelServices.' + ability
                : 'launchModel.' + ability;
            const translated = t(key);
            return (
              <span
                key={ability}
                className="inline-flex max-w-full items-center gap-1 rounded-md bg-muted/75 px-1.5 py-1 text-xs text-muted-foreground"
              >
                {Icon && <Icon className="size-3.5 shrink-0" />}
                <span className="truncate">{translated === key ? ability : translated}</span>
              </span>
            );
          })}
          {onTest && (
            <Button
              variant="ghost"
              size="sm"
              className="ml-auto h-7 px-1.5 text-xs text-primary"
              onClick={onTest}
            >
              <Play />
              {t('routing.test')}
            </Button>
          )}
          {isTokenRouterModel(model) && (
            <button
              type="button"
              className="inline-flex max-w-full items-center gap-1 rounded-md bg-violet-500/[0.08] px-2 py-1 text-xs text-violet-700 hover:bg-violet-500/15 dark:text-violet-300"
              aria-expanded={expanded}
              onClick={onExpand}
            >
              <span className="truncate">
                {model.router_uid || t('runningModels.routerRuntimeSummary')}
              </span>
              <ChevronDown className={cn('size-3.5 shrink-0', expanded && 'rotate-180')} />
            </button>
          )}
        </div>
        {route && !model.runtimeAvailable && (
          <div className="mt-auto flex min-h-11 flex-wrap items-center justify-between gap-2 border-t pt-3 text-xs text-muted-foreground">
            <span>
              {t('tokenRouter.onlineSummary', {
                online: route.online_instances,
                total: route.runtime_instances,
              })}
            </span>
            <span>
              {t('tokenRouter.revision')} {route.revision}
            </span>
          </div>
        )}
        {model.runtimeAvailable && onApi && (
          <div
            className={cn(
              'flex flex-wrap items-center justify-between gap-1 border-t pt-3',
              !chatRoute && 'mt-auto'
            )}
          >
            <Button
              size="sm"
              variant="ghost"
              className="-ml-2 px-2 text-muted-foreground hover:text-foreground"
              onClick={onApi}
            >
              <Code />
              {t('runningModels.tryApi')}
            </Button>
            <Button
              size="sm"
              variant="ghost"
              className="bg-primary/[0.08] px-3 text-primary hover:bg-primary hover:text-primary-foreground"
              onClick={() => router.push(modelServiceHref(model.id))}
            >
              {chat ? <MessageCircleMore /> : <Play />}
              {t(chat ? 'launchModel.chat' : 'modelServices.try')}
            </Button>
          </div>
        )}
      </div>
      {isTokenRouterModel(model) && expanded && (
        <RouterInfo key={`${model.router_uid}:${revision}`} activeModel={model} />
      )}
    </article>
  );
}
