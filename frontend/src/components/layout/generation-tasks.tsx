'use client';

import { useState, useCallback, useRef, useEffect, type ReactNode } from 'react';
import { getAccessToken, isAuthStorageEvent } from '@/lib/auth-storage';

import { accountIdentity } from '@/contexts/global-context';
import { ArrowRight, CircleAlert, CircleCheck, History, X } from 'lucide-react';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { useI18n } from '@/contexts/i18n-context';
import {
  generationApi,
  canPoll,
  deferLimitedPoll,
  taskNotFound,
  isActive,
  type GenerationTask,
} from '@/lib/generation-tasks';
import { GenerationContext } from './generation-context';
import { GenerationDrawer } from './generation-drawer';

type GenerationNotice = Pick<GenerationTask, 'model_name' | 'type' | 'status'>;

function showGenerationNotice(
  task: GenerationNotice,
  t: ReturnType<typeof useI18n>['t'],
  onView: () => void,
  id: string,
  forget: () => void
) {
  const success = task.status === 'succeeded';
  const Icon = success ? CircleCheck : CircleAlert;
  const ability = t(
    task.type === 'text_to_image' ? 'launchModel.text2image' : 'launchModel.text2video'
  );
  return toast.custom(
    (toastId) => (
      <div className="flex w-[min(356px,calc(100vw-32px))] items-start gap-3 rounded-xl border border-border bg-card p-4 text-card-foreground shadow-lg">
        <span
          className={
            success
              ? 'grid size-9 shrink-0 place-items-center rounded-full bg-emerald-50 text-emerald-600 dark:bg-emerald-400/15 dark:text-emerald-400'
              : 'grid size-9 shrink-0 place-items-center rounded-full bg-amber-50 text-amber-600 dark:bg-amber-400/15 dark:text-amber-400'
          }
        >
          <Icon className="size-5" aria-hidden="true" />
        </span>
        <div className="min-w-0 flex-1">
          <p className="text-sm font-semibold leading-5">{t('generations.' + task.status)}</p>
          <p className="mt-1 flex items-center gap-1.5 text-sm text-muted-foreground">
            <span className="truncate" title={task.model_name}>
              {task.model_name}
            </span>
            <span className="shrink-0">· {ability}</span>
          </p>
          <button
            type="button"
            className="mt-3 inline-flex items-center gap-1 rounded-sm text-sm font-medium text-primary hover:underline focus-visible:ring-2 focus-visible:ring-ring"
            onClick={() => {
              toast.dismiss(toastId);
              onView();
            }}
          >
            {t('generations.view')}
            <ArrowRight className="size-3.5" aria-hidden="true" />
          </button>
        </div>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          aria-label={t('common.close')}
          className="-mr-1.5 -mt-1.5 size-7 rounded-md text-muted-foreground hover:text-foreground"
          onClick={() => toast.dismiss(toastId)}
        >
          <X className="size-4" />
        </Button>
      </div>
    ),
    {
      id,
      onDismiss: forget,
      onAutoClose: forget,
      position: 'bottom-right',
      duration: 7000,
      className: '!rounded-xl !shadow-none',
    }
  );
}

const seenKey = 'xinference.notified-generations';
function markNotified(id: string) {
  try {
    const seen = JSON.parse(localStorage.getItem(seenKey) || '[]');
    if (seen.includes(id)) return false;
    localStorage.setItem(seenKey, JSON.stringify([...seen.slice(-99), id]));
  } catch {
    /* Private browsing can disable storage. */
  }
  return true;
}

type ProviderProps = { children: ReactNode; enabled?: boolean };
export function GenerationProvider({ children, enabled = true }: ProviderProps) {
  const [identity, setIdentity] = useState(() => accountIdentity(getAccessToken()));
  useEffect(() => {
    const reset = () => setIdentity(accountIdentity(getAccessToken()));
    const onStorage = (event: StorageEvent) => {
      if (isAuthStorageEvent(event)) reset();
    };
    window.addEventListener('xinference-auth-change', reset);
    window.addEventListener('storage', onStorage);
    return () => {
      window.removeEventListener('xinference-auth-change', reset);
      window.removeEventListener('storage', onStorage);
    };
  }, []);
  return (
    <SessionGenerations key={identity} enabled={enabled}>
      {children}
    </SessionGenerations>
  );
}
function SessionGenerations({ children, enabled }: ProviderProps) {
  const { t } = useI18n();

  const [tasks, setTasks] = useState<GenerationTask[] | null>(null);
  const [boundary, setBoundary] = useState<{ cursor: string; last: GenerationTask }>();
  const [unavailable, setUnavailable] = useState(false);
  const [drawer, setDrawer] = useState<string | null>(null);
  const watched = useRef('');
  const checkPage = useRef(false);
  useEffect(() => {
    checkPage.current = drawer !== null && !!boundary;
  }, [drawer, boundary]);
  const previous = useRef<GenerationTask[] | null>(null);
  const revision = useRef(0);
  const [snapshot, setSnapshot] = useState(0);
  const [missing, setMissing] = useState(new Set<string>());
  const mutations = useRef(new Map<string, number>());
  const version = useCallback((id: string) => mutations.current.get(id) ?? 0, []);
  const forget = useCallback((ids: string[]) => {
    for (const id of ids) mutations.current.set(id, ++revision.current);
    setMissing((old) => new Set([...old, ...ids]));
    setDrawer((current) => (current && ids.includes(current) ? '' : current));
  }, []);
  const evict = useCallback(
    (id: string) => {
      forget([id]);
      setTasks((old) => old?.filter((item) => item.task_id !== id) ?? null);
    },
    [forget]
  );
  const deferred = useRef(new Set<string>());
  const invalidate = useCallback(() => {
    ++revision.current;
  }, []);
  const [unread, setUnread] = useState(false);
  const notices = useRef(new Set<string>());
  useEffect(() => {
    const ids = notices.current;
    if (!enabled) {
      previous.current = null;
      mutations.current.clear();
      setMissing(new Set());
      deferred.current.clear();
      setTasks(null);
      setBoundary(undefined);
      setDrawer(null);
      setUnread(false);
      setUnavailable(false);
    }
    return () => {
      for (const id of ids) toast.dismiss(id);
      ids.clear();
    };
  }, [enabled]);
  const watch = useCallback((id: string) => {
    watched.current = id;
    return () => {
      if (watched.current === id) watched.current = '';
    };
  }, []);
  const refresh = useCallback(async () => {
    const current = ++revision.current;
    try {
      // Only a paged drawer can retain rows displaced from the first page.
      const check = (checkPage.current ? (previous.current ?? []) : [])
        .filter((task) => !isActive(task))
        .slice(0, 100)
        .map((task) => task.task_id);
      if (watched.current) check.push(watched.current);
      const { items, next_cursor, missing: gone } = await generationApi.list(undefined, check);
      if (current === revision.current) {
        if (gone?.length) forget(gone);
        setSnapshot(current);
        // Capture the server's (finished_at, task_id) boundary before UI sorting.
        const last = items[items.length - 1];
        setBoundary(next_cursor && last ? { cursor: next_cursor, last } : undefined);
        setTasks([...items].sort((a, b) => b.created_at - a.created_at));
        setUnavailable(false);
      }
    } catch (error) {
      deferLimitedPoll(error);
      if (current === revision.current) setUnavailable(true);
    }
  }, [forget]);
  const open = useCallback(
    (id = '') => {
      setDrawer(id);
      setUnread(false);
      void refresh();
    },
    [refresh]
  );
  const update = useCallback((task: GenerationTask) => {
    mutations.current.set(task.task_id, ++revision.current);
    setTasks((old) => {
      const row = old?.find((item) => item.task_id === task.task_id);
      if (
        row &&
        ((!isActive(row) && isActive(task)) ||
          (row.status === 'cancelling' &&
            (task.status === 'running' ||
              (task.status === 'cancelling' && row.error && !task.error))))
      )
        return old;
      return [task, ...(old || []).filter((item) => item.task_id !== task.task_id)].sort(
        (a, b) => b.created_at - a.created_at
      );
    });
    setUnavailable(false);
  }, []);
  const count = tasks?.filter(isActive).length || 0;
  const initialLoad = tasks === null;
  const listInterval = count ? 5_000 : 30_000;
  useEffect(() => {
    if (!enabled) return;
    let live = true;
    let timer: ReturnType<typeof setTimeout>;
    const run = async () => {
      clearTimeout(timer);
      if (canPoll('list', listInterval, initialLoad && !previous.current && !timer))
        await refresh();
      if (live) timer = setTimeout(run, listInterval);
    };
    const onFocus = () => {
      if (canPoll('list', listInterval)) void refresh();
    };
    if (initialLoad) void run();
    else timer = setTimeout(run, listInterval);
    window.addEventListener('focus', onFocus);
    document.addEventListener('visibilitychange', onFocus);
    return () => {
      live = false;
      clearTimeout(timer);
      invalidate();
      window.removeEventListener('focus', onFocus);
      document.removeEventListener('visibilitychange', onFocus);
    };
  }, [enabled, refresh, listInterval, initialLoad, invalidate]);

  useEffect(() => {
    if (!enabled) return;
    const prev = previous.current;
    previous.current = tasks;
    if (!prev || !tasks) return;
    const pending = new Set(prev.filter(isActive).map((task) => task.task_id));
    for (const task of tasks) {
      if (
        !(pending.has(task.task_id) || deferred.current.has(task.task_id)) ||
        isActive(task) ||
        task.status === 'cancelled'
      )
        continue;
      if (document.hidden) {
        deferred.current.add(task.task_id);
        setUnread(true);
        continue;
      }
      deferred.current.delete(task.task_id);
      if (drawer === task.task_id || watched.current === task.task_id) continue;
      setUnread(true);
      if (task.status === 'failed') continue;
      if (markNotified(task.task_id)) {
        const id = 'generation-' + task.task_id;
        notices.current.add(id);
        showGenerationNotice(
          task,
          t,
          () => open(task.task_id),
          id,
          () => notices.current.delete(id)
        );
      }
    }
  }, [enabled, tasks, t, open, drawer]);

  const remove = async (id: string) => {
    try {
      await generationApi.remove(id);
    } catch (error) {
      if (!taskNotFound(error)) {
        void refresh();
        return false;
      }
    }
    evict(id);
    return true;
  };
  const launcher = (
    <Button
      type="button"
      variant="ghost"
      size="icon"
      title={t('generations.recent')}
      aria-label={t('generations.recent')}
      className="relative size-9 shrink-0 rounded-full text-muted-foreground hover:text-foreground dark:hover:bg-accent"
      onClick={() => open()}
    >
      <History className="size-5" />
      {count > 0 ? (
        <span className="absolute -right-0.5 -top-0.5 grid size-[18px] place-items-center rounded-full bg-primary text-[10px] font-medium leading-none tabular-nums text-primary-foreground ring-2 ring-background">
          {count > 9 ? '9+' : count}
        </span>
      ) : unread ? (
        <span className="absolute right-0.5 top-0.5 size-2 rounded-full bg-primary ring-2 ring-background" />
      ) : null}
    </Button>
  );
  return (
    <GenerationContext.Provider
      value={
        enabled
          ? {
              tasks,
              snapshot,
              missing,
              evict,
              version,
              unavailable,
              open,
              refresh,
              update,
              watch,
              launcher,
            }
          : null
      }
    >
      {children}
      {enabled && drawer !== null && (
        <GenerationDrawer
          id={drawer}
          firstCursor={boundary?.cursor}
          lastOnFirstPage={boundary?.last}
          close={() => setDrawer(null)}
          select={setDrawer}
          remove={remove}
        />
      )}
    </GenerationContext.Provider>
  );
}
