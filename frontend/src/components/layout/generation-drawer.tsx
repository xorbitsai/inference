'use client';
import { usePathname, useRouter } from 'next/navigation';
import { toast } from 'sonner';
import { getAuthSnapshot } from '@/lib/auth-storage';
import { stageGeneration } from '@/lib/generation-tasks';
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import Link from 'next/link';
import { ChevronDown, Download, Loader2, Trash2, ExternalLink, X } from 'lucide-react';
import { Button } from '@/components/ui/button';
import {
  Sheet,
  SheetContent,
  SheetHeader,
  SheetTitle,
  SheetDescription,
} from '@/components/ui/sheet';
import { useI18n } from '@/contexts/i18n-context';
import { useMenuAuth } from '@/hooks/use-menu-auth';
import { generationTracePath } from '@/lib/ui-extensions';
import {
  generationApi,
  canPoll,
  deferLimitedPoll,
  taskNotFound,
  generationFailure,
  isActive,
  type GenerationArtifact,
  type GenerationTask,
} from '@/lib/generation-tasks';
import { useGenerationTasks } from './generation-context';

export function StopGeneration({ task }: { task: GenerationTask }) {
  const { t } = useI18n();
  const context = useGenerationTasks();
  const [pending, setPending] = useState(false);
  if (task.status === 'cancelling' && task.error === 'abort_unsupported') {
    return (
      <span role="status" className="text-xs text-muted-foreground">
        {t('generations.cannotStop')}
      </span>
    );
  }
  return (
    <Button
      type="button"
      variant="outline"
      className="border border-transparent hover:border-destructive/50 hover:bg-destructive/10 hover:text-destructive"
      disabled={pending || task.status === 'cancelling'}
      onClick={async () => {
        setPending(true);
        try {
          context?.update(await generationApi.cancel(task.task_id));
        } catch {
          context?.refresh();
        } finally {
          setPending(false);
        }
      }}
    >
      <X />
      {t(task.status === 'cancelling' ? 'generations.cancelling' : 'generations.cancel')}
    </Button>
  );
}

function ArtifactView({
  file,
  index,
  taskId,
}: {
  file: GenerationArtifact;
  index: number;
  taskId: string;
}) {
  const { t } = useI18n();
  const { id, mime_type, url: source } = file;
  const [url, setUrl] = useState('');
  const [error, setError] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    let objectUrl: string | undefined;
    generationApi
      .url({ id, mime_type, url: source }, controller.signal)
      .then((blob) => {
        if (!active) return;
        objectUrl = URL.createObjectURL(blob);
        setUrl(objectUrl);
      })
      .catch(() => {
        if (active) setError(true);
      });
    return () => {
      active = false;
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [id, mime_type, source, attempt]);
  if (error)
    return (
      <Button
        variant="outline"
        onClick={() => {
          setError(false);
          setAttempt(attempt + 1);
        }}
      >
        {t('generations.retry')}
      </Button>
    );
  if (!url) return <Loader2 className="size-5 animate-spin" />;
  const video = file.mime_type.startsWith('video/');
  const suffix = file.mime_type.split('/')[1]?.split(';')[0] || (video ? 'mp4' : 'png');
  return (
    <div className="flex flex-col items-center gap-2">
      {video ? (
        <video className="max-h-[60vh] w-full rounded-md" src={url} controls playsInline />
      ) : (
        // eslint-disable-next-line @next/next/no-img-element
        <img
          className="max-h-[60vh] max-w-full rounded-md object-contain"
          src={url}
          alt={t('generations.image') + ' ' + (index + 1)}
        />
      )}
      <a
        href={url}
        download={taskId + '-' + (index + 1) + '.' + suffix}
        className="inline-flex items-center gap-2 py-2 text-sm hover:underline"
      >
        <Download className="size-4" />
        {t('generations.download')}
      </a>
    </div>
  );
}

export function TaskOutput({ task }: { task: GenerationTask }) {
  const { t } = useI18n();
  const reason = generationFailure(task);
  if (reason) return <p className="break-words text-sm text-destructive">{reason}</p>;
  if (task.status !== 'succeeded')
    return <p className="break-words text-sm">{t('generations.' + task.status)}</p>;
  return (
    <div className="space-y-3">
      {task.artifacts.map((file, index) => (
        <ArtifactView
          key={task.task_id + ':' + file.id}
          file={file}
          index={index}
          taskId={task.task_id}
        />
      ))}
    </div>
  );
}

type Props = {
  id: string | undefined;
  close: () => void;
  select: (id: string) => void;

  firstCursor?: string;
  lastOnFirstPage?: GenerationTask;
  remove: (id: string) => Promise<boolean>;
};

export function GenerationDrawer({
  id,
  close,
  select,
  remove,
  firstCursor,
  lastOnFirstPage,
}: Props) {
  const router = useRouter();
  const pathname = usePathname();
  const reuseToken = useRef(0);
  useLayoutEffect(() => {
    const invalidate = () => {
      ++reuseToken.current;
    };
    window.addEventListener('popstate', invalidate);
    return () => window.removeEventListener('popstate', invalidate);
  }, []);
  useLayoutEffect(
    () => () => {
      ++reuseToken.current;
    },
    [id, pathname]
  );
  const reuse = async (task: GenerationTask) => {
    const token = ++reuseToken.current;
    const location = window.location.href;
    const session = getAuthSnapshot().session;
    const isCurrent = () =>
      token === reuseToken.current &&
      location === window.location.href &&
      getAuthSnapshot().session === session;
    try {
      const { parameters } = await generationApi.detail(task.task_id);
      if (!isCurrent()) return;
      const destination = stageGeneration({
        model_uid: task.model_uid,
        model_name: task.model_name,
        type: task.type,
        parameters,
      });
      close();
      router.push(destination);
    } catch (error) {
      if (!isCurrent()) return;
      if (taskNotFound(error)) {
        context.evict?.(task.task_id);
        prune(task.task_id);
      }
      toast.error(t('generations.error'));
    }
  };

  const { t } = useI18n();
  const { isAdmin } = useMenuAuth();
  const context = useGenerationTasks()!;
  // Only the first page is polled. Keep the older snapshot for this drawer
  // visit, merging by id so arrivals cannot displace the pagination boundary.
  const [history, setHistory] = useState<{
    items: GenerationTask[];
    next_cursor?: string;
    firstCursor: string;
  }>();
  const pageRequest = useRef(0);
  const [loadingMore, setLoadingMore] = useState(false);
  const [pageError, setPageError] = useState(false);
  const cursor = firstCursor && history ? history.next_cursor : firstCursor;
  const removed = useRef(new Set<string>());
  const { rows, missing } = useMemo(() => {
    const rows = new Map(context.tasks?.map((task) => [task.task_id, task]));
    // Missing rows inside the latest first page were deleted elsewhere. Keep
    // only rows displaced beyond its boundary, without one GET per missing id.
    const boundary = lastOnFirstPage;
    const missing: string[] = [];
    for (const task of history?.items ?? []) {
      if (rows.has(task.task_id)) continue;
      if (
        context.missing?.has(task.task_id) ||
        (task.expires_at && task.expires_at * 1000 <= Date.now())
      ) {
        missing.push(task.task_id);
        continue;
      }
      if (
        !firstCursor ||
        (boundary?.finished_at != null &&
          task.finished_at != null &&
          (task.finished_at > boundary.finished_at ||
            (task.finished_at === boundary.finished_at && task.task_id >= boundary.task_id)))
      ) {
        missing.push(task.task_id);
        continue;
      }
      rows.set(task.task_id, task);
    }
    return { rows, missing };
  }, [context.tasks, history, firstCursor, lastOnFirstPage, context.missing]);
  useEffect(() => {
    if (!history) return;
    for (const key of missing) removed.current.add(key);
    const known = new Set(history.items.map((task) => task.task_id));
    // After suspension the entire live page can be newer than our snapshot.
    // Restart pagination at its boundary instead of skipping the unseen gap.
    if (
      firstCursor !== history.firstCursor &&
      (!firstCursor || !context.tasks?.some((task) => known.has(task.task_id)))
    ) {
      pageRequest.current++;
      setHistory(undefined);
      setLoadingMore(false);
      setPageError(false);
      return;
    }
    const arrivals =
      context.tasks?.filter(
        (task) => !isActive(task) && !known.has(task.task_id) && !removed.current.has(task.task_id)
      ) ?? [];
    if (
      !firstCursor ||
      (!missing.length && !arrivals.length && history.firstCursor === firstCursor)
    )
      return;
    setHistory(
      (old) =>
        old && {
          ...old,
          firstCursor,
          items: [...arrivals, ...old.items.filter((task) => !removed.current.has(task.task_id))],
        }
    );
  }, [context.tasks, history, missing, firstCursor]);
  const loadMore = async () => {
    if (!firstCursor || !cursor || loadingMore) return;
    setHistory(
      (old) =>
        old ?? {
          firstCursor,
          items: [...rows.values()].filter((task) => !isActive(task)),
          next_cursor: cursor,
        }
    );
    const request = ++pageRequest.current;
    setLoadingMore(true);
    setPageError(false);
    try {
      const page = await generationApi.list(cursor);
      if (request !== pageRequest.current) return;
      const items = [...rows.values(), ...page.items].filter(
        (task) => !isActive(task) && !removed.current.has(task.task_id)
      );
      setHistory((old) => {
        // A rebase may have discarded this request's snapshot.
        if (!old) return old;
        const merged = new Map([...items, ...old.items].map((task) => [task.task_id, task]));
        return { ...old, items: [...merged.values()], next_cursor: page.next_cursor };
      });
    } catch {
      if (request === pageRequest.current) setPageError(true);
    } finally {
      if (request === pageRequest.current) setLoadingMore(false);
    }
  };
  const deleteTask = async (key: string) => {
    if (await remove(key)) prune(key);
  };
  const prune = (key: string) => {
    removed.current.add(key);
    setHistory((old) => old && { ...old, items: old.items.filter((task) => task.task_id !== key) });
  };
  const current = context.tasks?.find((task) => task.task_id === id);
  const pollId = current && isActive(current) ? current.task_id : undefined;
  const { update, version, evict } = context;
  useEffect(() => {
    if (!pollId) return;
    let live = true;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async (initial = false) => {
      const stamp = version?.(pollId);
      try {
        if (canPoll('detail', 5000, initial)) {
          const detail = await generationApi.detail(pollId);
          if (!live) return;
          if (version?.(pollId) === stamp) {
            update(detail);
            if (!isActive(detail)) return;
          }
        }
      } catch (error) {
        deferLimitedPoll(error);
        if (live && taskNotFound(error)) {
          evict?.(pollId);
          return;
        }
      }
      if (live) timer = setTimeout(poll, 5000);
    };
    void poll(true);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [pollId, current?.status, current?.error, update, version, evict]);
  return (
    <Sheet
      open
      onOpenChange={(next) => {
        if (!next) close();
      }}
    >
      <SheetContent className="flex flex-col gap-0 sm:max-w-lg">
        <SheetHeader>
          <SheetTitle>{t('generations.recent')}</SheetTitle>
          <SheetDescription>{t('generations.personal')}</SheetDescription>
        </SheetHeader>
        <div className="min-h-0 flex-1 space-y-3 overflow-y-auto p-4">
          {context.unavailable ? (
            <Button onClick={context.refresh} variant="outline">
              {t('generations.retry')}
            </Button>
          ) : !context.tasks ? (
            <Loader2 className="size-5 animate-spin" />
          ) : rows.size === 0 ? (
            <p className="py-10 text-center text-sm text-muted-foreground">
              {t('generations.empty')}
            </p>
          ) : null}
          {[...rows.values()].map((task) => {
            const active = isActive(task);
            const expanded = task.task_id === id;
            const title =
              task.model_name +
              ' · ' +
              t(
                task.type === 'text_to_image' ? 'launchModel.text2image' : 'launchModel.text2video'
              );
            return (
              <section key={task.task_id} className="rounded-lg border p-3 text-sm">
                <button
                  type="button"
                  className="group flex w-full cursor-pointer items-center gap-2 rounded-md text-left focus-visible:outline-ring"
                  aria-expanded={expanded}
                  onClick={() => select(expanded ? '' : task.task_id)}
                >
                  <span className="min-w-0 flex-1 group-hover:text-primary">
                    <strong className="block truncate">{title}</strong>
                    <span className="mt-1 block truncate text-xs text-muted-foreground">
                      {new Date(task.created_at * 1000).toLocaleString()} · {task.model_uid}
                    </span>
                  </span>
                  <span className="shrink-0 text-xs text-primary">
                    {t('generations.' + task.status)}
                    {active && task.progress != null
                      ? ' ' + Math.round(task.progress * 100) + '%'
                      : ''}
                  </span>
                  <ChevronDown
                    aria-hidden="true"
                    className={`size-4 shrink-0 text-muted-foreground transition-transform group-hover:text-foreground ${expanded ? 'rotate-180' : ''}`}
                  />
                </button>
                {expanded && (
                  <div className="mt-4 space-y-3">
                    {!active && <TaskOutput task={task} />}
                    {task.status === 'succeeded' && task.expires_at != null && (
                      <p className="text-xs text-muted-foreground">
                        {t('generations.expires')} ·{' '}
                        {new Date(task.expires_at * 1000).toLocaleString()}
                      </p>
                    )}
                    <div className="flex flex-wrap items-center gap-2">
                      {active ? (
                        <StopGeneration task={task} />
                      ) : (
                        <>
                          <Button
                            type="button"
                            variant="outline"
                            disabled={context.tasks?.some(
                              (other) =>
                                other.model_uid === task.model_uid &&
                                other.type === task.type &&
                                isActive(other)
                            )}
                            onClick={() => reuse(task)}
                          >
                            {t('generations.reuse')}
                          </Button>
                          <Button
                            type="button"
                            variant="ghost"
                            className="border border-transparent hover:border-destructive/50 hover:bg-destructive/10 hover:text-destructive"
                            onClick={() => {
                              if (window.confirm(t('generations.removeConfirm')))
                                void deleteTask(task.task_id);
                            }}
                          >
                            <Trash2 />
                            {t('generations.remove')}
                          </Button>
                        </>
                      )}
                      {!active && generationTracePath && isAdmin && task.trace_id && (
                        <Link
                          className="inline-flex items-center gap-1 hover:underline"
                          onClick={close}
                          href={
                            generationTracePath + '?trace_id=' + encodeURIComponent(task.trace_id)
                          }
                        >
                          {t('generations.trace')}
                          <ExternalLink className="size-3" />
                        </Link>
                      )}
                    </div>
                  </div>
                )}
              </section>
            );
          })}
          {cursor && (
            <Button
              type="button"
              variant="outline"
              className="w-full"
              disabled={loadingMore}
              onClick={loadMore}
            >
              {loadingMore && <Loader2 className="size-4 animate-spin" />}
              {t(pageError ? 'generations.retry' : 'generations.loadMore')}
            </Button>
          )}
        </div>
      </SheetContent>
    </Sheet>
  );
}
