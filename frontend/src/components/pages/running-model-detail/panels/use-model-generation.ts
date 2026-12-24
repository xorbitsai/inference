'use client';
import { useCallback, useEffect, useRef, useState } from 'react';
import { eventBus } from '@/lib/event-bus';
import { RequestEvents } from '@/constants';
import { useGenerationTasks } from '@/components/layout/generation-context';
import {
  generationApi,
  GenerationStorageError,
  canPoll,
  deferLimitedPoll,
  taskNotFound,
  generationId,
  isActive,
  restoreGenerationValues,
  type GenerationTask,
  type GenerationInput,
  type GenerationType,
} from '@/lib/generation-tasks';
import type { FormInstance } from '@/types/form';

export function useModelGeneration(
  form: FormInstance,
  uid: string,
  name: string,
  type: GenerationType | undefined,
  reuse?: GenerationInput
) {
  const ctx = useGenerationTasks();
  const watch = ctx?.watch;
  const tasks = ctx?.tasks;
  const [submitting, setSubmitting] = useState(false);
  const [shownId, setShownId] = useState<string>();
  const [attempt, setAttempt] = useState(0);
  const [detail, setDetail] = useState<GenerationTask>();
  const [loadError, setLoadError] = useState(false);
  const update = ctx?.update;
  const restored = useRef('');
  const initialTask = useRef<string | null | undefined>(undefined);
  const snapshot = ctx?.snapshot;
  const firstSnapshot = useRef(snapshot);
  const version = ctx?.version;
  const evict = ctx?.evict;
  const requested = useRef(false);
  const edited = useRef(false);
  const edits = useRef(0);
  const refreshList = ctx?.refresh;
  const retry = useRef<{ payload: string; id: string } | null>(null);
  const relevant = type
    ? tasks?.filter((t) => t.model_uid === uid && t.model_name === name && t.type === type)
    : undefined;
  const active = relevant?.find(isActive);
  // An empty cached list may predate this visit. Wait for a fresh snapshot
  // before deciding there is nothing to restore. Detail confirms active rows.
  useEffect(() => {
    if (!type || !refreshList || initialTask.current === null || restored.current) return;
    // A cached active row is provisional until detail confirms it. If A has
    // already finished, a new snapshot can replace it with running B.
    if (active) {
      initialTask.current = active.task_id;
    } else if (initialTask.current !== undefined) {
      return;
    } else if (tasks && snapshot !== firstSnapshot.current && !ctx?.unavailable) {
      initialTask.current = null;
    } else if (!requested.current && (tasks || ctx?.unavailable)) {
      requested.current = true;
      refreshList();
    }
  }, [type, refreshList, tasks, active, ctx?.unavailable, snapshot]);
  // Keep the result of a task followed on this visit. History requires explicit reuse.
  const retained =
    detail &&
    detail.task_id === shownId &&
    !ctx?.missing?.has(detail.task_id) &&
    (!detail.expires_at || detail.expires_at * 1000 > Date.now())
      ? detail
      : undefined;
  const candidate = active ?? relevant?.find((item) => item.task_id === shownId) ?? retained;
  const id = candidate?.task_id;
  const matching = detail?.task_id === id ? detail : undefined;
  // List rows are hints. Only show a task started here or confirmed active by detail.
  const task =
    shownId === id
      ? matching &&
        candidate &&
        matching.status === candidate.status &&
        matching.error === candidate.error
        ? matching
        : candidate
      : undefined;
  const filling = Boolean(
    type && ctx && !ctx.unavailable && (!tasks || (id && restored.current !== id && !loadError))
  );
  const busy = submitting || !!active || filling;
  useEffect(() => {
    if (!id) setLoadError(false);
    if (id && shownId === id) return watch?.(id);
  }, [id, shownId, watch]);
  // A list response is intentionally lightweight. Read the full form once per
  // selected task. Progress refreshes must not discard subsequent user edits.
  useEffect(() => {
    if (!id || !type) return;
    let live = true;
    let timer: ReturnType<typeof setTimeout>;
    const read = async (initial = false) => {
      if (!canPoll('detail', 2000, initial)) {
        timer = setTimeout(read, 2000);
        return;
      }
      const stamp = version?.(id);
      try {
        const next = await generationApi.detail(id);
        if (!live) return;
        if (version?.(id) !== stamp) {
          timer = setTimeout(read, 2000);
          return;
        }
        if (retry.current && retry.current.id === next.client_request_id) retry.current = null;
        setLoadError(false);
        if (restored.current !== id) {
          if (!isActive(next)) {
            update?.(next);
            if (initialTask.current === id) refreshList?.();
            return;
          }
          setShownId(id);
          if (initialTask.current === id && !edited.current) {
            form.resetFields();
            form.setFieldsValue(restoreGenerationValues(type, next.parameters));
          }
          initialTask.current = null;
          restored.current = id;
        }
        setDetail(next);
        if (isActive(next)) timer = setTimeout(read, 2000);
        else if (next.status !== candidate?.status) update?.(next);
      } catch (error) {
        deferLimitedPoll(error);
        if (live) {
          if (taskNotFound(error)) {
            evict?.(id);
            setDetail(undefined);
            setShownId(undefined);
            setLoadError(false);
            refreshList?.();
            return;
          }
          setLoadError(true);
          timer = setTimeout(read, 5000);
        }
      }
    };
    void read(true);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [
    id,
    type,
    form,
    candidate?.status,
    candidate?.error,
    update,
    refreshList,
    attempt,
    version,
    evict,
  ]);
  const reset = useCallback(() => {
    restored.current = '';
    retry.current = null;
    setShownId(undefined);
    setDetail(undefined);
    setLoadError(false);
  }, []);
  const applied = useRef<GenerationInput | undefined>(undefined);
  // A reuse requested while another tab's task runs is applied once the form is
  // free again, unless the user typed into the draft in the meantime.
  const staged = useRef<{ input: GenerationInput; edits: number } | null>(null);
  useEffect(() => {
    if (
      !type ||
      !tasks ||
      !reuse ||
      reuse.type !== type ||
      reuse.model_uid !== uid ||
      reuse === applied.current
    )
      return;
    // A different tab can start a task while the drawer is fetching details.
    if (active || submitting) {
      if (!staged.current || staged.current.input !== reuse)
        staged.current = { input: reuse, edits: edits.current };
      return;
    }
    const pending = staged.current?.input === reuse ? staged.current : null;
    staged.current = null;
    applied.current = reuse;
    // Never overwrite input typed while the reuse was waiting for the form.
    if (pending && edits.current !== pending.edits) return;
    edited.current = true;
    reset();
    form.resetFields();
    form.setFieldsValue(restoreGenerationValues(type, reuse.parameters));
  }, [active, submitting, form, reset, reuse, tasks, type, uid]);
  const submit = async (build: () => unknown) => {
    if (!type || !ctx || busy) return;
    setSubmitting(true);
    let started = false;
    try {
      const parameters = (await build()) as Record<string, unknown>;
      const payload = JSON.stringify(parameters);
      if (retry.current?.payload !== payload) retry.current = { payload, id: generationId() };
      started = true;
      const next = await generationApi.create({
        model_name: name,
        type,
        parameters,
        client_request_id: retry.current.id,
      });
      retry.current = null;
      restored.current = next.task_id;
      setShownId(next.task_id);
      setDetail(next);
      ctx.update(next);
    } catch (error) {
      if (!started || error instanceof GenerationStorageError)
        eventBus.emit(
          RequestEvents.SERVER_ERROR,
          error instanceof Error ? error.message : String(error)
        );
      ctx.refresh();
    } finally {
      setSubmitting(false);
    }
  };
  return {
    onUserChange: () => {
      edited.current = true;
      edits.current += 1;
    },
    enabled: Boolean(type && ctx),
    task,
    busy,
    submit,
    reset,
    loadError: loadError || ctx?.unavailable,
    refresh: () => {
      setAttempt((n) => n + 1);
      ctx?.refresh();
    },
  };
}
