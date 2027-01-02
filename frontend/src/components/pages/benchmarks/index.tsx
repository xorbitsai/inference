'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { isAxiosError } from 'axios';
import { Activity, Download, RefreshCw, Square, Split, Trash2 } from 'lucide-react';
import PageContainer from '@/components/ui/page-container';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { ConfirmDialog } from '@/components/ui/confirm-dialog';
import { useI18n } from '@/contexts/i18n-context';
import { useMenuAuth } from '@/hooks/use-menu-auth';
import request from '@/lib/request';
import BenchmarkCharts from './charts';
import ConsistencyResults, { caseIds, type ConsistencyStage } from './consistency';

interface Distribution {
  mean: number;
  p50: number;
  p95: number;
  p99: number;
}
interface Stage {
  concurrency: number;
  successful: number;
  failed: number;
  request_throughput: number;
  output_throughput: number | null;
  input_throughput: number | null;
  latency_ms: Distribution | null;
  ttft_ms: Distribution | null;
  tpot_ms: Distribution | null;
  itl_ms: Distribution | null;
  prompt_tokens: Distribution | null;
  output_tokens: Distribution | null;
}
interface Job<S = Stage> {
  id: string;
  name: string;
  created_at: string;
  state: string;
  progress: number;
  config: {
    model_uid: string;
    input_tokens: number;
    output_tokens: number;
    requests: number;
    warmup: number;
    seed: number;
  };
  snapshot: Record<string, unknown>;
  runner: { name: string; version: string; metrics_version: string };
  results: S[];
  logs: string[];
  error: string | null;
}
interface Model {
  id: string;
  model_type: string;
  model_ability?: string[];
}
type AnyJob = Job | Job<ConsistencyStage>;
const diagnostic = (job: AnyJob): job is Job<ConsistencyStage> => job.runner.name === 'kvretrace';
const active = (job: AnyJob) => ['queued', 'running'].includes(job.state);
function missingConsistencyRunner(error: unknown) {
  if (!isAxiosError(error) || !error.response) return false;
  const { headers, status, data } = error.response;
  const code = headers?.['x-xinference-error-code'];
  if (code) return code === 'kvretrace_unavailable';
  if (status !== 422) return false;
  // Match only known dependency errors when the server or proxy omits the code.
  const detail = data?.detail;
  return [
    'Install a compatible KV Retrace build on the benchmark host (tested with 0.4.0)',
    'Install KV Retrace with cancellation support on the benchmark host',
  ].some(
    (message) =>
      detail === message ||
      (Array.isArray(detail) && detail.some((item) => item?.msg === 'Value error, ' + message))
  );
}
const format = (value: number | null | undefined) =>
  value === null || value === undefined ? '—' : value.toFixed(2);
const cell = 'px-3 py-2 text-left whitespace-nowrap';

export default function Benchmarks() {
  const { t } = useI18n();
  const { canWriteModels, hasModelsRead } = useMenuAuth();
  const allowed = canWriteModels && hasModelsRead;
  const [jobs, setJobs] = useState<AnyJob[]>([]);
  const [checking, setChecking] = useState(false);
  const [question, setQuestion] = useState('water');
  const [checkTokens, setCheckTokens] = useState('64');
  const [checkLevels, setCheckLevels] = useState('2, 4');
  const [models, setModels] = useState<Model[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [detailId, setDetailId] = useState<string>();
  const [deleteId, setDeleteId] = useState<string>();
  const [modelUid, setModelUid] = useState('');
  const [name, setName] = useState('');
  const [inputTokens, setInputTokens] = useState('256');
  const [outputTokens, setOutputTokens] = useState('128');
  const [concurrency, setConcurrency] = useState('1, 4, 16');
  const [requests, setRequests] = useState('100');
  const [warmup, setWarmup] = useState('3');
  const [seed, setSeed] = useState('42');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [runnerLog, setRunnerLog] = useState('');
  const logRequest = useRef(0);

  const requested = useRef(0);
  const applied = useRef(0);
  const invalidate = useCallback(() => {
    applied.current = ++requested.current;
  }, []);
  const refresh = useCallback(async () => {
    const current = ++requested.current;
    try {
      const data = await request.get<AnyJob[]>('/v1/benchmarks');
      // Polls can overlap. Apply newer results even when another poll is still pending.
      if (current > applied.current) {
        applied.current = current;
        setJobs(data);
      }
    } catch {
      // The shared request handler displays server errors.
    }
  }, []);

  useEffect(() => {
    if (!allowed) return;
    let mounted = true;
    void refresh();
    const timer = setInterval(refresh, 3000);
    void request
      .get<{ data: Model[] }>('/v1/models')
      .then((data) => {
        if (!mounted) return;
        const candidates = data.data.filter(
          (m) => m.model_type === 'LLM' && m.model_ability?.includes('chat')
        );
        setModels(candidates);
        const initial = new URLSearchParams(window.location.search).get('model');
        setModelUid(candidates.find((m) => m.id === initial)?.id ?? candidates[0]?.id ?? '');
      })
      .catch(() => {});
    return () => {
      mounted = false;
      invalidate();
      clearInterval(timer);
    };
  }, [allowed, refresh, invalidate]);

  useEffect(() => {
    logRequest.current++;
    setRunnerLog('');
  }, [detailId]);

  if (!allowed) return <p>{t('common.accessDenied')}</p>;

  const detail = jobs.find((job) => job.id === detailId);
  const compared = jobs.filter((job): job is Job => !diagnostic(job) && selected.includes(job.id));
  const questions = question === 'all' ? caseIds : [question];
  const points = (checking ? checkLevels : concurrency)
    .split(/[,，]/)
    .map((value) => Number(value.trim()));
  const validPoints =
    points.every(
      (value) =>
        Number.isInteger(value) && value >= (checking ? 2 : 1) && value <= (checking ? 64 : 256)
    ) &&
    points.length <= 10 &&
    new Set(points).size === points.length;
  const requestLimit = questions.length * points.reduce((sum, level) => sum + 2 + level, 0);
  const create = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!validPoints) {
      setError(t(checking ? 'benchmarks.consistency.invalid' : 'benchmarks.invalidConcurrency'));
      return;
    }
    setBusy(true);
    setError('');
    try {
      const job = await request.post<AnyJob>('/v1/benchmarks', {
        model_uid: modelUid,
        name: checking ? '' : name,
        output_tokens: Number(checking ? checkTokens : outputTokens),
        concurrency: points,
        ...(checking
          ? { runner: 'kvretrace', case_ids: questions }
          : {
              runner: 'xinference',
              input_tokens: Number(inputTokens),
              requests: Number(requests),
              warmup: Number(warmup),
              seed: Number(seed),
            }),
      });
      // A poll started before creation must not hide the new job or its Stop button.
      invalidate();
      setDetailId(job.id);
      setJobs((items) => [job, ...items.filter((item) => item.id !== job.id)]);
    } catch (err) {
      // The shared request handler displays other errors, including model access failures.
      if (checking && missingConsistencyRunner(err))
        setError(t('benchmarks.consistency.failedStart'));
    } finally {
      setBusy(false);
    }
  };
  const mutate = async (jobId: string, operation: 'stop' | 'delete') => {
    setBusy(true);
    try {
      if (operation === 'stop') {
        const stopped = await request.post<AnyJob>(`/v1/benchmarks/${jobId}/stop`);
        setJobs((items) => items.map((item) => (item.id === jobId ? stopped : item)));
      } else {
        await request.delete(`/v1/benchmarks/${jobId}`);
        setJobs((items) => items.filter((item) => item.id !== jobId));
        setSelected((ids) => ids.filter((id) => id !== jobId));
        if (detailId === jobId) setDetailId(undefined);
        setDeleteId(undefined);
      }
      invalidate();
      await refresh();
    } catch {
      // Keep the existing job available for retry after the shared handler reports the error.
    } finally {
      setBusy(false);
    }
  };
  const download = async (jobId: string) => {
    const data = await request.get<AnyJob>(`/v1/benchmarks/${jobId}/export`).catch(() => null);
    if (!data) return;
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' })
    );
    const link = document.createElement('a');
    link.href = url;
    link.download = `benchmark-${jobId}.json`;
    link.click();
    URL.revokeObjectURL(url);
  };
  const logControls = detail && (
    <>
      <Button
        variant="outline"
        onClick={async () => {
          const requestId = ++logRequest.current;
          const data = await request.get<{ logs: string }>(`/v1/benchmarks/${detail.id}/logs`);
          if (requestId === logRequest.current) setRunnerLog(data.logs);
        }}
      >
        {t('benchmarks.logs')}
      </Button>
      {runnerLog && (
        <pre className="max-h-80 overflow-auto whitespace-pre-wrap text-xs">{runnerLog}</pre>
      )}
    </>
  );
  const results = (items: Job[]) => (
    <div className="overflow-x-auto rounded-lg border">
      <table className="w-full text-sm">
        <thead className="bg-muted/50">
          <tr>
            {[
              t('benchmarks.name'),
              t('benchmarks.model'),
              t('benchmarks.concurrency'),
              t('benchmarks.successFailed'),
              'req/s',
              t('benchmarks.inputThroughput'),
              t('benchmarks.outputThroughput'),
              t('benchmarks.actualInput'),
              t('benchmarks.actualOutput'),
              'TTFT mean / P95 / P99 (ms)',
              'TPOT mean / P95 / P99 (ms)',
              'ITL mean / P95 / P99 (ms)',
              t('benchmarks.latency'),
            ].map((label) => (
              <th key={label} className={cell}>
                {label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {items.flatMap((job) =>
            job.results.map((stage) => (
              <tr key={`${job.id}-${stage.concurrency}`} className="border-t">
                <td className={cell}>{job.name}</td>
                <td className={cell}>{job.config.model_uid}</td>
                <td className={cell}>{stage.concurrency}</td>
                <td className={cell}>
                  {stage.successful} / {stage.failed}
                </td>
                <td className={cell}>{format(stage.request_throughput)}</td>
                <td className={cell}>{format(stage.input_throughput)}</td>
                <td className={cell}>{format(stage.output_throughput)}</td>
                <td className={cell}>{format(stage.prompt_tokens?.mean)}</td>
                <td className={cell}>{format(stage.output_tokens?.mean)}</td>
                {[stage.ttft_ms, stage.tpot_ms, stage.itl_ms].map((metric, index) => (
                  <td className={cell} key={index}>
                    {[metric?.mean, metric?.p95, metric?.p99].map(format).join(' / ')}
                  </td>
                ))}
                <td className={cell}>{format(stage.latency_ms?.p95)}</td>
              </tr>
            ))
          )}
        </tbody>
      </table>
    </div>
  );

  return (
    <PageContainer
      title={t('benchmarks.title')}
      subTitle={t('benchmarks.description')}
      extraContent={
        <Button variant="outline" onClick={() => void refresh()}>
          <RefreshCw />
          {t('common.refresh')}
        </Button>
      }
    >
      <div className="space-y-6">
        <form
          onSubmit={(event) => void create(event)}
          className="rounded-xl border bg-card p-5 space-y-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="font-semibold flex items-center gap-2">
              <Activity className="size-4" />
              {t('benchmarks.create')}
            </h2>
            <div
              role="group"
              aria-label={t('benchmarks.consistency.type')}
              className="flex flex-wrap gap-1 rounded-lg bg-muted p-1"
            >
              {[false, true].map((mode) => (
                <Button
                  key={String(mode)}
                  size="sm"
                  variant={mode === checking ? 'outline' : 'ghost'}
                  aria-pressed={mode === checking}
                  disabled={busy}
                  onClick={() => {
                    setChecking(mode);
                    setError('');
                  }}
                >
                  {mode ? <Split /> : <Activity />}
                  {t(mode ? 'benchmarks.consistency.title' : 'benchmarks.consistency.performance')}
                </Button>
              ))}
            </div>
          </div>
          {checking && (
            <p className="text-sm text-muted-foreground">{t('benchmarks.consistency.intro')}</p>
          )}
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <label className="space-y-2 text-sm">
              <span>{t('benchmarks.model')}</span>
              <select
                className="h-9 w-full rounded-md border bg-background px-3"
                value={modelUid}
                onChange={(event) => setModelUid(event.target.value)}
                required
              >
                <option value="" disabled>
                  {t('benchmarks.selectModel')}
                </option>
                {models.map((m) => (
                  <option value={m.id} key={m.id}>
                    {m.id}
                  </option>
                ))}
              </select>
            </label>
            {checking ? (
              <label className="space-y-2 text-sm">
                <span>{t('benchmarks.consistency.prompt')}</span>
                <select
                  className="h-9 w-full rounded-md border bg-background px-3"
                  value={question}
                  onChange={(event) => setQuestion(event.target.value)}
                >
                  {['all', ...caseIds].map((id) => (
                    <option key={id} value={id}>
                      {t(`benchmarks.consistency.${id}`)}
                    </option>
                  ))}
                </select>
              </label>
            ) : (
              <>
                <label className="space-y-2 text-sm">
                  <span>{t('benchmarks.name')}</span>
                  <Input
                    value={name}
                    maxLength={128}
                    onChange={(event) => setName(event.target.value)}
                  />
                </label>
                <label className="space-y-2 text-sm">
                  <span>{t('benchmarks.inputTokens')}</span>
                  <Input
                    type="number"
                    min={16}
                    max={32768}
                    required
                    value={inputTokens}
                    onChange={(event) => setInputTokens(event.target.value)}
                  />
                </label>
              </>
            )}
            <label className="space-y-2 text-sm">
              <span>{t('benchmarks.outputTokens')}</span>
              <Input
                type="number"
                min={1}
                max={8192}
                required
                value={checking ? checkTokens : outputTokens}
                onChange={(event) =>
                  (checking ? setCheckTokens : setOutputTokens)(event.target.value)
                }
              />
            </label>
            <label className="space-y-2 text-sm">
              <span>{t('benchmarks.concurrency')}</span>
              <Input
                required
                value={checking ? checkLevels : concurrency}
                onChange={(event) =>
                  (checking ? setCheckLevels : setConcurrency)(event.target.value)
                }
              />
            </label>
            {!checking && (
              <>
                <label className="space-y-2 text-sm">
                  <span>{t('benchmarks.requests')}</span>
                  <Input
                    type="number"
                    min={1}
                    max={5000}
                    required
                    value={requests}
                    onChange={(event) => setRequests(event.target.value)}
                  />
                </label>
                <label className="space-y-2 text-sm">
                  <span>{t('benchmarks.warmup')}</span>
                  <Input
                    type="number"
                    min={0}
                    max={10}
                    required
                    value={warmup}
                    onChange={(event) => setWarmup(event.target.value)}
                  />
                </label>
                <label className="space-y-2 text-sm">
                  <span>{t('benchmarks.seed')}</span>
                  <Input
                    type="number"
                    min={0}
                    max={2147483647}
                    required
                    value={seed}
                    onChange={(event) => setSeed(event.target.value)}
                  />
                </label>
              </>
            )}
          </div>
          <p className="text-xs text-muted-foreground">
            {checking
              ? validPoints
                ? t('benchmarks.consistency.budget', { count: requestLimit })
                : t('benchmarks.consistency.invalid')
              : t('benchmarks.workloadHint')}
          </p>
          {error && (
            <p role="alert" className="text-sm text-destructive">
              {error}
            </p>
          )}
          <Button type="submit" loading={busy} disabled={!modelUid || (checking && !validPoints)}>
            {t(checking ? 'benchmarks.consistency.start' : 'benchmarks.start')}
          </Button>
        </form>

        {detail && diagnostic(detail) && (
          <section
            key={detail.id}
            id="consistency-result"
            className="space-y-4 rounded-xl border bg-card px-2 py-4 [overflow-wrap:anywhere] sm:p-5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="flex flex-wrap items-center gap-2 font-semibold">
                <Split className="size-4" />
                {t('benchmarks.consistency.title')} · {detail.config.model_uid}
              </h2>
              <div className="flex max-w-full flex-wrap items-center gap-2">
                <span role="status" className="text-sm text-muted-foreground">
                  {t(`benchmarks.states.${detail.state}`)} {active(detail) && `${detail.progress}%`}
                </span>
                {active(detail) ? (
                  <Button
                    size="sm"
                    variant="outline"
                    disabled={busy}
                    onClick={() => void mutate(detail.id, 'stop')}
                  >
                    <Square />
                    {t('benchmarks.stop')}
                  </Button>
                ) : (
                  <Button
                    size="sm"
                    variant="outline"
                    className="h-auto max-w-full whitespace-normal py-1.5"
                    onClick={() => void download(detail.id)}
                  >
                    <Download />
                    {t('benchmarks.export')}
                  </Button>
                )}
              </div>
            </div>
            {detail.error && (
              <p role="alert" className="text-sm text-destructive">
                {detail.error}
              </p>
            )}
            <ConsistencyResults jobId={detail.id} stages={detail.results} active={active(detail)} />
            <details className="text-sm text-muted-foreground">
              <summary className="cursor-pointer">{t('benchmarks.configuration')}</summary>
              <pre className="mt-3 overflow-auto text-xs">
                {JSON.stringify(
                  { config: detail.config, runner: detail.runner, snapshot: detail.snapshot },
                  null,
                  2
                )}
              </pre>
            </details>
            <pre className="max-h-40 overflow-auto whitespace-pre-wrap text-xs">
              {detail.logs?.join('\n')}
            </pre>
            {logControls}
          </section>
        )}

        <section className="space-y-3">
          <h2 className="font-semibold">{t('benchmarks.history')}</h2>
          {jobs.length === 0 ? (
            <p className="text-sm text-muted-foreground">{t('benchmarks.empty')}</p>
          ) : (
            <div className="overflow-x-auto rounded-lg border">
              <table className="w-full text-sm">
                <thead className="bg-muted/50">
                  <tr>
                    {[
                      t('benchmarks.compare'),
                      t('benchmarks.name'),
                      t('benchmarks.model'),
                      t('benchmarks.created'),
                      t('benchmarks.status'),
                      t('benchmarks.actions'),
                    ].map((label) => (
                      <th key={label} className={cell}>
                        {label}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {jobs.map((job) => (
                    <tr key={job.id} className="border-t">
                      <td className={cell}>
                        {diagnostic(job) ? (
                          <span className="inline-flex items-center gap-1 text-xs text-muted-foreground">
                            <Split className="size-3.5" />
                            {t('benchmarks.consistency.title')} · {job.runner.name}
                          </span>
                        ) : (
                          <input
                            type="checkbox"
                            aria-label={`${t('benchmarks.compare')} ${job.name}`}
                            checked={selected.includes(job.id)}
                            onChange={(event) =>
                              setSelected((ids) =>
                                event.target.checked
                                  ? [...ids, job.id]
                                  : ids.filter((id) => id !== job.id)
                              )
                            }
                          />
                        )}
                      </td>
                      <td className={cell}>
                        <button
                          type="button"
                          className="text-primary underline-offset-4 hover:underline"
                          onClick={() => {
                            setDetailId(job.id);
                            if (diagnostic(job))
                              window.requestAnimationFrame?.(() =>
                                document
                                  .getElementById('consistency-result')
                                  ?.scrollIntoView?.({ block: 'nearest' })
                              );
                          }}
                        >
                          {job.name}
                        </button>
                      </td>
                      <td className={cell}>{job.config.model_uid}</td>
                      <td className={cell}>{new Date(job.created_at).toLocaleString()}</td>
                      <td className={cell}>
                        {t(`benchmarks.states.${job.state}`)} {active(job) && `${job.progress}%`}
                      </td>
                      <td className={`${cell} flex gap-1`}>
                        <Button
                          variant="ghost"
                          size="icon"
                          aria-label={t('benchmarks.export')}
                          onClick={() => void download(job.id)}
                        >
                          <Download />
                        </Button>
                        {active(job) ? (
                          <Button
                            variant="ghost"
                            size="icon"
                            disabled={busy}
                            aria-label={t('benchmarks.stop')}
                            onClick={() => void mutate(job.id, 'stop')}
                          >
                            <Square />
                          </Button>
                        ) : (
                          <Button
                            variant="ghost"
                            size="icon"
                            aria-label={t('common.delete')}
                            onClick={() => setDeleteId(job.id)}
                          >
                            <Trash2 />
                          </Button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        {compared.length > 0 && (
          <section className="space-y-3">
            <h2 className="font-semibold">
              {t('benchmarks.compare')} ({compared.length})
            </h2>
            <p className="text-xs text-muted-foreground">{t('benchmarks.compareHint')}</p>
            <BenchmarkCharts runs={compared} />
            {results(compared)}
            <div className="grid gap-3 lg:grid-cols-2">
              {compared.map((job) => (
                <details key={job.id} className="rounded-lg border p-3">
                  <summary>
                    {job.name} · {job.runner.name} {job.runner.version}
                  </summary>
                  <pre className="mt-3 overflow-auto text-xs">
                    {JSON.stringify(
                      { config: job.config, runner: job.runner, snapshot: job.snapshot },
                      null,
                      2
                    )}
                  </pre>
                </details>
              ))}
            </div>
          </section>
        )}

        {detail && !diagnostic(detail) && (
          <section className="rounded-xl border p-5 space-y-3">
            <h2 className="font-semibold">
              {detail.name} · {t(`benchmarks.states.${detail.state}`)}
            </h2>
            {detail.error && (
              <p role="alert" className="text-sm text-destructive">
                {detail.error}
              </p>
            )}
            {detail.results.length > 0 && (
              <>
                <BenchmarkCharts runs={[detail]} />
                {results([detail])}
              </>
            )}
            <pre className="overflow-auto text-xs text-muted-foreground">
              {detail.logs.join('\n')}
            </pre>
            <details>
              <summary>{t('benchmarks.configuration')}</summary>
              <pre className="mt-3 overflow-auto text-xs">
                {JSON.stringify(
                  { config: detail.config, runner: detail.runner, snapshot: detail.snapshot },
                  null,
                  2
                )}
              </pre>
            </details>
            {logControls}
          </section>
        )}
        <ConfirmDialog
          isOpen={Boolean(deleteId)}
          onOpenChange={(open) => {
            if (!open) setDeleteId(undefined);
          }}
          onConfirm={() => {
            if (deleteId) void mutate(deleteId, 'delete');
          }}
          isLoading={busy}
        />
      </div>
    </PageContainer>
  );
}
