'use client';

import { useState } from 'react';
import { ArrowLeftRight, ArrowRight, Check, ChevronDown, CircleHelp } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { useI18n } from '@/contexts/i18n-context';
import request from '@/lib/request';

export const caseIds = ['water', 'bicycle', 'addition', 'zh-summary', 'extract', 'sequence'];

interface Positions {
  case_id: string;
  first_char: number | null;
  first_token: number | null;
}

interface Reply extends Positions {
  slot: number;
  status: 'matched' | 'changed' | 'error' | 'inconclusive';
  scope?: 'text' | 'token_ids' | null;
  reference_finish: string | null;
  finish_reason: string | null;
}

export interface ConsistencyStage {
  concurrency: number;
  comparisons: number;
  matched: number;
  changed: number;
  failed: number;
  inconclusive: number;
  partial_overlap: number;
  capped_pairs: number;
  cases: (Positions & { baseline: string; comparisons: number; changed: number })[];
}

const key = 'benchmarks.consistency.';
const cell = 'block text-left text-balance sm:table-cell sm:p-2';
const same = 'text-emerald-800 dark:text-emerald-200';
const different = 'text-rose-800 dark:text-rose-200';

function Counts({
  comparisons,
  changed,
  question = false,
}: {
  comparisons: number;
  changed: number;
  question?: boolean;
}) {
  const { t } = useI18n();
  if (!comparisons) return <span className="text-xs text-muted-foreground">{t(key + 'none')}</span>;
  const matched = comparisons - changed;
  const changeLabel =
    !question || comparisons === 1 ? 'changedCount' : matched ? 'someChanged' : 'allChanged';
  return (
    <div className="flex flex-wrap gap-2 text-xs font-medium tabular-nums">
      {matched > 0 && (!question || changed === 0) && (
        <span
          className={`inline-flex items-center gap-1 rounded-md bg-emerald-50 px-2 py-1 dark:bg-emerald-950 ${same}`}
        >
          <Check aria-hidden="true" className="size-3.5" />
          {t(key + 'matchedCount', { count: matched })}
        </span>
      )}
      {changed > 0 && (
        <span
          className={`inline-flex items-center gap-1 rounded-md bg-rose-50 px-2 py-1 dark:bg-rose-950 ${different}`}
        >
          <ArrowLeftRight aria-hidden="true" className="size-3.5" />
          {t(key + changeLabel, { count: changed, total: comparisons })}
        </span>
      )}
    </div>
  );
}

// The summary has independent minima across replies. Only the export has each reply's positions.
function TextDifference({ position, earliest = false }: { position: number; earliest?: boolean }) {
  const { t } = useI18n();
  return (
    <div className="flex flex-wrap items-center gap-1.5 text-xs font-medium tabular-nums">
      {position > 1 && (
        <span className={`rounded-md bg-emerald-50 px-2 py-1 dark:bg-emerald-950 ${same}`}>
          {t(key + (position === 2 ? 'firstMatches' : 'prefix'), { count: position - 1 })}
        </span>
      )}
      <span className="inline-flex min-w-0 items-center gap-1.5">
        {position > 1 && (
          <ArrowRight aria-hidden="true" className="size-3.5 shrink-0 text-muted-foreground" />
        )}
        <span className={`rounded-md bg-rose-50 px-2 py-1 dark:bg-rose-950 ${different}`}>
          {t(key + (earliest ? 'earliestChar' : 'firstChar'), { count: position })}
        </span>
      </span>
    </div>
  );
}

function ReplyResult({ row }: { row: Reply }) {
  const { t } = useI18n();
  if (row.status !== 'changed') {
    return (
      <span className={row.status === 'matched' ? same : 'text-muted-foreground'}>
        {t(key + row.status)}
      </span>
    );
  }
  return (
    <div className="space-y-1">
      {row.first_char != null ? (
        <TextDifference position={row.first_char} />
      ) : (
        <span className={row.first_token != null ? same : different}>
          {t(key + (row.first_token != null ? 'textMatches' : 'changed'))}
        </span>
      )}
      <p className={row.first_token != null ? different : 'text-muted-foreground'}>
        {row.first_token != null
          ? t(key + 'firstToken', { count: row.first_token })
          : t(key + (row.scope === 'token_ids' ? 'tokensMatch' : 'noTokens'))}
      </p>
    </div>
  );
}

function ReplyDetails({ jobId, level }: { jobId: string; level: number }) {
  const { t } = useI18n();
  const [rows, setRows] = useState<Reply[]>();
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(false);
  const finish = (reason: string | null) =>
    reason === 'stop' || reason === 'length' ? t(key + reason) : (reason ?? t(key + 'na'));
  const toggle = async () => {
    if (rows) {
      setOpen(!open);
      return;
    }
    setBusy(true);
    setError(false);
    try {
      // Completed stages are immutable. The list response intentionally omits individual replies.
      const job = await request.get<{ results: { concurrency: number; raw_requests: Reply[] }[] }>(
        `/v1/benchmarks/${jobId}/export`
      );
      const replies = job.results.find((stage) => stage.concurrency === level)?.raw_requests;
      if (!replies?.length) throw new Error();
      setRows(replies);
      setOpen(true);
    } catch {
      setError(true);
    } finally {
      setBusy(false);
    }
  };
  return (
    <>
      <Button
        variant="ghost"
        size="sm"
        className="h-auto max-w-full whitespace-normal py-1.5"
        loading={busy}
        aria-expanded={open}
        onClick={() => void toggle()}
      >
        <ChevronDown className={open ? 'rotate-180' : ''} />
        {t(key + 'details')}
      </Button>
      {error && (
        <p role="alert" className="text-sm text-destructive">
          {t(key + 'detailsFailed')}
        </p>
      )}
      {open && (
        <div className="max-h-80 overflow-auto rounded-md border">
          <table className="block w-full text-xs tabular-nums sm:table">
            <thead className="sr-only bg-muted sm:not-sr-only sm:sticky sm:top-0">
              <tr>
                {['received', 'comparison', 'finish'].map((field) => (
                  <th key={field} scope="col" className={cell + ' whitespace-pre-line'}>
                    {t(key + field)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="block sm:table-row-group">
              {rows?.map((row) => (
                <tr
                  key={row.case_id + '-' + row.slot}
                  className="grid gap-1.5 border-t p-2 sm:table-row"
                >
                  <th scope="row" className={cell + ' font-medium'}>
                    {t(key + row.case_id)} #{row.slot}
                  </th>
                  <td className={cell}>
                    <ReplyResult row={row} />
                  </td>
                  <td className={cell + ' text-muted-foreground'}>
                    <span className="block sm:hidden">{t(key + 'finish')}</span>
                    {finish(row.reference_finish)} → {finish(row.finish_reason)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}

export default function ConsistencyResults({
  jobId,
  stages,
  active,
}: {
  jobId: string;
  stages: ConsistencyStage[];
  active: boolean;
}) {
  const { t } = useI18n();
  if (!stages.length)
    return (
      <p className="text-sm text-muted-foreground">{t(key + (active ? 'pending' : 'noData'))}</p>
    );
  return (
    <div className="space-y-3 text-sm">
      <p className="text-muted-foreground">{t(key + 'note')}</p>
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        {stages.map((stage) => (
          <article
            key={stage.concurrency}
            className="min-w-0 space-y-2 rounded-lg border p-2 sm:p-4"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="font-semibold">
                {t(key + 'clients', { count: stage.concurrency })}{' '}
                <span className="ml-1 text-xs font-normal text-muted-foreground">
                  {t(key + 'compared', { count: stage.comparisons })}
                </span>
              </h3>
              <Counts comparisons={stage.comparisons} changed={stage.changed} />
            </div>
            {stage.comparisons > 0 && (
              <div className="flex h-1.5 overflow-hidden rounded-full bg-muted" aria-hidden="true">
                <div className="bg-emerald-500" style={{ flex: stage.matched }} />
                <div className="bg-rose-500" style={{ flex: stage.changed }} />
              </div>
            )}
            <ul className="divide-y">
              {stage.cases?.map((item) => (
                <li key={item.case_id} className="space-y-2 py-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <p className="font-medium">{t(key + item.case_id)}</p>
                    {item.baseline !== 'matched' ? (
                      <span className="inline-flex items-center gap-1 text-xs text-muted-foreground">
                        <CircleHelp className="size-3.5" />
                        {t(key + (item.baseline === 'unstable' ? 'skip' : 'skipped'))}
                      </span>
                    ) : (
                      <Counts
                        comparisons={item.comparisons}
                        changed={item.changed}
                        question={item.comparisons === stage.concurrency}
                      />
                    )}
                  </div>
                  {item.baseline === 'matched' && item.changed > 0 && (
                    <>
                      {item.first_char != null && (
                        <TextDifference position={item.first_char} earliest />
                      )}
                      {item.first_token != null && (
                        <p className={`text-xs ${different}`}>
                          {t(key + 'earliestToken', { count: item.first_token })}
                        </p>
                      )}
                    </>
                  )}
                </li>
              ))}
            </ul>
            {stage.capped_pairs > 0 && (
              <p className="text-xs text-muted-foreground">
                {t(key + 'capped', { count: stage.capped_pairs })}
              </p>
            )}
            <div className="flex flex-wrap gap-3 text-xs text-amber-800 dark:text-amber-300">
              {stage.failed > 0 && (
                <span>
                  {t(key + 'failed')} {stage.failed}
                </span>
              )}
              {stage.inconclusive > 0 && (
                <span>
                  {t(key + 'unclear')} {stage.inconclusive}
                </span>
              )}
              {stage.partial_overlap > 0 && (
                <span>
                  {t(key + 'overlap')} {stage.partial_overlap}
                </span>
              )}
            </div>
            {stage.cases?.some((item) => item.baseline === 'matched') && (
              <ReplyDetails jobId={jobId} level={stage.concurrency} />
            )}
          </article>
        ))}
      </div>
      <p className="text-xs text-muted-foreground">{t(key + 'ungraded')}</p>
    </div>
  );
}
