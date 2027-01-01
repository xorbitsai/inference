import { useEffect, useRef, useState } from 'react';
import { isAxiosError } from 'axios';
import { Play } from 'lucide-react';
import { Button } from '@/components/ui/button';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Textarea } from '@/components/ui/textarea';
import { useI18n } from '@/contexts/i18n-context';
import { testRoute } from './chat-routes';

export function RouteTest({ uid, onClose }: { uid: string; onClose: () => void }) {
  const { t } = useI18n();
  const [prompt, setPrompt] = useState('');
  const [result, setResult] = useState<Awaited<ReturnType<typeof testRoute>>>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);
  async function run() {
    if (busy || !prompt.trim()) return;
    const active = new AbortController();
    controller.current = active;
    setBusy(true);
    setError('');
    setResult(undefined);
    try {
      const output = await testRoute(uid, prompt, active.signal);
      if (!active.signal.aborted) setResult(output);
    } catch (err) {
      if (active.signal.aborted) return;
      const status = isAxiosError(err) ? err.response?.status : undefined;
      setError(t('routing.testFailed') + (status ? ' (HTTP ' + status + ')' : ''));
    } finally {
      if (!active.signal.aborted) setBusy(false);
    }
  }
  const decision = result?.decision;
  return (
    <Dialog open onOpenChange={onClose}>
      <DialogContent className="max-h-[94dvh] max-w-[96vw] rounded-2xl p-5 sm:max-w-lg">
        <DialogHeader>
          <DialogTitle className="pr-7 [overflow-wrap:anywhere]">
            {t('routing.test')} · {uid}
          </DialogTitle>
          <DialogDescription>{t('routing.testHint')}</DialogDescription>
        </DialogHeader>
        <div className="space-y-4 text-sm">
          <Textarea
            disabled={busy}
            className="resize-y"
            aria-label={t('routing.prompt')}
            placeholder={t('routing.prompt')}
            value={prompt}
            onChange={(event) => {
              setPrompt(event.target.value);
              setError('');
              setResult(undefined);
            }}
          />
          {error && (
            <p role="alert" className="text-destructive">
              {error}
            </p>
          )}
          {result && decision && (
            <div role="status" className="space-y-3 [overflow-wrap:anywhere]">
              <dl className="grid grid-cols-[auto_1fr] gap-x-5 gap-y-2 rounded-xl border bg-muted/30 p-4 text-sm">
                {!decision.backend && (
                  <dt className="col-span-full text-muted-foreground">{t('routing.noDecision')}</dt>
                )}
                {[
                  'backend',
                  'provider',
                  'strategy',
                  'attempts',
                  'reason',
                  'elapsed',
                  'requestId',
                ].map((key) => {
                  let value = key === 'elapsed' ? result.elapsed + ' ms' : decision[key];
                  if (!value) return null;
                  if (key === 'strategy' && (value === 'fallback' || value === 'local_first'))
                    value = t('routing.' + value);
                  if (key === 'reason') {
                    const reason = t('routing.reasons.' + value);
                    if (reason !== 'routing.reasons.' + value) value = reason;
                  }
                  return (
                    <div key={key} className="contents">
                      <dt className="text-muted-foreground">{t('routing.' + key)}</dt>
                      <dd className={key === 'backend' ? 'font-semibold text-primary' : ''}>
                        {value}
                      </dd>
                    </div>
                  );
                })}
              </dl>
              {result.text && (
                <p className="whitespace-pre-wrap rounded-xl bg-primary/[0.05] p-4">
                  {result.text}
                </p>
              )}
            </div>
          )}
        </div>
        <DialogFooter>
          <Button variant="outline" onClick={onClose}>
            {t('common.cancel')}
          </Button>
          <Button onClick={run} disabled={!prompt.trim()} loading={busy}>
            {!busy && <Play />}
            {t('routing.run')}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
