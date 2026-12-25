'use client';

import { useEffect, useRef, useState } from 'react';
import { AudioLines, Mic, MicOff, Send, Square, Hand } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { useI18n } from '@/contexts/i18n-context';
import { modelInstanceUrl } from '@/lib/model-instance-url';
import { getApiUrl } from '@/lib/utils';
import { DuplexSession, type DuplexCapabilities, type Microphones } from '../duplex-session';

const empty = { input: 0, processed: 0, output: 0, peak: 0, quiet: false };

export function DuplexPanel({ modelUid }: { modelUid: string }) {
  const { t } = useI18n();
  const current = useRef<DuplexSession | null>(null);
  const [active, setActive] = useState(false);
  const [caps, setCaps] = useState<DuplexCapabilities>();
  const [muted, setMuted] = useState(false);
  const [mics, setMics] = useState<Microphones>();
  const [switching, setSwitching] = useState(false);
  const [stats, setStats] = useState(empty);
  const [draft, setDraft] = useState('');
  const [requestReply, setRequestReply] = useState(true);
  const [lastSent, setLastSent] = useState('');
  const prefix = requestReply ? t('runningModels.detail.duplexPrefix') : '';
  const message = draft.trim().startsWith(prefix) ? draft.trim() : prefix + draft.trim();
  const [text, setText] = useState('');
  const [error, setError] = useState('');
  const [interrupting, setInterrupting] = useState(false);
  const output = useRef<HTMLDivElement>(null);

  const send = (value: string) => {
    if (!current.current?.sendText(value)) {
      setError(t('runningModels.detail.duplexSendError'));
      return false;
    }
    setLastSent(value);
    return true;
  };

  const selectMicrophone = async (deviceId: string) => {
    const session = current.current;
    if (!session || switching) return;
    setSwitching(true);
    setError('');
    try {
      await session.selectMicrophone(deviceId);
    } catch {
      if (current.current === session) setError(t('runningModels.detail.duplexMicError'));
    } finally {
      if (current.current === session) setSwitching(false);
    }
  };

  useEffect(() => {
    const stop = () => {
      current.current?.close();
    };
    window.addEventListener('pagehide', stop);
    return () => {
      window.removeEventListener('pagehide', stop);
      stop();
    };
  }, []);
  useEffect(() => {
    const element = output.current;
    if (element) element.scrollTop = element.scrollHeight;
  }, [text]);

  const connect = () => {
    if (current.current) return;
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia || !window.AudioContext) {
      setError(t('runningModels.detail.duplexSecure'));
      return;
    }
    const url = new URL(
      getApiUrl() + modelInstanceUrl(modelUid, '/realtime'),
      window.location.origin
    );
    url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
    setError('');
    setText('');
    setLastSent('');
    setMics(undefined);
    setSwitching(false);
    setStats(empty);
    setMuted(false);
    setInterrupting(false);
    try {
      const session = new DuplexSession({
        ready: setCaps,
        text: (chunk) => setText((previous) => (previous + chunk).slice(-16000)),
        activity: setStats,
        microphones: setMics,
        interrupted: () => setInterrupting(false),
        closed: (reason) => {
          current.current = null;
          setActive(false);
          setCaps(undefined);
          if (reason) setError(t('runningModels.detail.duplexError') + ' (' + reason + ')');
        },
      });
      current.current = session;
      setActive(true);
      void session.start(url.href);
    } catch (e) {
      setError(String(e));
    }
  };

  return (
    <section className="space-y-5 rounded-xl border bg-card p-5 text-sm">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="flex items-center gap-2 text-lg font-semibold">
          <AudioLines className="size-5 text-primary" />
          {t('launchModel.full_duplex')}
        </h2>
        <span role="status" className="flex items-center gap-2 text-muted-foreground">
          <span
            className={
              'size-2 rounded-full ' +
              (caps && !muted ? 'bg-emerald-500' : active ? 'bg-amber-500' : 'bg-muted-foreground')
            }
          />
          {caps
            ? t(muted ? 'runningModels.detail.duplexMuted' : 'runningModels.detail.duplexLive')
            : t(
                active
                  ? 'runningModels.detail.duplexConnecting'
                  : 'runningModels.detail.duplexReady'
              )}
        </span>
      </div>
      <p className="text-muted-foreground">{t('runningModels.detail.duplexHint')}</p>
      <div className="flex flex-wrap items-center gap-3">
        {!active ? (
          <Button onClick={connect}>
            <Mic />
            {t('runningModels.detail.duplexStart')}
          </Button>
        ) : (
          <Button onClick={() => current.current?.close()} variant="destructive">
            <Square />
            {t('runningModels.detail.duplexStop')}
          </Button>
        )}
        {caps && (
          <Button
            variant="outline"
            onClick={() => {
              if (current.current) current.current.muted = !muted;
              setMuted(!muted);
            }}
          >
            {muted ? <Mic /> : <MicOff />}
            {t(muted ? 'runningModels.detail.duplexUnmute' : 'runningModels.detail.duplexMute')}
          </Button>
        )}
        {caps?.interrupt && (
          <Button
            variant="outline"
            disabled={interrupting}
            onClick={() => {
              setInterrupting(true);
              current.current?.interrupt();
            }}
          >
            <Hand />
            {t('runningModels.detail.duplexInterrupt')}
          </Button>
        )}
        {caps && mics && (
          <label className="flex min-w-0 items-center gap-2">
            <span className="shrink-0">{t('runningModels.detail.duplexMic')}</span>
            <select
              className="h-9 min-w-0 max-w-xs truncate rounded-md border bg-background px-2"
              value={mics.selected}
              disabled={switching || mics.devices.length < 2}
              onChange={(event) => void selectMicrophone(event.target.value)}
            >
              {mics.devices.map(({ deviceId, label }, index) => (
                <option key={deviceId} value={deviceId}>
                  {label || t('runningModels.detail.duplexMic') + ' ' + (index + 1)}
                </option>
              ))}
            </select>
          </label>
        )}
        <div className="min-w-24 flex-1 rounded-full bg-muted">
          <div
            className="h-2 rounded-full bg-emerald-500 transition-[width]"
            style={{
              width: (caps && !muted ? Math.min(100, Math.sqrt(stats.peak) * 125) : 0) + '%',
            }}
          />
        </div>
        {caps && !muted && (
          <span className="w-20 text-right text-xs tabular-nums text-muted-foreground">
            {stats.peak ? Math.round(20 * Math.log10(stats.peak)) : '−∞'} dBFS
          </span>
        )}
      </div>
      {caps && !muted && stats.quiet && (
        <p role="status" className="text-amber-700 dark:text-amber-400">
          {t('runningModels.detail.duplexQuiet')}
        </p>
      )}
      {error && (
        <p role="alert" className="break-words text-destructive">
          {error}
        </p>
      )}
      <div className="flex flex-wrap items-center gap-4 text-xs tabular-nums text-muted-foreground">
        <span>
          {t('runningModels.detail.duplexInput')} {stats.input.toFixed(1)} s
        </span>
        <span>
          {t('runningModels.detail.duplexProcessed')} {stats.processed.toFixed(1)} s
        </span>
        <span>
          {t('runningModels.detail.duplexOutput')} {stats.output.toFixed(1)} s
        </span>
        {caps && (
          <span>
            {caps.unit_ms} ms · {caps.output_audio_rate / 1000} kHz
          </span>
        )}
      </div>
      {lastSent && (
        <p role="status" className="max-h-24 overflow-y-auto break-words">
          <span className="mr-2 font-medium text-primary">
            {t('runningModels.detail.duplexSent')}
          </span>
          {lastSent}
        </p>
      )}
      <div
        ref={output}
        className="max-h-64 min-h-24 overflow-y-auto whitespace-pre-wrap break-words rounded-lg bg-muted/50 p-4 leading-relaxed"
      >
        {text.trim() ? (
          text
        ) : (
          <span className="text-muted-foreground">
            {t('runningModels.detail.duplexTranscript')}
          </span>
        )}
      </div>
      {caps?.input.includes('text') && (
        <form
          className="space-y-3"
          onSubmit={(event) => {
            event.preventDefault();
            if (draft.trim() && message.length <= 2048 && send(message)) setDraft('');
          }}
        >
          <div className="flex items-center gap-2">
            <Input
              className="min-w-0"
              maxLength={2048 - prefix.length}
              placeholder={t('runningModels.detail.duplexText')}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
            />
            <Button type="submit" disabled={!draft.trim() || message.length > 2048}>
              <Send />
              {t('runningModels.detail.duplexSend')}
            </Button>
          </div>
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-muted-foreground">
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={requestReply}
                onChange={(event) => setRequestReply(event.target.checked)}
              />
              {t('runningModels.detail.duplexAddPrefix', {
                prefix: t('runningModels.detail.duplexPrefix').trim(),
              })}
            </label>
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => send(t('runningModels.detail.duplexExample'))}
            >
              <Send />
              {t('runningModels.detail.duplexExample')}
            </Button>
            <span className="text-xs">{t('runningModels.detail.duplexTip')}</span>
          </div>
        </form>
      )}
    </section>
  );
}
