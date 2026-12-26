'use client';

import { memo, useEffect, useRef, useState } from 'react';
import {
  AudioLines,
  BrushCleaning,
  Hand,
  Mic,
  MicOff,
  Phone,
  PhoneOff,
  Send,
  SlidersHorizontal,
  Volume2,
} from 'lucide-react';

import { Button } from '@/components/ui/button';
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover';
import { Textarea } from '@/components/ui/textarea';
import { useI18n } from '@/contexts/i18n-context';
import { modelInstanceUrl } from '@/lib/model-instance-url';
import { cn, getApiUrl } from '@/lib/utils';
import { ChatBubble } from '../components/chat-bubble';
import { DuplexChat, type DuplexMessage } from '../duplex-chat';
import { DuplexSession, type DuplexCapabilities, type Microphones } from '../duplex-session';

const empty = {
  input: 0,
  elapsed: 0,
  interval: 0,
  processed: 0,
  output: 0,
  peak: 0,
  rms: 0,
  quiet: false,
  playing: false,
  queued: 0,
  underruns: 0,
};

const Message = memo(function Message({ item }: { item: DuplexMessage }) {
  const { t } = useI18n();
  return (
    <ChatBubble role={item.role}>
      {item.text && <div className="whitespace-pre-wrap px-1.5 leading-relaxed">{item.text}</div>}
      {item.seconds > 0 && (
        <div
          className={cn(
            'flex min-h-5 items-center gap-2 px-1 text-xs tabular-nums',
            item.role === 'assistant' && 'text-muted-foreground',
            item.text && 'mt-1'
          )}
        >
          {item.levels ? (
            <>
              <Mic className="size-4" aria-label={t('runningModels.detail.duplexMic')} />
              <div aria-hidden className="flex h-6 min-w-0 items-center gap-0.5 overflow-hidden">
                {item.levels.map((level, i) => (
                  <span
                    key={i}
                    className="w-0.5 rounded-full bg-current"
                    style={{ height: 3 + Math.min(21, Math.sqrt(level) * 32) }}
                  />
                ))}
              </div>
            </>
          ) : (
            <Volume2 className="size-3.5" />
          )}
          {item.seconds.toFixed(1)} s
        </div>
      )}
    </ChatBubble>
  );
});

export function DuplexPanel({ modelUid, modelName }: { modelUid: string; modelName: string }) {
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
  const prefix = requestReply ? t('runningModels.detail.duplexPrefix') : '';
  const compose = (raw: string) => {
    const text = raw.trim();
    return text.startsWith(prefix) ? text : prefix + text;
  };
  const [messages, setMessages] = useState<DuplexMessage[]>([]);
  const [chat] = useState(() => new DuplexChat(setMessages));
  const [error, setError] = useState('');
  const [interrupting, setInterrupting] = useState(false);
  const output = useRef<HTMLDivElement>(null);
  const follow = useRef(true);
  const canType = caps?.input.includes('text');
  const canSend = !!draft.trim() && compose(draft).length <= 2048;
  const settings = t('runningModels.detail.duplexSettings');
  const micLabel = caps && mics?.devices.find((d) => d.deviceId === mics.selected)?.label;
  const waiting = messages.at(-1)?.role === 'user';
  const status = caps
    ? t(
        muted
          ? 'runningModels.detail.duplexMuted'
          : stats.playing
            ? 'runningModels.detail.duplexSpeaking'
            : waiting
              ? 'runningModels.detail.duplexWaiting'
              : 'runningModels.detail.duplexLive'
      )
    : t(active ? 'runningModels.detail.duplexConnecting' : 'runningModels.detail.duplexReady');
  const time = [Math.floor(stats.elapsed / 60), Math.floor(stats.elapsed % 60)]
    .map((n) => String(n).padStart(2, '0'))
    .join(':');

  const send = (raw: string) => {
    const value = compose(raw);
    if (!current.current?.sendText(value)) {
      setError(t('runningModels.detail.duplexSendError'));
      return;
    }
    setError('');
    follow.current = true;
    chat.send(value);
    setDraft('');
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
    const stop = () => current.current?.close();
    window.addEventListener('pagehide', stop);
    return () => {
      window.removeEventListener('pagehide', stop);
      stop();
    };
  }, []);
  useEffect(() => {
    const element = output.current;
    if (element && follow.current) element.scrollTop = element.scrollHeight;
  }, [messages]);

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
    setMics(undefined);
    setSwitching(false);
    setStats(empty);
    setMuted(false);
    setInterrupting(false);
    try {
      const session = new DuplexSession({
        ready: (capabilities) => {
          follow.current = true;
          chat.clear();
          setCaps(capabilities);
        },
        reply: (text, seconds) => chat.append(text, seconds),
        endReply: () => chat.endReply(),
        activity: (stats) => {
          if (stats.input > 0) chat.microphone(stats.rms, stats.interval);
          setStats(stats);
        },
        microphones: setMics,
        interrupted: () => setInterrupting(false),
        inputRejected: () => setError(t('runningModels.detail.duplexInputRejected')),
        closed: (reason) => {
          current.current = null;
          setActive(false);
          setStats((prev) => ({ ...prev, playing: false, queued: 0 }));
          setCaps(undefined);
          if (reason === 'tools_required') setError(t('runningModels.detail.duplexToolsRequired'));
          else if (reason) setError(t('runningModels.detail.duplexError') + ' (' + reason + ')');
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
    <section
      aria-label={t('launchModel.full_duplex')}
      className="flex h-[calc(100dvh-216px)] min-h-96 flex-col overflow-hidden rounded-xl border bg-card text-sm shadow-sm"
    >
      <div className="flex items-center justify-between gap-2 border-b px-4 py-2">
        <div className="flex min-w-0 items-center gap-2">
          <AudioLines className="size-4 shrink-0 text-primary" />
          <span className="truncate font-medium">{modelName}</span>
          <span className="hidden shrink-0 rounded-md bg-muted px-2 py-1 text-xs text-muted-foreground sm:inline">
            {t('launchModel.full_duplex')}
          </span>
        </div>
        <div className="flex items-center gap-1 text-muted-foreground">
          {!active && messages.length > 0 && (
            <span className="text-xs tabular-nums">
              {t('runningModels.detail.duplexEnded')} · {time}
            </span>
          )}
          {!active && messages.length > 0 && (
            <Button
              variant="ghost"
              size="icon"
              className="size-8 rounded-full"
              aria-label={t('runningModels.detail.duplexClear')}
              title={t('runningModels.detail.duplexClear')}
              onClick={() => chat.clear()}
            >
              <BrushCleaning className="rotate-45" />
            </Button>
          )}
          <Popover>
            <PopoverTrigger asChild>
              <Button
                aria-label={settings}
                title={micLabel || settings}
                variant="ghost"
                size="sm"
                className="rounded-full"
              >
                {micLabel && (
                  <>
                    {muted ? <MicOff /> : <Mic />}
                    <span className="max-w-[29vw] truncate sm:max-w-60">{micLabel}</span>
                  </>
                )}
                <SlidersHorizontal />
              </Button>
            </PopoverTrigger>
            <PopoverContent
              align="end"
              className="max-h-[75dvh] w-80 max-w-[90vw] space-y-4 overflow-auto text-sm"
            >
              <h3 className="font-semibold">{settings}</h3>
              {caps && mics && (
                <label className="grid gap-2">
                  {t('runningModels.detail.duplexMic')}
                  <select
                    className="h-9 w-full min-w-0 truncate rounded-md border bg-background px-2"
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
              {canType && (
                <div className="space-y-2">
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
                  <p className="text-xs text-muted-foreground">
                    {t('runningModels.detail.duplexTip')}
                  </p>
                </div>
              )}
              <p className="text-xs leading-relaxed text-muted-foreground">
                {t('runningModels.detail.duplexHint')}
              </p>
              <div className="space-y-2 border-t pt-3 text-xs tabular-nums text-muted-foreground">
                {caps && (
                  <div className="flex justify-between">
                    <span>
                      {caps.unit_ms} ms · {caps.output_audio_rate / 1000} kHz
                    </span>
                    <span>{stats.peak ? Math.round(20 * Math.log10(stats.peak)) : '−∞'} dBFS</span>
                  </div>
                )}
                {[
                  [t('runningModels.detail.duplexInput'), stats.input.toFixed(1) + ' s'],
                  [t('runningModels.detail.duplexProcessed'), stats.processed.toFixed(1) + ' s'],
                  [t('runningModels.detail.duplexOutput'), stats.output.toFixed(1) + ' s'],
                  [t('runningModels.detail.duplexBuffer'), Math.round(stats.queued * 1000) + ' ms'],
                  [t('runningModels.detail.duplexGaps'), stats.underruns],
                ].map(([key, value]) => (
                  <div className="flex justify-between" key={key}>
                    <span>{key}</span>
                    <span>{value}</span>
                  </div>
                ))}
              </div>
            </PopoverContent>
          </Popover>
        </div>
      </div>
      <div
        ref={output}
        onScroll={(e) => {
          const el = e.currentTarget;
          follow.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
        }}
        className="min-h-0 flex-1 overflow-y-auto bg-background/40 px-3 py-4 sm:px-6 sm:py-6"
      >
        {!messages.length ? (
          <div className="flex h-full flex-col items-center justify-center gap-3 text-center">
            <div className="flex size-14 items-center justify-center rounded-full bg-primary/10 text-primary">
              <AudioLines className={cn('size-7', caps && !muted && 'motion-safe:animate-pulse')} />
            </div>
            <h2 className="text-lg font-medium">
              {active ? status : t('runningModels.detail.duplexTitle')}
            </h2>
            <p className="max-w-md text-sm leading-relaxed text-muted-foreground">
              {t('runningModels.detail.duplexIntro')}
            </p>
            {canType && (
              <Button
                size="sm"
                variant="outline"
                className="rounded-full"
                onClick={() => send(t('runningModels.detail.duplexExample'))}
              >
                {t('runningModels.detail.duplexExample')}
              </Button>
            )}
          </div>
        ) : (
          <div role="log" className="mx-auto flex w-full max-w-4xl flex-col gap-4">
            {messages.map((item) => (
              <Message key={item.id} item={item} />
            ))}
          </div>
        )}
      </div>
      <div className="border-t bg-card px-3 py-3 sm:px-5">
        {error && (
          <p role="alert" className="mb-3 break-words text-center text-destructive">
            {error}
          </p>
        )}
        {caps && !muted && stats.quiet && !messages.length && (
          <p role="status" className="mb-3 text-center text-xs text-amber-700 dark:text-amber-400">
            {t('runningModels.detail.duplexQuiet')}
          </p>
        )}
        {canType && (
          <form
            className="mb-3 flex items-end gap-2 rounded-xl bg-muted/60 p-2"
            onSubmit={(event) => {
              event.preventDefault();
              if (canSend) send(draft);
            }}
          >
            <Textarea
              className="min-h-9 flex-1 border-0 px-2 text-sm shadow-none focus-visible:ring-0"
              rows={1}
              maxLength={2048 - prefix.length}
              placeholder={t('runningModels.detail.duplexText')}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (
                  e.key === 'Enter' &&
                  !e.shiftKey &&
                  !e.nativeEvent.isComposing &&
                  e.keyCode !== 229
                ) {
                  e.preventDefault();
                  e.currentTarget.form?.requestSubmit();
                }
              }}
            />
            <Button
              type="submit"
              size="icon"
              className="rounded-full"
              aria-label={t('runningModels.detail.duplexSend')}
              disabled={!canSend}
            >
              <Send />
            </Button>
          </form>
        )}
        {!active ? (
          <div className="flex justify-center">
            <Button className="rounded-full" size="lg" onClick={connect}>
              <Phone />
              {t('runningModels.detail.duplexStart')}
            </Button>
          </div>
        ) : (
          <div className="flex flex-wrap items-center justify-center gap-3 sm:justify-between">
            <div role="status" className="flex items-center gap-2 text-xs text-muted-foreground">
              <span
                className={cn(
                  'size-2 rounded-full',
                  caps && !muted ? 'bg-emerald-500' : 'bg-amber-500'
                )}
              />
              <span>{status}</span>
              <span className="tabular-nums">{time}</span>
              {caps && !muted && (
                <div aria-hidden className="flex h-5 items-center gap-0.5">
                  {[0.45, 0.8, 1, 0.75, 0.5].map((n) => (
                    <span
                      key={n}
                      className="w-0.5 rounded-full bg-emerald-500 transition-[height]"
                      style={{ height: 3 + n * Math.min(17, Math.sqrt(stats.peak) * 30) }}
                    />
                  ))}
                </div>
              )}
            </div>
            <div className="flex flex-wrap items-center justify-center gap-2">
              {caps && (
                <Button
                  className="rounded-full"
                  variant={muted ? 'secondary' : 'outline'}
                  aria-pressed={muted}
                  aria-label={t(
                    muted ? 'runningModels.detail.duplexUnmute' : 'runningModels.detail.duplexMute'
                  )}
                  onClick={() => {
                    if (current.current) current.current.muted = !muted;
                    setMuted(!muted);
                  }}
                >
                  {muted ? <MicOff /> : <Mic />}
                  <span className="hidden sm:inline">
                    {t(
                      muted
                        ? 'runningModels.detail.duplexUnmute'
                        : 'runningModels.detail.duplexMute'
                    )}
                  </span>
                </Button>
              )}
              {caps?.interrupt && (
                <Button
                  className="rounded-full max-sm:px-2"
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
              <Button
                className="rounded-full max-sm:px-2"
                onClick={() => current.current?.close()}
                variant="destructive"
              >
                <PhoneOff />
                {t('runningModels.detail.duplexStop')}
              </Button>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
