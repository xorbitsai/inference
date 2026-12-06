'use client';

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useId,
  useRef,
  useState,
  useSyncExternalStore,
  type ReactNode,
  type RefObject,
} from 'react';
import { Loader2, Sparkles, X } from 'lucide-react';
import { isAxiosError } from 'axios';
import { Button } from '@/components/ui/button';
import { ASSISTANT_SETTINGS_CHANGED_EVENT } from '@/constants';
import { useI18n } from '@/contexts/i18n-context';
import request, { refreshAccessTokenIfExpiring } from '@/lib/request';
import { cn } from '@/lib/utils';

interface LauncherState {
  panelId: string;
  open: boolean;
  triggerRef: RefObject<HTMLButtonElement | null>;
  toggle: () => void;
}

const AssistantLauncherContext = createContext<LauncherState | null>(null);
// Match the xl breakpoint that puts the panel back into the console layout.
const compactQuery = '(width < 80rem)';
// Access tokens can have a lifetime as short as one minute.
const sessionRenewalInterval = 30_000;
const sessionRefreshHorizon = 120_000;

function subscribeToCompactMode(notify: () => void) {
  const query = window.matchMedia(compactQuery);
  query.addEventListener('change', notify);
  return () => query.removeEventListener('change', notify);
}

function getCompactMode() {
  return window.matchMedia(compactQuery).matches;
}

export function useAssistantAvailable() {
  return useContext(AssistantLauncherContext) !== null;
}

export function AssistantLauncher() {
  const launcher = useContext(AssistantLauncherContext);
  const { t } = useI18n();
  if (!launcher) return null;

  const label = t(launcher.open ? 'assistant.close' : 'assistant.ask');
  return (
    <Button
      ref={launcher.triggerRef}
      className="h-10 w-10 rounded-full bg-[#116B63] font-semibold text-white hover:bg-[#0D5953] aria-expanded:bg-[#0B4C47] dark:bg-teal-300 dark:text-teal-950 dark:hover:bg-teal-200 dark:aria-expanded:bg-teal-100 [@container_assistant-header_(min-width:20rem)]:w-auto"
      aria-label={label}
      aria-expanded={launcher.open}
      aria-controls={launcher.open ? launcher.panelId : undefined}
      onClick={launcher.toggle}
    >
      <Sparkles aria-hidden="true" />
      <span className="hidden [@container_assistant-header_(min-width:20rem)]:inline">{label}</span>
    </Button>
  );
}

export function AssistantWidget({
  eligible,
  children,
}: {
  eligible: boolean;
  children: ReactNode;
}) {
  const { t } = useI18n();
  const panelId = useId();
  const compact = useSyncExternalStore(subscribeToCompactMode, getCompactMode, () => false);
  const [enabled, setEnabled] = useState(false);
  const [open, setOpen] = useState(false);
  const [widget, setWidget] = useState<{ url: URL; sessionId?: string }>();
  const [expanded, setExpanded] = useState(false);
  const [chromeReady, setChromeReady] = useState(false);
  const [error, setError] = useState(false);
  const [sessionExpired, setSessionExpired] = useState(false);
  const sessionRequest = useRef<AbortController | null>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const panelRef = useRef<HTMLElement>(null);
  const frameRef = useRef<HTMLIFrameElement>(null);
  const available = eligible && enabled;
  const visible = available && open;
  const widgetUrl = widget?.url;
  const sessionId = widget?.sessionId;

  const resetWidget = useCallback(() => {
    sessionRequest.current?.abort();
    sessionRequest.current = null;
    setOpen(false);
    setWidget(undefined);
    setExpanded(false);
    setChromeReady(false);
    setError(false);
    setSessionExpired(false);
  }, []);

  useEffect(() => {
    if (!eligible) {
      setEnabled(false);
      resetWidget();
      return;
    }

    let availabilityRequest: AbortController | undefined;
    let retry: ReturnType<typeof setTimeout> | undefined;
    async function checkAvailability() {
      availabilityRequest?.abort();
      clearTimeout(retry);
      const current = new AbortController();
      availabilityRequest = current;
      try {
        const status = await request.get<{ enabled: boolean; initializing?: boolean }>(
          '/v1/assistant',
          { signal: current.signal, suppressGlobalError: true }
        );
        if (current.signal.aborted) return;
        setEnabled(status.enabled);
        if (!status.enabled) resetWidget();
        if (status.initializing) retry = setTimeout(checkAvailability, 2000);
      } catch {
        // Older servers can serve this static bundle without the assistant API.
      }
    }
    void checkAvailability();
    window.addEventListener(ASSISTANT_SETTINGS_CHANGED_EVENT, checkAvailability);
    window.addEventListener('focus', checkAvailability);
    return () => {
      availabilityRequest?.abort();
      clearTimeout(retry);
      window.removeEventListener(ASSISTANT_SETTINGS_CHANGED_EVENT, checkAvailability);
      window.removeEventListener('focus', checkAvailability);
      sessionRequest.current?.abort();
      sessionRequest.current = null;
    };
  }, [eligible, resetWidget]);

  async function openWidget() {
    if (sessionRequest.current) return;
    const controller = new AbortController();
    sessionRequest.current = controller;
    setOpen(true);
    setError(false);
    try {
      // Keep delegated access usable through the first scheduled renewal.
      await refreshAccessTokenIfExpiring(sessionRefreshHorizon).catch(() => undefined);
      if (controller.signal.aborted) return;
      const { widget_url, session_id } = await request.post<{
        widget_url: string;
        session_id?: string;
      }>('/v1/assistant/session', {}, { signal: controller.signal, suppressGlobalError: true });
      const url = new URL(widget_url);
      if (url.protocol !== 'http:' && url.protocol !== 'https:')
        throw new Error('Invalid iframe URL');
      url.searchParams.set('process_view', 'tools');
      if (!controller.signal.aborted) setWidget({ url, sessionId: session_id });
    } catch {
      if (!controller.signal.aborted) setError(true);
    } finally {
      if (sessionRequest.current === controller) sessionRequest.current = null;
    }
  }

  const closeWidget = useCallback(() => {
    resetWidget();
    requestAnimationFrame(() => triggerRef.current?.focus());
  }, [resetWidget]);

  useEffect(() => {
    if (!visible || !sessionId) return;
    const controller = new AbortController();
    let renewing = false;
    async function renew() {
      // Assistant turns can continue on the server after the tab is hidden.
      if (renewing) return;
      renewing = true;
      try {
        // A tool call must not have to wait for the next renewal after JWT expiry.
        await refreshAccessTokenIfExpiring(sessionRefreshHorizon).catch(() => undefined);
        if (controller.signal.aborted) return;
        await request.post(
          '/v1/assistant/session/renew',
          { session_id: sessionId },
          { signal: controller.signal, suppressGlobalError: true }
        );
        if (!controller.signal.aborted) setSessionExpired(false);
      } catch (error) {
        if (
          !controller.signal.aborted &&
          isAxiosError(error) &&
          [401, 403, 404].includes(error.response?.status ?? 0)
        ) {
          setSessionExpired(true);
        }
      } finally {
        renewing = false;
      }
    }
    const timer = window.setInterval(renew, sessionRenewalInterval);
    window.addEventListener('focus', renew);
    document.addEventListener('visibilitychange', renew);
    void renew();
    return () => {
      controller.abort();
      window.clearInterval(timer);
      window.removeEventListener('focus', renew);
      document.removeEventListener('visibilitychange', renew);
    };
  }, [visible, sessionId]);

  useEffect(() => {
    if (visible) panelRef.current?.focus();
  }, [visible]);

  useEffect(() => {
    if (!visible) return;
    function onKeyDown(event: KeyboardEvent) {
      if (
        event.key === 'Escape' &&
        !event.defaultPrevented &&
        (compact || panelRef.current?.contains(document.activeElement))
      ) {
        closeWidget();
      }
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [visible, compact, closeWidget]);

  useEffect(() => {
    if (!visible || !widgetUrl) return;
    const origin = widgetUrl.origin;
    const reportSize = (value: boolean) =>
      frameRef.current?.contentWindow?.postMessage(
        { xagent: true, v: 1, type: 'widget_expand_state', expanded: value },
        origin
      );

    function onWidgetMessage(event: MessageEvent) {
      const frameWindow = frameRef.current?.contentWindow;
      if (!frameWindow || event.source !== frameWindow || event.origin !== origin) return;
      const data = event.data;
      if (!data || data.xagent !== true || data.v !== 1) return;

      switch (data.type) {
        case 'widget_chrome_ready':
          setChromeReady(true);
          frameWindow.postMessage({ xagent: true, v: 1, type: 'widget_close_ends_chat' }, origin);
          reportSize(expanded && !compact);
          break;
        case 'widget_chrome_not_ready':
          setChromeReady(false);
          break;
        case 'widget_close':
          closeWidget();
          break;
        case 'widget_escape':
          if (compact) closeWidget();
          break;
        case 'widget_expand':
        case 'widget_collapse': {
          const next = data.type === 'widget_expand' && !compact;
          setExpanded(next);
          reportSize(next);
          break;
        }
      }
    }

    reportSize(expanded && !compact);
    window.addEventListener('message', onWidgetMessage);
    return () => window.removeEventListener('message', onWidgetMessage);
  }, [visible, widgetUrl, expanded, compact, closeWidget]);

  const title = t('assistant.title');
  return (
    <AssistantLauncherContext.Provider
      value={
        available ? { panelId, open, triggerRef, toggle: open ? closeWidget : openWidget } : null
      }
    >
      <div className="contents" inert={visible && compact}>
        {children}
      </div>
      {visible && (
        <aside
          ref={panelRef}
          id={panelId}
          role={compact ? 'dialog' : undefined}
          aria-modal={compact || undefined}
          aria-label={title}
          tabIndex={-1}
          className={cn(
            'fixed inset-0 z-50 flex min-h-0 w-full flex-col bg-background outline-none xl:static xl:z-auto xl:shrink-0 xl:border-l xl:border-border',
            expanded ? 'xl:w-[min(40rem,40vw)]' : 'xl:w-[25rem] 2xl:w-[27.5rem]'
          )}
        >
          {sessionExpired && (
            <div className="flex shrink-0 flex-wrap items-center gap-2 border-b border-border p-3 text-sm">
              <p role="status" className="flex-1 text-muted-foreground">
                {t('assistant.sessionExpired')}
              </p>
              <Button
                variant="outline"
                size="sm"
                onClick={() => {
                  setWidget(undefined);
                  setChromeReady(false);
                  setSessionExpired(false);
                  void openWidget();
                }}
              >
                {t('assistant.reconnect')}
              </Button>
            </div>
          )}
          {!chromeReady && (
            <div className="flex shrink-0 justify-end border-b border-border p-2">
              <Button
                variant="ghost"
                size="icon"
                aria-label={t('assistant.close')}
                onClick={closeWidget}
              >
                <X aria-hidden="true" />
              </Button>
            </div>
          )}
          {widgetUrl ? (
            <iframe
              ref={frameRef}
              className="min-h-0 w-full flex-1 border-0 bg-background"
              title={title}
              src={widgetUrl.href}
              referrerPolicy="no-referrer"
            />
          ) : (
            <div className="flex flex-1 items-center justify-center p-6 text-center text-sm text-muted-foreground">
              {error ? (
                <div className="space-y-3">
                  <p role="alert">{t('assistant.unavailable')}</p>
                  <Button variant="outline" onClick={() => void openWidget()}>
                    {t('assistant.open')}
                  </Button>
                </div>
              ) : (
                <div role="status" aria-label={title}>
                  <Loader2 className="size-5 animate-spin" aria-hidden="true" />
                </div>
              )}
            </div>
          )}
        </aside>
      )}
    </AssistantLauncherContext.Provider>
  );
}
