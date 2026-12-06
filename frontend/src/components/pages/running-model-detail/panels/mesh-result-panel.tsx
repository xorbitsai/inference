'use client';

import {
  createElement,
  type PointerEvent,
  type ReactNode,
  useEffect,
  useRef,
  useState,
} from 'react';
import { ChevronDown, Download, Loader2 } from 'lucide-react';
import { toast } from 'sonner';

import { Button } from '@/components/ui/button';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import { useI18n } from '@/contexts/i18n-context';

import type { MeshDownloadFormat } from './mesh-export';

const DOWNLOAD_FORMATS = ['glb', 'obj', 'fbx', 'stl'] as const;

function MeshPreview({ url }: { url: string }) {
  const { t } = useI18n();
  const [status, setStatus] = useState<
    'loading-viewer' | 'loading-model' | 'ready' | 'unavailable'
  >('loading-viewer');

  useEffect(() => {
    let active = true;

    async function loadViewer() {
      try {
        if (!window.customElements.get('model-viewer')) {
          const context = document.createElement('canvas').getContext('webgl2');
          if (!context) {
            setStatus('unavailable');
            return;
          }
          context.getExtension('WEBGL_lose_context')?.loseContext();
          await import('@google/model-viewer');
        }
        if (active) setStatus('loading-model');
      } catch {
        if (active) setStatus('unavailable');
      }
    }

    void loadViewer();
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="relative min-h-64 flex-1 overflow-hidden rounded-xl border bg-slate-800 sm:min-h-80">
      {status !== 'ready' && (
        <p
          role="status"
          className="pointer-events-none absolute inset-0 z-10 grid place-items-center p-4 text-center text-sm text-slate-100"
        >
          {t(
            status === 'unavailable'
              ? 'runningModels.detail.meshPreviewUnavailable'
              : 'runningModels.detail.meshPreviewLoading'
          )}
        </p>
      )}
      {(status === 'loading-model' || status === 'ready') &&
        createElement('model-viewer', {
          onload: () => setStatus('ready'),
          onerror: () => setStatus('unavailable'),
          src: url,
          alt: t('runningModels.detail.meshPreview'),
          className: 'absolute inset-0 size-full',
          'camera-controls': true,
          exposure: 0.65,
          'touch-action': 'pan-y',
        })}
    </div>
  );
}

function clickDownload(url: string, filename: string) {
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.hidden = true;
  try {
    document.body.append(link);
    link.click();
  } finally {
    link.remove();
  }
}

function MeshDownloadActions({ blob, url }: { blob: Blob; url: string }) {
  const { t } = useI18n();
  const controls = useRef<HTMLDivElement>(null);
  const menu = useRef<HTMLDivElement>(null);
  const openedOnHover = useRef(false);
  const hoverCloseTimer = useRef(0);
  const busy = useRef(false);
  const [open, setOpen] = useState(false);
  const [exporting, setExporting] = useState(false);

  useEffect(() => () => window.clearTimeout(hoverCloseTimer.current), []);

  function cancelHoverClose() {
    window.clearTimeout(hoverCloseTimer.current);
  }

  function handleOpenChange(next: boolean) {
    cancelHoverClose();
    if (next) openedOnHover.current = false;
    setOpen(next);
  }

  function handleHoverOpen(event: PointerEvent) {
    if (event.pointerType !== 'mouse') return;
    cancelHoverClose();
    if (!open) {
      openedOnHover.current = true;
      setOpen(true);
    }
  }

  function handleHoverLeave(event: PointerEvent) {
    if (event.pointerType !== 'mouse' || !openedOnHover.current) return;
    cancelHoverClose();
    hoverCloseTimer.current = window.setTimeout(() => setOpen(false), 200);
  }

  function preventHoverFocus(event: PointerEvent) {
    if (openedOnHover.current && event.pointerType === 'mouse') event.preventDefault();
  }

  // Radix forwards this FocusScope hook on non-modal content but omits it from the public type.
  const hoverAutoFocus = {
    onOpenAutoFocus(event: Event) {
      if (openedOnHover.current) event.preventDefault();
    },
  };

  async function download(format: MeshDownloadFormat) {
    if (busy.current) return;
    busy.current = true;
    setExporting(true);

    try {
      const { exportMesh } = await import('./mesh-export');
      if (!controls.current) return;
      const result = await exportMesh(blob, format);
      if (!controls.current) return;

      const downloadUrl = URL.createObjectURL(result.blob);
      try {
        clickDownload(downloadUrl, result.filename);
      } finally {
        // Let the browser acquire the URL before releasing the export.
        window.setTimeout(() => URL.revokeObjectURL(downloadUrl), 1000);
      }
    } catch {
      if (controls.current) {
        toast.error(t('runningModels.detail.meshDownloadFailed', { format: format.toUpperCase() }));
      }
    } finally {
      busy.current = false;
      if (controls.current) setExporting(false);
    }
  }

  return (
    <div ref={controls} className="shrink-0">
      <DropdownMenu modal={false} open={open} onOpenChange={handleOpenChange}>
        <DropdownMenuTrigger asChild>
          <Button
            variant="outline"
            size="sm"
            className="px-4 has-[>svg]:px-4"
            aria-busy={exporting}
            onPointerEnter={handleHoverOpen}
            onPointerLeave={handleHoverLeave}
            onPointerDown={(event) => {
              if (open && event.button === 0 && !event.ctrlKey) preventHoverFocus(event);
            }}
            onKeyDown={(event) => {
              if (
                !open ||
                !openedOnHover.current ||
                !['Enter', ' ', 'ArrowDown'].includes(event.key)
              ) {
                return;
              }
              event.preventDefault();
              cancelHoverClose();
              openedOnHover.current = false;
              menu.current?.focus({ preventScroll: true });
            }}
          >
            {exporting ? (
              <Loader2 className="size-4 animate-spin" aria-hidden="true" />
            ) : (
              <Download className="size-4" aria-hidden="true" />
            )}
            {t('runningModels.detail.downloadMesh')}
            <ChevronDown className="size-3.5" aria-hidden="true" />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent
          ref={menu}
          align="end"
          className="data-[state=closed]:!animate-none"
          onPointerEnter={cancelHoverClose}
          onPointerLeave={handleHoverLeave}
          {...hoverAutoFocus}
          onCloseAutoFocus={(event) => {
            if (openedOnHover.current || menu.current) event.preventDefault();
          }}
        >
          {DOWNLOAD_FORMATS.map((format) => (
            <DropdownMenuItem
              key={format}
              className="hover:bg-accent hover:text-accent-foreground"
              disabled={exporting && format !== 'glb'}
              onPointerMove={preventHoverFocus}
              onPointerLeave={preventHoverFocus}
              onSelect={() => {
                if (format === 'glb') clickDownload(url, 'mesh.glb');
                else void download(format);
              }}
            >
              {format.toUpperCase()}
            </DropdownMenuItem>
          ))}
        </DropdownMenuContent>
      </DropdownMenu>
      {exporting && (
        <span role="status" className="sr-only">
          {t('runningModels.detail.meshDownloadPreparing')}
        </span>
      )}
    </div>
  );
}

export function MeshResultPanel({
  blob,
  renderHeader,
}: {
  blob: Blob;
  renderHeader: (action?: ReactNode) => ReactNode;
}) {
  const [asset, setAsset] = useState<{ blob: Blob; url: string }>();

  useEffect(() => {
    const url = URL.createObjectURL(blob);
    setAsset({ blob, url });
    return () => URL.revokeObjectURL(url);
  }, [blob]);

  const url = asset?.blob === blob ? asset.url : undefined;

  return (
    <>
      {renderHeader(url && <MeshDownloadActions key={url} blob={blob} url={url} />)}
      <div className="flex min-h-0 flex-1 flex-col p-4">
        {url && <MeshPreview key={url} url={url} />}
      </div>
    </>
  );
}
