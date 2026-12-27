import { Copy } from 'lucide-react';

import { Button } from '@/components/ui/button';
import { JSONSyntaxHighlighter } from '@/components/ui/json-syntax-highlighter';
import { useI18n } from '@/contexts/i18n-context';
import { modelInstanceUrl } from '@/lib/model-instance-url';
import { copyToClipboard, getApiUrl } from '@/lib/utils';

const sessionStart = {
  event: 'session.start',
  protocol_version: 1,
  input: { audio: { encoding: 'pcm_s16le', sample_rate: 16000, channels: 1 } },
};

export function RealtimeSessionGuide({ modelUid, duplex }: { modelUid: string; duplex: boolean }) {
  const start = duplex
    ? { ...sessionStart, task: 'full_duplex' }
    : {
        ...sessionStart,
        task: 'audio.transcription',
        parameters: { language: 'auto', hotwords: [] },
      };
  const { t } = useI18n();
  const endpoint = new URL(
    getApiUrl() + modelInstanceUrl(modelUid, '/realtime'),
    typeof window === 'undefined' ? undefined : window.location.origin
  );
  endpoint.protocol = endpoint.protocol === 'https:' ? 'wss:' : 'ws:';

  return (
    <section className="space-y-4 rounded-xl border bg-card p-5 text-sm">
      <h2 className="text-lg font-semibold">
        {t(duplex ? 'launchModel.full_duplex' : 'launchModel.audio2text_streaming_only')}
      </h2>
      <div className="flex items-center gap-2 rounded-lg bg-muted px-4 py-2">
        <code className="flex-1 break-all">{endpoint.href}</code>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          aria-label={t('runningModels.detail.copyWebSocketUrl')}
          onClick={() => copyToClipboard(endpoint.href)}
        >
          <Copy />
        </Button>
      </div>
      <p>{t('runningModels.detail.realtimeConnect')}</p>
      <JSONSyntaxHighlighter data={start} />
      <p>
        {t(duplex ? 'runningModels.detail.realtimeDuplex' : 'runningModels.detail.realtimeAudio')}
      </p>
    </section>
  );
}
