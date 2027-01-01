'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { ChevronDown, ServerCog } from 'lucide-react';
import { useI18n } from '@/contexts/i18n-context';
import request from '@/lib/request';
import type {
  TokenizerAssetItem,
  TokenizerAssetListResponse,
  TokenRouterNode,
} from '@/types/services';
import { RouterNodeSection } from './router-node-section';
import { TokenizerAssetSection } from './tokenizer-asset-section';

interface Props {
  canOperate: boolean;
  canWrite: boolean;
  revision: number;
}

export function RouterResources({ canOperate, canWrite, revision }: Props) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const [nodes, setNodes] = useState<TokenRouterNode[]>([]);
  const [assets, setAssets] = useState<TokenizerAssetItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [failed, setFailed] = useState(false);
  const requestId = useRef(0);
  const refresh = useCallback(async () => {
    const id = ++requestId.current;
    const [nodeResult, assetResult] = await Promise.allSettled([
      request.get<TokenRouterNode[]>('/v1/token_router_nodes?include_offline=false', {
        suppressGlobalError: true,
      }),
      request.get<TokenizerAssetListResponse>('/v1/tokenizer_assets', {
        suppressGlobalError: true,
      }),
    ]);
    if (id !== requestId.current) return;
    if (nodeResult.status === 'fulfilled')
      setNodes(Array.isArray(nodeResult.value) ? nodeResult.value : []);
    if (assetResult.status === 'fulfilled')
      setAssets(Array.isArray(assetResult.value.items) ? assetResult.value.items : []);
    setFailed(nodeResult.status === 'rejected' || assetResult.status === 'rejected');
    setLoading(false);
  }, []);
  useEffect(() => {
    if (!open) return;
    void refresh();
    const timer = window.setInterval(() => void refresh(), 10000);
    return () => {
      window.clearInterval(timer);
      requestId.current += 1;
    };
  }, [open, refresh, revision]);
  return (
    <section className="min-w-0 rounded-xl border">
      <button
        type="button"
        className="flex w-full items-center gap-2 rounded-xl p-4 text-left text-sm font-medium hover:bg-muted/40"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        <ServerCog className="size-4 shrink-0 text-muted-foreground" />
        {t('modelServices.resources')}
        <ChevronDown
          className={`ml-auto size-4 shrink-0 transition-transform ${open ? 'rotate-180' : ''}`}
        />
      </button>
      {open && (
        <div className="min-w-0 space-y-6 border-t p-4">
          {failed && (
            <p role="status" className="text-sm text-muted-foreground">
              {t('runningModels.statusUnavailable')}
            </p>
          )}
          <RouterNodeSection
            nodes={nodes}
            initialLoading={loading}
            canOperate={canOperate}
            onChanged={refresh}
          />
          <TokenizerAssetSection
            assets={assets}
            nodes={nodes}
            initialLoading={loading}
            canWrite={canWrite}
            canOperate={canOperate}
            onChanged={refresh}
          />
        </div>
      )}
    </section>
  );
}
