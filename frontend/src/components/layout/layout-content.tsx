'use client';

import { usePathname } from 'next/navigation';
import { cn } from '@/lib/utils';
import { GenerationProvider } from './generation-tasks';
import { AssistantWidget } from '@/components/layout/assistant-widget';
import { Sidebar } from '@/components/layout/sidebar';
import { HIDE_SIDEBAR_PATHS } from '@/constants';
import { AppHeader } from './app-header';
import { useMenuAuth } from '@/hooks/use-menu-auth';
import { useI18n } from '@/contexts/i18n-context';
import { useGlobal } from '@/contexts/global-context';
import { Loader2 } from 'lucide-react';
interface LayoutContentProps {
  children: React.ReactNode;
}

export function LayoutContent({ children }: LayoutContentProps) {
  const pathname = usePathname();
  const hiddenSidebar = HIDE_SIDEBAR_PATHS.includes(pathname);
  const auth = useMenuAuth();
  const { t } = useI18n();
  const { globalReady } = useGlobal();
  const ready = globalReady && auth.permissionsReady;
  const allowed = ready && auth.hasPageAccess(pathname);
  const content = (
    <>
      <AppHeader />
      <main
        className={cn(
          'flex min-w-0 flex-1 flex-col overflow-x-hidden overflow-y-auto bg-background',
          pathname.startsWith('/running-model/') ? 'p-3 md:p-8' : 'p-4 sm:p-8'
        )}
      >
        {!ready ? (
          <div
            role="status"
            aria-busy="true"
            className="flex min-h-[60vh] items-center justify-center"
          >
            <Loader2 className="size-8 animate-spin text-muted-foreground" />
          </div>
        ) : allowed ? (
          children
        ) : (
          <p role="status">{t('common.accessDenied')}</p>
        )}
      </main>
    </>
  );
  return (
    <div className="relative flex h-dvh overflow-hidden bg-background">
      <AssistantWidget eligible={!hiddenSidebar && ready && auth.hasModelsList}>
        {!hiddenSidebar && <Sidebar />}
        {hiddenSidebar ? (
          <main className="flex min-w-0 flex-1 flex-col overflow-y-auto bg-background">
            {children}
          </main>
        ) : (
          <div className="flex min-w-0 flex-1 flex-col">
            <GenerationProvider enabled={allowed && Boolean(auth.hasModelsRead)}>
              {content}
            </GenerationProvider>
          </div>
        )}
      </AssistantWidget>
    </div>
  );
}
