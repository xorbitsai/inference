'use client';

import { usePathname } from 'next/navigation';
import { AssistantWidget } from '@/components/layout/assistant-widget';
import { GenerationProvider } from './generation-tasks';
import { Sidebar } from '@/components/layout/sidebar';
import { HIDE_SIDEBAR_PATHS } from '@/constants';
import { cn } from '@/lib/utils';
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
  return (
    <div className="relative flex h-dvh overflow-hidden bg-background">
      <AssistantWidget
        eligible={!hiddenSidebar && globalReady && auth.permissionsReady && auth.hasModelsList}
      >
        <GenerationProvider
          enabled={
            !hiddenSidebar &&
            globalReady &&
            auth.permissionsReady &&
            auth.hasModelsRead &&
            auth.hasPageAccess(pathname)
          }
        >
          {!hiddenSidebar && <Sidebar />}
          <main
            className={cn(
              'flex min-w-0 flex-1 flex-col overflow-hidden overflow-y-auto bg-background',
              hiddenSidebar ? '' : 'p-8'
            )}
          >
            {hiddenSidebar ? (
              children
            ) : !globalReady || !auth.permissionsReady ? (
              <div
                role="status"
                aria-busy="true"
                className="flex min-h-[60vh] items-center justify-center"
              >
                <Loader2 className="h-8 w-8 animate-spin text-muted-foreground" />
              </div>
            ) : auth.hasPageAccess(pathname) ? (
              children
            ) : (
              <p role="status">{t('common.accessDenied')}</p>
            )}
          </main>
        </GenerationProvider>
      </AssistantWidget>
    </div>
  );
}
