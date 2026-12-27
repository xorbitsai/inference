'use client';

import { FC, PropsWithChildren } from 'react';
import { Loader2 } from 'lucide-react';
import { AssistantLauncher, useAssistantAvailable } from '@/components/layout/assistant-widget';
import { cn } from '@/lib/utils';

interface PageHeaderProps {
  showPageHeader?: boolean;
  title?: React.ReactNode;
  subTitle?: React.ReactNode;
  extraContent?: React.ReactNode;
  loading?: boolean;
  className?: string;
  headerClassName?: string;
  contentClassName?: string;
}
const PageContainer: FC<PropsWithChildren<PageHeaderProps>> = ({
  showPageHeader = true,
  title,
  subTitle,
  extraContent,
  children,
  loading = false,
  className,
  headerClassName,
  contentClassName,
}) => {
  const showAssistant = useAssistantAvailable();
  return (
    <div className={cn('w-full flex flex-col gap-6', className)}>
      {showPageHeader && (
        <header
          className={
            showAssistant
              ? 'grid grid-cols-[minmax(0,1fr)_auto] items-start gap-x-3 [container:assistant-header/inline-size]'
              : cn('flex items-center justify-between', headerClassName)
          }
        >
          <div className="min-w-0">
            <h1 className="mb-1 min-w-0 break-words text-3xl font-bold">{title}</h1>
            {subTitle && <div className="text-muted-foreground">{subTitle}</div>}
          </div>
          <AssistantLauncher />
          {showAssistant && extraContent ? (
            <div className="col-span-full mt-3 flex min-w-0 justify-end">{extraContent}</div>
          ) : (
            extraContent
          )}
        </header>
      )}
      {loading ? (
        <div className="min-h-[60vh] flex items-center justify-center bg-background">
          <Loader2 className="h-8 w-8 animate-spin text-muted-foreground" />
        </div>
      ) : (
        <div className={contentClassName}>{children}</div>
      )}
    </div>
  );
};
export default PageContainer;
