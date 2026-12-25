import type { ReactNode } from 'react';
import { Bot, User } from 'lucide-react';
import { cn } from '@/lib/utils';

interface ChatBubbleProps {
  role: 'user' | 'assistant';
  before?: ReactNode;
  children: ReactNode;
}

export function ChatBubble({ role, before, children }: ChatBubbleProps) {
  const user = role === 'user';
  const Icon = user ? User : Bot;
  return (
    <div className={cn('flex w-full gap-2', user && 'flex-row-reverse fade-in')}>
      <div className="flex size-9 shrink-0 items-center justify-center rounded-full bg-muted">
        <Icon className="size-5" />
      </div>
      <div className={cn('flex min-w-0 max-w-[78%] flex-col gap-2', user && 'items-end')}>
        {before}
        {children && (
          <div
            className={cn(
              'w-fit max-w-full break-words rounded-lg p-2',
              user ? 'rounded-tr-none bg-primary text-white' : 'rounded-tl-none bg-muted'
            )}
          >
            {children}
          </div>
        )}
      </div>
    </div>
  );
}
