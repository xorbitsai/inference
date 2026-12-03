'use client';

import { Star } from 'lucide-react';
import { XINFERENCE_GITHUB } from '@/constants';
import { useI18n } from '@/contexts/i18n-context';
import { buttonVariants } from '@/components/ui/button';
import { cn } from '@/lib/utils';

const projects = [
  { name: 'Xinference', shortName: 'Xinf', repository: 'inference' },
  { name: 'Xagent', shortName: 'Xagent', repository: 'xagent' },
];

export default function OpenSourceSupport({ collapsed }: { collapsed: boolean }) {
  const { t } = useI18n();
  return (
    <section
      aria-label={t('openSource.support')}
      className={cn('shrink-0 border-t border-border py-3', collapsed ? 'px-1' : 'px-3')}
    >
      {!collapsed && (
        <p className="mb-2 px-1 text-xs font-medium text-muted-foreground">
          {t('openSource.support')}
        </p>
      )}
      <div className={cn('grid gap-2', collapsed ? 'grid-cols-1' : 'grid-cols-2')}>
        {projects.map((project) => {
          const label = t('openSource.starProject', { project: project.name });
          return (
            <a
              key={project.repository}
              href={`${XINFERENCE_GITHUB}/${project.repository}`}
              target="_blank"
              rel="noopener noreferrer"
              title={label}
              aria-label={label}
              className={cn(
                buttonVariants({ variant: 'outline', size: 'sm' }),
                'gap-1.5 px-2 text-xs',
                collapsed && 'h-10 flex-col gap-0.5 px-0 text-[10px]'
              )}
            >
              <Star aria-hidden="true" className="size-3.5" />
              {collapsed ? project.shortName : project.name}
            </a>
          );
        })}
      </div>
    </section>
  );
}
