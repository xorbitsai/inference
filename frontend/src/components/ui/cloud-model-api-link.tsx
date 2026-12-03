'use client';

import { ArrowUpRight, Cloud } from 'lucide-react';
import { useI18n } from '@/contexts/i18n-context';
import { getCloudModelApi } from '@/lib/cloud-model-api';
import { cn } from '@/lib/utils';
import { buttonVariants } from '@/components/ui/button';

interface CloudModelApiLinkProps {
  modelType: string;
  modelName?: string;
  className?: string;
}

export default function CloudModelApiLink({
  modelType,
  modelName,
  className,
}: CloudModelApiLinkProps) {
  const { t } = useI18n();
  const cloud = getCloudModelApi(modelType, modelName);
  if (!cloud) return null;
  const label = t('cloudModelApi.linkLabel', { model: cloud.name });
  return (
    <a
      href={cloud.href}
      target="_blank"
      rel="noopener noreferrer"
      title={label}
      aria-label={label}
      onClick={(event) => event.stopPropagation()}
      className={cn(buttonVariants({ variant: 'outline', size: 'sm' }), className)}
    >
      <Cloud aria-hidden="true" />
      {t('cloudModelApi.action')}
      <ArrowUpRight aria-hidden="true" />
    </a>
  );
}
