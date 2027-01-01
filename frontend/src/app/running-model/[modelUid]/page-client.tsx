'use client';

import { Suspense } from 'react';
import { usePathname, useSearchParams } from 'next/navigation';
import RunningModelDetail from '@/components/pages/running-model-detail';
import { getPathSegmentsAfter, SHELL_ROUTE_PARAM } from '@/lib/route-params';

export default function RunningModelDetailPageClient() {
  const pathname = usePathname();
  const [modelUid = ''] = getPathSegmentsAfter(pathname, '/running-model');

  if (modelUid === SHELL_ROUTE_PARAM) {
    return (
      <Suspense>
        <NamespacedModelDetail />
      </Suspense>
    );
  }
  return <RunningModelDetail key={modelUid} modelUid={modelUid} />;
}

function NamespacedModelDetail() {
  const modelUid = useSearchParams().get('model_uid');
  return modelUid ? <RunningModelDetail key={modelUid} modelUid={modelUid} /> : null;
}
