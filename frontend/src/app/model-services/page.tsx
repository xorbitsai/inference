'use client';

import { Suspense } from 'react';
import dynamic from 'next/dynamic';
import { useSearchParams } from 'next/navigation';
import { PermissionGuard } from '@/components/auth/permission-guard';
import ModelServices from '@/components/pages/model-services';

const ModelDetail = dynamic(() => import('@/components/pages/running-model-detail'));

function ServiceView() {
  const modelUid = useSearchParams().get('model_uid');
  return modelUid ? (
    <PermissionGuard scope="models:read">
      <ModelDetail key={modelUid} modelUid={modelUid} service />
    </PermissionGuard>
  ) : (
    <ModelServices />
  );
}

export default function Page() {
  return (
    <PermissionGuard scope="models:list">
      <Suspense>
        <ServiceView />
      </Suspense>
    </PermissionGuard>
  );
}
