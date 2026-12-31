'use client';

import { Suspense } from 'react';
import dynamic from 'next/dynamic';
import { useSearchParams } from 'next/navigation';
import { PermissionGuard } from '@/components/auth/permission-guard';
import ModelServices from '@/components/pages/model-services';
import { useMenuAuth } from '@/hooks/use-menu-auth';
import { useGlobal } from '@/contexts/global-context';

const ModelDetail = dynamic(() => import('@/components/pages/running-model-detail'));

function ServiceView() {
  const params = useSearchParams();
  const modelUid = params.get('model_uid');
  const { clusterUIConfig } = useGlobal();
  const { hasModelsList, hasPageAccess } = useMenuAuth();
  const routersOnly =
    !modelUid &&
    clusterUIConfig?.auth_advanced &&
    !hasModelsList &&
    clusterUIConfig.token_router_enabled !== false &&
    hasPageAccess('/token-router');
  return (
    <PermissionGuard scope={routersOnly ? 'routers:list' : 'models:list'}>
      {modelUid ? (
        <PermissionGuard scope="models:read">
          <ModelDetail key={modelUid} modelUid={modelUid} service />
        </PermissionGuard>
      ) : (
        <ModelServices initialRouted={params.get('tab') === 'routed'} />
      )}
    </PermissionGuard>
  );
}

export default function Page() {
  return (
    <Suspense>
      <ServiceView />
    </Suspense>
  );
}
