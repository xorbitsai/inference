'use client';

import { Loader2, ShieldAlert } from 'lucide-react';
import { useI18n } from '@/contexts/i18n-context';
import { useGlobal } from '@/contexts/global-context';
import { useMenuAuth } from '@/hooks/use-menu-auth';

type PermissionScope =
  | 'admin'
  | 'monitor:view'
  | 'logs:list'
  | 'model_requests:read_body'
  | 'settings:read'
  | 'models:list'
  | 'models:read'
  | 'models:register'
  | 'cache:list'
  | 'virtualenv:list'
  | 'routers:list'
  | 'routers:read'
  | 'routers:write'
  | 'routers:operate';

interface PermissionGuardProps {
  scope: PermissionScope | PermissionScope[];
  children: React.ReactNode;
}

export function PermissionGuard({ scope, children }: PermissionGuardProps) {
  const { t } = useI18n();
  const { clusterAuth, clusterUIConfig, globalReady } = useGlobal();
  const auth = useMenuAuth();

  // Wait for the global configuration (cluster auth, ui_config) to load
  // before making any visibility decision.  clusterUIConfig starts as {},
  // so checking auth_advanced before globalReady would render children
  // for unauthorized users during the initial load window.
  if (!globalReady || !auth.permissionsReady) {
    return (
      <div className="flex min-h-[60vh] items-center justify-center">
        <Loader2 className="h-8 w-8 animate-spin text-muted-foreground" />
      </div>
    );
  }

  const requestedScopes = Array.isArray(scope) ? scope : [scope];
  const isRouterScope = requestedScopes.some((item) => item.startsWith('routers:'));
  if (isRouterScope && clusterUIConfig?.token_router_enabled === false) {
    return (
      <div className="flex min-h-[60vh] flex-col items-center justify-center gap-4 text-muted-foreground">
        <ShieldAlert className="h-16 w-16" />
        <h2 className="text-xl font-semibold">{t('tokenRouter.featureDisabled')}</h2>
        <p className="text-sm">{t('tokenRouter.featureDisabledDescription')}</p>
      </div>
    );
  }

  // Provider management needs authenticated administrators even in local mode.
  if (
    requestedScopes.includes('admin') &&
    (!clusterUIConfig?.auth_advanced || clusterAuth?.auth === false)
  ) {
    return <p className="p-6 text-muted-foreground">{t('providers.authRequired')}</p>;
  }

  // When auth_advanced is disabled, all other pages are accessible
  if (clusterAuth?.auth === false || !clusterUIConfig?.auth_advanced) {
    return <>{children}</>;
  }

  // Admin has all scopes
  if (auth.isAdmin) {
    return <>{children}</>;
  }

  const scopeMap: Record<string, boolean> = {
    'monitor:view': auth.hasMonitorView,
    'logs:list': auth.hasLogsList,
    'model_requests:read_body': auth.canReadModelRequestBody,
    'settings:read': auth.hasSettingsRead,
    'models:list': auth.hasModelsList,
    'models:read': auth.hasModelsRead,
    'models:register': auth.canRegisterModel,
    'cache:list': auth.hasCacheList,
    'virtualenv:list': auth.hasVirtualEnvList,
    'routers:list': auth.hasRouterList,
    'routers:read': auth.hasRouterRead,
    'routers:write': auth.canWriteRouters,
    'routers:operate': auth.canOperateRouters,
  };

  if (requestedScopes.some((item) => scopeMap[item])) {
    return <>{children}</>;
  }

  return (
    <div className="flex min-h-[60vh] flex-col items-center justify-center gap-4 text-muted-foreground">
      <ShieldAlert className="h-16 w-16" />
      <h2 className="text-xl font-semibold">{t('common.accessDenied')}</h2>
      <p className="text-sm">
        {t('common.accessDeniedDescription', { scope: requestedScopes.join(', ') })}
      </p>
    </div>
  );
}
