'use client';

import { ComponentType, FC, useEffect, useMemo, useState } from 'react';
import Link from 'next/link';
import Image from 'next/image';
import { FaGithub } from 'react-icons/fa';
import {
  Activity,
  Box,
  Layers,
  Network,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Cloud,
  FileSearch,
  FileTextIcon,
  SquareArrowOutUpRight,
  Globe,
  BotIcon,
  Rocket,
  Route,
  Plug,
  Monitor,
  ScrollText,
  ShieldCheck,
  Settings2,
  Users,
  KeyRound,
  Database,
  ArrowUpCircle,
} from 'lucide-react';
import { usePathname } from 'next/navigation';

import { useI18n } from '@/contexts/i18n-context';
import { useGlobal } from '@/contexts/global-context';
import { navigationExtensions, navigationGroupExtensions } from '@/lib/ui-extensions';
import { cn } from '@/lib/utils';
import { getBrandingFromEnv } from '@/lib/branding';
import {
  XINFERENCE_DOCS_URL,
  XINFERENCE_BASE_URL,
  XINFERENCE_MODEL_API_URL,
  XINFERENCE_CN_URL,
  XINFERENCE_GITHUB,
  XAGENT_BASE_URL,
} from '@/constants';
import OpenSourceSupport from '@/components/layout/open-source-support';
import { SoftwareUpdateDialog } from '@/components/layout/software-update';
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/tooltip';
import { useMenuAuth } from '@/hooks/use-menu-auth';

type IconComponent = ComponentType<{ className?: string }>;

interface NavItem {
  path: string;
  name: React.ReactNode;
  target?: '_blank';
  Icon: IconComponent;
  Extra?: IconComponent;
  show?: boolean;
}

interface NavGroup {
  id: string;
  name: string;
  items: NavItem[];
}

const Nav: FC<NavItem & { collapsed: boolean }> = ({
  path,
  name,
  target,
  Icon,
  Extra,
  collapsed,
}) => {
  const pathname = usePathname();

  const isActive = useMemo(() => {
    if (path === '/') {
      return pathname === '/';
    }
    return pathname === path || pathname.startsWith(`${path}/`);
  }, [pathname, path]);
  const link = (
    <Link
      href={path}
      target={target}
      rel={target === '_blank' ? 'noreferrer' : undefined}
      className={cn(
        'flex h-10 items-center rounded-lg transition-colors',
        collapsed ? 'justify-center px-0' : 'justify-between px-2',
        isActive
          ? 'bg-primary/10 text-primary'
          : 'text-muted-foreground hover:bg-accent hover:text-foreground'
      )}
      aria-label={typeof name === 'string' ? name : undefined}
    >
      <div className={cn('flex min-w-0 items-center', collapsed ? 'justify-center' : 'gap-2.5')}>
        <Icon className="h-5 w-5 shrink-0" />
        {!collapsed && <span className="truncate">{name}</span>}
      </div>
      {!collapsed && Extra && <Extra className="h-3.5 w-3.5 shrink-0" />}
    </Link>
  );

  if (!collapsed) {
    return link;
  }

  return (
    <Tooltip>
      <TooltipTrigger asChild>{link}</TooltipTrigger>
      <TooltipContent side="right">
        <p>{name}</p>
      </TooltipContent>
    </Tooltip>
  );
};

const NavGroupSection: FC<NavGroup & { collapsed: boolean; showDivider: boolean }> = ({
  name,
  items,
  collapsed,
  showDivider,
}) => {
  if (items.length === 0) {
    return null;
  }

  return (
    <section className="flex flex-col gap-1">
      {collapsed ? (
        showDivider && <div className="mx-auto my-2 h-px w-8 bg-border" />
      ) : (
        <div
          className={cn(
            'px-2 pb-1 text-xs font-medium text-muted-foreground',
            showDivider && 'pt-3'
          )}
        >
          {name}
        </div>
      )}
      {items.map((item) => (
        <Nav {...item} collapsed={collapsed} key={item.path} />
      ))}
    </section>
  );
};

export function Sidebar() {
  const { t, locale } = useI18n();
  const path = usePathname();
  const compactPage =
    path.startsWith('/running-model/') || path === '/providers' || path === '/model-services';
  const [compact, setCompact] = useState(false);
  const desktopState = useState(false);
  const compactState = useState(true);
  const [collapsed, setCollapsed] = compactPage && compact ? compactState : desktopState;

  useEffect(() => {
    if (!compactPage) return;
    const media = window.matchMedia('(max-width: 767px)');
    const update = () => setCompact(media.matches);
    update();
    media.addEventListener('change', update);
    return () => media.removeEventListener('change', update);
  }, [compactPage]);

  const [updateOpen, setUpdateOpen] = useState(false);
  const branding = getBrandingFromEnv();
  const { clusterVersion, clusterAuth, clusterUIConfig, globalReady } = useGlobal();
  const {
    isAdmin,
    canWriteModels,
    hasModelsList,
    hasModelsRead,
    usersManagePage,
    canAccessKeysPage,
    hasLogsList,
    hasMonitorView,
    hasSettingsRead,
    canRegisterModel,
    canAccessRouterPage,
    canAccessCacheManagement,
    hasPageAccess,
  } = useMenuAuth();
  const navGroups = useMemo<NavGroup[]>(() => {
    const groups: NavGroup[] = [
      {
        id: 'models',
        name: t('menu.modelManagement'),
        items: [
          {
            path: '/launch-model',
            name: t('menu.launchModel'),
            Icon: Rocket,
            Extra: ChevronRight,
          },
          {
            path: '/running-model',
            name: t('menu.runningModels'),
            Icon: Layers,
            Extra: ChevronRight,
          },
          {
            path: '/register-model',
            name: t('menu.registerModel'),
            Icon: Box,
            Extra: ChevronRight,
            show: !clusterUIConfig?.auth_advanced || canRegisterModel,
          },
          {
            path: '/cache-management',
            name: t('menu.cacheManagement'),
            Icon: Database,
            Extra: ChevronRight,
            show:
              clusterAuth?.auth === false ||
              !clusterUIConfig?.auth_advanced ||
              canAccessCacheManagement,
          },
          {
            path: '/benchmarks',
            name: t('benchmarks.title'),
            Icon: Activity,
            Extra: ChevronRight,
            show: canWriteModels && hasModelsRead,
          },
        ],
      },
      {
        id: 'gateway',
        name: t('menu.modelGateway'),
        items: [
          {
            path: '/model-services',
            name: t('menu.modelServices'),
            Icon: Network,
            Extra: ChevronRight,
            show: !clusterUIConfig?.auth_advanced || hasModelsList,
          },
          {
            path: '/providers',
            name: t('providers.title'),
            Icon: Plug,
            Extra: ChevronRight,
            show: Boolean(clusterUIConfig?.auth_advanced) && isAdmin,
          },
          {
            path: '/token-router',
            name: t('tokenRouter.routingPolicies'),
            Icon: Route,
            Extra: ChevronRight,
            show:
              clusterUIConfig?.token_router_enabled !== false &&
              (!clusterUIConfig?.auth_advanced || canAccessRouterPage),
          },
        ],
      },
      {
        id: 'monitoring',
        name: t('menu.monitoringManagement'),
        items: [
          {
            path: '/cluster-information',
            name: t('menu.clusterInfo'),
            Icon: Cpu,
            Extra: ChevronRight,
          },
          {
            path: '/monitor-center',
            name: t('menu.monitorCenter'),
            Icon: Monitor,
            Extra: ChevronRight,
            show: !clusterUIConfig?.auth_advanced || hasMonitorView,
          },
          {
            path: '/log-center',
            name: t('menu.logCenter'),
            Icon: ScrollText,
            Extra: ChevronRight,
            show: !clusterUIConfig?.auth_advanced || hasLogsList,
          },
        ],
      },
      {
        id: 'system',
        name: t('menu.systemManagement'),
        items: [
          {
            path: '/user-management',
            name: t('menu.userManagement'),
            Icon: Users,
            Extra: ChevronRight,
            show: Boolean(clusterUIConfig?.auth_advanced) && usersManagePage,
          },
          {
            path: '/api-key-management',
            name: t('menu.apiKeyManagement'),
            Icon: KeyRound,
            Extra: ChevronRight,
            show: Boolean(clusterUIConfig?.auth_advanced) && canAccessKeysPage,
          },
          {
            path: '/security-settings',
            name: t('menu.securitySettings'),
            Icon: ShieldCheck,
            Extra: ChevronRight,
            show: Boolean(clusterUIConfig?.auth_advanced) && isAdmin,
          },
          {
            path: '/system-settings',
            name: t('menu.systemSettings'),
            Icon: Settings2,
            Extra: ChevronRight,
            show:
              Object.keys(clusterUIConfig).length > 0 &&
              (!clusterUIConfig.auth_advanced || hasSettingsRead),
          },
          {
            path: '/audit-center',
            name: t('menu.auditCenter'),
            Icon: FileSearch,
            Extra: ChevronRight,
            show: Boolean(clusterUIConfig?.auth_advanced) && isAdmin,
          },
        ],
      },
      {
        id: 'resources',
        name: t('menu.resourcesAndSupport'),
        items: [
          {
            path: `${XINFERENCE_DOCS_URL}/${locale.startsWith('zh') ? 'zh-cn' : ''}`,
            name: t('menu.documentation'),
            target: '_blank',
            Icon: FileTextIcon,
            Extra: SquareArrowOutUpRight,
          },
          {
            path: `${XINFERENCE_GITHUB}/inference`,
            name: 'GitHub',
            target: '_blank',
            Icon: FaGithub as IconComponent,
            Extra: SquareArrowOutUpRight,
          },
          {
            path: XINFERENCE_MODEL_API_URL,
            name: t('cloudModelApi.menu'),
            target: '_blank',
            Icon: Cloud,
            Extra: SquareArrowOutUpRight,
          },
          {
            path: locale.startsWith('zh') ? XINFERENCE_CN_URL : XINFERENCE_BASE_URL,
            name: t('menu.website'),
            target: '_blank',
            Icon: Globe,
            Extra: SquareArrowOutUpRight,
          },
          {
            path: XAGENT_BASE_URL,
            name: t('menu.xagent'),
            target: '_blank',
            Icon: BotIcon,
            Extra: SquareArrowOutUpRight,
          },
        ],
      },
    ];

    for (const extension of navigationGroupExtensions) {
      if (groups.some((group) => group.id === extension.id)) continue;
      const before = groups.findIndex((group) => group.id === (extension.before ?? 'resources'));
      groups.splice(before < 0 ? groups.length : before, 0, {
        id: extension.id,
        name: extension.labels?.[locale] ?? extension.label,
        items: [],
      });
    }

    for (const item of navigationExtensions) {
      const group =
        groups.find((group) => group.id === (item.group ?? 'system')) ??
        groups.find((group) => group.id === 'system');
      group?.items.push({
        path: item.path,
        name: item.labels?.[locale] ?? item.label,
        Icon: item.Icon ?? Box,
        Extra: ChevronRight,
        show: !item.adminOnly || clusterAuth?.auth === false || isAdmin,
      });
    }

    return groups
      .map((group) => ({
        ...group,
        items: group.items.filter(({ show = true, path }) => show && hasPageAccess(path)),
      }))
      .filter(({ items }) => items.length > 0);
  }, [
    clusterUIConfig,
    clusterAuth,
    locale,
    t,
    hasModelsList,
    usersManagePage,
    canAccessKeysPage,
    isAdmin,
    canWriteModels,
    hasModelsRead,
    hasLogsList,
    hasMonitorView,
    hasSettingsRead,
    canRegisterModel,
    canAccessRouterPage,
    canAccessCacheManagement,
    hasPageAccess,
  ]);

  return (
    <div
      className={cn(
        'relative flex flex-col bg-card border-r border-border transition-all duration-300 shrink-0 overflow-visible',
        collapsed ? 'w-16' : 'w-60'
      )}
    >
      <button
        type="button"
        aria-label={collapsed ? t('common.unfold') : t('common.packUp')}
        title={collapsed ? t('common.unfold') : t('common.packUp')}
        className="absolute -right-3 top-20 z-20 flex h-6 w-6 items-center justify-center rounded-full border border-border bg-card text-muted-foreground shadow-sm transition-colors hover:bg-accent hover:text-foreground"
        onClick={() => setCollapsed((value) => !value)}
      >
        {collapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
      </button>

      <div
        className={cn(
          'flex h-16 items-center px-4 mt-2 mb-4',
          collapsed ? 'justify-center' : 'justify-between px-6'
        )}
      >
        <Link href="/" className="flex min-w-0 items-center justify-center gap-2">
          <Image
            src={branding.logoPath}
            alt={branding.logoAlt}
            width={32}
            height={32}
            className="shrink-0 rounded-lg"
          />
          {!collapsed && (
            <h1 className="truncate text-xl font-bold text-foreground">{branding.appName}</h1>
          )}
        </Link>
      </div>

      <TooltipProvider delayDuration={300}>
        <nav className="flex-1 min-h-0 overflow-y-auto px-3 pb-4 flex flex-col gap-1">
          {navGroups.map((group, index) => (
            <NavGroupSection
              {...group}
              collapsed={collapsed}
              showDivider={index > 0}
              key={group.id}
            />
          ))}
        </nav>
      </TooltipProvider>

      <OpenSourceSupport collapsed={collapsed} />

      {clusterVersion?.version && (
        <div className="flex min-w-0 justify-center border-t px-3 py-2 text-xs text-muted-foreground">
          {isAdmin ? (
            <button
              type="button"
              disabled={!globalReady}
              title={t('softwareUpdate.check') + ' · v' + clusterVersion.version}
              aria-label={t('softwareUpdate.check')}
              onClick={() => setUpdateOpen(true)}
              className="flex min-w-0 items-center gap-2 rounded-md px-2 py-1.5 hover:bg-accent hover:text-foreground"
            >
              <ArrowUpCircle className="size-4 shrink-0" />
              {!collapsed && <span className="truncate">v{clusterVersion.version}</span>}
            </button>
          ) : (
            <span className="truncate py-1.5" title={'v' + clusterVersion.version}>
              {collapsed
                ? 'v' + clusterVersion.version.split('.')[0]
                : 'v' + clusterVersion.version}
            </span>
          )}
        </div>
      )}
      <SoftwareUpdateDialog open={updateOpen} onOpenChange={setUpdateOpen} />
    </div>
  );
}
