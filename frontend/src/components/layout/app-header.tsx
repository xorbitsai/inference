'use client';
import { getAuthSnapshot, isAuthStorageEvent, removeAuthTokens } from '@/lib/auth-storage';
import { withAuthMutation } from '@/lib/auth-refresh-lock';
import { ChangePasswordDialog } from '@/components/pages/login/change-password-dialog';
import ThemeToggle from '@/components/layout/theme-toggle';
import LanguageSwitcher from '@/components/layout/language-switcher';
import LoginOut from '@/components/layout/login-out';
import { useEffect, useMemo, useRef, useState } from 'react';
import Link from 'next/link';
import { usePathname, useRouter } from 'next/navigation';
import { CircleUserRound, KeyRound, Settings2, UserRound } from 'lucide-react';
import { NO_AUTH } from '@/constants';
import { useI18n } from '@/contexts/i18n-context';
import { useGlobal } from '@/contexts/global-context';
import { useMenuAuth } from '@/hooks/use-menu-auth';
import { decodeJwtPayload } from '@/lib/utils';
import { AssistantLauncher } from './assistant-widget';
import { useGenerationTasks } from './generation-context';

const tool =
  'flex size-9 shrink-0 items-center justify-center rounded-full text-muted-foreground hover:bg-accent hover:text-foreground';
const item = 'flex w-full items-center gap-2 rounded-md px-3 py-2 text-sm hover:bg-accent';

export function AppHeader() {
  const router = useRouter();
  const pathname = usePathname();
  const { t } = useI18n();
  const { clusterAuth } = useGlobal();
  const { canChangePassword } = useMenuAuth();
  const [passwordOpen, setPasswordOpen] = useState(false);
  const [open, setOpen] = useState(false);
  const menu = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const generations = useGenerationTasks();
  const [token, setToken] = useState<string | undefined>();
  const showLoginOut = useMemo(
    () => Boolean(clusterAuth?.auth && token && token !== NO_AUTH),
    [clusterAuth, token]
  );
  const settingsLabel = t(showLoginOut ? 'preferences.accountSettings' : 'preferences.title');
  const username = useMemo(() => {
    if (!showLoginOut || !token || token === NO_AUTH) {
      return '';
    }

    const payload = decodeJwtPayload(token);
    if (!payload) {
      return '';
    }

    const usernameKeys = ['username', 'preferred_username', 'name', 'sub', 'user_name'];
    const usernameValue = usernameKeys
      .map((key) => payload[key])
      .find((value) => typeof value === 'string' && value.trim());

    if (typeof usernameValue === 'string') {
      return usernameValue;
    }

    const userId = payload.user_id;
    return typeof userId === 'string' || typeof userId === 'number' ? String(userId) : '';
  }, [showLoginOut, token]);

  useEffect(() => {
    let session = getAuthSnapshot().session;
    const syncIdentity = () => {
      const current = getAuthSnapshot();
      if (current.session !== session) {
        session = current.session;
        setPasswordOpen(false);
        setOpen(false);
      }
      setToken(current.accessToken);
    };
    const syncVisibleIdentity = () => {
      if (document.visibilityState === 'visible') syncIdentity();
    };
    let active = true;
    const syncSharedIdentity = (event: StorageEvent) => {
      if (!isAuthStorageEvent(event)) return;
      void withAuthMutation(() => {
        if (active) syncIdentity();
      }).catch(() => {
        if (active) syncIdentity();
      });
    };
    syncIdentity();
    window.addEventListener('storage', syncSharedIdentity);
    window.addEventListener('focus', syncIdentity);
    window.addEventListener('xinference-auth-change', syncIdentity);
    document.addEventListener('visibilitychange', syncVisibleIdentity);
    return () => {
      active = false;
      window.removeEventListener('storage', syncSharedIdentity);
      window.removeEventListener('focus', syncIdentity);
      window.removeEventListener('xinference-auth-change', syncIdentity);
      document.removeEventListener('visibilitychange', syncVisibleIdentity);
    };
  }, []);

  useEffect(() => {
    setOpen(false);
  }, [pathname]);
  useEffect(() => {
    if (!open) return;
    const dismiss = (event: PointerEvent) => {
      if (!menu.current?.contains(event.target as Node)) setOpen(false);
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      setOpen(false);
      trigger.current?.focus();
    };
    document.addEventListener('pointerdown', dismiss);
    document.addEventListener('keydown', escape);
    return () => {
      document.removeEventListener('pointerdown', dismiss);
      document.removeEventListener('keydown', escape);
    };
  }, [open]);
  return (
    <header className="flex min-h-14 shrink-0 flex-wrap items-center justify-end gap-1 border-b bg-card px-4 py-2 [container:assistant-header/inline-size] sm:px-8">
      <AssistantLauncher />
      {generations?.launcher}
      <ThemeToggle className={tool} />
      <LanguageSwitcher className={tool} />
      <div
        ref={menu}
        className="relative ml-2 border-l pl-3"
        onPointerEnter={(event) => {
          if (event.pointerType === 'mouse') setOpen(true);
        }}
        onPointerLeave={(event) => {
          if (event.pointerType === 'mouse' && !menu.current?.contains(document.activeElement))
            setOpen(false);
        }}
        onBlur={(event) => {
          if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false);
        }}
      >
        <button
          ref={trigger}
          type="button"
          className={tool}
          aria-expanded={open}
          // Disclosure over a panel of links, not an ARIA menu: advertise the
          // controlled panel and its expanded state instead of a menu popup.
          aria-controls="account-menu-panel"
          aria-label={username ? `${settingsLabel} (${username})` : settingsLabel}
          onClick={() => setOpen((current) => !current)}
        >
          {showLoginOut ? <UserRound className="size-5" /> : <Settings2 className="size-5" />}
        </button>
        <div
          id="account-menu-panel"
          hidden={!open}
          className="absolute right-0 top-full z-40 w-56 pt-2"
        >
          <div className="rounded-xl border bg-popover p-1.5 text-popover-foreground shadow-md">
            {username && (
              <div className="mb-1 flex items-center gap-2 border-b px-3 py-2 text-sm font-medium">
                <CircleUserRound
                  aria-hidden="true"
                  className="size-4 shrink-0 text-muted-foreground"
                />
                <span className="truncate" title={username}>
                  {username}
                </span>
              </div>
            )}
            <Link href="/account" className={item} onClick={() => setOpen(false)}>
              <Settings2 className="size-4" />
              {settingsLabel}
            </Link>
            {showLoginOut && canChangePassword && (
              <button
                type="button"
                className={item}
                aria-label={t('userManagement.changePassword')}
                onClick={() => {
                  setOpen(false);
                  setPasswordOpen(true);
                }}
              >
                <KeyRound className="size-4" />
                {t('userManagement.changePassword')}
              </button>
            )}
            {showLoginOut && (
              <div className="mt-1 border-t pt-1">
                <LoginOut
                  className={
                    item + ' text-destructive hover:bg-destructive/10 hover:text-destructive'
                  }
                />
              </div>
            )}
          </div>
        </div>
      </div>
      {passwordOpen && (
        <ChangePasswordDialog
          open
          userId={Number(decodeJwtPayload(token ?? '')?.user_id)}
          forced={false}
          onCancel={() => setPasswordOpen(false)}
          onChanged={async (session) => {
            try {
              if (!(await removeAuthTokens({ session }, 'session'))) return;
            } catch {
              // Cleanup can fail after the server commits. Recover only this login.
              if (getAuthSnapshot().session === session) {
                router.replace('/login?reauthenticate=' + encodeURIComponent(session ?? ''));
              }
              return;
            }
            window.location.assign('/login');
          }}
        />
      )}
    </header>
  );
}
