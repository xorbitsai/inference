'use client';

import { useEffect, useRef } from 'react';
import { useRouter, usePathname } from 'next/navigation';
import { toast } from 'sonner';
import { NO_AUTH, LOGIN_PATH, SETUP_PATH } from '@/constants';
import { useGlobal } from '@/contexts/global-context';
import {
  getAccessToken,
  getAuthSnapshot,
  isPasswordChangeRequired,
  isAuthStorageEvent,
  getRefreshToken,
  setNoAuthToken,
} from '@/lib/auth-storage';
import { getApiUrl } from '@/lib/utils';
import { withAuthMutation } from '@/lib/auth-refresh-lock';
import type { ClusterAuth } from '@/types/services';

interface SetupStatus {
  needs_setup?: boolean;
}

async function fetchNeedsSetup(): Promise<boolean> {
  try {
    const res = await fetch(getApiUrl() + '/v1/admin/setup/status', {
      cache: 'no-store',
    });
    // A 404 here means this deployment isn't running advanced auth (the
    // endpoint only exists under it), so there's nothing to set up.
    if (!res.ok) return false;
    const data: SetupStatus = await res.json();
    return Boolean(data.needs_setup);
  } catch {
    return false;
  }
}

export default function AppInit() {
  const router = useRouter();
  const pathname = usePathname();
  const { clusterAuth, globalReady, setClusterAuth, fetchGlobalAfterAuth } = useGlobal();

  const initialized = useRef(false);

  useEffect(() => {
    if (initialized.current) return;

    initialized.current = true;
    const init = async () => {
      // Fetched client-side: the app ships as a static export, so there is no
      // request-time server rendering to resolve the cluster auth mode.
      let clusterAuth: ClusterAuth | null = null;
      try {
        const res = await fetch(getApiUrl() + '/v1/cluster/auth', {
          cache: 'no-store',
        });
        let data = null;
        try {
          data = await res.json();
        } catch {
          data = null;
        }
        if (!res.ok) {
          throw new Error(`Server error: ${res.status} - ${data?.detail || 'Unknown error'}`);
        }
        clusterAuth = data;
      } catch (error) {
        const message = error instanceof Error ? error.message : 'Cluster auth failed';
        // Fix Sonner not being mounted during initialization
        queueMicrotask(() => {
          toast.error(message);
        });
        return;
      }
      setClusterAuth(clusterAuth);
      // no_auth (login not required)
      if (clusterAuth?.auth === false) {
        await setNoAuthToken();
        if (pathname === LOGIN_PATH || pathname === SETUP_PATH) router.push('/');
        fetchGlobalAfterAuth();
        return;
      }
      // The following requires login logic
      const token = getAccessToken();
      const refreshToken = getRefreshToken();
      // If auth is true && already logged in -> request global APIs directly
      if ((token && token !== NO_AUTH) || refreshToken) {
        // A committed password change may leave revoked strings if cleanup fails.
        // Only the originating login may stay here; a newer login proceeds normally.
        const recovery = new URLSearchParams(window.location.search);
        if (
          pathname === LOGIN_PATH &&
          recovery.has('reauthenticate') &&
          recovery.get('reauthenticate') === (getAuthSnapshot().session ?? '')
        )
          return;
        if (isPasswordChangeRequired()) {
          if (pathname !== LOGIN_PATH) router.replace(LOGIN_PATH);
          return;
        }
        if (pathname === LOGIN_PATH || pathname === SETUP_PATH) router.push('/');
        fetchGlobalAfterAuth();
        return;
      }
      // Not logged in: a fresh deployment with no accounts yet needs to be
      // routed to /setup instead of /login (there's nothing to log into).
      const needsSetup = await fetchNeedsSetup();
      if (needsSetup) {
        if (pathname !== SETUP_PATH) router.replace(SETUP_PATH);
        return;
      }
      // Setup already completed (or not applicable): send /setup visitors
      // to the normal login page, and redirect anywhere else to login.
      if (pathname === SETUP_PATH) {
        router.replace(LOGIN_PATH);
        return;
      }
      if (pathname !== LOGIN_PATH) {
        router.replace(LOGIN_PATH);
      }
    };
    init();
  }, [pathname, router, setClusterAuth, fetchGlobalAfterAuth]);

  useEffect(() => {
    // Permission guards can stop API calls after credentials disappear, so a
    // missing login must not depend on a later request returning 401.
    if (clusterAuth?.auth !== true) return;
    if (pathname === LOGIN_PATH || pathname === SETUP_PATH) return;
    const checkLogin = () => {
      const token = getAccessToken();
      if (
        isPasswordChangeRequired() ||
        (globalReady && (!token || token === NO_AUTH) && !getRefreshToken())
      ) {
        router.replace(LOGIN_PATH);
      }
    };
    const checkVisibleLogin = () => {
      if (document.visibilityState === 'visible') checkLogin();
    };
    let active = true;
    const checkSharedLogin = (event: StorageEvent) => {
      if (!isAuthStorageEvent(event)) return;
      // Read after a credential writer finishes, rather than during pair publication.
      void withAuthMutation(() => {
        if (active) checkLogin();
      }).catch(() => {
        if (active) checkLogin();
      });
    };
    checkLogin();
    window.addEventListener('storage', checkSharedLogin);
    window.addEventListener('xinference-auth-change', checkLogin);
    window.addEventListener('focus', checkLogin);
    document.addEventListener('visibilitychange', checkVisibleLogin);
    return () => {
      active = false;
      window.removeEventListener('storage', checkSharedLogin);
      window.removeEventListener('xinference-auth-change', checkLogin);
      window.removeEventListener('focus', checkLogin);
      document.removeEventListener('visibilitychange', checkVisibleLogin);
    };
  }, [clusterAuth?.auth, globalReady, pathname, router]);

  return null;
}
