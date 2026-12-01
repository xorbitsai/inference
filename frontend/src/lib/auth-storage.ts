import { NO_AUTH } from '@/constants';
import { withAuthMutation } from '@/lib/auth-refresh-lock';
const ACCESS_TOKEN_KEY = 'token';
const REFRESH_TOKEN_KEY = 'refresh_token';
const SESSION_KEY = 'xinference_auth_session';
function getStoredValue(key: string): string | undefined {
  return typeof window === 'undefined' ? undefined : window.localStorage.getItem(key) || undefined;
}
export function getAccessToken(): string | undefined {
  return getStoredValue(ACCESS_TOKEN_KEY);
}
export function getRefreshToken(): string | undefined {
  return getStoredValue(REFRESH_TOKEN_KEY);
}
function clearCredentials(): void {
  window.localStorage.removeItem(SESSION_KEY);
  window.localStorage.removeItem(ACCESS_TOKEN_KEY);
  window.localStorage.removeItem(REFRESH_TOKEN_KEY);
}
function notifyAuthChange(): void {
  window.dispatchEvent(new Event('xinference-auth-change'));
}
export async function setAuthTokens(access: string, refresh?: string): Promise<void> {
  if (typeof window === 'undefined') return;
  try {
    await withAuthMutation(() => {
      clearCredentials();
      try {
        window.localStorage.setItem(ACCESS_TOKEN_KEY, access);
        if (refresh) window.localStorage.setItem(REFRESH_TOKEN_KEY, refresh);
        window.localStorage.setItem(SESSION_KEY, Date.now() + ':' + Math.random());
      } catch (error) {
        clearCredentials();
        throw error;
      }
    });
  } finally {
    notifyAuthChange();
  }
}
export function setAccessToken(token: string): Promise<void> {
  return setAuthTokens(token);
}
export async function setRefreshToken(token: string): Promise<void> {
  if (typeof window !== 'undefined') {
    await withAuthMutation(() => window.localStorage.setItem(REFRESH_TOKEN_KEY, token));
  }
}
export function setNoAuthToken(): Promise<void> {
  return setAuthTokens(NO_AUTH);
}
export interface AuthSnapshot {
  accessToken?: string;
  refreshToken?: string;
  session?: string;
}
export function getAuthSnapshot(): AuthSnapshot {
  return {
    accessToken: getAccessToken(),
    refreshToken: getRefreshToken(),
    session: getStoredValue(SESSION_KEY),
  };
}
export function isCurrentAuth(expected: AuthSnapshot): boolean {
  const current = getAuthSnapshot();
  return (
    current.session === expected.session &&
    current.accessToken === expected.accessToken &&
    current.refreshToken === expected.refreshToken
  );
}
// Deletion allocates no storage. Conditional 401 cleanup validates ownership
// inside the same transaction as logout, login and refresh publication.
export async function removeAuthTokens(expected?: AuthSnapshot): Promise<AuthSnapshot | undefined> {
  if (typeof window === 'undefined') return;
  const removed = await withAuthMutation(() => {
    if (expected && !isCurrentAuth(expected)) return undefined;
    const previous = getAuthSnapshot();
    clearCredentials();
    return previous;
  });
  if (removed) notifyAuthChange();
  return removed;
}
export async function publishRefreshedTokens(
  expected: AuthSnapshot,
  access: string,
  refresh: string | undefined,
  owner: string
): Promise<boolean> {
  return withAuthMutation((lease) => {
    if (!lease || lease.owner !== owner || lease.expires <= Date.now() || !isCurrentAuth(expected))
      return false;
    try {
      if (refresh) window.localStorage.setItem(REFRESH_TOKEN_KEY, refresh);
      window.localStorage.setItem(ACCESS_TOKEN_KEY, access);
    } catch (error) {
      clearCredentials();
      throw error;
    }
    return true;
  }).then((published) => {
    if (published) notifyAuthChange();
    return published;
  });
}
