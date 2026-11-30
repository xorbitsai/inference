import { NO_AUTH } from '@/constants';

const ACCESS_TOKEN_KEY = 'token';
const REFRESH_TOKEN_KEY = 'refresh_token';
const SESSION_KEY = 'xinference_auth_session';

function getStoredValue(key: string): string | undefined {
  if (typeof window === 'undefined') {
    return undefined;
  }

  return window.localStorage.getItem(key) || undefined;
}

export function getAccessToken(): string | undefined {
  return getStoredValue(ACCESS_TOKEN_KEY);
}

export function setAccessToken(token: string): void {
  if (typeof window === 'undefined') {
    return;
  }

  window.localStorage.setItem(SESSION_KEY, Date.now() + ':' + Math.random());
  window.localStorage.removeItem(REFRESH_TOKEN_KEY);
  window.localStorage.setItem(ACCESS_TOKEN_KEY, token);
  window.dispatchEvent(new Event('xinference-auth-change'));
}

export function getRefreshToken(): string | undefined {
  return getStoredValue(REFRESH_TOKEN_KEY);
}

export function setRefreshToken(token: string): void {
  if (typeof window === 'undefined') {
    return;
  }

  window.localStorage.setItem(REFRESH_TOKEN_KEY, token);
}

export function setNoAuthToken(): void {
  setAccessToken(NO_AUTH);
}

export function removeAuthTokens(): void {
  if (typeof window === 'undefined') {
    return;
  }

  window.localStorage.setItem(SESSION_KEY, Date.now() + ':' + Math.random());
  window.localStorage.removeItem(ACCESS_TOKEN_KEY);
  window.localStorage.removeItem(REFRESH_TOKEN_KEY);
  window.dispatchEvent(new Event('xinference-auth-change'));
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
// Refresh keeps the login session identity; login/logout replace it. A delayed
// response must never republish credentials belonging to a previous login.
export function publishRefreshedTokens(
  expected: AuthSnapshot,
  access: string,
  refresh?: string
): boolean {
  if (!isCurrentAuth(expected)) return false;
  if (refresh) window.localStorage.setItem(REFRESH_TOKEN_KEY, refresh);
  window.localStorage.setItem(ACCESS_TOKEN_KEY, access);
  window.dispatchEvent(new Event('xinference-auth-change'));
  return true;
}
