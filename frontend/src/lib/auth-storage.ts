import { NO_AUTH } from '@/constants';
import { withAuthMutation } from '@/lib/auth-refresh-lock';
const ACCESS_TOKEN_KEY = 'token';
const REFRESH_TOKEN_KEY = 'refresh_token';
const SESSION_KEY = 'xinference_auth_session';
const PASSWORD_CHANGE_KEY = 'xinference_password_change_required';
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
  window.localStorage.removeItem(PASSWORD_CHANGE_KEY);
  window.localStorage.removeItem(SESSION_KEY);
  window.localStorage.removeItem(ACCESS_TOKEN_KEY);
  window.localStorage.removeItem(REFRESH_TOKEN_KEY);
}
function notifyAuthChange(): void {
  window.dispatchEvent(new Event('xinference-auth-change'));
}
export async function setAuthTokens(
  access: string,
  refresh?: string,
  mustChangePassword = false
): Promise<void> {
  if (typeof window === 'undefined') return;
  try {
    await withAuthMutation(() => {
      // Anonymous tab startup reuses the same shared collection and generation.
      if (access === NO_AUTH && !refresh && getAccessToken() === NO_AUTH && !getRefreshToken())
        return;
      clearCredentials();
      try {
        window.localStorage.setItem(ACCESS_TOKEN_KEY, access);
        if (refresh) window.localStorage.setItem(REFRESH_TOKEN_KEY, refresh);
        const session = Date.now() + ':' + Math.random();
        if (mustChangePassword) window.localStorage.setItem(PASSWORD_CHANGE_KEY, session);
        window.localStorage.setItem(SESSION_KEY, session);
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
export async function setNoAuthToken(): Promise<void> {
  try {
    await setAuthTokens(NO_AUTH);
  } catch {
    // No-auth mode needs no credential. Do not let an auxiliary DB failure
    // block startup, or install a new session outside the mutation boundary.
    if (getAccessToken() !== NO_AUTH || getRefreshToken()) clearCredentials();
    notifyAuthChange();
  }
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
export function isPasswordChangeRequired(auth = getAuthSnapshot()): boolean {
  return Boolean(auth.session) && getStoredValue(PASSWORD_CHANGE_KEY) === auth.session;
}
export async function markPasswordChangeRequired(expected?: AuthSnapshot): Promise<boolean> {
  const session = expected?.session;
  if (!session) return false;
  const marked = await withAuthMutation(() => {
    if (getAuthSnapshot().session !== session) return false;
    window.localStorage.setItem(PASSWORD_CHANGE_KEY, session);
    return true;
  });
  if (marked) notifyAuthChange();
  return marked;
}
export function isAuthStorageEvent(event: StorageEvent): boolean {
  return (
    (!event.storageArea || event.storageArea === window.localStorage) &&
    (event.key === null ||
      [ACCESS_TOKEN_KEY, REFRESH_TOKEN_KEY, SESSION_KEY, PASSWORD_CHANGE_KEY].includes(event.key))
  );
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
export async function removeAuthTokens(
  expected?: AuthSnapshot,
  match: 'credentials' | 'session' = 'credentials'
): Promise<AuthSnapshot | undefined> {
  if (typeof window === 'undefined') return;
  const remove = () => {
    // Password-change completion owns a login, including any token rotations
    // within it. A 401 still owns only the exact credential snapshot it used.
    if (
      expected &&
      (match === 'session'
        ? getStoredValue(SESSION_KEY) !== expected.session
        : !isCurrentAuth(expected))
    )
      return undefined;
    const previous = getAuthSnapshot();
    clearCredentials();
    return previous;
  };
  let removed: AuthSnapshot | undefined;
  try {
    removed = await withAuthMutation(remove);
  } catch (error) {
    // Only explicit sign-out may fall back to deletion. Conditional 401
    // cleanup must keep its serialized ownership check.
    if (expected) throw error;
    removed = remove();
  }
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
    // An expired but unreplaced owner may finish publication after suspension.
    // A successor owner or a changed login must still reject this response.
    if (!lease || lease.owner !== owner || !expected.session || !isCurrentAuth(expected))
      return false;
    try {
      if (refresh) window.localStorage.setItem(REFRESH_TOKEN_KEY, refresh);
      window.localStorage.setItem(ACCESS_TOKEN_KEY, access);
      // Emergency sign-out can delete the session without IndexedDB. Refresh
      // never recreates it: also check after writes to fence that deletion.
      if (getStoredValue(SESSION_KEY) !== expected.session) {
        clearCredentials();
        return false;
      }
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
