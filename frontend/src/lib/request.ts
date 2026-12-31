import axios from 'axios';
import type { AxiosRequestConfig, AxiosResponse } from 'axios';
import { RequestEvents, NO_AUTH } from '@/constants';
import { eventBus } from '@/lib/event-bus';
import { requestManager } from '@/lib/request-manager';
import { validateRequestErrorExtensions } from '@/lib/request-extension-types';
import { requestErrorExtensions } from '@/lib/request-extensions';
import { decodeJwtPayload, getApiUrl } from '@/lib/utils';
import {
  getAccessToken,
  getRefreshToken,
  getAuthSnapshot,
  isCurrentAuth,
  markPasswordChangeRequired,
  publishRefreshedTokens,
  type AuthSnapshot,
} from '@/lib/auth-storage';
import { withAuthRefreshLock } from '@/lib/auth-refresh-lock';

declare module 'axios' {
  export interface AxiosRequestConfig {
    noTimeout?: boolean;
    onResponseHeaders?: (headers: AxiosResponse['headers']) => void;
    skipAuthRefresh?: boolean;
    expectedUserId?: number;
    _retry?: boolean;
    _auth?: AuthSnapshot;
    errorMessages?: Record<number, string>;
    suppressGlobalError?: boolean;
  }
}

// Keep untyped request calls backward-compatible while typed calls can still pass <T>.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type LooseResponse = any;

interface TokenResponse {
  access_token?: string;
  refresh_token?: string;
}

export interface UnauthorizedNotification {
  message?: string;
  auth?: AuthSnapshot;
}

export interface AuthBanNotification {
  kind: 'ip' | 'key';
  remainingSeconds?: number;
}

function normalizeExtensionMessage(message: unknown): string {
  if (typeof message === 'string') return message;
  try {
    return JSON.stringify(message) ?? 'Unknown error';
  } catch {
    return 'Unknown error';
  }
}

const requestInstance = axios.create({
  baseURL: getApiUrl(),
  timeout: 60000,
});

function shouldRefreshToken(status: number, config?: AxiosRequestConfig): boolean {
  if (status !== 401 || !config || config._retry || config.skipAuthRefresh) {
    return false;
  }

  const url = config.url || '';
  if (url === '/token' || url === '/v1/auth/refresh') {
    return false;
  }

  return Boolean(getRefreshToken());
}

function replacementAccessToken(expected: AuthSnapshot): string {
  const current = getAuthSnapshot();
  if (
    current.session === expected.session &&
    current.accessToken &&
    current.accessToken !== NO_AUTH
  ) {
    return current.accessToken;
  }
  throw new axios.CanceledError('Login changed while refreshing credentials');
}
async function performRefresh(expected: AuthSnapshot): Promise<string> {
  let entered = false;
  try {
    return await withAuthRefreshLock(async (ownsLock) => {
      entered = true;
      if (!isCurrentAuth(expected)) return replacementAccessToken(expected);
      if (!expected.refreshToken) throw new axios.CanceledError('Missing refresh token');
      if (!expected.session) throw new Error('Missing auth session');
      try {
        const response = await axios.post<TokenResponse>(
          getApiUrl() + '/v1/auth/refresh',
          { refresh_token: expected.refreshToken },
          { timeout: 10_000 }
        );
        if (!isCurrentAuth(expected)) return replacementAccessToken(expected);
        if (!(await ownsLock())) throw new axios.CanceledError('Refresh lease expired');
        const accessToken = response.data?.access_token;
        if (!accessToken) throw new Error('Missing access token');
        if (
          !(await publishRefreshedTokens(
            expected,
            accessToken,
            response.data?.refresh_token,
            ownsLock.owner
          ))
        ) {
          if (!isCurrentAuth(expected)) return replacementAccessToken(expected);
          throw new axios.CanceledError('Refresh ownership lost');
        }
        return accessToken;
      } catch (error) {
        if (!isCurrentAuth(expected)) return replacementAccessToken(expected);
        if (!(await ownsLock().catch(() => false))) {
          throw new axios.CanceledError('Refresh lease lost');
        }
        throw error;
      }
    });
  } catch (error) {
    // Failure to coordinate is not proof that the shared login is invalid.
    if (!entered) throw new axios.CanceledError('Auth refresh lock unavailable');
    throw error;
  }
}

let refreshFlight: { expected: AuthSnapshot; promise: Promise<string> } | undefined;
async function refreshAccessToken(expected = getAuthSnapshot()): Promise<string> {
  const pending = refreshFlight?.expected;
  if (
    !pending ||
    pending.session !== expected.session ||
    pending.accessToken !== expected.accessToken ||
    pending.refreshToken !== expected.refreshToken
  ) {
    const flight = { expected, promise: performRefresh(expected) };
    flight.promise = flight.promise.finally(() => {
      if (refreshFlight === flight) refreshFlight = undefined;
    });
    refreshFlight = flight;
  }
  await refreshFlight!.promise;
  return replacementAccessToken(expected);
}

export async function refreshAccessTokenIfExpiring(withinMs: number) {
  const expiresAt = decodeJwtPayload(getAccessToken())?.exp;
  if (
    typeof expiresAt === 'number' &&
    expiresAt * 1000 - Date.now() <= withinMs &&
    getRefreshToken()
  ) {
    await refreshAccessToken();
  }
}

/** Request Interception */
requestInstance.interceptors.request.use(
  (config) => {
    if (config.noTimeout) {
      config.timeout = 0;
    }
    const current = getAuthSnapshot();
    // Account-dependent operations must use the actor captured by their caller.
    if (
      config.expectedUserId !== undefined &&
      (!Number.isFinite(config.expectedUserId) ||
        Number(decodeJwtPayload(current.accessToken)?.user_id) !== config.expectedUserId)
    ) {
      throw new axios.CanceledError('Account changed before self-service request');
    }
    if (config._auth && config._auth.session !== current.session) {
      throw new axios.CanceledError('Login changed before request dispatch');
    }
    config._auth = current;
    const token = config._auth.accessToken;
    if (!token || token === NO_AUTH) {
      return config;
    }
    config.headers = config.headers || {};
    config.headers.Authorization = 'Bearer ' + token;
    return config;
  },
  (error) => {
    return Promise.reject(error);
  }
);

/** Response Interception */
requestInstance.interceptors.response.use(
  (response) => {
    response.config.onResponseHeaders?.(response.headers);
    return response.data;
  },
  async (error) => {
    if (axios.isCancel(error)) return Promise.reject(error);
    const response = error.response;
    const originalRequest = error.config as AxiosRequestConfig | undefined;
    if (!response) {
      if (!originalRequest?.suppressGlobalError) {
        eventBus.emit(RequestEvents.SERVER_ERROR, error.message || 'Network Error');
      }

      return Promise.reject(error);
    }
    const status = response.status;

    if (shouldRefreshToken(status, originalRequest)) {
      try {
        const token = await refreshAccessToken(originalRequest?._auth);
        if (originalRequest) {
          originalRequest._retry = true;
          originalRequest.headers = originalRequest.headers || {};
          originalRequest.headers.Authorization = 'Bearer ' + token;
          return requestInstance(originalRequest);
        }
      } catch (refreshError) {
        if (axios.isCancel(refreshError)) return Promise.reject(refreshError);
        const refreshStatus = axios.isAxiosError(refreshError)
          ? refreshError.response?.status
          : undefined;
        // A transient transport/server failure is not proof that the login expired.
        if (refreshStatus !== 400 && refreshStatus !== 401 && originalRequest?._auth?.session) {
          if (!originalRequest.suppressGlobalError)
            eventBus.emit(
              RequestEvents.SERVER_ERROR,
              refreshError instanceof Error
                ? refreshError.message
                : 'Token refresh temporarily unavailable'
            );
          return Promise.reject(refreshError);
        }
        // A late failure must not invalidate a replacement login/rotation.
        if (originalRequest?._auth && !isCurrentAuth(originalRequest._auth)) {
          return Promise.reject(error);
        }
      }
    }

    const body = response.data;
    if (typeof Blob !== 'undefined' && body instanceof Blob) {
      const contentType = response.headers?.['content-type'] || body.type;
      if (/^application\/(?:json|[\w.+-]+\+json)(?:\s*;|$)/i.test(contentType)) {
        try {
          const data: unknown = JSON.parse(await body.text());
          if (data && typeof data === 'object') response.data = data;
        } catch {
          // Keep the original response and HTTP error for unreadable error bodies.
        }
      }
    }

    if (
      status === 403 &&
      response.data?.detail === 'Password change required before using this account.'
    ) {
      // Also recover older sessions that predate the persisted login hint.
      await markPasswordChangeRequired(originalRequest?._auth).catch(() => false);
      return Promise.reject(error);
    }

    const errorMessage =
      originalRequest?.errorMessages?.[status] ||
      response.data?.detail ||
      response.data?.message ||
      response.data?.msg ||
      error.message ||
      'Unknown error';

    if (status === 429 && !originalRequest?.errorMessages?.[status]) {
      // Keep compatibility with servers that predate the machine-readable header.
      const banCode =
        response.headers?.['x-xinference-error-code'] ||
        (response.data?.detail === 'Too many failed attempts. IP temporarily banned.'
          ? 'ip_banned'
          : response.data?.detail === 'Too many failed attempts for this key.'
            ? 'key_banned'
            : undefined);
      if (banCode === 'ip_banned' || banCode === 'key_banned') {
        if (!originalRequest?.suppressGlobalError) {
          const retryAfter = Number(response.headers?.['retry-after']);
          eventBus.emit<AuthBanNotification>(RequestEvents.AUTH_BANNED, {
            kind: banCode === 'ip_banned' ? 'ip' : 'key',
            remainingSeconds:
              Number.isFinite(retryAfter) && retryAfter > 0 ? Math.ceil(retryAfter) : undefined,
          });
        }
        return Promise.reject(error);
      }
    }

    const extension = validateRequestErrorExtensions(requestErrorExtensions).find((rule) =>
      rule.statuses.includes(status)
    );
    if (extension && status !== 401 && status !== 403 && status !== 499) {
      if (originalRequest?.suppressGlobalError) return Promise.reject(error);
      const release = requestManager.acquireErrorLock(extension.event);
      if (release) {
        eventBus.emit(extension.event, {
          status,
          message: normalizeExtensionMessage(errorMessage),
          error,
          release,
        });
      }
      return Promise.reject(error);
    }

    switch (status) {
      case 401: {
        if (originalRequest?._auth && !isCurrentAuth(originalRequest._auth)) {
          return Promise.reject(error);
        }
        /** trigger only once */
        if (requestManager.canHandle401()) {
          eventBus.emit<UnauthorizedNotification>(RequestEvents.UNAUTHORIZED, {
            message: errorMessage,
            auth: originalRequest?._auth,
          });
        }
        break;
      }
      case 403: {
        /** trigger only once */
        if (!originalRequest?.suppressGlobalError && requestManager.canHandle403()) {
          eventBus.emit(RequestEvents.FORBIDDEN);
        }
        break;
      }
      case 499: {
        /** Client closed the request, e.g. the user cancelled a launch — not a server error. */
        break;
      }
      default: {
        if (!originalRequest?.suppressGlobalError) {
          eventBus.emit(RequestEvents.SERVER_ERROR, `Server error: ${status} - ${errorMessage}`);
        }
      }
    }
    return Promise.reject(error);
  }
);

// Capture before Axios queues its asynchronous interceptor, including callers
// without an explicit form owner. Preserve stronger caller-provided ownership.
function bindAuth(url: string, config?: AxiosRequestConfig): AxiosRequestConfig {
  // Logout revokes the refresh token in its body, independently of a newer login.
  if (url === '/v1/auth/logout' && !config?._auth && config?.expectedUserId === undefined)
    return config ?? {};
  const auth = config?._auth ?? getAuthSnapshot();
  const id = Number(decodeJwtPayload(auth.accessToken)?.user_id);
  return {
    ...config,
    _auth: auth,
    expectedUserId: config?.expectedUserId ?? (Number.isSafeInteger(id) && id > 0 ? id : undefined),
  };
}

const request = {
  async get<T = LooseResponse>(url: string, config?: AxiosRequestConfig) {
    return requestInstance.get<LooseResponse, T>(url, bindAuth(url, config));
  },

  async post<T = LooseResponse>(url: string, data?: LooseResponse, config?: AxiosRequestConfig) {
    return requestInstance.post<LooseResponse, T, LooseResponse>(url, data, bindAuth(url, config));
  },

  async put<T = LooseResponse>(url: string, data?: LooseResponse, config?: AxiosRequestConfig) {
    return requestInstance.put<LooseResponse, T, LooseResponse>(url, data, bindAuth(url, config));
  },

  async patch<T = LooseResponse>(url: string, data?: LooseResponse, config?: AxiosRequestConfig) {
    return requestInstance.patch<LooseResponse, T, LooseResponse>(url, data, bindAuth(url, config));
  },

  async delete<T = LooseResponse>(url: string, config?: AxiosRequestConfig) {
    return requestInstance.delete<LooseResponse, T>(url, bindAuth(url, config));
  },
};
export default request;
