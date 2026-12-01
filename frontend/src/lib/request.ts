import axios from 'axios';
import type { AxiosRequestConfig } from 'axios';
import { RequestEvents, NO_AUTH } from '@/constants';
import { eventBus } from '@/lib/event-bus';
import { requestManager } from '@/lib/request-manager';
import { validateRequestErrorExtensions } from '@/lib/request-extension-types';
import { requestErrorExtensions } from '@/lib/request-extensions';
import { decodeJwtPayload, getApiUrl } from '@/lib/utils';
import {
  getAccessToken,
  getRefreshToken,
  setAccessToken,
  setRefreshToken,
} from '@/lib/auth-storage';

declare module 'axios' {
  export interface AxiosRequestConfig {
    noTimeout?: boolean;
    skipAuthRefresh?: boolean;
    _retry?: boolean;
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

let refreshTokenPromise: Promise<string> | null = null;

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

async function refreshAccessToken(): Promise<string> {
  if (!refreshTokenPromise) {
    refreshTokenPromise = (async () => {
      const refreshToken = getRefreshToken();
      if (!refreshToken) {
        throw new Error('Missing refresh token');
      }

      const response = await axios.post<TokenResponse>(
        `${getApiUrl()}/v1/auth/refresh`,
        { refresh_token: refreshToken },
        { timeout: 10_000 }
      );
      const accessToken = response.data?.access_token;

      if (!accessToken) {
        throw new Error('Missing access token');
      }

      setAccessToken(accessToken);
      if (response.data?.refresh_token) {
        setRefreshToken(response.data.refresh_token);
      }

      return accessToken;
    })().finally(() => {
      refreshTokenPromise = null;
    });
  }

  return refreshTokenPromise;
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
    const token = getAccessToken();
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
    return response.data;
  },
  async (error) => {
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
        const token = await refreshAccessToken();
        if (originalRequest) {
          originalRequest._retry = true;
          originalRequest.headers = originalRequest.headers || {};
          originalRequest.headers.Authorization = 'Bearer ' + token;
          return requestInstance(originalRequest);
        }
      } catch {
        // Keep the existing 401/403/default handling below when refresh fails.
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
        /** trigger only once */
        if (requestManager.canHandle401()) {
          eventBus.emit(RequestEvents.UNAUTHORIZED, errorMessage);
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

const request = {
  get<T = LooseResponse>(url: string, config?: AxiosRequestConfig) {
    return requestInstance.get<LooseResponse, T>(url, config);
  },

  post<T = LooseResponse>(url: string, data?: LooseResponse, config?: AxiosRequestConfig) {
    return requestInstance.post<LooseResponse, T, LooseResponse>(url, data, config);
  },

  put<T = LooseResponse>(url: string, data?: LooseResponse, config?: AxiosRequestConfig) {
    return requestInstance.put<LooseResponse, T, LooseResponse>(url, data, config);
  },

  patch<T = LooseResponse>(url: string, data?: LooseResponse, config?: AxiosRequestConfig) {
    return requestInstance.patch<LooseResponse, T, LooseResponse>(url, data, config);
  },

  delete<T = LooseResponse>(url: string, config?: AxiosRequestConfig) {
    return requestInstance.delete<LooseResponse, T>(url, config);
  },
};
export default request;
