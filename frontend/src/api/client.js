const API_BASE = (import.meta.env.VITE_API_BASE || '').replace(/\/+$/, '');

let inMemoryAccessToken = null;
let refreshPromise = null;
let onUnauthorizedHandler = null;
let onSessionRefreshedHandler = null;

export function setAccessToken(token) {
  inMemoryAccessToken = token || null;
}

export function getAccessToken() {
  return inMemoryAccessToken;
}

export function setAuthCallbacks({ onUnauthorized, onSessionRefreshed }) {
  onUnauthorizedHandler = onUnauthorized || null;
  onSessionRefreshedHandler = onSessionRefreshed || null;
}

export async function refreshSession() {
  if (!refreshPromise) {
    refreshPromise = (async () => {
      try {
        const resp = await fetch(`${API_BASE}/api/auth/refresh`, {
          method: 'POST',
          credentials: 'include',
        });
        if (!resp.ok) {
          setAccessToken(null);
          return null;
        }
        const data = await resp.json();
        setAccessToken(data.access_token);
        if (onSessionRefreshedHandler) {
          onSessionRefreshedHandler(data);
        }
        return data;
      } catch {
        setAccessToken(null);
        return null;
      } finally {
        refreshPromise = null;
      }
    })();
  }
  return refreshPromise;
}

export async function apiFetch(path, options = {}, _retried = false) {
  const headers = new Headers(options.headers || {});
  if (inMemoryAccessToken && !headers.has('Authorization')) {
    headers.set('Authorization', `Bearer ${inMemoryAccessToken}`);
  }

  const resp = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
    credentials: 'include',
  });

  const isAuthEndpoint =
    path.startsWith('/api/auth/login') ||
    path.startsWith('/api/auth/register') ||
    path.startsWith('/api/auth/refresh');

  if (resp.status === 401 && !_retried && !isAuthEndpoint) {
    const refreshed = await refreshSession();
    if (refreshed && refreshed.access_token) {
      return apiFetch(path, options, true);
    }
    if (onUnauthorizedHandler) {
      onUnauthorizedHandler();
    }
  }

  return resp;
}

export { API_BASE };
