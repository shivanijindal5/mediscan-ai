import React, { createContext, useContext, useState, useEffect, useCallback } from 'react';
import { apiFetch, refreshSession, setAccessToken, setAuthCallbacks } from '../api/client';

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [accessToken, setTokenState] = useState(null);
  const [loading, setLoading] = useState(true);

  const clearSession = useCallback(() => {
    setAccessToken(null);
    setTokenState(null);
    setUser(null);
    try {
      localStorage.removeItem('mediscan_history');
    } catch {
      // ignore storage errors
    }
  }, []);

  useEffect(() => {
    setAuthCallbacks({
      onUnauthorized: clearSession,
      onSessionRefreshed: (data) => {
        setTokenState(data.access_token || null);
        if (data.user) {
          setUser(data.user);
        }
      },
    });
  }, [clearSession]);

  // Restore session on page reload via httpOnly refresh cookie
  useEffect(() => {
    let cancelled = false;
    (async () => {
      const data = await refreshSession();
      if (!cancelled) {
        if (data && data.access_token) {
          setTokenState(data.access_token);
          setUser(data.user || null);
        } else {
          clearSession();
        }
        setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [clearSession]);

  const login = async (email, password) => {
    const resp = await apiFetch('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password }),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.detail || 'Login failed.');
    }
    setAccessToken(data.access_token);
    setTokenState(data.access_token);
    setUser(data.user);
    return data.user;
  };

  const register = async (fullName, email, password) => {
    const resp = await apiFetch('/api/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ full_name: fullName, email, password }),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const detail = Array.isArray(data.detail)
        ? data.detail.map((d) => d.msg).join(' ')
        : data.detail;
      throw new Error(detail || 'Registration failed.');
    }
    return data.user;
  };

  const logout = async () => {
    try {
      await apiFetch('/api/auth/logout', { method: 'POST' });
    } finally {
      clearSession();
    }
  };

  return (
    <AuthContext.Provider value={{ user, accessToken, loading, login, register, logout }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return ctx;
}
