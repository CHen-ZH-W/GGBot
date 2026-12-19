import { useCallback, useEffect, useRef, useState } from 'react';
import { authEvents, request } from './shared/api.js';

export function useAuth() {
  const [state, setState] = useState({ ready: false, gate: false });
  const revision = useRef(0);
  const show = useCallback((error = '') => {
    revision.current++;
    setState({ gate: true, ready: false, error });
  }, []);
  const check = useCallback(async () => {
    const version = ++revision.current;
    try {
      const result = await request('/api/auth/status', { cache: 'no-store' });
      if (version !== revision.current) return false;
      setState({ ready: !!result.authenticated, gate: !result.authenticated, required: result.required });
      return !!result.authenticated;
    } catch {
      if (version === revision.current) show('Cannot connect to the server. Try signing in again.');
      return false;
    }
  }, [show]);
  useEffect(() => {
    const expired = () => show('Sign in to continue.');
    authEvents.addEventListener('signin', expired);
    check();
    return () => {
      revision.current++;
      authEvents.removeEventListener('signin', expired);
    };
  }, [check, show]);
  async function login(token) {
    try {
      await request('/api/auth/login', { method: 'POST', body: { token } });
      await check();
    } catch (e) {
      show(e.message);
    }
  }
  async function logout() {
    try {
      await request('/api/auth/logout', { method: 'POST' });
      show();
    } catch (e) {
      alert(e.message);
    }
  }
  return { ...state, check, login, logout };
}

export function AuthGate({ auth }) {
  if (!auth.gate) return null;
  return (
    <section id="authGate" className="auth-gate" aria-labelledby="authTitle">
      <form
        id="authForm"
        className="auth-form"
        onSubmit={(e) => {
          e.preventDefault();
          auth.login(e.currentTarget.elements.token.value);
        }}
      >
        <h1 id="authTitle">Sign in to GGBot</h1>
        <label htmlFor="authToken">Access token</label>
        <input
          id="authToken"
          name="token"
          autoFocus
          type="password"
          autoComplete="current-password"
          required
        />
        <p id="authError" role="alert">
          {auth.error}
        </p>
        <button type="submit">Sign in</button>
      </form>
    </section>
  );
}
