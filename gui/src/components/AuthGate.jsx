import { createContext, useContext, useEffect, useState } from 'react';
import {
  authLogin,
  authLogout,
  authMe,
  authRegister,
  clearAuthToken,
} from '../services/api';

const AuthContext = createContext({
  user: null,
  logout: async () => {},
});

export function useAuth() {
  return useContext(AuthContext);
}

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [checking, setChecking] = useState(true);
  const [mode, setMode] = useState('login'); // 'login' | 'register'
  const [identifier, setIdentifier] = useState('');
  const [username, setUsername] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    let mounted = true;
    authMe()
      .then((u) => {
        if (mounted) setUser(u);
      })
      .finally(() => {
        if (mounted) setChecking(false);
      });

    const handleUnauth = () => {
      clearAuthToken();
      setUser(null);
      setError('Session expired or signed out. Please sign in again.');
    };
    window.addEventListener('gf-unauthorized', handleUnauth);
    return () => {
      mounted = false;
      window.removeEventListener('gf-unauthorized', handleUnauth);
    };
  }, []);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setSubmitting(true);
    setError('');
    try {
      const res =
        mode === 'login'
          ? await authLogin(identifier, password)
          : await authRegister(username, email, password);
      setUser(res.user);
      setPassword('');
    } catch (err) {
      setError(err.message || 'Authentication failed.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleDemoLogin = async (demoUser, demoPass) => {
    setMode('login');
    setIdentifier(demoUser);
    setPassword(demoPass);
    setSubmitting(true);
    setError('');
    try {
      const res = await authLogin(demoUser, demoPass);
      setUser(res.user);
      setPassword('');
    } catch (err) {
      setError(err.message || 'Demo sign-in failed.');
    } finally {
      setSubmitting(false);
    }
  };

  const logout = async () => {
    await authLogout();
    setUser(null);
    setIdentifier('');
    setPassword('');
    setError('');
  };

  if (checking) {
    return (
      <div style={{ minHeight: '100vh', display: 'flex', alignItems: 'center', justifyContent: 'center', background: '#0b0f19', color: '#cbd5e1', fontFamily: 'Inter, system-ui, sans-serif' }}>
        <div style={{ textAlign: 'center' }}>
          <div style={{ fontSize: 32, marginBottom: 10 }}>🔐</div>
          <div style={{ fontSize: 14, fontWeight: 600 }}>Verifying GameForge AI Session...</div>
        </div>
      </div>
    );
  }

  if (!user) {
    return (
      <div style={{ minHeight: '100vh', display: 'flex', alignItems: 'center', justifyContent: 'center', padding: '1.5rem', background: 'radial-gradient(circle at top, #1e1b4b 0%, #0b0f19 60%)', color: '#f8fafc', fontFamily: 'Inter, system-ui, sans-serif' }}>
        <div style={{ width: '100%', maxWidth: 440, background: 'rgba(15, 23, 42, 0.92)', border: '1px solid rgba(99, 102, 241, 0.35)', borderRadius: 16, padding: '1.75rem', boxShadow: '0 24px 60px rgba(0,0,0,0.55)' }}>
          <div style={{ textAlign: 'center', marginBottom: '1.25rem' }}>
            <div style={{ fontSize: 34, marginBottom: 6 }}>🎮</div>
            <h1 style={{ margin: 0, fontSize: 22, fontWeight: 800, letterSpacing: '0.5px' }}>GAMEFORGE AI</h1>
            <p style={{ margin: '4px 0 0', fontSize: 12, color: '#94a3b8' }}>
              Authenticated Access &amp; Role-Based Studio Authorization
            </p>
            <div style={{ marginTop: 10, display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 11, color: '#34d399', background: 'rgba(16, 185, 129, 0.12)', border: '1px solid rgba(16, 185, 129, 0.3)', borderRadius: 99, padding: '3px 10px' }}>
              <span>🛡️</span>
              <span>Scrypt Hash • HS256 JWT + HttpOnly Cookie • RBAC</span>
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6, marginBottom: '1rem', background: '#0f172a', padding: 4, borderRadius: 10, border: '1px solid #1e293b' }}>
            <button
              type="button"
              onClick={() => { setMode('login'); setError(''); }}
              style={{
                padding: '0.5rem', borderRadius: 8, border: 'none', cursor: 'pointer', fontSize: 13, fontWeight: 600,
                background: mode === 'login' ? '#6366f1' : 'transparent',
                color: mode === 'login' ? '#fff' : '#94a3b8',
              }}
            >
              Sign In
            </button>
            <button
              type="button"
              onClick={() => { setMode('register'); setError(''); }}
              style={{
                padding: '0.5rem', borderRadius: 8, border: 'none', cursor: 'pointer', fontSize: 13, fontWeight: 600,
                background: mode === 'register' ? '#6366f1' : 'transparent',
                color: mode === 'register' ? '#fff' : '#94a3b8',
              }}
            >
              Create Account
            </button>
          </div>

          <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
            {mode === 'login' ? (
              <div>
                <label style={{ display: 'block', fontSize: 12, color: '#cbd5e1', marginBottom: 4, fontWeight: 600 }}>Username or Email</label>
                <input
                  type="text"
                  required
                  value={identifier}
                  onChange={(e) => setIdentifier(e.target.value)}
                  placeholder="creator@gameforge.ai"
                  style={{ width: '100%', boxSizing: 'border-box', padding: '0.6rem 0.75rem', borderRadius: 8, background: '#0f172a', border: '1px solid #334155', color: '#f8fafc', fontSize: 13 }}
                />
              </div>
            ) : (
              <>
                <div>
                  <label style={{ display: 'block', fontSize: 12, color: '#cbd5e1', marginBottom: 4, fontWeight: 600 }}>Username</label>
                  <input
                    type="text"
                    required
                    value={username}
                    onChange={(e) => setUsername(e.target.value)}
                    placeholder="player_one"
                    style={{ width: '100%', boxSizing: 'border-box', padding: '0.6rem 0.75rem', borderRadius: 8, background: '#0f172a', border: '1px solid #334155', color: '#f8fafc', fontSize: 13 }}
                  />
                </div>
                <div>
                  <label style={{ display: 'block', fontSize: 12, color: '#cbd5e1', marginBottom: 4, fontWeight: 600 }}>Email</label>
                  <input
                    type="email"
                    required
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="you@example.com"
                    style={{ width: '100%', boxSizing: 'border-box', padding: '0.6rem 0.75rem', borderRadius: 8, background: '#0f172a', border: '1px solid #334155', color: '#f8fafc', fontSize: 13 }}
                  />
                </div>
              </>
            )}

            <div>
              <label style={{ display: 'block', fontSize: 12, color: '#cbd5e1', marginBottom: 4, fontWeight: 600 }}>Password</label>
              <input
                type="password"
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="••••••••"
                style={{ width: '100%', boxSizing: 'border-box', padding: '0.6rem 0.75rem', borderRadius: 8, background: '#0f172a', border: '1px solid #334155', color: '#f8fafc', fontSize: 13 }}
              />
            </div>

            {error && (
              <div style={{ padding: '0.6rem 0.75rem', borderRadius: 8, background: 'rgba(239, 68, 68, 0.15)', border: '1px solid rgba(239, 68, 68, 0.4)', color: '#fca5a5', fontSize: 12 }}>
                ⚠️ {error}
              </div>
            )}

            <button
              type="submit"
              disabled={submitting}
              style={{
                padding: '0.7rem', borderRadius: 8, border: 'none', cursor: 'pointer', fontSize: 14, fontWeight: 700,
                background: 'linear-gradient(135deg, #6366f1, #8b5cf6)', color: '#ffffff', opacity: submitting ? 0.7 : 1,
              }}
            >
              {submitting ? 'Authenticating...' : mode === 'login' ? 'Sign In to Studios →' : 'Register & Sign In →'}
            </button>
          </form>

          <div style={{ marginTop: '1.25rem', paddingTop: '1rem', borderTop: '1px solid #1e293b' }}>
            <div style={{ fontSize: 11, color: '#94a3b8', marginBottom: 8, textAlign: 'center', fontWeight: 600 }}>
              Quick Evaluator Access (Role-Based Accounts)
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
              <button
                type="button"
                disabled={submitting}
                onClick={() => handleDemoLogin('creator@gameforge.ai', 'GameForge@2026')}
                style={{ padding: '0.5rem 0.6rem', borderRadius: 8, background: 'rgba(99, 102, 241, 0.14)', border: '1px solid rgba(99, 102, 241, 0.4)', color: '#c7d2fe', cursor: 'pointer', fontSize: 11, fontWeight: 600 }}
              >
                👤 Demo Creator
              </button>
              <button
                type="button"
                disabled={submitting}
                onClick={() => handleDemoLogin('admin@gameforge.ai', 'AdminForge@2026')}
                style={{ padding: '0.5rem 0.6rem', borderRadius: 8, background: 'rgba(245, 158, 11, 0.14)', border: '1px solid rgba(245, 158, 11, 0.4)', color: '#fde68a', cursor: 'pointer', fontSize: 11, fontWeight: 600 }}
              >
                🛡️ Demo Admin
              </button>
            </div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <AuthContext.Provider value={{ user, logout }}>
      {children}
    </AuthContext.Provider>
  );
}
