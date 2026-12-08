import { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import { authListUsers, checkAEStatus } from '../services/api';
import { useAuth } from './AuthGate';
import './TopBar.css';

export default function TopBar() {
  const { user, logout } = useAuth();
  const [sysStatus, setSysStatus] = useState({ online: true, text: 'Neural Services Online', allLoaded: true });
  const [showAdminUsers, setShowAdminUsers] = useState(false);
  const [adminUsers, setAdminUsers] = useState([]);
  const [adminErr, setAdminErr] = useState('');

  useEffect(() => {
    const fetchStatus = async () => {
      try {
        const res = await checkAEStatus();
        if (typeof res === 'string') {
          setSysStatus({ online: !res.includes('Offline'), text: res, allLoaded: res.includes('Loaded') });
        } else if (res) {
          setSysStatus(res);
        }
      } catch (e) {
        setSysStatus({ online: false, text: 'Backend Initializing...', allLoaded: false });
      }
    };
    fetchStatus();
    const interval = setInterval(fetchStatus, 5000);
    return () => clearInterval(interval);
  }, []);

  const openAdminModal = async () => {
    setShowAdminUsers(true);
    setAdminErr('');
    try {
      const list = await authListUsers();
      setAdminUsers(list);
    } catch (err) {
      setAdminErr(err.message || 'Access denied');
    }
  };

  const badgeColor = !sysStatus.online ? '#ef4444' : sysStatus.allLoaded ? '#10b981' : '#f59e0b';
  const badgeLabel = !sysStatus.online ? 'Backend Offline' : sysStatus.allLoaded ? 'All 5 Neural Engines Active' : 'Initializing Engines...';
  const isAdmin = user?.role === 'admin';

  return (
    <>
      <header className="topbar" style={{
        height: 64,
        background: "rgba(15, 23, 42, 0.8)",
        backdropFilter: "blur(12px)",
        borderBottom: "1px solid rgba(148, 163, 184, 0.12)",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        padding: "0 1.5rem"
      }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <Link to="/" style={{ textDecoration: "none", color: "inherit", display: "flex", alignItems: "center", gap: 8 }}>
            <span style={{ fontSize: 20 }}>⚔️</span>
            <strong style={{ fontSize: 16, letterSpacing: "1px", color: "#f8fafc", fontWeight: 800 }}>GAMEFORGE AI</strong>
          </Link>
        </div>

        <div style={{ fontSize: 13, color: "#94a3b8", display: "flex", alignItems: "center", gap: 6 }}>
          <span style={{ color: "#6366f1" }}>◆</span>
          <span>AI Game Asset Synthesis &amp; Latent Exploration Engine</span>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <div style={{
            background: "rgba(15, 23, 42, 0.6)",
            border: `1px solid ${badgeColor}44`,
            color: badgeColor,
            padding: "0.3rem 0.75rem",
            borderRadius: 20,
            fontSize: 11,
            fontWeight: 600,
            display: "flex",
            alignItems: "center",
            gap: 6
          }}>
            <span style={{ width: 7, height: 7, borderRadius: "50%", background: badgeColor, display: "inline-block" }}></span>
            {badgeLabel}
          </div>

          {user && (
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <div style={{
                display: "flex", alignItems: "center", gap: 6,
                background: "rgba(30, 41, 59, 0.85)", border: "1px solid rgba(148, 163, 184, 0.25)",
                borderRadius: 20, padding: "0.25rem 0.65rem", fontSize: 12, color: "#e2e8f0"
              }}>
                <span>{isAdmin ? '🛡️' : '👤'}</span>
                <span style={{ fontWeight: 600 }}>{user.username}</span>
                <span style={{
                  fontSize: 10, fontWeight: 700, textTransform: "uppercase",
                  padding: "1px 6px", borderRadius: 99,
                  background: isAdmin ? "rgba(245, 158, 11, 0.2)" : "rgba(99, 102, 241, 0.22)",
                  color: isAdmin ? "#fbbf24" : "#a5b4fc",
                  border: `1px solid ${isAdmin ? "rgba(245, 158, 11, 0.45)" : "rgba(99, 102, 241, 0.45)"}`
                }}>
                  {user.role}
                </span>
              </div>

              {isAdmin && (
                <button
                  type="button"
                  onClick={openAdminModal}
                  style={{
                    background: "rgba(245, 158, 11, 0.14)", border: "1px solid rgba(245, 158, 11, 0.4)",
                    color: "#fde68a", padding: "0.3rem 0.65rem", borderRadius: 8, fontSize: 11, fontWeight: 600, cursor: "pointer"
                  }}
                >
                  Users
                </button>
              )}

              <button
                type="button"
                onClick={logout}
                style={{
                  background: "rgba(239, 68, 68, 0.14)", border: "1px solid rgba(239, 68, 68, 0.4)",
                  color: "#fca5a5", padding: "0.3rem 0.7rem", borderRadius: 8, fontSize: 11, fontWeight: 700, cursor: "pointer"
                }}
              >
                Logout
              </button>
            </div>
          )}
        </div>
      </header>

      {showAdminUsers && (
        <div style={{
          position: "fixed", inset: 0, zIndex: 9999, background: "rgba(0,0,0,0.65)",
          display: "flex", alignItems: "center", justifyContent: "center", padding: "1rem"
        }}>
          <div style={{ width: "100%", maxWidth: 520, background: "#0f172a", border: "1px solid #334155", borderRadius: 12, padding: "1.25rem", color: "#f8fafc" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
              <h3 style={{ margin: 0, fontSize: 16 }}>🛡️ Admin RBAC User Registry</h3>
              <button type="button" onClick={() => setShowAdminUsers(false)} style={{ background: "transparent", border: "1px solid #334155", color: "#cbd5e1", borderRadius: 6, padding: "2px 8px", cursor: "pointer" }}>
                Close
              </button>
            </div>
            {adminErr ? (
              <div style={{ color: "#fca5a5", fontSize: 13 }}>{adminErr}</div>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: 6, maxHeight: 300, overflowY: "auto" }}>
                {adminUsers.map((u) => (
                  <div key={u.id} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "0.5rem 0.75rem", background: "#1e293b", borderRadius: 8, fontSize: 12 }}>
                    <div>
                      <strong>{u.username}</strong> <span style={{ color: "#94a3b8" }}>({u.email})</span>
                    </div>
                    <span style={{ fontSize: 10, fontWeight: 700, textTransform: "uppercase", color: u.role === 'admin' ? '#fbbf24' : '#a5b4fc' }}>
                      {u.role}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </>
  );
}
