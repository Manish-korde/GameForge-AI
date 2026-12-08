"""
Lightweight Authentication & Role-Based Authorization service for GameForge AI.

Uses Python standard-library cryptography only (zero extra dependencies):
- Salted scrypt password hashing (hashlib.scrypt + hmac.compare_digest)
- Signed HS256 JWT tokens with jti server-side revocation on logout
- SQLite user, revocation, and per-user saved-asset ownership tables
- Sliding-window brute-force login/register rate limiting
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import tempfile
import threading
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

from fastapi import Depends, HTTPException, Request, Response

AUTH_COOKIE_NAME = "gf_token"
TOKEN_TTL_SECONDS = 12 * 3600  # 12 hours
MAX_AUTH_ATTEMPTS = 12
RATE_WINDOW_SECONDS = 60

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _resolve_db_path() -> str:
    env_db = os.environ.get("GAMEFORGE_AUTH_DB")
    if env_db:
        return env_db
    candidate_dirs = [_BASE_DIR, tempfile.gettempdir()]
    for d in candidate_dirs:
        try:
            os.makedirs(d, exist_ok=True)
            probe = os.path.join(d, ".gf_write_probe")
            with open(probe, "w", encoding="utf-8") as f:
                f.write("ok")
            os.remove(probe)
            return os.path.join(d, "gameforge_auth.db")
        except Exception:
            continue
    return "file:gameforge_auth?mode=memory&cache=shared"


DEFAULT_DB_PATH = _resolve_db_path()
_SECRET_DIR = _BASE_DIR if os.access(_BASE_DIR, os.W_OK) else tempfile.gettempdir()
_SECRET_PATH = os.path.join(_SECRET_DIR, ".auth_secret")

_db_lock = threading.RLock()
_rate_lock = threading.Lock()
_rate_buckets: Dict[str, List[float]] = defaultdict(list)


def _load_or_create_jwt_secret() -> bytes:
    env_secret = os.environ.get("GAMEFORGE_JWT_SECRET")
    if env_secret:
        return env_secret.encode("utf-8")
    if os.path.exists(_SECRET_PATH):
        with open(_SECRET_PATH, "r", encoding="utf-8") as f:
            val = f.read().strip()
            if len(val) >= 32:
                return val.encode("utf-8")
    val = secrets.token_hex(32)
    try:
        with open(_SECRET_PATH, "w", encoding="utf-8") as f:
            f.write(val)
        os.chmod(_SECRET_PATH, 0o600)
    except Exception:
        pass
    return val.encode("utf-8")


_JWT_SECRET = _load_or_create_jwt_secret()


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(txt: str) -> bytes:
    pad = "=" * (-len(txt) % 4)
    return base64.urlsafe_b64decode(txt + pad)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, salt_hex, dk_hex = stored_hash.split("$", 2)
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(dk_hex)
        actual = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def create_jwt_token(user: Dict[str, Any]) -> Dict[str, Any]:
    now = int(time.time())
    exp = now + TOKEN_TTL_SECONDS
    jti = secrets.token_hex(16)
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    payload_obj = {
        "sub": str(user["id"]),
        "username": user["username"],
        "email": user["email"],
        "role": user["role"],
        "jti": jti,
        "iat": now,
        "exp": exp,
    }
    payload = _b64url_encode(json.dumps(payload_obj, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = _b64url_encode(hmac.new(_JWT_SECRET, signing_input, hashlib.sha256).digest())
    return {"token": f"{header}.{payload}.{sig}", "jti": jti, "exp": exp}


def decode_and_verify_jwt(token: str) -> Optional[Dict[str, Any]]:
    try:
        parts = token.strip().split(".")
        if len(parts) != 3:
            return None
        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = _b64url_encode(hmac.new(_JWT_SECRET, signing_input, hashlib.sha256).digest())
        if not hmac.compare_digest(sig_b64, expected_sig):
            return None
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        jti = payload.get("jti")
        if not jti or is_token_revoked(jti):
            return None
        return payload
    except Exception:
        return None


_mem_anchor_conn: Optional[sqlite3.Connection] = None


def _get_conn() -> sqlite3.Connection:
    global _mem_anchor_conn
    is_uri = DEFAULT_DB_PATH.startswith("file:")
    if is_uri and _mem_anchor_conn is None:
        _mem_anchor_conn = sqlite3.connect(DEFAULT_DB_PATH, uri=True, check_same_thread=False)
    conn = sqlite3.connect(DEFAULT_DB_PATH, uri=is_uri, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_auth_db() -> None:
    """Initializes SQLite tables and seeds idempotent demo Creator & Admin accounts."""
    global DEFAULT_DB_PATH
    with _db_lock:
        try:
            conn = _get_conn()
        except sqlite3.OperationalError:
            DEFAULT_DB_PATH = os.path.join(tempfile.gettempdir(), "gameforge_auth.db")
            try:
                conn = _get_conn()
            except sqlite3.OperationalError:
                DEFAULT_DB_PATH = "file:gameforge_auth?mode=memory&cache=shared"
                conn = _get_conn()
        try:
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
            except sqlite3.OperationalError:
                pass
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'creator',
                    created_at INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS revoked_tokens (
                    jti TEXT PRIMARY KEY,
                    exp INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_assets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    asset_type TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    data_json TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                )
                """
            )
            now = int(time.time())
            demo_accounts = [
                ("creator", "creator@gameforge.ai", "GameForge@2026", "creator"),
                ("admin", "admin@gameforge.ai", "AdminForge@2026", "admin"),
            ]
            for uname, email, raw_pw, role in demo_accounts:
                row = conn.execute(
                    "SELECT id FROM users WHERE LOWER(username)=LOWER(?) OR LOWER(email)=LOWER(?)",
                    (uname, email),
                ).fetchone()
                if row is None:
                    conn.execute(
                        "INSERT INTO users (username, email, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?)",
                        (uname, email, hash_password(raw_pw), role, now),
                    )
            conn.commit()
        finally:
            conn.close()


def is_token_revoked(jti: str) -> bool:
    with _db_lock:
        conn = _get_conn()
        try:
            row = conn.execute("SELECT jti FROM revoked_tokens WHERE jti = ?", (jti,)).fetchone()
            return row is not None
        finally:
            conn.close()


def revoke_token(jti: str, exp: int) -> None:
    now = int(time.time())
    with _db_lock:
        conn = _get_conn()
        try:
            conn.execute("DELETE FROM revoked_tokens WHERE exp < ?", (now,))
            conn.execute("INSERT OR IGNORE INTO revoked_tokens (jti, exp) VALUES (?, ?)", (jti, int(exp)))
            conn.commit()
        finally:
            conn.close()


def check_rate_limit(client_key: str) -> None:
    now = time.time()
    with _rate_lock:
        attempts = [t for t in _rate_buckets[client_key] if now - t < RATE_WINDOW_SECONDS]
        _rate_buckets[client_key] = attempts
        if len(attempts) >= MAX_AUTH_ATTEMPTS:
            raise HTTPException(
                status_code=429,
                detail="Too many authentication attempts. Please wait 60 seconds and retry.",
            )
        attempts.append(now)


def register_user(username: str, email: str, password: str) -> Dict[str, Any]:
    uname = (username or "").strip()
    mail = (email or "").strip().lower()
    if len(uname) < 3 or len(uname) > 32 or not re.match(r"^[A-Za-z0-9_.-]+$", uname):
        raise HTTPException(status_code=400, detail="Username must be 3-32 characters (letters, numbers, _, ., -).")
    if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", mail):
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    if len(password or "") < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")

    now = int(time.time())
    with _db_lock:
        conn = _get_conn()
        try:
            existing = conn.execute(
                "SELECT id FROM users WHERE LOWER(username)=LOWER(?) OR LOWER(email)=LOWER(?)",
                (uname, mail),
            ).fetchone()
            if existing is not None:
                raise HTTPException(status_code=409, detail="Username or email is already registered.")
            # Public self-registration is strictly scoped to standard 'creator' role (prevents privilege escalation)
            cur = conn.execute(
                "INSERT INTO users (username, email, password_hash, role, created_at) VALUES (?, ?, ?, 'creator', ?)",
                (uname, mail, hash_password(password), now),
            )
            conn.commit()
            user_id = cur.lastrowid
            return {"id": user_id, "username": uname, "email": mail, "role": "creator", "created_at": now}
        finally:
            conn.close()


def authenticate_user(identifier: str, password: str) -> Dict[str, Any]:
    ident = (identifier or "").strip()
    if not ident or not password:
        raise HTTPException(status_code=401, detail="Invalid username/email or password.")
    with _db_lock:
        conn = _get_conn()
        try:
            row = conn.execute(
                "SELECT id, username, email, password_hash, role, created_at FROM users WHERE LOWER(username)=LOWER(?) OR LOWER(email)=LOWER(?)",
                (ident, ident),
            ).fetchone()
            if row is None or not verify_password(password, row["password_hash"]):
                raise HTTPException(status_code=401, detail="Invalid username/email or password.")
            return {
                "id": row["id"],
                "username": row["username"],
                "email": row["email"],
                "role": row["role"],
                "created_at": row["created_at"],
            }
        finally:
            conn.close()


def list_all_users() -> List[Dict[str, Any]]:
    with _db_lock:
        conn = _get_conn()
        try:
            rows = conn.execute(
                "SELECT id, username, email, role, created_at FROM users ORDER BY id ASC"
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


def extract_token_from_request(request: Request) -> Optional[str]:
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        tok = auth_header[7:].strip()
        if tok:
            return tok
    cookie_tok = request.cookies.get(AUTH_COOKIE_NAME)
    if cookie_tok:
        return cookie_tok.strip()
    return None


def get_current_user(request: Request) -> Dict[str, Any]:
    token = extract_token_from_request(request)
    if not token:
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Please sign in to access GameForge AI.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    payload = decode_and_verify_jwt(token)
    if not payload:
        raise HTTPException(
            status_code=401,
            detail="Session expired, invalid, or logged out. Please sign in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return {
        "id": int(payload["sub"]),
        "username": payload["username"],
        "email": payload["email"],
        "role": payload["role"],
        "jti": payload["jti"],
        "exp": int(payload["exp"]),
    }


def require_admin(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin role required for this action.")
    return user


def set_auth_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=AUTH_COOKIE_NAME,
        value=token,
        max_age=TOKEN_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        path="/",
    )


def clear_auth_cookie(response: Response) -> None:
    response.delete_cookie(key=AUTH_COOKIE_NAME, path="/")


def list_user_assets(user_id: int) -> List[Dict[str, Any]]:
    with _db_lock:
        conn = _get_conn()
        try:
            rows = conn.execute(
                "SELECT id, user_id, title, asset_type, model_name, data_json, created_at FROM user_assets WHERE user_id = ? ORDER BY id DESC",
                (user_id,),
            ).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                try:
                    item["data"] = json.loads(item.pop("data_json"))
                except Exception:
                    item["data"] = {}
                out.append(item)
            return out
        finally:
            conn.close()


def create_user_asset(user_id: int, title: str, asset_type: str, model_name: str, data: Dict[str, Any]) -> Dict[str, Any]:
    now = int(time.time())
    clean_title = (title or "Generated Asset").strip()[:120]
    with _db_lock:
        conn = _get_conn()
        try:
            cur = conn.execute(
                "INSERT INTO user_assets (user_id, title, asset_type, model_name, data_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (user_id, clean_title, asset_type[:40], model_name[:60], json.dumps(data or {}), now),
            )
            conn.commit()
            return {
                "id": cur.lastrowid,
                "user_id": user_id,
                "title": clean_title,
                "asset_type": asset_type,
                "model_name": model_name,
                "data": data or {},
                "created_at": now,
            }
        finally:
            conn.close()


def delete_user_asset(item_id: int, current_user: Dict[str, Any]) -> Dict[str, Any]:
    with _db_lock:
        conn = _get_conn()
        try:
            row = conn.execute("SELECT id, user_id FROM user_assets WHERE id = ?", (item_id,)).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail="Saved asset not found.")
            if int(row["user_id"]) != int(current_user["id"]) and current_user.get("role") != "admin":
                raise HTTPException(status_code=403, detail="Forbidden: you do not own this saved asset.")
            conn.execute("DELETE FROM user_assets WHERE id = ?", (item_id,))
            conn.commit()
            return {"status": "deleted", "id": item_id}
        finally:
            conn.close()


# Ensure SQLite schema and demo accounts exist immediately on import
init_auth_db()
