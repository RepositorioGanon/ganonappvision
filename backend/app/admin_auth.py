"""Sesión simple para el panel de administración (cookie firmada en memoria)."""

from __future__ import annotations

import os
import secrets
import threading
import time
from typing import Optional

ADMIN_COOKIE_NAME = "ipcam_admin_session"
_SESSION_TTL_SEC = 12 * 3600

_sessions: dict[str, float] = {}
_lock = threading.Lock()


def admin_password() -> str:
    return (os.environ.get("IPCAM_ADMIN_PASSWORD") or "g4nonsistemas").strip()


def _session_secret() -> bytes:
    raw = (os.environ.get("IPCAM_ADMIN_SESSION_SECRET") or "ipcam-admin-dev-secret-change-me").encode()
    return raw


def verify_admin_password(password: str) -> bool:
    expected = admin_password()
    if not expected:
        return False
    return secrets.compare_digest(expected, (password or "").strip())


def create_session_token() -> str:
    token = secrets.token_urlsafe(32)
    with _lock:
        _sessions[token] = time.time() + _SESSION_TTL_SEC
    return token


def session_valid(token: Optional[str]) -> bool:
    if not token or not str(token).strip():
        return False
    now = time.time()
    with _lock:
        exp = _sessions.get(str(token).strip())
        if exp is None:
            return False
        if exp < now:
            _sessions.pop(str(token).strip(), None)
            return False
        return True


def revoke_session(token: Optional[str]) -> None:
    if not token:
        return
    with _lock:
        _sessions.pop(str(token).strip(), None)


def purge_expired_sessions() -> None:
    now = time.time()
    with _lock:
        dead = [k for k, exp in _sessions.items() if exp < now]
        for k in dead:
            _sessions.pop(k, None)
