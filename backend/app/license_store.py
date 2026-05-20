"""Persistencia del tope de cámaras elevado por administración (Vision Ganon)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

_lock = threading.Lock()


def _license_path() -> Path:
    base = Path(__file__).resolve().parent.parent / "data"
    base.mkdir(parents=True, exist_ok=True)
    return base / "license_admin.json"


def load_admin_license() -> Dict[str, Any]:
    with _lock:
        p = _license_path()
        if not p.exists():
            return {"max_connections_override": None, "notes": "", "updated_at": None}
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {"max_connections_override": None, "notes": "", "updated_at": None}
        if not isinstance(raw, dict):
            return {"max_connections_override": None, "notes": "", "updated_at": None}
        ov = raw.get("max_connections_override")
        if ov is not None:
            try:
                ov = int(ov)
                if ov < 1:
                    ov = None
            except (TypeError, ValueError):
                ov = None
        return {
            "max_connections_override": ov,
            "notes": str(raw.get("notes") or ""),
            "updated_at": raw.get("updated_at"),
        }


def save_admin_license(*, max_connections_override: Optional[int], notes: str = "") -> Dict[str, Any]:
    with _lock:
        if max_connections_override is not None:
            max_connections_override = max(1, int(max_connections_override))
        payload = {
            "max_connections_override": max_connections_override,
            "notes": (notes or "").strip()[:2000],
            "updated_at": time.time(),
        }
        _license_path().write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return dict(payload)
