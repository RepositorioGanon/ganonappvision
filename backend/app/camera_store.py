"""
Persistencia de perfiles de cámara (JSON) para modo multi‑worker.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

_VALID_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")


def normalize_browser_facing_mode(raw: Any) -> str:
    """Modo navegador getUserMedia: user (frontal) o environment (trasera)."""
    if str(raw or "").strip().lower() == "environment":
        return "environment"
    return "user"


def _profiles_path() -> Path:
    base = Path(__file__).resolve().parent.parent / "data"
    base.mkdir(parents=True, exist_ok=True)
    return base / "cameras.json"


@dataclass
class CameraProfile:
    """Una cámara / módulo registrado — credenciales en claro como el resto de la app."""

    id: str
    name: str
    video_source: str = "rtsp"
    rtsp_url: str = "rtsp://127.0.0.1:8554/cam"
    usb_camera_index: int = 0
    barcode_camera_index: int = 0
    base_url: str = "https://localhost:5000"
    username: Optional[str] = None
    password: Optional[str] = None
    token: Optional[str] = None
    project_id: str = "1"
    secondary_project_id: Optional[str] = None
    tertiary_project_id: Optional[str] = None
    # "split" = primario + secundario + terciario; "unique" = un solo Project ID (sin flujos auxiliares).
    infer_project_layout: str = "split"
    unique_project_id: Optional[str] = None
    verify_ssl: bool = False
    overlay_random_colors: bool = False
    auto_start: bool = True
    enabled_infer: bool = True
    # Solo modo vídeo desde el navegador: período entre envíos JPEG al backend (ms).
    browser_push_interval_ms: int = 45
    # Solo modo navegador: getUserMedia facingMode (user=frontal, environment=trasera).
    browser_facing_mode: str = "user"

    def to_json_dict(self) -> Dict[str, Any]:
        return asdict(self)


def sanitize_camera_id(raw: str) -> str:
    s = (raw or "").strip()
    if not s or not _VALID_ID.fullmatch(s):
        raise ValueError(
            "id: 1‑64 caracteres, alfanumérico inicial; permitidos . _ -"
        )
    return s


def load_profiles_raw() -> List[Dict[str, Any]]:
    p = _profiles_path()
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict)]
    except (json.JSONDecodeError, OSError):
        pass
    return []


def save_profiles_raw(rows: List[Dict[str, Any]]) -> None:
    p = _profiles_path()
    p.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def profiles_from_disk() -> Dict[str, CameraProfile]:
    out: Dict[str, CameraProfile] = {}
    for row in load_profiles_raw():
        try:
            _layout_raw = str(row.get("infer_project_layout") or "split").strip().lower()
            _layout = _layout_raw if _layout_raw in ("split", "unique") else "split"
            prof = CameraProfile(
                id=sanitize_camera_id(str(row["id"])),
                name=str(row.get("name") or row["id"]),
                video_source=str(row.get("video_source") or "rtsp"),
                rtsp_url=str(row.get("rtsp_url") or "rtsp://127.0.0.1:8554/cam"),
                usb_camera_index=max(0, int(row.get("usb_camera_index") or 0)),
                barcode_camera_index=max(0, int(row.get("barcode_camera_index") or 0)),
                base_url=str(row.get("base_url") or "https://localhost:5000"),
                username=_opt_str(row.get("username")),
                password=_opt_str(row.get("password")),
                token=_opt_str(row.get("token")),
                project_id=str(row.get("project_id") or row.get("flow_url") or "1"),
                secondary_project_id=_opt_str(
                    row.get("secondary_project_id") or row.get("secondary_project")
                ),
                tertiary_project_id=_opt_str(
                    row.get("tertiary_project_id") or row.get("tertiary_project")
                ),
                infer_project_layout=_layout,
                unique_project_id=_opt_str(row.get("unique_project_id")),
                verify_ssl=bool(row.get("verify_ssl")),
                overlay_random_colors=bool(row.get("overlay_random_colors")),
                auto_start=bool(row.get("auto_start", True)),
                enabled_infer=bool(row.get("enabled_infer", True)),
                browser_push_interval_ms=_clamp_browser_push_interval_ms(
                    row.get("browser_push_interval_ms", 45)
                ),
                browser_facing_mode=normalize_browser_facing_mode(
                    row.get("browser_facing_mode") or row.get("browser_facing")
                ),
            )
            out[prof.id] = prof
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _clamp_browser_push_interval_ms(raw: Any) -> int:
    try:
        n = int(raw)
    except (TypeError, ValueError):
        n = 45
    return max(10, min(500, n))


def _opt_str(v: Any) -> Optional[str]:
    if v is None:
        return None
    s = str(v).strip()
    return s or None


def ensure_default_profiles(
    *,
    default_project: str,
    default_base_url: str,
    default_rtsp: str,
) -> Dict[str, CameraProfile]:
    """
    Si no existe archivo o está vacío, crea una cámara `cam-default`.
    """
    p = _profiles_path()
    if p.exists() and load_profiles_raw():
        return profiles_from_disk()
    proj = os.environ.get("SOLOMON_DEFAULT_PROJECT_ID", default_project)
    tok = os.environ.get("SOLOMON_BEARER_TOKEN", "").strip() or None
    user = os.environ.get("SOLOMON_DEFAULT_USER", "").strip() or None
    pw = os.environ.get("SOLOMON_DEFAULT_PASSWORD", "").strip() or None
    prof = CameraProfile(
        id="cam-default",
        name="Principal",
        video_source="rtsp",
        rtsp_url=default_rtsp,
        base_url=default_base_url,
        username=user,
        password=pw if not tok else None,
        token=tok,
        project_id=proj,
        auto_start=True,
        enabled_infer=True,
    )
    save_profiles_raw([prof.to_json_dict()])
    return {prof.id: prof}


def persist_profile(prof: CameraProfile) -> None:
    rows = load_profiles_raw()
    nid = prof.id
    replaced = False
    for i, row in enumerate(rows):
        if isinstance(row, dict) and str(row.get("id")) == nid:
            rows[i] = prof.to_json_dict()
            replaced = True
            break
    if not replaced:
        rows.append(prof.to_json_dict())
    save_profiles_raw(rows)


def delete_profile_disk(camera_id: str) -> bool:
    rows = load_profiles_raw()
    nid = sanitize_camera_id(camera_id)
    new_rows = [r for r in rows if not (isinstance(r, dict) and str(r.get("id")) == nid)]
    if len(new_rows) == len(rows):
        return False
    save_profiles_raw(new_rows)
    return True
