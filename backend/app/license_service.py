"""Licencias: Solomon nativo + tope elevado por administrador; límite de cámaras en marcha."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

from . import solomon_client
from .license_store import load_admin_license, save_admin_license

log = logging.getLogger("ipcam.license")

_DEFAULT_INFER_LOGIN_USER = os.environ.get("SOLOMON_DEFAULT_USER", "admin")
_DEFAULT_INFER_LOGIN_PASSWORD = os.environ.get("SOLOMON_DEFAULT_PASSWORD", "admin")


class LicenseLimitError(RuntimeError):
    """No se puede arrancar otra cámara: cupo de conexiones agotado."""


class LicenseOverrideError(ValueError):
    """Tope admin inválido (p. ej. menor que la licencia Solomon)."""


def resolve_solomon_token(
    *,
    base_url: Optional[str] = None,
    verify_ssl: bool = False,
    username: Optional[str] = None,
    password: Optional[str] = None,
    token: Optional[str] = None,
) -> str:
    tok = (token or "").strip() or (os.environ.get("SOLOMON_BEARER_TOKEN") or "").strip()
    if tok:
        return tok
    bu = (base_url or os.environ.get("SOLOMON_BASE_URL") or "https://localhost:5000").strip()
    user = (username or "").strip() or _DEFAULT_INFER_LOGIN_USER
    pw = (password or "").strip() or _DEFAULT_INFER_LOGIN_PASSWORD
    return solomon_client.login(bu, username=user, password=pw, verify_ssl=verify_ssl)


def fetch_solomon_license(
    *,
    base_url: Optional[str] = None,
    verify_ssl: bool = False,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    bu = (base_url or os.environ.get("SOLOMON_BASE_URL") or "https://localhost:5000").strip()
    tok = resolve_solomon_token(base_url=bu, verify_ssl=verify_ssl, token=token)
    version_payload = solomon_client.get_server_version(bu, tok, verify_ssl=verify_ssl)
    devices_payload = solomon_client.get_devices(bu, tok, verify_ssl=verify_ssl)
    data = version_payload.get("data") if isinstance(version_payload, dict) else {}
    if not isinstance(data, dict):
        data = {}
    try:
        solomon_max = int(data.get("max_connections") or 0)
    except (TypeError, ValueError):
        solomon_max = 0
    dev_block = devices_payload.get("data") if isinstance(devices_payload, dict) else {}
    devices: List[Dict[str, Any]] = []
    solomon_device_total = 0
    if isinstance(dev_block, dict):
        try:
            solomon_device_total = int(dev_block.get("total") or 0)
        except (TypeError, ValueError):
            solomon_device_total = 0
        raw_dev = dev_block.get("device")
        if isinstance(raw_dev, list):
            devices = [d for d in raw_dev if isinstance(d, dict)]
    return {
        "solomon_ok": bool(version_payload.get("result")) if isinstance(version_payload, dict) else False,
        "solomon_message": str(version_payload.get("message") or "") if isinstance(version_payload, dict) else "",
        "solomon_max_connections": solomon_max,
        "available_quotes": data.get("available_quotes"),
        "available_tool": data.get("available_tool") if isinstance(data.get("available_tool"), list) else [],
        "server_version": str(data.get("server_version") or ""),
        "devices": devices,
        "solomon_device_total": solomon_device_total,
        "devices_ok": bool(devices_payload.get("result")) if isinstance(devices_payload, dict) else False,
    }


def _solomon_floor(solomon_max: int) -> int:
    return max(1, int(solomon_max) if solomon_max > 0 else 1)


def effective_max_connections(solomon_max: int) -> Tuple[int, Optional[int], str]:
    """
    Devuelve (effective_max, admin_override, source_label).
    Override admin solo eleva: debe ser >= max_connections de Solomon; si no, se ignora.
    """
    sm = _solomon_floor(solomon_max)
    admin = load_admin_license()
    ov = admin.get("max_connections_override")
    if ov is not None:
        try:
            n = max(1, int(ov))
            if n >= sm:
                return n, n, "admin_override"
            # Valor guardado por debajo de Solomon (legacy): no reduce el cupo.
            return sm, n, "solomon_native"
        except (TypeError, ValueError):
            pass
    return sm, None, "solomon_native"


def build_license_status(*, running_cameras: int) -> Dict[str, Any]:
    """Resumen para API / panel admin."""
    verify_ssl = os.environ.get("SOLOMON_VERIFY_SSL", "").strip().lower() in ("1", "true", "yes")
    solomon_err: Optional[str] = None
    solomon_max = 0
    solomon_extra: Dict[str, Any] = {}
    try:
        sl = fetch_solomon_license(verify_ssl=verify_ssl)
        solomon_max = int(sl.get("solomon_max_connections") or 0)
        solomon_extra = sl
    except Exception as exc:  # noqa: BLE001
        solomon_err = str(exc)[:500]
        log.warning("fetch_solomon_license: %s", exc)

    eff, admin_ov, source = effective_max_connections(solomon_max)
    admin_cfg = load_admin_license()
    slots_left = max(0, eff - int(running_cameras))
    sm_floor = _solomon_floor(solomon_max) if solomon_max > 0 else None
    ov_stored = admin_cfg.get("max_connections_override")
    override_ignored = (
        ov_stored is not None
        and sm_floor is not None
        and int(ov_stored) < sm_floor
        and source == "solomon_native"
    )

    return {
        "running_cameras": int(running_cameras),
        "effective_max_connections": eff,
        "slots_available": slots_left,
        "license_source": source,
        "solomon_max_connections": solomon_max if solomon_max > 0 else None,
        "min_admin_override": sm_floor,
        "admin_override_ignored": override_ignored,
        "admin_max_connections_override": admin_ov,
        "admin_notes": admin_cfg.get("notes") or "",
        "admin_updated_at": admin_cfg.get("updated_at"),
        "solomon_error": solomon_err,
        "solomon": solomon_extra if solomon_err is None else None,
        "at_limit": running_cameras >= eff,
    }


def check_can_start_camera(running_cameras: int) -> Tuple[bool, Dict[str, Any]]:
    status = build_license_status(running_cameras=running_cameras)
    ok = int(status["running_cameras"]) < int(status["effective_max_connections"])
    return ok, status


def set_admin_override(max_connections: Optional[int], notes: str = "") -> Dict[str, Any]:
    """Solo permite elevar el cupo respecto a Solomon; `max_connections=None` quita el tope admin."""
    if max_connections is not None:
        verify_ssl = os.environ.get("SOLOMON_VERIFY_SSL", "").strip().lower() in ("1", "true", "yes")
        sl = fetch_solomon_license(verify_ssl=verify_ssl)
        solomon_max = int(sl.get("solomon_max_connections") or 0)
        floor = _solomon_floor(solomon_max)
        n = max(1, int(max_connections))
        if n < floor:
            raise LicenseOverrideError(
                f"El tope ({n}) no puede ser menor que la licencia Solomon (max_connections={floor}). "
                "Solo puedes elevar el cupo, no reducirlo por debajo del nativo."
            )
        max_connections = n
    saved = save_admin_license(max_connections_override=max_connections, notes=notes)
    return {"saved": saved}
