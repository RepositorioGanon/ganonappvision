"""
Varias cámaras / módulos en paralelo: un RtspWorker por perfil persistido.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Dict, List, Optional

from .camera_store import (
    CameraProfile,
    delete_profile_disk,
    normalize_browser_facing_mode,
    persist_profile,
    profiles_from_disk,
)
from .license_service import LicenseLimitError, check_can_start_camera
from .worker import InferenceStartConfig, RtspWorker

log = logging.getLogger("ipcam.camera_manager")

_DEFAULT_INFER_LOGIN_USER = os.environ.get("SOLOMON_DEFAULT_USER", "admin")
_DEFAULT_INFER_LOGIN_PASSWORD = os.environ.get("SOLOMON_DEFAULT_PASSWORD", "admin")


def profile_to_inference(p: CameraProfile) -> InferenceStartConfig:
    tok = (p.token or "").strip() or None
    user = (p.username or "").strip() or None
    pw = (p.password or "").strip() or None
    if tok:
        user = user or None
        pw = None
    else:
        user = user or _DEFAULT_INFER_LOGIN_USER
        pw = pw or _DEFAULT_INFER_LOGIN_PASSWORD
    infer_on = bool(p.enabled_infer)
    b_ms = max(10, min(500, int(getattr(p, "browser_push_interval_ms", 45))))
    bf = normalize_browser_facing_mode(getattr(p, "browser_facing_mode", None))
    layout = getattr(p, "infer_project_layout", None) or "split"
    if layout not in ("split", "unique"):
        layout = "split"
    if layout == "unique":
        uid = (getattr(p, "unique_project_id", None) or "").strip() or (p.project_id or "").strip()
        return InferenceStartConfig(
            enabled=infer_on,
            base_url=(p.base_url or "").strip() or "https://localhost:5000",
            username=user,
            email=None,
            password=pw,
            token=tok,
            flow_url=uid or None,
            flow_url_secondary=None,
            flow_url_tertiary=None,
            verify_ssl=p.verify_ssl,
            return_data=True,
            overlay_random_colors=p.overlay_random_colors,
            browser_push_interval_ms=b_ms,
            browser_facing_mode=bf,
            infer_project_layout="unique",
        )
    fu_sec = (p.secondary_project_id or "").strip() or None
    fu_ter = (p.tertiary_project_id or "").strip() or None
    return InferenceStartConfig(
        enabled=infer_on,
        base_url=(p.base_url or "").strip() or "https://localhost:5000",
        username=user,
        email=None,
        password=pw,
        token=tok,
        flow_url=(p.project_id or "").strip() or None,
        flow_url_secondary=fu_sec,
        flow_url_tertiary=fu_ter,
        verify_ssl=p.verify_ssl,
        return_data=True,
        overlay_random_colors=p.overlay_random_colors,
        browser_push_interval_ms=b_ms,
        browser_facing_mode=bf,
        infer_project_layout="split",
    )


class CameraManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._workers: Dict[str, RtspWorker] = {}
        self._profiles: Dict[str, CameraProfile] = {}

    def bootstrap_from_disk(self, profiles: Dict[str, CameraProfile]) -> None:
        with self._lock:
            self._profiles = dict(profiles)

    def list_profiles(self) -> Dict[str, CameraProfile]:
        with self._lock:
            return dict(self._profiles)

    def upsert_profile(self, p: CameraProfile) -> CameraProfile:
        with self._lock:
            self._profiles[p.id] = p
        persist_profile(p)
        return p

    def remove_profile(self, camera_id: str) -> bool:
        self.stop(camera_id)
        with self._lock:
            ok = camera_id in self._profiles
            self._profiles.pop(camera_id, None)
        if not ok:
            return False
        delete_profile_disk(camera_id)
        return True

    def get_profile(self, camera_id: str) -> Optional[CameraProfile]:
        with self._lock:
            return self._profiles.get(camera_id)

    def worker(self, camera_id: str) -> Optional[RtspWorker]:
        with self._lock:
            return self._workers.get(camera_id)

    def count_running(self) -> int:
        with self._lock:
            n = 0
            for w in self._workers.values():
                try:
                    if w.snapshot().running:
                        n += 1
                except Exception:  # noqa: BLE001
                    continue
            return n

    def start(self, camera_id: str) -> Any:
        with self._lock:
            prof = self._profiles.get(camera_id)
            if not prof:
                raise KeyError(f"Cámara desconocida: {camera_id}")
            if camera_id in self._workers and self._workers[camera_id].snapshot().running:
                raise RuntimeError(f"La cámara {camera_id} ya está en marcha")
        running = self.count_running()
        allowed, lic = check_can_start_camera(running)
        if not allowed:
            eff = lic.get("effective_max_connections", "?")
            raise LicenseLimitError(
                f"Límite de licencia alcanzado: {running}/{eff} cámaras en marcha. "
                "Detén otra cámara o eleva el cupo en Administración."
            )
        with self._lock:
            prof = self._profiles.get(camera_id)
            if not prof:
                raise KeyError(f"Cámara desconocida: {camera_id}")
            infer = profile_to_inference(prof)
            w = RtspWorker(camera_id=camera_id, camera_name=prof.name)
            st = w.start(
                prof.rtsp_url,
                inference=infer,
                video_source=prof.video_source,
                usb_camera_index=prof.usb_camera_index,
                barcode_camera_index=prof.barcode_camera_index,
            )
            self._workers[camera_id] = w
            log.info("Cámara %s (%s) iniciada", camera_id, prof.name)
            return st

    def stop(self, camera_id: str) -> Any:
        with self._lock:
            w = self._workers.get(camera_id)
        if not w:
            return None
        st = w.stop()
        with self._lock:
            self._workers.pop(camera_id, None)
        log.info("Cámara %s detenida", camera_id)
        return st

    def stop_all(self) -> None:
        with self._lock:
            ids = list(self._workers.keys())
        for cid in ids:
            try:
                self.stop(cid)
            except Exception as exc:  # noqa: BLE001
                log.warning("stop_all %s: %s", cid, exc)

    def auto_start_all(self) -> List[str]:
        """Arranca perfiles con auto_start (sin rebasar workers ya en marcha)."""
        started: List[str] = []
        with self._lock:
            items = list(self._profiles.items())
        for cid, prof in items:
            if not prof.auto_start:
                continue
            allowed, lic = check_can_start_camera(self.count_running())
            if not allowed:
                log.warning(
                    "auto_start: límite de licencia (%s/%s); omitiendo %s y siguientes",
                    lic.get("running_cameras"),
                    lic.get("effective_max_connections"),
                    cid,
                )
                break
            try:
                self.start(cid)
                started.append(cid)
            except LicenseLimitError as exc:
                log.warning("auto_start %s: %s", cid, exc)
                break
            except Exception as exc:  # noqa: BLE001 — no tumbar el lifespan por red/config
                log.warning("auto_start %s: %s", cid, exc)
        return started

    def summary_list(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        with self._lock:
            for cid, prof in sorted(self._profiles.items(), key=lambda x: x[0]):
                w = self._workers.get(cid)
                running = bool(w and w.snapshot().running)
                out.append(
                    {
                        "id": cid,
                        "name": prof.name,
                        "video_source": prof.video_source,
                        "project_id": prof.project_id,
                        "secondary_project_id": prof.secondary_project_id or "",
                        "tertiary_project_id": prof.tertiary_project_id or "",
                        "infer_project_layout": getattr(prof, "infer_project_layout", "split") or "split",
                        "unique_project_id": getattr(prof, "unique_project_id", None) or "",
                        "auto_start": prof.auto_start,
                        "enabled_infer": prof.enabled_infer,
                        "running": running,
                        "browser_facing_mode": normalize_browser_facing_mode(
                            getattr(prof, "browser_facing_mode", None)
                        ),
                    }
                )
        return out
