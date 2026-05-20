import json
import logging
import os
import re
import time
import urllib.parse
from contextlib import asynccontextmanager
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional, Tuple

import requests
import urllib3
from fastapi import Cookie, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import admin_auth
from .camera_manager import CameraManager, profile_to_inference
from .camera_store import CameraProfile, ensure_default_profiles, normalize_browser_facing_mode, sanitize_camera_id
from .license_service import (
    LicenseLimitError,
    LicenseOverrideError,
    build_license_status,
    set_admin_override,
)
from .admin_ui import ADMIN_JS, ADMIN_MAIN
from .server_metrics import get_server_metrics
from .worker import (
    InferenceStartConfig,
    RtspWorker,
    WorkerState,
    get_infer_input_placeholder_jpeg,
    get_preview_placeholder_jpeg,
)

def _configure_quiet_console_logging() -> None:
    """Menos ruido en consola: sin access log HTTP ni mensajes INFO."""
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s %(message)s",
    )
    logging.getLogger().setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").disabled = True
    for name in ("uvicorn", "uvicorn.error", "fastapi", "watchfiles", "ipcam", "ipcam.worker", "ipcam.mask", "ipcam.solomon"):
        logging.getLogger(name).setLevel(logging.WARNING)


_configure_quiet_console_logging()

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

_status_log = logging.getLogger("ipcam.status")
_status_log_throttle: Dict[str, float] = {}


def _apply_status_debug_from_env() -> None:
    """Activa logs de diagnóstico para /worker/status (ver IPCAM_DEBUG_STATUS)."""
    if os.environ.get("IPCAM_DEBUG_STATUS", "").strip().lower() in ("1", "true", "yes"):
        _status_log.setLevel(logging.INFO)
    else:
        _status_log.setLevel(logging.WARNING)


_apply_status_debug_from_env()


def _throttled_status_log(key: str, msg: str, *args: Any) -> None:
    if not _status_log.isEnabledFor(logging.INFO):
        return
    now = time.time()
    last = _status_log_throttle.get(key, 0.0)
    if now - last < 5.0:
        return
    _status_log_throttle[key] = now
    _status_log.info(msg, *args)


camera_manager = CameraManager()

# Fijo según tus curls (meta-proxy).
SOLOMON_BASE_URL = os.environ.get("SOLOMON_BASE_URL", "https://localhost:5000")


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    _configure_quiet_console_logging()
    _apply_status_debug_from_env()
    profs = ensure_default_profiles(
        default_project=os.environ.get("SOLOMON_DEFAULT_PROJECT_ID", "1"),
        default_base_url=SOLOMON_BASE_URL,
        default_rtsp=os.environ.get("IPCAM_DEFAULT_RTSP", "rtsp://127.0.0.1:8554/cam"),
    )
    camera_manager.bootstrap_from_disk(profs)
    camera_manager.auto_start_all()
    yield
    camera_manager.stop_all()


app = FastAPI(title="Vision Ganon API", version="0.1.1", lifespan=_lifespan)

SOLOMON_DEFAULT_USER = "admin"
SOLOMON_DEFAULT_PASSWORD = "admin"
SOLOMON_DEFAULT_PROJECT_ID = os.environ.get("SOLOMON_DEFAULT_PROJECT_ID", "1")
IPC_DEFAULT_CAMERA_ID = "cam-default"

# NetSuite scriptlet (mismo destino que tu targetUrl; el backend evita CORS / corsproxy.io).
_NETSUITE_SCRIPTLET_BASE = os.environ.get(
    "NETSUITE_SCRIPTLET_BASE",
    "https://4804048.extforms.netsuite.com/app/site/hosting/scriptlet.nl",
)
_NETSUITE_SCRIPT = os.environ.get("NETSUITE_SCRIPT", "6087")
_NETSUITE_DEPLOY = os.environ.get("NETSUITE_DEPLOY", "1")
_NETSUITE_COMPID = os.environ.get("NETSUITE_COMPID", "4804048")
_NETSUITE_NS_AT = os.environ.get(
    "NETSUITE_NS_AT",
    "AAEJ7tMQiaTiZ_Xj3Uw2Zh0Q6edKWBPDCdR9D7HzalimSVs05do",
)


class InferencePayload(BaseModel):
    """
    Por defecto usa exactamente:
      POST {SOLOMON_BASE_URL}/sol_server/login  (admin/admin si no hay token)
      POST {SOLOMON_BASE_URL}/v2/sol_server/inference  (resuelto por projectId)
    Solo necesitas `token` si ya traes Bearer; si va vacío, login automático admin/admin.
    """

    enabled: bool = Field(default=True, description="false desactiva inferencia por completo")
    token: Optional[str] = Field(default=None, description="Bearer; vacío → env SOLOMON_BEARER_TOKEN o login admin/admin")
    interval_sec: float = Field(
        default=1.0,
        ge=0.2,
        le=60,
        description="Obsoleto: el worker lo ignora; cada inferencia arranca al terminar la anterior.",
    )
    verify_ssl: bool = False
    return_data: bool = True
    # Overrides opcionales (no hace falta tocarlos en uso normal)
    base_url: Optional[str] = None
    project_id: Optional[str] = Field(
        default=None,
        description="Project ID principal (numérico) para resolver flow_url y class_name",
    )
    secondary_project_id: Optional[str] = Field(
        default=None,
        description="Project ID secundario (opcional, solo datos)",
    )
    tertiary_project_id: Optional[str] = Field(
        default=None,
        description="Project ID terciario (opcional, solo datos)",
    )
    infer_project_layout: Optional[Literal["split", "unique"]] = Field(
        default=None,
        description="split = primario+sec+ter en perfil; unique = un solo Project ID (sin auxiliares).",
    )
    unique_project_id: Optional[str] = Field(
        default=None,
        description="Solo inferencia unique: Project ID del flujo único.",
    )
    flow_url: Optional[str] = None
    flow_url_secondary: Optional[str] = None
    flow_url_tertiary: Optional[str] = None
    username: Optional[str] = None
    password: Optional[str] = None
    model_id: Optional[str] = None
    tool_name: Optional[str] = None
    overlay_random_colors: bool = Field(
        default=False,
        description="Si True, cada ROI/capa se pinta con color BGR aleatorio; si False, verde como hasta ahora.",
    )


def inference_payload_to_config(p: InferencePayload) -> InferenceStartConfig:
    if not p.enabled:
        return InferenceStartConfig(enabled=False)

    tok = (p.token or "").strip() or None
    if not tok:
        env_tok = (os.environ.get("SOLOMON_BEARER_TOKEN") or "").strip()
        if env_tok:
            tok = env_tok

    base = (p.base_url or "").strip() or SOLOMON_BASE_URL
    flow = (p.project_id or "").strip() or (p.flow_url or "").strip() or SOLOMON_DEFAULT_PROJECT_ID
    if tok:
        user = (p.username or "").strip() or None
        pw = (p.password or "").strip() or None
    else:
        user = (p.username or "").strip() or SOLOMON_DEFAULT_USER
        pw = (p.password or "").strip() or SOLOMON_DEFAULT_PASSWORD
    layout = (p.infer_project_layout or "split").strip().lower()
    if layout not in ("split", "unique"):
        layout = "split"
    if layout == "unique":
        uid = (p.unique_project_id or "").strip() or flow
        return InferenceStartConfig(
            enabled=p.enabled,
            base_url=base, 
            username=user,
            email=None,
            password=pw,
            token=tok,
            model_id=p.model_id,
            tool_name=p.tool_name,
            flow_url=uid,
            flow_url_secondary=None,
            flow_url_tertiary=None,
            interval_sec=p.interval_sec,
            verify_ssl=p.verify_ssl,
            return_data=p.return_data,
            overlay_random_colors=p.overlay_random_colors,
            infer_project_layout="unique",
        )
    flow_sec = (p.secondary_project_id or "").strip() or (p.flow_url_secondary or "").strip() or None
    flow_ter = (p.tertiary_project_id or "").strip() or (p.flow_url_tertiary or "").strip() or None
    return InferenceStartConfig(
        enabled=p.enabled,
        base_url=base,
        username=user,
        email=None,
        password=pw,
        token=tok,
        model_id=p.model_id,
        tool_name=p.tool_name,
        flow_url=flow,
        flow_url_secondary=flow_sec,
        flow_url_tertiary=flow_ter,
        interval_sec=p.interval_sec,
        verify_ssl=p.verify_ssl,
        return_data=p.return_data,
        overlay_random_colors=p.overlay_random_colors,
        infer_project_layout="split",
    )


class StartWorkerRequest(BaseModel):
    camera_id: str = Field(
        default=IPC_DEFAULT_CAMERA_ID,
        description="Identificador de cámara (persistido); varias pueden inferir en paralelo.",
    )
    name: Optional[str] = Field(
        default=None,
        description="Nombre legible opcional para listados/logs.",
    )
    rtsp_url: str = Field(
        default="rtsp://localhost:8554/cam",
        description="URL RTSP (solo se usa si video_source es rtsp)",
    )
    video_source: Literal["rtsp", "webcam", "barcode_scanner", "browser"] = Field(
        default="rtsp",
        description="Origen: RTSP, webcam servidor, escáner UVC servidor, o browser (JPEG desde el cliente).",
    )
    usb_camera_index: int = Field(
        default=0,
        ge=0,
        le=63,
        description="Índice de cámara USB si video_source=webcam (0 suele ser la webcam principal).",
    )
    barcode_camera_index: int = Field(
        default=0,
        ge=0,
        le=63,
        description="Índice de cámara USB si video_source=barcode_scanner (p. ej. 1 si el lector es el segundo /dev/video*).",
    )
    browser_push_interval_ms: int = Field(
        default=45,
        ge=10,
        le=500,
        description="Modo navegador: tiempo entre JPEG enviados al servidor (ms), persistido en el perfil de cámara.",
    )
    browser_facing_mode: Optional[Literal["user", "environment"]] = Field(
        default=None,
        description="Modo navegador: user (frontal) o environment (trasera). None conserva el valor del perfil.",
    )
    inference: Optional[InferencePayload] = Field(
        default=None,
        description="Omitir = inferencia Solomon ON con los curls fijos. {enabled:false} la apaga.",
    )


def _sanitize_opt_cam(raw: Optional[str]) -> Optional[str]:
    if not raw or not str(raw).strip():
        return None
    return sanitize_camera_id(str(raw).strip())


def _running_workers_ordered() -> List[Tuple[str, RtspWorker]]:
    out: List[Tuple[str, RtspWorker]] = []
    for row in sorted(camera_manager.summary_list(), key=lambda r: str(r["id"])):
        if not row["running"]:
            continue
        w = camera_manager.worker(str(row["id"]))
        if w and w.snapshot().running:
            out.append((str(row["id"]), w))
    return out


def _pick_preview_worker(camera_id: Optional[str]) -> Optional[RtspWorker]:
    sc = _sanitize_opt_cam(camera_id)
    if sc:
        w = camera_manager.worker(sc)
        return w if w and w.snapshot().running else None
    pairs = _running_workers_ordered()
    if not pairs:
        return None
    for cid, w in pairs:
        if cid == IPC_DEFAULT_CAMERA_ID:
            return w
    return pairs[0][1]


def _effective_status_camera(camera_id_query: Optional[str]) -> Tuple[str, Optional[RtspWorker]]:
    """id resuelto para /worker/status sin parámetro: prioriza default en marcha, luego cualquier en marcha, luego default."""
    sc = _sanitize_opt_cam(camera_id_query)
    if sc:
        w = camera_manager.worker(sc)
        return sc, w
    pairs = _running_workers_ordered()
    for cid, w in pairs:
        if cid == IPC_DEFAULT_CAMERA_ID:
            return cid, w
    if pairs:
        return pairs[0][0], pairs[0][1]
    return IPC_DEFAULT_CAMERA_ID, None


def _stopped_worker_view(cid: str) -> dict:
    prof = camera_manager.get_profile(cid)
    name = prof.name if prof else cid
    d = WorkerState(camera_id=cid, camera_name=name, running=False).__dict__
    if prof:
        d["video_source"] = prof.video_source
        d["browser_push_interval_ms"] = prof.browser_push_interval_ms
        d["browser_facing_mode"] = normalize_browser_facing_mode(prof.browser_facing_mode)
        inf = profile_to_inference(prof)
        d["infer_project_layout"] = getattr(inf, "infer_project_layout", "split") or "split"
        d["infer_flow_url"] = inf.flow_url
        d["infer_flow_url_secondary"] = inf.flow_url_secondary
        d["infer_flow_url_tertiary"] = inf.flow_url_tertiary
    return d


def _effective_inference_merge(
    incoming: Optional[InferencePayload], prev: Optional[CameraProfile]
) -> InferencePayload:
    if incoming is not None:
        return incoming
    if prev is None:
        return InferencePayload()
    return InferencePayload(
        enabled=prev.enabled_infer,
        token=prev.token,
        verify_ssl=prev.verify_ssl,
        base_url=prev.base_url or None,
        project_id=prev.project_id,
        secondary_project_id=prev.secondary_project_id,
        tertiary_project_id=prev.tertiary_project_id,
        infer_project_layout=(
            lambda pl: pl if pl in ("split", "unique") else "split"
        )(str(getattr(prev, "infer_project_layout", None) or "split").strip().lower()),
        unique_project_id=getattr(prev, "unique_project_id", None),
        username=prev.username,
        password=prev.password,
        overlay_random_colors=prev.overlay_random_colors,
    )


def _profile_from_start_request(cid: str, req: StartWorkerRequest) -> CameraProfile:
    prev = camera_manager.get_profile(cid)
    infer = _effective_inference_merge(req.inference, prev)
    name = (req.name or "").strip() or (prev.name if prev else cid)
    tok = (infer.token or "").strip() or None
    user = (infer.username or "").strip() or None
    pw = (infer.password or "").strip() or None
    if tok:
        user = user or None
        pw = None
    elif not pw and not user:
        user = SOLOMON_DEFAULT_USER
        pw = SOLOMON_DEFAULT_PASSWORD
    base_url = (infer.base_url or "").strip() or (prev.base_url if prev else SOLOMON_BASE_URL)
    layout_raw = getattr(infer, "infer_project_layout", None)
    if layout_raw is not None:
        layout = str(layout_raw).strip().lower()
    else:
        layout = str(getattr(prev, "infer_project_layout", None) or "split").strip().lower()
    if layout not in ("split", "unique"):
        layout = "split"

    uniq: Optional[str] = None
    if layout == "unique":
        uid = (getattr(infer, "unique_project_id", None) or "").strip()
        if not uid:
            uid = (
                (infer.project_id or "").strip()
                or (infer.flow_url or "").strip()
                or (getattr(prev, "unique_project_id", None) or "").strip()
                or (prev.project_id if prev else "")
                or SOLOMON_DEFAULT_PROJECT_ID
            )
        pid = uid
        sec: Optional[str] = None
        ter: Optional[str] = None
        uniq = uid or None
    else:
        pid = (
            (infer.project_id or "").strip()
            or (infer.flow_url or "").strip()
            or (prev.project_id if prev else SOLOMON_DEFAULT_PROJECT_ID)
        )
        sec = (
            (infer.secondary_project_id or "").strip()
            or (infer.flow_url_secondary or "").strip()
            or (prev.secondary_project_id if prev else None)
        )
        ter = (
            (infer.tertiary_project_id or "").strip()
            or (infer.flow_url_tertiary or "").strip()
            or (prev.tertiary_project_id if prev else None)
        )
    bf_src = (
        req.browser_facing_mode
        if req.browser_facing_mode is not None
        else (prev.browser_facing_mode if prev else "user")
    )
    return CameraProfile(
        id=cid,
        name=name,
        video_source=req.video_source,
        rtsp_url=(req.rtsp_url or "").strip() or (prev.rtsp_url if prev else "rtsp://127.0.0.1:8554/cam"),
        usb_camera_index=req.usb_camera_index,
        barcode_camera_index=req.barcode_camera_index,
        browser_push_interval_ms=max(10, min(500, int(req.browser_push_interval_ms))),
        base_url=base_url,
        username=user,
        password=pw,
        token=tok,
        project_id=pid,
        secondary_project_id=sec or None,
        tertiary_project_id=ter or None,
        infer_project_layout=layout,
        unique_project_id=uniq,
        verify_ssl=infer.verify_ssl,
        overlay_random_colors=infer.overlay_random_colors,
        auto_start=prev.auto_start if prev else True,
        enabled_infer=infer.enabled,
        browser_facing_mode=normalize_browser_facing_mode(bf_src),
    )


class CameraUpsertBody(BaseModel):
    id: str
    name: Optional[str] = None
    video_source: Optional[Literal["rtsp", "webcam", "barcode_scanner", "browser"]] = None
    rtsp_url: Optional[str] = None
    usb_camera_index: Optional[int] = Field(default=None, ge=0, le=63)
    barcode_camera_index: Optional[int] = Field(default=None, ge=0, le=63)
    base_url: Optional[str] = None
    username: Optional[str] = None
    password: Optional[str] = None
    token: Optional[str] = None
    project_id: Optional[str] = None
    secondary_project_id: Optional[str] = None
    tertiary_project_id: Optional[str] = None
    infer_project_layout: Optional[Literal["split", "unique"]] = None
    unique_project_id: Optional[str] = None
    verify_ssl: Optional[bool] = None
    overlay_random_colors: Optional[bool] = None
    auto_start: Optional[bool] = None
    enabled_infer: Optional[bool] = None
    browser_push_interval_ms: Optional[int] = Field(default=None, ge=10, le=500)
    browser_facing_mode: Optional[Literal["user", "environment"]] = None


def _merge_camera_upsert(body: CameraUpsertBody) -> CameraProfile:
    cid = sanitize_camera_id(body.id.strip())
    prev = camera_manager.get_profile(cid)
    if not prev:
        prev = CameraProfile(id=cid, name=cid)
    vs = body.video_source if body.video_source is not None else prev.video_source
    if vs not in ("rtsp", "webcam", "barcode_scanner", "browser"):
        vs = "rtsp"

    def _opt_str_patch(v: Optional[str], old: Optional[str]) -> Optional[str]:
        if v is None:
            return old
        s = v.strip()
        return s or None

    prev_layout = str(getattr(prev, "infer_project_layout", None) or "split").strip().lower()
    if prev_layout not in ("split", "unique"):
        prev_layout = "split"
    layout = body.infer_project_layout if body.infer_project_layout is not None else prev_layout
    if layout not in ("split", "unique"):
        layout = "split"

    if layout == "unique":
        uid = ""
        if body.unique_project_id is not None:
            uid = (body.unique_project_id or "").strip()
        else:
            uid = (getattr(prev, "unique_project_id", None) or "").strip()
        if not uid and body.project_id is not None:
            uid = (body.project_id or "").strip()
        if not uid:
            uid = (prev.project_id or "").strip()
        proj = uid or prev.project_id
        secondary = None
        tertiary = None
        unique_out = (proj or "").strip() or None
    else:
        proj = ((body.project_id or "").strip() or prev.project_id) if body.project_id is not None else prev.project_id
        secondary = (
            _opt_str_patch(body.secondary_project_id, prev.secondary_project_id)
            if body.secondary_project_id is not None
            else prev.secondary_project_id
        )
        tertiary = (
            _opt_str_patch(body.tertiary_project_id, prev.tertiary_project_id)
            if body.tertiary_project_id is not None
            else prev.tertiary_project_id
        )
        unique_out = None
    uname = _opt_str_patch(body.username, prev.username) if body.username is not None else prev.username
    passwd = _opt_str_patch(body.password, prev.password) if body.password is not None else prev.password
    tok = _opt_str_patch(body.token, prev.token) if body.token is not None else prev.token

    return CameraProfile(
        id=cid,
        name=(body.name or "").strip() or prev.name,
        video_source=vs,
        rtsp_url=(body.rtsp_url or "").strip() or prev.rtsp_url,
        usb_camera_index=body.usb_camera_index if body.usb_camera_index is not None else prev.usb_camera_index,
        barcode_camera_index=(
            body.barcode_camera_index if body.barcode_camera_index is not None else prev.barcode_camera_index
        ),
        base_url=(body.base_url or "").strip() or prev.base_url,
        username=uname,
        password=passwd,
        token=tok,
        project_id=proj,
        secondary_project_id=secondary,
        tertiary_project_id=tertiary,
        infer_project_layout=layout,
        unique_project_id=unique_out,
        verify_ssl=body.verify_ssl if body.verify_ssl is not None else prev.verify_ssl,
        overlay_random_colors=(
            body.overlay_random_colors if body.overlay_random_colors is not None else prev.overlay_random_colors
        ),
        auto_start=body.auto_start if body.auto_start is not None else prev.auto_start,
        enabled_infer=body.enabled_infer if body.enabled_infer is not None else prev.enabled_infer,
        browser_push_interval_ms=(
            max(10, min(500, int(body.browser_push_interval_ms)))
            if body.browser_push_interval_ms is not None
            else prev.browser_push_interval_ms
        ),
        browser_facing_mode=(
            normalize_browser_facing_mode(body.browser_facing_mode)
            if body.browser_facing_mode is not None
            else prev.browser_facing_mode
        ),
    )


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.get("/api/server_metrics")
def api_server_metrics() -> dict:
    """CPU, RAM y GPU (NVIDIA) del host donde corre el backend; datos cacheados ~2 s."""
    return get_server_metrics()


@app.get("/api/license/status")
def api_license_status() -> dict:
    """Cupo de cámaras: Solomon nativo + override admin; sin datos sensibles de sesión."""
    return build_license_status(running_cameras=camera_manager.count_running())


class AdminLoginBody(BaseModel):
    password: str = Field(min_length=1, max_length=200)


class AdminLicenseOverrideBody(BaseModel):
    max_connections: Optional[int] = Field(
        default=None,
        ge=1,
        le=999,
        description="Tope Vision Ganon; null = volver a usar solo licencia Solomon",
    )
    notes: str = Field(default="", max_length=2000)


def _require_admin_session(
    ipcam_admin_session: Optional[str] = Cookie(None),
) -> None:
    admin_auth.purge_expired_sessions()
    if not admin_auth.session_valid(ipcam_admin_session):
        raise HTTPException(status_code=401, detail="Sesión de administrador no válida")


@app.post("/api/admin/login")
def api_admin_login(body: AdminLoginBody, response: Response) -> dict:
    if not admin_auth.verify_admin_password(body.password):
        raise HTTPException(status_code=401, detail="Contraseña incorrecta")
    token = admin_auth.create_session_token()
    response.set_cookie(
        key=admin_auth.ADMIN_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=12 * 3600,
        path="/",
    )
    return {"ok": True}


@app.post("/api/admin/logout")
def api_admin_logout(
    response: Response,
    ipcam_admin_session: Optional[str] = Cookie(None),
) -> dict:
    admin_auth.revoke_session(ipcam_admin_session)
    response.delete_cookie(admin_auth.ADMIN_COOKIE_NAME, path="/")
    return {"ok": True}


@app.get("/api/admin/me")
def api_admin_me(ipcam_admin_session: Optional[str] = Cookie(None)) -> dict:
    _require_admin_session(ipcam_admin_session)
    return {"ok": True, "authenticated": True}


@app.get("/api/admin/license")
def api_admin_license_full(ipcam_admin_session: Optional[str] = Cookie(None)) -> dict:
    _require_admin_session(ipcam_admin_session)
    status = build_license_status(running_cameras=camera_manager.count_running())
    return status


@app.put("/api/admin/license/override")
def api_admin_license_override(
    body: AdminLicenseOverrideBody,
    ipcam_admin_session: Optional[str] = Cookie(None),
) -> dict:
    _require_admin_session(ipcam_admin_session)
    try:
        saved = set_admin_override(body.max_connections, body.notes)
    except LicenseOverrideError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=502,
            detail=f"No se pudo validar la licencia Solomon: {exc}",
        ) from exc
    status = build_license_status(running_cameras=camera_manager.count_running())
    return {"saved": saved, "status": status}


@app.get("/api/cameras")
def api_cameras_list() -> dict:
    return {"cameras": camera_manager.summary_list()}


@app.get("/api/cameras/{camera_id}")
def api_camera_get(camera_id: str) -> dict:
    cid = sanitize_camera_id(camera_id.strip())
    prof = camera_manager.get_profile(cid)
    if not prof:
        raise HTTPException(status_code=404, detail=f"No existe la cámara {cid}")
    w = camera_manager.worker(cid)
    d = prof.to_json_dict()
    d["running"] = bool(w and w.snapshot().running)
    return d


@app.post("/api/cameras")
def api_cameras_upsert(body: CameraUpsertBody) -> dict:
    prof = _merge_camera_upsert(body)
    camera_manager.upsert_profile(prof)
    return prof.to_json_dict()


@app.delete("/api/cameras/{camera_id}")
def api_cameras_delete(camera_id: str) -> dict:
    cid = sanitize_camera_id(camera_id.strip())
    if not camera_manager.remove_profile(cid):
        raise HTTPException(status_code=404, detail=f"No existe la cámara {cid}")
    return {"ok": True, "id": cid}


@app.post("/api/cameras/{camera_id}/start")
def api_camera_start(camera_id: str) -> dict:
    cid = sanitize_camera_id(camera_id.strip())
    try:
        st = camera_manager.start(cid)
    except LicenseLimitError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        msg = str(exc)
        code = 409 if "ya está" in msg.lower() or "already" in msg.lower() else 400
        raise HTTPException(status_code=code, detail=msg) from exc
    return st.__dict__


@app.post("/api/cameras/{camera_id}/stop")
def api_camera_stop(camera_id: str) -> dict:
    cid = sanitize_camera_id(camera_id.strip())
    st = camera_manager.stop(cid)
    if st is None:
        raise HTTPException(status_code=404, detail=f"La cámara {cid} no estaba en marcha")
    return st.__dict__


@app.get("/api/netsuite/lookup")
def netsuite_lookup(documentnumber: str = Query(..., min_length=1, max_length=200)) -> Dict[str, Any]:
    """
    Consulta el scriptlet de NetSuite con ?documentnumber=…
    Equivalente a tu URL fija + encodeURIComponent(documentnumber); desde el servidor no hace falta corsproxy.io.
    """
    doc = documentnumber.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", doc):
        raise HTTPException(
            status_code=400,
            detail="documentnumber: solo caracteres alfanuméricos, guión y guión bajo.",
        )
    params = {
        "script": _NETSUITE_SCRIPT,
        "deploy": _NETSUITE_DEPLOY,
        "compid": _NETSUITE_COMPID,
        "ns-at": _NETSUITE_NS_AT,
        "documentnumber": doc,
    }
    url = f"{_NETSUITE_SCRIPTLET_BASE}?{urllib.parse.urlencode(params)}"
    try:
        r = requests.get(url, timeout=60, verify=True)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Error al contactar NetSuite: {exc}") from exc
    body = r.text
    max_len = 12000
    truncated = len(body) > max_len
    if truncated:
        body = body[:max_len] + "\n… [truncado]"
    ct = (r.headers.get("content-type") or "").split(";")[0].strip()
    return {
        "ok": r.ok,
        "status": r.status_code,
        "content_type": ct,
        "body": body,
        "truncated": truncated,
    }


def _shell_html(*, title: str, navbar_blurb: str, main_inner: str, dashboard_js: str) -> str:
    """Layout común: Bootstrap, menú offcanvas claro, barra superior."""
    return f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>{title}</title>
  <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
  <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.min.css" rel="stylesheet">
</head>
<body class="bg-light">
  <div class="offcanvas offcanvas-start bg-white shadow" tabindex="-1" id="sidebarMenu" aria-labelledby="sidebarMenuLabel">
    <div class="offcanvas-header border-bottom bg-light">
      <h5 class="offcanvas-title text-body mb-0" id="sidebarMenuLabel"><i class="bi bi-camera-video me-2 text-primary"></i>Vision Ganon</h5>
      <button type="button" class="btn-close" data-bs-dismiss="offcanvas" aria-label="Cerrar"></button>
    </div>
    <div class="offcanvas-body d-flex flex-column gap-0 p-0">
      <div class="px-3 pt-3 pb-1 small text-muted text-uppercase">Principal</div>
      <a class="nav-link text-body px-3 py-2 rounded-0 ipcam-menu-nav" href="/#panelInferencia">
        <i class="bi bi-cpu me-2"></i>Detección de artículos
      </a>
      <hr class="border-secondary-subtle my-2 mx-3" />
      <div class="px-3 pb-1 small text-muted text-uppercase">Configuración</div>
      <a class="nav-link text-body px-3 py-2 rounded-0 ipcam-menu-nav" href="/cameras">
        <i class="bi bi-collection me-2"></i>Cámaras (varias en paralelo)
      </a>
      <a class="nav-link text-body px-3 py-2 rounded-0 ipcam-menu-nav" href="/config">
        <i class="bi bi-sliders me-2"></i>Configuración
      </a>
      <a class="nav-link text-body px-3 py-2 rounded-0 ipcam-menu-nav" href="/admin">
        <i class="bi bi-shield-lock me-2"></i>Administración · Licencias
      </a>
      <hr class="border-secondary-subtle my-2 mx-3" />
      <div class="px-3 pb-1 small text-muted text-uppercase">Enlaces</div>
      <a class="nav-link text-secondary px-3 py-2" href="/worker/status" target="_blank" rel="noopener">
        <i class="bi bi-braces me-2"></i><code>/worker/status</code>
      </a>
      <a class="nav-link text-secondary px-3 py-2" href="/health" target="_blank" rel="noopener">
        <i class="bi bi-heart-pulse me-2"></i><code>/health</code>
      </a>
      <a class="nav-link text-secondary px-3 py-2" href="/preview_raw.mjpeg" target="_blank" rel="noopener">
        <i class="bi bi-film me-2"></i>MJPEG crudo
      </a>
      <a class="nav-link text-secondary px-3 py-2" href="/preview_infer_input.jpg" target="_blank" rel="noopener">
        <i class="bi bi-image me-2"></i>Último JPEG (detección)
      </a>
    </div>
  </div>

  <header class="navbar navbar-light bg-white border-bottom shadow-sm sticky-top">
    <div class="container-fluid d-flex flex-wrap align-items-center justify-content-between gap-2 py-1">
      <div class="d-flex align-items-center flex-shrink-0 gap-2">
        <button class="btn btn-outline-secondary d-flex align-items-center gap-2 px-3 py-2"
                type="button"
                data-bs-toggle="offcanvas"
                data-bs-target="#sidebarMenu"
                aria-controls="sidebarMenu"
                aria-label="Abrir menú">
          <i class="bi bi-list fs-4"></i>
          <span class="d-none d-sm-inline small">Menú</span>
        </button>
        <span class="navbar-text text-muted small">{navbar_blurb}</span>
      </div>
      <div class="d-flex align-items-center gap-1 gap-sm-2 small flex-wrap justify-content-end ms-lg-auto"
           id="ipcamServerMetricsStrip"
           title="Uso del servidor (equipo donde corre el backend FastAPI)">
        <span class="badge rounded-pill text-bg-secondary fw-normal" id="ipcamMetricCpu">CPU —</span>
        <span class="badge rounded-pill text-bg-secondary fw-normal" id="ipcamMetricRam">RAM —</span>
        <span class="badge rounded-pill text-bg-secondary fw-normal" id="ipcamMetricGpu">GPU —</span>
      </div>
    </div>
  </header>

  {main_inner}

  <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/js/bootstrap.bundle.min.js"></script>
  {dashboard_js}
  <script>
    (function () {{
      var cpuEl = document.getElementById('ipcamMetricCpu');
      var ramEl = document.getElementById('ipcamMetricRam');
      var gpuEl = document.getElementById('ipcamMetricGpu');
      if (!cpuEl || !ramEl || !gpuEl) return;
      function fmtPct(n) {{
        if (n == null || n === '' || Number.isNaN(Number(n))) return 'n/d';
        var x = Number(n);
        return (Math.round(x * 10) / 10) + '%';
      }}
      async function tick() {{
        try {{
          var res = await fetch('/api/server_metrics', {{ credentials: 'same-origin' }});
          if (!res.ok) {{
            cpuEl.textContent = 'CPU HTTP' + res.status;
            ramEl.textContent = 'RAM —';
            gpuEl.textContent = 'GPU —';
            cpuEl.setAttribute('title', '/api/server_metrics respondió ' + res.status);
            ramEl.removeAttribute('title');
            gpuEl.removeAttribute('title');
            return;
          }}
          var j = await res.json();
          if (!j || j.ok !== true) {{
            var why = (j && j.error) ? String(j.error) : 'sin_datos';
            cpuEl.textContent = 'CPU —';
            ramEl.textContent = 'RAM —';
            gpuEl.textContent = 'GPU —';
            cpuEl.setAttribute('title', why + (j && j.source ? ' · ' + String(j.source) : ''));
            ramEl.removeAttribute('title');
            gpuEl.removeAttribute('title');
            return;
          }}
          cpuEl.removeAttribute('title');
          cpuEl.textContent = 'CPU ' + fmtPct(j.cpu_percent);
          ramEl.textContent = 'RAM ' + fmtPct(j.ram_percent);
          if (j.ram_used_mb != null && j.ram_total_mb != null) {{
            ramEl.setAttribute('title', j.ram_used_mb + ' / ' + j.ram_total_mb + ' MB');
          }} else {{
            ramEl.removeAttribute('title');
          }}
          if (j.gpu_percent != null) {{
            gpuEl.textContent = 'GPU ' + fmtPct(j.gpu_percent);
            if (j.gpu_vram_percent != null) {{
              gpuEl.setAttribute('title', 'VRAM ' + fmtPct(j.gpu_vram_percent) + ' del total');
            }} else {{
              gpuEl.removeAttribute('title');
            }}
          }} else {{
            gpuEl.textContent = 'GPU n/d';
            gpuEl.setAttribute('title', 'Sin NVIDIA o nvidia-smi no disponible en el servidor');
          }}
        }} catch (e) {{
          cpuEl.textContent = 'CPU ?';
          ramEl.textContent = 'RAM ?';
          gpuEl.textContent = 'GPU ?';
          cpuEl.setAttribute('title', e && e.message ? String(e.message) : 'red');
          ramEl.removeAttribute('title');
          gpuEl.removeAttribute('title');
        }}
      }}
      tick();
      setInterval(tick, 2500);
    }})();
  </script>
  <script>
    (function () {{
      var sidebar = document.getElementById('sidebarMenu');
      if (!sidebar) return;
      function offcanvasInstance() {{
        return window.bootstrap && bootstrap.Offcanvas
          ? bootstrap.Offcanvas.getInstance(sidebar)
          : null;
      }}
      function goHref(href) {{
        if (href.indexOf('/#') === 0) {{
          var id = href.substring(1);
          var path = window.location.pathname || '';
          if ((path === '/' || path === '') && document.querySelector(id)) {{
            document.querySelector(id).scrollIntoView({{ behavior: 'smooth', block: 'start' }});
            try {{ history.replaceState(null, '', href); }} catch (err) {{}}
            return;
          }}
        }}
        window.location.assign(href);
      }}
      function onMenuLinkClick(e, href) {{
        e.preventDefault();
        var inst = offcanvasInstance();
        if (inst && sidebar.classList.contains('show')) {{
          sidebar.addEventListener('hidden.bs.offcanvas', function () {{
            goHref(href);
          }}, {{ once: true }});
          inst.hide();
        }} else {{
          goHref(href);
        }}
      }}
      sidebar.querySelectorAll('a.ipcam-menu-nav[href]').forEach(function (a) {{
        a.addEventListener('click', function (e) {{
          var href = a.getAttribute('href');
          if (!href) return;
          onMenuLinkClick(e, href);
        }});
      }});
    }})();
  </script>
</body>
</html>
"""


_HOME_MAIN = """
  <main class="container-fluid py-4 px-0">
    <video id="browserCamVideo" playsinline muted autoplay webkit-playsinline
      style="position:absolute;width:1px;height:1px;opacity:0;pointer-events:none;left:-9999px;top:0;border:0;"
      aria-hidden="true"></video>
    <div id="panelInferencia">
      <div class="row g-3 mx-0 w-100">
        <div class="col-12 px-3 px-lg-4">
          <div class="card shadow-sm border-0">
            <div class="card-body py-3">
              <div class="d-flex flex-wrap align-items-end gap-2 mb-3">
                <button type="button" class="btn btn-sm btn-outline-warning mb-0" onclick="restartActiveCamera()">Reiniciar cámara activa</button>
                <div class="d-none" id="ipcamBrowserUsageWrap">
                  <label for="ipcamBrowserUsageMode" class="form-label small mb-0 text-muted">Modo de uso</label>
                  <select id="ipcamBrowserUsageMode" class="form-select form-select-sm" style="min-width:11rem;" title="Visualización: solo miras el MJPEG (otro equipo puede estar en Escaneo). Escaneo: este navegador abre la webcam y envía JPEG al servidor.">
                    <option value="view">Visualización</option>
                    <option value="scan">Escaneo</option>
                  </select>
                </div>
              </div>
              <form class="mb-0" id="formInferenciaBuscar" action="#" method="get">
                <label for="inferenciaDocumento" class="form-label mb-1">Transacción</label>
                <div class="input-group input-group-lg">
                  <input type="text" class="form-control" id="inferenciaDocumento" name="documentnumber" inputmode="text" autocomplete="off" placeholder="Ej. SO123 o ABC-01" maxlength="200" pattern="[A-Za-z0-9_-]+" title="Letras, números, guión (-) y guión bajo (_)." autofocus />
                  <button type="submit" class="btn btn-outline-primary" id="inferenciaBuscarBtn">
                    <i class="bi bi-search me-1"></i>Buscar
                  </button>
                </div>
                <p id="inferenciaBuscarMsg" class="small text-muted mt-2 mb-0" aria-live="polite"></p>
              </form>
            </div>
          </div>
        </div>
      </div>
      <div class="row g-4 align-items-start mx-0 w-100 mt-1 px-3 px-lg-4">
        <div class="col-12 col-lg-6 ps-lg-0 pe-lg-2">
          <div class="card shadow-sm border-0 h-100" id="inferenciaBuscarResultWrap" style="display:none;">
            <div class="card-header py-2 small text-muted">Resultado transacción (NetSuite)</div>
            <div class="card-body p-2 p-md-3">
              <div id="inferenciaBuscarItemPreview" class="mb-3 text-center border rounded-2 bg-white p-2 shadow-sm" style="display:none;">
                <img id="netsuiteMatchedItemPreviewImg" class="img-fluid rounded" alt="Vista previa del artículo" style="max-height:min(52vh, 480px);max-width:100%;width:auto;object-fit:contain;" />
              </div>
              <div id="inferenciaBuscarResult" class="table-results-scroll"></div>
              <pre id="inferenciaBuscarPreview" class="small bg-light border rounded p-2 mt-3 mb-0 text-break" style="display:none; max-height:min(50vh, 22rem); overflow:auto; font-size:0.75rem;"></pre>
            </div>
          </div>
        </div>
        <div class="col-12 col-lg-6 ps-lg-2 pe-lg-0" id="panelPreview">
          <div class="card shadow-sm border-0 h-100">
            <div class="card-body d-flex flex-column">
              <h2 class="h5 mb-2">Vistas en vivo</h2>
              <p class="small text-muted mb-2">Miniaturas de cada cámara en marcha; clic para elegir la activa (Producto / UPC / transacción).</p>
              <div id="ipcamMultiPreviewEmpty" class="small text-muted mb-2">Sin cámaras en marcha. Inicia perfiles en <a href="/cameras">Cámaras</a>.</div>
              <div id="ipcamMultiPreviewGrid" class="row g-2 mb-3"></div>
              <div class="small text-muted mb-1">Vista principal · <span id="ipcamActiveCamLabel" class="fw-semibold">—</span></div>
              <img id="previewImg" class="img-fluid rounded border w-100 bg-dark" alt="vídeo en vivo" src="/preview.jpg" />
              <p id="previewHint" class="small text-muted mt-2 mb-0"></p>
            </div>
          </div>
        </div>
      </div>
      <div class="row g-3 mx-0 w-100 mt-2 px-3 px-lg-4">
        <div class="col-12" id="ipcamSkuUpcWrap">
          <div class="card shadow-sm border-0">
            <div class="card-body py-3">
              <div class="row g-3 mb-0">
                <div class="col-12 col-md-6">
                  <label for="inferAutoCob" class="form-label small mb-1 text-muted">Producto</label>
                  <input type="text" class="form-control" id="inferAutoCob" autocomplete="off" placeholder="Producto… detectado en word" />
                </div>
                <div class="col-12 col-md-6">
                  <label for="inferAutoUpc" class="form-label small mb-1 text-muted">UPC</label>
                  <input type="text" class="form-control" id="inferAutoUpc" autocomplete="off" placeholder="UPC desde word numérico" />
                </div>
              </div>
            </div>
          </div>
        </div>
        <div class="col-12" id="ipcamInferProductLogWrap">
          <div class="card shadow-sm border-0">
            <div class="card-header py-2 d-flex flex-wrap align-items-center justify-content-between gap-2">
              <span class="small text-muted mb-0">Registro detección · Producto y UPC</span>
              <button type="button" class="btn btn-sm btn-outline-secondary" id="ipcamInferProductLogClear">Limpiar</button>
            </div>
            <div class="card-body p-2">
              <pre id="ipcamInferProductLog" class="small mb-0 bg-light border rounded p-2 text-break" style="max-height:14rem; overflow:auto; white-space:pre-wrap; font-size:0.72rem;"></pre>
              <p class="small text-muted mb-0 mt-2">Una línea cada vez que cambian los valores mostrados arriba (polling del worker). Las mismas entradas van al log del worker (<code>/worker/logs</code>). Mostrar u ocultar este panel en <a href="/config#inferencia">Configuración</a> → pestaña <strong>Detección de artículos</strong>.</p>
            </div>
          </div>
        </div>
        <div class="col-12" id="ipcamInferLastResponseWrap">
          <div class="card shadow-sm border-0">
            <div class="card-header py-2 small text-muted">Última respuesta de inferencia (JSON)</div>
            <div class="card-body p-2">
              <pre id="ipcamInferLastResponse" class="small mb-0 bg-light border rounded p-2 text-break" style="max-height:min(55vh, 28rem); overflow:auto; white-space:pre-wrap; font-size:0.72rem;"></pre>
              <p class="small text-muted mb-0 mt-2">Mismo contenido que <code>infer_last_result_preview</code> en <code>/worker/status</code>. Los campos <code>masks</code> se sustituyen por un resumen binario. Si el texto llega cortado, sube <code>IPCAM_INFER_RESULT_PREVIEW_MAX</code> en el servidor.</p>
            </div>
          </div>
        </div>
      </div>
      <div class="row g-3 mx-0 w-100 mt-1 px-3 px-lg-4 mb-4 d-none" id="ipcamAuxFlowPanels" aria-hidden="true">
        <div class="col-12 col-md-6">
          <div class="card shadow-sm border-0 h-100">
            <div class="card-header py-2 small text-muted">Flujo secundario (datos, asíncrono)</div>
            <div class="card-body p-2">
              <pre id="inferAuxSecondary" class="small mb-0 bg-light border rounded p-2 text-break" style="max-height:12rem; overflow:auto; white-space:pre-wrap; font-size:0.72rem;"></pre>
            </div>
          </div>
        </div>
        <div class="col-12 col-md-6">
          <div class="card shadow-sm border-0 h-100">
            <div class="card-header py-2 small text-muted">Flujo terciario (datos, asíncrono)</div>
            <div class="card-body p-2">
              <pre id="inferAuxTertiary" class="small mb-0 bg-light border rounded p-2 text-break" style="max-height:12rem; overflow:auto; white-space:pre-wrap; font-size:0.72rem;"></pre>
            </div>
          </div>
        </div>
      </div>
    </div>
  </main>
  <style>
    .table-results-scroll { max-height: min(50vh, 28rem); overflow: auto; }
    #ipcamMultiPreviewGrid.d-none { display: none !important; }
    .ipcam-multi-tile { border: 2px solid transparent !important; border-radius: 0.375rem; }
    .ipcam-multi-tile.ipcam-multi-tile-active { border-color: var(--bs-primary) !important; box-shadow: 0 0 0 1px var(--bs-primary); }
    .ipcam-multi-tile-img { display: block; width: 100%; height: clamp(72px, 14vh, 140px); object-fit: contain; }
    #inferenciaBuscarItemPreview { flex-shrink: 0; }
    #inferenciaBuscarResult .table-responsive { margin-bottom: 0; }
    .ipcam-error-flash {
      position: fixed;
      inset: 0;
      background: rgba(220, 53, 69, 0.32);
      pointer-events: none;
      z-index: 3000;
      opacity: 0;
      transition: opacity 220ms ease-in-out;
    }
    .ipcam-error-flash.active { opacity: 1; }
    .ipcam-error-toast {
      position: fixed;
      left: 50%;
      top: 1.1rem;
      transform: translateX(-50%);
      z-index: 3050;
      background: #dc3545;
      color: #fff;
      font-weight: 700;
      border-radius: 0.5rem;
      padding: 0.35rem 0.75rem;
      box-shadow: 0 0.2rem 0.6rem rgba(0, 0, 0, 0.25);
      display: none;
    }
    .ipcam-success-flash {
      position: fixed;
      inset: 0;
      background: rgba(25, 135, 84, 0.28);
      pointer-events: none;
      z-index: 3000;
      opacity: 0;
      transition: opacity 220ms ease-in-out;
    }
    .ipcam-success-flash.active { opacity: 1; }
    .ipcam-success-toast {
      position: fixed;
      left: 50%;
      top: 1.1rem;
      transform: translateX(-50%);
      z-index: 3050;
      background: #198754;
      color: #fff;
      font-weight: 700;
      border-radius: 0.5rem;
      padding: 0.35rem 0.75rem;
      box-shadow: 0 0.2rem 0.6rem rgba(0, 0, 0, 0.25);
      display: none;
    }
    .ipcam-warn-flash {
      position: fixed;
      inset: 0;
      background: rgba(255, 193, 7, 0.34);
      pointer-events: none;
      z-index: 3000;
      opacity: 0;
      transition: opacity 220ms ease-in-out;
    }
    .ipcam-warn-flash.active { opacity: 1; }
    .ipcam-warn-toast {
      position: fixed;
      left: 50%;
      top: 1.1rem;
      transform: translateX(-50%);
      z-index: 3050;
      background: #ffc107;
      color: #212529;
      font-weight: 700;
      border-radius: 0.5rem;
      padding: 0.35rem 0.75rem;
      box-shadow: 0 0.2rem 0.6rem rgba(0, 0, 0, 0.25);
      display: none;
    }
  </style>
"""

_HOME_DASHBOARD_JS = """
  <script>
    (function _ipcamDebugInit() {
      try {
        var q = String(window.location.search || '');
        if (q.indexOf('ipcam_debug=1') >= 0) localStorage.setItem('ipcam_debug_status', '1');
        if (q.indexOf('ipcam_debug=0') >= 0) localStorage.removeItem('ipcam_debug_status');
      } catch (e) {}
    })();
    function _ipcamStatusDebugEnabled() {
      try { return localStorage.getItem('ipcam_debug_status') === '1'; } catch (e) { return false; }
    }
    function _ipcamSkuUpcVisiblePref() {
      try { return localStorage.getItem('ipcam_show_sku_upc') !== '0'; } catch (e) { return true; }
    }
    function _applySkuUpcVisibility() {
      var wrap = document.getElementById('ipcamSkuUpcWrap');
      if (!wrap) return;
      if (_ipcamSkuUpcVisiblePref()) wrap.classList.remove('d-none');
      else wrap.classList.add('d-none');
    }
    function _focusTransactionInput(force) {
      var inp = document.getElementById('inferenciaDocumento');
      if (!inp) return;
      if (!force) {
        // no robar foco si el usuario está escribiendo en otro input
        var ae = document.activeElement;
        if (ae && ae !== document.body && ae !== inp) return;
      }
      try { inp.focus(); } catch (e) {}
      try { inp.select(); } catch (e2) {}
    }
    let _videoStreamsActive = false;
    var _multiPreviewTimers = {};
    var _multiPreviewPollMs = 750;
    var _multiPreviewLastSig = '';
    var _multiPreviewLastCheck = 0;
    var _visibleCamerasMeta = {};
    let _browserPushTimer = null;
    let _browserStream = null;
    let _browserCaptureStarting = false;
    let _browserCaptureSession = 0;
    let _browserLocalCaptureSkip = false;
    var _browserJpegAbort = null;
    var _browserSoftRestartTimer = null;
    var _cachedBrowserPushMs = 45;
    var _cachedBrowserFacingMode = 'user';
    var _cachedActiveCamVideoSource = 'rtsp';
    var _browserAutoStartedByCam = {};
    var _transactionSearchedOnce = false;
    var _netsuiteActiveTicket = '';
    var _netsuiteValidatedOk = false;
    var _netsuiteValidatedRowKeys = [];
    var _netsuiteLockedPreviewUrl = '';
    var _nextProductVerifyAt = 0;
    var _incorrectRedClearFlash = null;
    var _incorrectRedClearToast = null;
    var _validationTick = '';
    var _inferEval = {
      primaryReady: false,
      primaryGateOk: false,
      secFlow: false,
      terFlow: false,
      secError: false,
      terError: false,
      secEmpty: false,
      terEmpty: false
    };

    function _clampBrowserPushMs(n) {
      var v = parseInt(String(n), 10);
      if (isNaN(v)) v = 45;
      return Math.max(10, Math.min(500, v));
    }
    function _effectiveBrowserPushMs() {
      return _clampBrowserPushMs(_cachedBrowserPushMs);
    }
    function _effectiveBrowserFacing() {
      var f = String(_cachedBrowserFacingMode || 'user').toLowerCase();
      return f === 'environment' ? 'environment' : 'user';
    }
    function _ipcamUsageModeStorageKey() {
      return 'ipcam_browser_usage_mode_' + _activeCamId();
    }
    function _browserUsageMode() {
      try {
        var v = sessionStorage.getItem(_ipcamUsageModeStorageKey());
        if (v === 'view') return 'view';
        try {
          if (sessionStorage.getItem('ipcam_browser_view_only_' + _activeCamId()) === '1') {
            sessionStorage.setItem(_ipcamUsageModeStorageKey(), 'view');
            sessionStorage.removeItem('ipcam_browser_view_only_' + _activeCamId());
            return 'view';
          }
        } catch (e2) {}
        return 'scan';
      } catch (e) {
        return 'scan';
      }
    }
    function _setBrowserUsageMode(mode) {
      try {
        sessionStorage.setItem(_ipcamUsageModeStorageKey(), mode === 'view' ? 'view' : 'scan');
      } catch (e) {}
    }
    function _browserIsVisualizationMode() {
      return _browserUsageMode() === 'view';
    }

    function _browserSoftRestartPeriodMs() {
      try {
        var m = parseInt(String(localStorage.getItem('ipcam_browser_soft_restart_minutes') || '1'), 10);
        if (isNaN(m)) m = 1;
        m = Math.max(1, Math.min(120, m));
        return m * 60 * 1000;
      } catch (e) {
        return 1 * 60 * 1000;
      }
    }
    function _clearBrowserSoftRestartTimer() {
      if (_browserSoftRestartTimer != null) {
        try { clearTimeout(_browserSoftRestartTimer); } catch (e) {}
        _browserSoftRestartTimer = null;
      }
    }
    function _scheduleBrowserSoftRestart() {
      _clearBrowserSoftRestartTimer();
      var ms = _browserSoftRestartPeriodMs();
      _browserSoftRestartTimer = setTimeout(function () {
        _browserSoftRestartCapture();
      }, ms);
    }
    function _browserSoftRestartCapture() {
      _browserSoftRestartTimer = null;
      if (_browserIsVisualizationMode()) return;
      if (_activeProfileVideoSource() !== 'browser') return;
      if (!_browserPushTimer) return;
      stopBrowserPushFromNav();
      loadStatus();
    }
    function _activeProfileVideoSource() {
      var v = _cachedActiveCamVideoSource;
      if (v === 'webcam' || v === 'barcode_scanner' || v === 'browser') return v;
      return 'rtsp';
    }
    async function _syncActiveCameraProfile() {
      var cid = _activeCamId();
      try {
        var rp = await fetch('/api/cameras/' + encodeURIComponent(cid));
        if (rp.ok) {
          var pj = await rp.json();
          if (pj.video_source) _cachedActiveCamVideoSource = String(pj.video_source);
          if (pj.browser_push_interval_ms != null) {
            _cachedBrowserPushMs = _clampBrowserPushMs(pj.browser_push_interval_ms);
          }
          if (pj.browser_facing_mode != null && pj.browser_facing_mode !== '') {
            _cachedBrowserFacingMode = String(pj.browser_facing_mode).toLowerCase() === 'environment' ? 'environment' : 'user';
          }
        }
      } catch (e) {}
    }

    function _activeCamId() {
      try {
        var s = sessionStorage.getItem('ipcam_active_camera_id');
        return (s != null && String(s).trim() !== '') ? String(s).trim() : 'cam-default';
      } catch (e) { return 'cam-default'; }
    }

    function _qCam() {
      var id = encodeURIComponent(_activeCamId());
      return '?camera_id=' + id;
    }

    function _setActiveCamId(cid) {
      try { sessionStorage.setItem('ipcam_active_camera_id', cid); } catch (e) {}
    }

    var _inferProdLogSig = null;
    var _inferProdLogCamId = null;
    var _inferProdLogLines = [];
    function _inferProductLogPref() {
      try { return localStorage.getItem('ipcam_show_infer_product_logs') !== '0'; } catch (e2) { return true; }
    }
    function _inferProductLogCamResetIfNeeded() {
      var cid = _activeCamId();
      if (_inferProdLogCamId !== cid) {
        _inferProdLogCamId = cid;
        _inferProdLogSig = null;
      }
    }
    function _applyInferProductLogVisibility() {
      var wrap = document.getElementById('ipcamInferProductLogWrap');
      if (!wrap) return;
      if (_inferProductLogPref()) wrap.classList.remove('d-none');
      else wrap.classList.add('d-none');
    }
    function _inferProductLogPush(text) {
      if (!_inferProductLogPref()) return;
      var pre = document.getElementById('ipcamInferProductLog');
      if (!pre) return;
      var maxLines = 120;
      _inferProdLogLines.push(text);
      if (_inferProdLogLines.length > maxLines) {
        _inferProdLogLines.splice(0, _inferProdLogLines.length - maxLines);
      }
      pre.textContent = _inferProdLogLines.join(String.fromCharCode(10));
      try { pre.scrollTop = pre.scrollHeight; } catch (e3) {}
    }
    function _inferProductLogClear() {
      _inferProdLogLines = [];
      var pre = document.getElementById('ipcamInferProductLog');
      if (pre) pre.textContent = '';
    }

    function _switchActiveCamera(cid) {
      if (!cid || cid === _activeCamId()) return;
      _browserAutoStartedByCam = {};
      _setActiveCamId(cid);
      _updateMultiPreviewActiveStyles(cid);
      disconnectVideoStreams();
      _videoStreamsActive = false;
      stopBrowserPushFromNav();
      _clearInferAuxForCamera('Cambiando cámara…', 'Cambiando cámara…');
      _syncActiveCameraProfile().then(function () {
        var us0 = document.getElementById('ipcamBrowserUsageMode');
        if (us0) us0.value = _browserUsageMode();
        loadStatus();
        _focusTransactionInput(true);
      });
    }

    async function _refreshVisibleCameras() {
      try {
        var res = await fetch('/api/cameras');
        var data = await res.json();
        var listAll = (data && data.cameras) ? data.cameras : [];
        var list = listAll.filter(function (c) {
          return !!(c && c.running && c.enabled_infer !== false);
        });
        _visibleCamerasMeta = {};
        list.forEach(function (c) {
          if (c && c.id) _visibleCamerasMeta[String(c.id)] = c.name ? String(c.name) : String(c.id);
        });
        var cur = _activeCamId();
        var has = list.some(function (c) { return c && String(c.id) === cur; });
        if (!has) cur = list.length ? String(list[0].id) : '';
        _setActiveCamId(cur);
        if (cur) await _syncActiveCameraProfile();
        _multiPreviewLastSig = list.map(function (c) { return String(c.id || ''); }).sort().join('|');
        _renderMultiCameraPreviews(list);
        _updateMultiPreviewActiveStyles(cur);
      } catch (e) {
        _visibleCamerasMeta = {};
        _renderMultiCameraPreviews([]);
        _updateMultiPreviewActiveStyles('');
      }
    }

    function _videoModeExplain(sv) {
      if (sv === 'rtsp') return 'El servidor lee un stream RTSP por URL (cámara típicamente en red, no la del portátil del navegador).';
      if (sv === 'webcam') return 'OpenCV abre una cámara USB en el SERVIDOR. Si entras desde otro PC, no es la webcam de tu PC.';
      if (sv === 'barcode_scanner') return 'OpenCV abre un dispositivo UVC en el SERVIDOR.';
      if (sv === 'browser') return 'El navegador envía JPEG al servidor de forma automática cuando el worker está en marcha (intervalo en el perfil de cámara).';
      return '';
    }

    function _renderVideoModeBanner(data) {
      var ban = document.getElementById('videoModeBanner');
      if (!ban) return;
      if (!data || !data.running) {
        ban.style.display = 'none';
        ban.innerHTML = '';
        return;
      }
      var sv = data.video_source != null ? String(data.video_source) : 'rtsp';
      var wanted = _activeProfileVideoSource();
      var expl = _videoModeExplain(sv);
      var parts = [];
      parts.push('<div class="fw-semibold mb-1">Origen de vídeo activo en el worker: <code class="user-select-all">' + sv + '</code></div>');
      parts.push('<div class="text-secondary">' + expl + '</div>');
      if (wanted === 'browser' && sv !== 'browser') {
        parts.push('<div class="mt-2 text-danger small"><strong>Desajuste:</strong> el perfil de esta cámara en <a href="/cameras">Cámaras</a> indica modo <strong>navegador</strong>, pero el worker sigue en <code>' + sv + '</code>. Detén el worker y vuelve a iniciarlo.</div>');
      }
      if (sv === 'webcam' || sv === 'barcode_scanner') {
        parts.push('<div class="mt-2 text-warning small">¿Quieres la cámara del equipo donde está <em>este</em> navegador? Pon en <a href="/cameras">Cámaras</a> el origen «Navegador (JPEG)» en el perfil, guarda y reinicia el worker.</div>');
      }
      if (sv === 'browser' && _browserIsVisualizationMode()) {
        parts.push('<div class="mt-2 text-info small">Modo de uso en este navegador: <strong>Visualización</strong> (no se envía la webcam; otro equipo puede estar en Escaneo para esta cámara).</div>');
      }
      ban.innerHTML = parts.join('');
      ban.style.display = '';
    }

    function netsuiteEsc(s) {
      if (s == null || s === '') return '';
      var t = document.createElement('textarea');
      t.textContent = String(s);
      return t.innerHTML;
    }

    /** Ruta parcial tipo /core/media/media.nl?… → URL absoluta con resize NetSuite. */
    function netsuiteItemImageUrl(partial) {
      if (partial == null) return '';
      var p = String(partial).trim();
      if (!p) return '';
      var resizeQs = 'resizeid=4&resizeh=1024&resizew=1024';
      if (/^https?:\\/\\//i.test(p)) {
        return p.indexOf('resizeid=') >= 0 ? p : (p + (p.indexOf('?') >= 0 ? '&' : '?') + resizeQs);
      }
      var base = 'https://4804048.app.netsuite.com/';
      var path = p.replace(/^\\/+/, '');
      var sep = path.indexOf('?') >= 0 ? '&' : '?';
      return base + path + sep + resizeQs;
    }

    function _netsuiteClearValidationLock() {
      _netsuiteValidatedOk = false;
      _netsuiteValidatedRowKeys = [];
      _netsuiteLockedPreviewUrl = '';
    }

    function netsuiteHideResult() {
      var wrap = document.getElementById('inferenciaBuscarResultWrap');
      var root = document.getElementById('inferenciaBuscarResult');
      var pre = document.getElementById('inferenciaBuscarPreview');
      if (wrap) wrap.style.display = 'none';
      if (root) root.innerHTML = '';
      if (pre) { pre.style.display = 'none'; pre.textContent = ''; }
      netsuiteClearItemPreview();
      _netsuiteClearValidationLock();
      _netsuiteActiveTicket = '';
      _nextProductVerifyAt = 0;
    }

    function netsuiteClearItemPreview() {
      var ipw = document.getElementById('inferenciaBuscarItemPreview');
      var ipi = document.getElementById('netsuiteMatchedItemPreviewImg');
      if (ipw) ipw.style.display = 'none';
      if (ipi) {
        try { ipi.removeAttribute('src'); } catch (ePv) {}
      }
    }

    function _normSku(v) {
      return String(v || '').toUpperCase().replace(/[^A-Z0-9]/g, '');
    }

    function _normUpc(v) {
      return String(v || '').replace(/\\D/g, '');
    }

    function _ipcamSkuO0AlternativesPref() {
      try { return localStorage.getItem('ipcam_sku_o0_alternatives') === '1'; } catch (e) { return false; }
    }

    /** Posiciones O/0 o B/8 (tras _normSku): 2^n combinaciones; máx. 6 posiciones → 64 variantes. */
    function _skuExpandO0Variants(normSku) {
      var s = String(normSku || '');
      if (!s) return [];
      var idxs = [];
      for (var i = 0; i < s.length; i++) {
        var ch = s.charAt(i);
        if (ch === 'O' || ch === '0' || ch === 'B' || ch === '8') idxs.push(i);
      }
      if (idxs.length === 0) return [s];
      var maxPos = 6;
      if (idxs.length > maxPos) idxs = idxs.slice(0, maxPos);
      var n = idxs.length;
      var out = [];
      var total = 1 << n;
      for (var mask = 0; mask < total; mask++) {
        var arr = s.split('');
        for (var j = 0; j < n; j++) {
          var pos = idxs[j];
          var orig = s.charAt(pos);
          var bit = (mask >> j) & 1;
          if (orig === 'O' || orig === '0') {
            arr[pos] = bit ? 'O' : '0';
          } else {
            arr[pos] = bit ? 'B' : '8';
          }
        }
        out.push(arr.join(''));
      }
      return out;
    }

    function _skuCodesSoftMatch(cobNorm, skuCellNorm) {
      if (!cobNorm || !skuCellNorm) return false;
      if (_ipcamSkuO0AlternativesPref()) {
        var cs = _skuExpandO0Variants(cobNorm);
        var ss = _skuExpandO0Variants(skuCellNorm);
        for (var i = 0; i < cs.length; i++) {
          var a = cs[i];
          for (var j = 0; j < ss.length; j++) {
            var b = ss[j];
            if (a === b || b.indexOf(a) >= 0 || a.indexOf(b) >= 0) return true;
          }
        }
        return false;
      }
      return skuCellNorm === cobNorm || skuCellNorm.indexOf(cobNorm) >= 0 || cobNorm.indexOf(skuCellNorm) >= 0;
    }

    function _triggerMissingCodeAlert(text) {
      var flash = document.getElementById('ipcamErrorFlash');
      if (!flash) {
        flash = document.createElement('div');
        flash.id = 'ipcamErrorFlash';
        flash.className = 'ipcam-error-flash';
        document.body.appendChild(flash);
      }
      var toast = document.getElementById('ipcamErrorToast');
      if (!toast) {
        toast = document.createElement('div');
        toast.id = 'ipcamErrorToast';
        toast.className = 'ipcam-error-toast';
        document.body.appendChild(toast);
      }
      if (_incorrectRedClearFlash) {
        try { clearTimeout(_incorrectRedClearFlash); } catch (e0) {}
        _incorrectRedClearFlash = null;
      }
      if (_incorrectRedClearToast) {
        try { clearTimeout(_incorrectRedClearToast); } catch (e0b) {}
        _incorrectRedClearToast = null;
      }
      toast.textContent = text || 'ERROR';
      toast.style.display = 'block';
      flash.classList.add('active');
      var longRed = String(text || '').toLowerCase() === 'incorrecto';
      if (longRed) {
        _incorrectRedClearFlash = setTimeout(function () {
          _incorrectRedClearFlash = null;
          try { flash.classList.remove('active'); } catch (e1) {}
        }, 2000);
        _incorrectRedClearToast = setTimeout(function () {
          _incorrectRedClearToast = null;
          try { toast.style.display = 'none'; } catch (e2) {}
        }, 2000);
      } else {
        setTimeout(function () { flash.classList.remove('active'); }, 650);
        setTimeout(function () { toast.style.display = 'none'; }, 2200);
      }
      try {
        var AC = window.AudioContext || window.webkitAudioContext;
        if (AC) {
          var ctx = new AC();
          var playBeep = function () {
            var gain = ctx.createGain();
            gain.gain.value = 0.0001;
            gain.connect(ctx.destination);
            var t = ctx.currentTime + 0.01;
            function pulse(freq, dur, pause) {
              var osc = ctx.createOscillator();
              osc.type = 'square';
              osc.frequency.value = freq;
              osc.connect(gain);
              gain.gain.cancelScheduledValues(t);
              gain.gain.setValueAtTime(0.0001, t);
              gain.gain.exponentialRampToValueAtTime(0.08, t + 0.02);
              gain.gain.exponentialRampToValueAtTime(0.0001, t + dur);
              osc.start(t);
              osc.stop(t + dur + 0.01);
              t += dur + pause;
            }
            pulse(760, 0.22, 0.06);
            pulse(660, 0.26, 0.0);
            setTimeout(function () { try { ctx.close(); } catch (e) {} }, 900);
          };
          if (ctx.state === 'suspended' && typeof ctx.resume === 'function') {
            ctx.resume().then(playBeep).catch(function () { try { ctx.close(); } catch (e) {} });
          } else {
            playBeep();
          }
        }
      } catch (e2) {}
      try {
        if (window.speechSynthesis) {
          var uttErr = new SpeechSynthesisUtterance(text || 'incorrecto');
          uttErr.lang = 'es-MX';
          uttErr.rate = 0.95;
          uttErr.pitch = 0.9;
          window.speechSynthesis.cancel();
          window.speechSynthesis.speak(uttErr);
        }
      } catch (e3) {}
    }

    function _triggerSuccessCodeAlert(text) {
      var flash = document.getElementById('ipcamSuccessFlash');
      if (!flash) {
        flash = document.createElement('div');
        flash.id = 'ipcamSuccessFlash';
        flash.className = 'ipcam-success-flash';
        document.body.appendChild(flash);
      }
      var toast = document.getElementById('ipcamSuccessToast');
      if (!toast) {
        toast = document.createElement('div');
        toast.id = 'ipcamSuccessToast';
        toast.className = 'ipcam-success-toast';
        document.body.appendChild(toast);
      }
      toast.textContent = text || 'OK';
      toast.style.display = 'block';
      flash.classList.add('active');
      setTimeout(function () { flash.classList.remove('active'); }, 520);
      setTimeout(function () { toast.style.display = 'none'; }, 1600);
      try {
        var AC = window.AudioContext || window.webkitAudioContext;
        if (AC) {
          var ctx = new AC();
          var playBeep = function () {
            var gain = ctx.createGain();
            gain.gain.value = 0.0001;
            gain.connect(ctx.destination);
            var t = ctx.currentTime + 0.01;
            function pulse(freq, dur, pause) {
              var osc = ctx.createOscillator();
              osc.type = 'sine';
              osc.frequency.value = freq;
              osc.connect(gain);
              gain.gain.cancelScheduledValues(t);
              gain.gain.setValueAtTime(0.0001, t);
              gain.gain.exponentialRampToValueAtTime(0.055, t + 0.02);
              gain.gain.exponentialRampToValueAtTime(0.0001, t + dur);
              osc.start(t);
              osc.stop(t + dur + 0.01);
              t += dur + pause;
            }
            pulse(880, 0.15, 0.04);
            pulse(1175, 0.18, 0.0);
            setTimeout(function () { try { ctx.close(); } catch (e) {} }, 700);
          };
          if (ctx.state === 'suspended' && typeof ctx.resume === 'function') {
            ctx.resume().then(playBeep).catch(function () { try { ctx.close(); } catch (e) {} });
          } else {
            playBeep();
          }
        }
      } catch (e2) {}
    }

    function _triggerUnreadableLabelAlert(text) {
      var flash = document.getElementById('ipcamWarnFlash');
      if (!flash) {
        flash = document.createElement('div');
        flash.id = 'ipcamWarnFlash';
        flash.className = 'ipcam-warn-flash';
        document.body.appendChild(flash);
      }
      var toast = document.getElementById('ipcamWarnToast');
      if (!toast) {
        toast = document.createElement('div');
        toast.id = 'ipcamWarnToast';
        toast.className = 'ipcam-warn-toast';
        document.body.appendChild(toast);
      }
      toast.textContent = text || 'ETIQUETA NO LEGIBLE';
      toast.style.display = 'block';
      flash.classList.add('active');
      setTimeout(function () { flash.classList.remove('active'); }, 700);
      setTimeout(function () { toast.style.display = 'none'; }, 2400);
      try {
        var AC = window.AudioContext || window.webkitAudioContext;
        if (AC) {
          var ctx = new AC();
          var playWarn = function () {
            var gain = ctx.createGain();
            gain.gain.value = 0.0001;
            gain.connect(ctx.destination);
            var t = ctx.currentTime + 0.01;
            function pulse(freq, dur, pause) {
              var osc = ctx.createOscillator();
              osc.type = 'triangle';
              osc.frequency.value = freq;
              osc.connect(gain);
              gain.gain.cancelScheduledValues(t);
              gain.gain.setValueAtTime(0.0001, t);
              gain.gain.exponentialRampToValueAtTime(0.07, t + 0.02);
              gain.gain.exponentialRampToValueAtTime(0.0001, t + dur);
              osc.start(t);
              osc.stop(t + dur + 0.01);
              t += dur + pause;
            }
            pulse(540, 0.2, 0.06);
            pulse(520, 0.24, 0.08);
            pulse(500, 0.28, 0.0);
            setTimeout(function () { try { ctx.close(); } catch (e) {} }, 1000);
          };
          if (ctx.state === 'suspended' && typeof ctx.resume === 'function') {
            ctx.resume().then(playWarn).catch(function () { try { ctx.close(); } catch (e) {} });
          } else {
            playWarn();
          }
        }
      } catch (e2) {}
    }

    function highlightNetsuiteRowsByCodes() {
      var root = document.getElementById('inferenciaBuscarResult');
      var cobIn = document.getElementById('inferAutoCob');
      var upcIn = document.getElementById('inferAutoUpc');
      if (!root || !cobIn || !upcIn) return;
      var cob = _normSku(cobIn.value);
      var upc = _normUpc(upcIn.value);
      var rows = root.querySelectorAll('tbody tr');
      var skuFound = !cob;
      var upcFound = !upc;
      var previewUrlUpc = '';
      var previewUrlSku = '';
      var previewWrap = document.getElementById('inferenciaBuscarItemPreview');
      var previewImg = document.getElementById('netsuiteMatchedItemPreviewImg');
      var lockActive = !!(
        _netsuiteValidatedOk
        && _netsuiteActiveTicket
        && _netsuiteValidatedRowKeys.length
      );
      rows.forEach(function (tr) {
        var rowKey = tr.getAttribute('data-ns-row-key') || '';
        var locked = lockActive && _netsuiteValidatedRowKeys.indexOf(rowKey) >= 0;
        if (!locked) tr.classList.remove('table-success');
        var tds = tr.querySelectorAll('td');
        if (!tds || tds.length < 5) return;
        var skuCell = _normSku(tds[0].textContent || '');
        var upcCell = _normUpc(tds[4].textContent || '');
        var skuMatch = !!(cob && skuCell && _skuCodesSoftMatch(cob, skuCell));
        var upcMatch = !!(upc && upcCell && (upcCell === upc || upcCell.indexOf(upc) >= 0 || upc.indexOf(upcCell) >= 0));
        if (skuMatch) skuFound = true;
        if (upcMatch) upcFound = true;
        if (skuMatch || upcMatch) {
          tr.classList.add('table-success');
          var du = tr.getAttribute('data-ns-image');
          if (du) {
            if (upcMatch && !previewUrlUpc) previewUrlUpc = du;
            if (skuMatch && !previewUrlSku) previewUrlSku = du;
          }
        } else if (locked) {
          tr.classList.add('table-success');
          var duLock = tr.getAttribute('data-ns-image');
          if (duLock && !previewUrlUpc && !previewUrlSku) {
            previewUrlSku = duLock;
          }
        }
      });
      var previewUrl = previewUrlUpc || previewUrlSku;
      if (!previewUrl && lockActive && _netsuiteLockedPreviewUrl) previewUrl = _netsuiteLockedPreviewUrl;
      if (previewWrap && previewImg) {
        if (previewUrl) {
          previewImg.src = previewUrl;
          previewWrap.style.display = '';
        } else if (!lockActive) {
          try { previewImg.removeAttribute('src'); } catch (ePv) {}
          previewWrap.style.display = 'none';
        }
      }
      if (!_inferEval.primaryGateOk) return;
      if (!_inferEval.primaryReady) return;
      if (Date.now() < _nextProductVerifyAt) return;
      /** Con UPC+SKU: basta una coincidencia (se prioriza UPC; si falla, cuenta el SKU). */
      var productLineOk = true;
      if (upc && cob) productLineOk = !!(upcFound || skuFound);
      else if (upc) productLineOk = !!upcFound;
      else if (cob) productLineOk = !!skuFound;
      var missingProductLine = _transactionSearchedOnce && !!(cob || upc) && !productLineOk;
      var badSec = !!(_inferEval.secFlow && (_inferEval.secError || _inferEval.secEmpty));
      var badTer = !!(_inferEval.terFlow && (_inferEval.terError || _inferEval.terEmpty));
      var unreadable = _transactionSearchedOnce && (
        (_inferEval.secFlow && _inferEval.terFlow && badSec && badTer)
        || (_inferEval.secFlow && !_inferEval.terFlow && badSec)
        || (!_inferEval.secFlow && _inferEval.terFlow && badTer)
      );
      if (unreadable) {
        _triggerUnreadableLabelAlert('ETIQUETA NO LEGIBLE');
      }

      if (!unreadable && missingProductLine) {
        _triggerMissingCodeAlert('incorrecto');
        _nextProductVerifyAt = Date.now() + 2000;
        _notifyInferCooldown(2000);
      }
      var providedAny = !!(cob || upc);
      var allProvidedMatched = !!(providedAny && productLineOk);
      if (!unreadable && _transactionSearchedOnce && providedAny && allProvidedMatched) {
        _nextProductVerifyAt = 0;
        _netsuiteValidatedOk = true;
        _netsuiteValidatedRowKeys = [];
        rows.forEach(function (tr) {
          if (tr.classList.contains('table-success')) {
            var k = tr.getAttribute('data-ns-row-key');
            if (k && _netsuiteValidatedRowKeys.indexOf(k) < 0) _netsuiteValidatedRowKeys.push(k);
          }
        });
        _netsuiteLockedPreviewUrl = previewUrlUpc || previewUrlSku || _netsuiteLockedPreviewUrl || '';
        _triggerSuccessCodeAlert('correcto');
      }
    }

    function netsuiteRenderTables(bodyStr) {
      var parsed = null;
      try {
        parsed = JSON.parse(String(bodyStr).trim());
      } catch (e) { return false; }
      if (!parsed || typeof parsed !== 'object') return false;

      var wrap = document.getElementById('inferenciaBuscarResultWrap');
      var root = document.getElementById('inferenciaBuscarResult');
      var pre = document.getElementById('inferenciaBuscarPreview');
      if (!root || !wrap) return false;

      netsuiteClearItemPreview();
      _netsuiteClearValidationLock();

      _nextProductVerifyAt = 0;

      var parts = [];

      if (parsed.transaction && typeof parsed.transaction === 'object') {
        var tx = parsed.transaction;
        var txRows = [
          ['documentNumber', 'Nº documento'],
          ['date', 'Fecha'],
          ['customer', 'Cliente']
        ];
        var segs = [];
        txRows.forEach(function (pr) {
          var k = pr[0];
          var lab = pr[1];
          if (tx[k] != null && tx[k] !== '') {
            segs.push(
              '<span class="d-inline-block me-2 mb-1"><span class="text-muted">' + netsuiteEsc(lab) + '</span> '
              + netsuiteEsc(tx[k]) + '</span>'
            );
          }
        });
        if (segs.length) {
          parts.push(
            '<div class="netsuite-tx-line small text-body border rounded-1 bg-light px-2 py-2 mb-3">'
            + segs.join('<span class="text-secondary px-1" aria-hidden="true">·</span>')
            + '</div>'
          );
        }
      }

      if (Array.isArray(parsed.items)) {
        parts.push(
          '<h6 class="mb-2 fw-semibold">Ítems <span class="badge bg-secondary">'
          + netsuiteEsc(String(parsed.totalItems != null ? parsed.totalItems : parsed.items.length))
          + '</span></h6>'
        );
        if (parsed.items.length === 0) {
          parts.push('<p class="text-muted small mb-0">Sin líneas de ítem.</p>');
        } else {
          parts.push('<div class="table-responsive"><table class="table table-sm table-striped table-hover table-bordered align-middle mb-0">');
          parts.push('<thead class="table-light"><tr>');
          ['Producto', 'Nombre', 'Cantidad', 'Importe', 'UPC'].forEach(function (h) {
            parts.push('<th class="small">' + netsuiteEsc(h) + '</th>');
          });
          parts.push('</tr></thead><tbody>');
          var colKeys = ['itemSku', 'itemName', 'quantity', 'amount', 'upc'];
          parsed.items.forEach(function (it) {
            if (!it) return;
            var imgFull = netsuiteItemImageUrl(it.image);
            var rowKey = _normSku(it.itemSku) + '|' + _normUpc(it.upc);
            var trExtra = ' data-ns-row-key="' + netsuiteEsc(rowKey) + '"';
            if (imgFull) trExtra += ' data-ns-image="' + netsuiteEsc(imgFull) + '"';
            parts.push('<tr' + trExtra + '>');
            colKeys.forEach(function (key) {
              var cls = key === 'itemName' ? '' : ' class="text-nowrap small"';
              parts.push('<td' + cls + '>' + netsuiteEsc(it[key]) + '</td>');
            });
            parts.push('</tr>');
          });
          parts.push('</tbody></table></div>');
        }
      }

      if (!parts.length) return false;
      root.innerHTML = parts.join('');
      wrap.style.display = '';
      if (pre) { pre.style.display = 'none'; pre.textContent = ''; }
      highlightNetsuiteRowsByCodes();
      return true;
    }

    function _netsuiteBodyHasItemsArray(bodyStr) {
      try {
        var p = JSON.parse(String(bodyStr).trim());
        return !!(p && typeof p === 'object' && Array.isArray(p.items));
      } catch (e) {
        return false;
      }
    }

    async function _setNetsuiteListingHold(on) {
      try {
        var u = '/worker/netsuite_listing_hold' + _qCam() + '&hold=' + (on ? '1' : '0');
        await fetch(u, { method: 'POST', credentials: 'same-origin' });
      } catch (e2) {}
    }

    async function buscarDocumentoNetsuite(e, opts) {
      if (e) e.preventDefault();
      var opt = opts || {};
      var inp = document.getElementById('inferenciaDocumento');
      var msg = document.getElementById('inferenciaBuscarMsg');
      var pre = document.getElementById('inferenciaBuscarPreview');
      var btn = document.getElementById('inferenciaBuscarBtn');
      if (!inp || !msg) return false;
      var raw = String(inp.value).trim();
      if (raw === '') {
        msg.textContent = 'Introduce una transacción.';
        msg.classList.remove('text-success');
        msg.classList.add('text-danger');
        netsuiteHideResult();
        return false;
      }
      if (!/^[A-Za-z0-9_-]+$/.test(raw)) {
        msg.textContent = 'Solo letras, números, guión (-) y guión bajo (_).';
        msg.classList.remove('text-success');
        msg.classList.add('text-danger');
        netsuiteHideResult();
        return false;
      }
      try { localStorage.setItem('ipcam_buscar_documentnumber', raw); } catch (err) {}
      _transactionSearchedOnce = true;
      msg.classList.remove('text-danger', 'text-success');
      netsuiteHideResult();
      if (btn) btn.disabled = true;
      var inferHoldEngaged = false;
      try {
        msg.textContent = 'Iniciando worker desde el perfil de la cámara activa…';
        var sw = await startWorker();
        if (!sw.ok) {
          msg.classList.add('text-danger');
          msg.textContent = 'No se pudo iniciar la detección'
            + (sw.detail ? ': ' + sw.detail : ' (HTTP ' + sw.status + ')');
          netsuiteHideResult();
          return false;
        }
        await _setNetsuiteListingHold(true);
        inferHoldEngaged = true;
        msg.textContent = 'Consultando NetSuite (detección en pausa hasta el listado de ítems)…';
        var url = '/api/netsuite/lookup?documentnumber=' + encodeURIComponent(raw);
        var res = await fetch(url);
        var data = null;
        try { data = await res.json(); } catch (j) { data = null; }
        if (!res.ok) {
          msg.classList.add('text-danger');
          var det = (data && (data.detail || (typeof data.detail === 'string' ? data.detail : null)));
          if (Array.isArray(det)) det = det.map(function (x) { return x.msg || x; }).join('; ');
          msg.textContent = 'Detección iniciada. Error documento NetSuite ' + res.status + (det ? ': ' + det : '');
          netsuiteHideResult();
          return false;
        }
        msg.classList.add('text-success');
        msg.textContent = 'Detección iniciada · documento HTTP ' + (data.status != null ? data.status : res.status)
          + (data.content_type ? ' · ' + data.content_type : '')
          + (data.truncated ? ' (vista previa truncada)' : '');
        if (data.body != null) {
          var bodyStr = String(data.body);
          var wrap = document.getElementById('inferenciaBuscarResultWrap');
          var root = document.getElementById('inferenciaBuscarResult');
          var hasItemsArray = _netsuiteBodyHasItemsArray(bodyStr);
          if (!netsuiteRenderTables(bodyStr)) {
            if (wrap) wrap.style.display = '';
            netsuiteClearItemPreview();
            if (root) {
              root.innerHTML = '<p class="small text-muted mb-2">Respuesta no reconocida como JSON de documento; texto bruto:</p>';
            }
            if (pre) {
              pre.textContent = bodyStr;
              pre.style.display = 'block';
            }
          }
          if (hasItemsArray && inferHoldEngaged) {
            await _setNetsuiteListingHold(false);
            inferHoldEngaged = false;
          }
          _netsuiteActiveTicket = raw;
        }
        if (!opt.noPostReload) {
          try { sessionStorage.setItem('ipcam_after_reload_buscar', '1'); } catch (se) {}
          setTimeout(function () { window.location.reload(); }, 0);
        }
      } catch (err) {
        msg.classList.add('text-danger');
        msg.textContent = 'Fallo de red: ' + (err && err.message ? err.message : String(err));
      } finally {
        if (btn) btn.disabled = false;
        if (inferHoldEngaged) {
          try { await _setNetsuiteListingHold(false); } catch (eH) {}
        }
      }
      return false;
    }

    function _stopAllMultiPreviewTimers() {
      Object.keys(_multiPreviewTimers).forEach(function (cid) {
        try { clearInterval(_multiPreviewTimers[cid]); } catch (e0) {}
        delete _multiPreviewTimers[cid];
      });
    }
    function _multiPreviewColClass(n) {
      if (n <= 1) return 'col-12';
      if (n === 2) return 'col-6';
      if (n === 3) return 'col-4';
      return 'col-6 col-md-3';
    }
    function _startMultiPreviewJpeg(cid) {
      if (_multiPreviewTimers[cid]) return;
      var img = document.querySelector('[data-ipcam-tile-img="' + cid + '"]');
      if (!img) return;
      function tick() {
        img.src = '/preview.jpg?camera_id=' + encodeURIComponent(cid) + '&t=' + Date.now();
      }
      tick();
      _multiPreviewTimers[cid] = setInterval(tick, _multiPreviewPollMs);
    }
    function _updateMultiPreviewActiveStyles(activeId) {
      document.querySelectorAll('.ipcam-multi-tile').forEach(function (el) {
        var cid = el.getAttribute('data-camera-id');
        if (cid === activeId) el.classList.add('ipcam-multi-tile-active');
        else el.classList.remove('ipcam-multi-tile-active');
      });
      var labEl = document.getElementById('ipcamActiveCamLabel');
      if (!labEl) return;
      var label = '—';
      if (activeId) {
        label = _visibleCamerasMeta[activeId] || activeId;
        var tileName = document.querySelector(
          '.ipcam-multi-tile[data-camera-id="' + activeId + '"] .ipcam-multi-tile-name'
        );
        if (tileName && tileName.textContent) label = tileName.textContent;
      }
      labEl.textContent = label;
    }
    function _renderMultiCameraPreviews(list) {
      var grid = document.getElementById('ipcamMultiPreviewGrid');
      var empty = document.getElementById('ipcamMultiPreviewEmpty');
      if (!grid) return;
      _stopAllMultiPreviewTimers();
      grid.innerHTML = '';
      list = list || [];
      if (!list.length) {
        if (empty) empty.classList.remove('d-none');
        grid.classList.add('d-none');
        _updateMultiPreviewActiveStyles('');
        return;
      }
      if (empty) empty.classList.add('d-none');
      grid.classList.remove('d-none');
      var active = _activeCamId();
      var colClass = _multiPreviewColClass(list.length);
      list.forEach(function (c) {
        var cid = String(c.id || '');
        if (!cid) return;
        var lab = c.name ? String(c.name) : cid;
        var vs = c.video_source ? String(c.video_source) : 'rtsp';
        var col = document.createElement('div');
        col.className = colClass;
        var isActive = cid === active;
        var esc = function (s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/"/g, '&quot;'); };
        col.innerHTML =
          '<button type="button" class="ipcam-multi-tile w-100 btn btn-sm p-0 border-0 bg-transparent text-start' +
          (isActive ? ' ipcam-multi-tile-active' : '') + '" data-camera-id="' + esc(cid) + '" title="Activar ' + esc(lab) + '">' +
          '<div class="rounded border overflow-hidden bg-dark">' +
          '<img data-ipcam-tile-img="' + esc(cid) + '" class="ipcam-multi-tile-img" alt="" />' +
          '</div>' +
          '<div class="d-flex justify-content-between align-items-center gap-1 mt-1 px-1">' +
          '<span class="ipcam-multi-tile-name small text-truncate">' + esc(lab) + '</span>' +
          '<span class="badge text-bg-secondary text-uppercase flex-shrink-0" style="font-size:0.6rem">' + esc(vs) + '</span>' +
          '</div>' +
          '</button>';
        grid.appendChild(col);
        var btn = col.querySelector('.ipcam-multi-tile');
        if (btn) {
          btn.addEventListener('click', function () {
            _switchActiveCamera(cid);
          });
        }
        _startMultiPreviewJpeg(cid);
      });
      _updateMultiPreviewActiveStyles(active);
    }
    async function _fetchRunningCamerasList() {
      try {
        var res = await fetch('/api/cameras');
        var data = await res.json();
        return ((data && data.cameras) ? data.cameras : []).filter(function (c) {
          return !!(c && c.running && c.enabled_infer !== false);
        });
      } catch (e) { return []; }
    }
    function _refreshMultiPreviewGridIfNeeded() {
      var now = Date.now();
      if (now - _multiPreviewLastCheck < 2500) {
        _updateMultiPreviewActiveStyles(_activeCamId());
        return;
      }
      _multiPreviewLastCheck = now;
      _fetchRunningCamerasList().then(function (running) {
        var sig = running.map(function (c) { return String(c.id || ''); }).sort().join('|');
        if (sig !== _multiPreviewLastSig) {
          _multiPreviewLastSig = sig;
          _renderMultiCameraPreviews(running);
        } else {
          _updateMultiPreviewActiveStyles(_activeCamId());
        }
      });
    }

    function connectVideoStreams() {
      if (_videoStreamsActive) return;
      const t = Date.now();
      document.getElementById('previewImg').src = '/preview.mjpeg' + _qCam() + '&t=' + t;
      document.getElementById('previewHint').textContent = 'Stream MJPEG activo.';
      _videoStreamsActive = true;
      _updateMultiPreviewActiveStyles(_activeCamId());
    }
    function disconnectVideoStreams() {
      if (!_videoStreamsActive) return;
      document.getElementById('previewImg').src = '/preview.jpg' + _qCam() + '&t=' + Date.now();
      _videoStreamsActive = false;
    }

    function stopBrowserPushFromNav() {
      _clearBrowserSoftRestartTimer();
      _browserLocalCaptureSkip = false;
      _browserCaptureSession += 1;
      if (_browserPushTimer) {
        clearInterval(_browserPushTimer);
        _browserPushTimer = null;
      }
      if (_browserJpegAbort) {
        try { _browserJpegAbort.abort(); } catch (e) {}
        _browserJpegAbort = null;
      }
      if (_browserStream) {
        try {
          _browserStream.getTracks().forEach(function (t) { t.stop(); });
        } catch (e) {}
        _browserStream = null;
      }
      var v = document.getElementById('browserCamVideo');
      if (v) {
        try { v.srcObject = null; } catch (e2) {}
      }
      _browserCaptureStarting = false;
    }

    function _getUserMediaCompat(constraints) {
      if (navigator.mediaDevices && typeof navigator.mediaDevices.getUserMedia === 'function') {
        return navigator.mediaDevices.getUserMedia(constraints);
      }
      var gum = navigator.getUserMedia || navigator.webkitGetUserMedia || navigator.mozGetUserMedia || navigator.msGetUserMedia;
      if (!gum) {
        return Promise.reject(new Error('getUserMedia no está disponible (¿HTTP sin HTTPS en esta URL?)'));
      }
      return new Promise(function (resolve, reject) {
        gum.call(navigator, constraints, resolve, reject);
      });
    }

    function _isGumNoLocalCameraErr(err) {
      if (!err) return false;
      var n = err.name ? String(err.name) : '';
      if (n === 'NotFoundError' || n === 'DevicesNotFoundError') return true;
      var m = (err.message ? String(err.message) : '').toLowerCase();
      if (m.indexOf('requested device not found') >= 0) return true;
      if (m.indexOf('no se ha encontrado ningún dispositivo') >= 0) return true;
      return false;
    }

    function _previewHintBrowserErr(text) {
      var ph = document.getElementById('previewHint');
      if (!ph) return;
      if (text) {
        ph.textContent = text;
        ph.className = 'small text-danger mt-2 mb-0';
      } else {
        ph.className = 'small text-muted mt-2 mb-0';
      }
    }

    function _waitBrowserVideoMetadata(videoEl) {
      return new Promise(function (resolve) {
        try {
          if (videoEl.readyState >= 1) {
            resolve();
            return;
          }
        } catch (e0) {}
        var settled = false;
        var to = setTimeout(function () {
          if (settled) return;
          settled = true;
          try { videoEl.removeEventListener('loadedmetadata', onMeta); } catch (e1) {}
          resolve();
        }, 8000);
        function onMeta() {
          if (settled) return;
          settled = true;
          clearTimeout(to);
          try { videoEl.removeEventListener('loadedmetadata', onMeta); } catch (e2) {}
          resolve();
        }
        videoEl.addEventListener('loadedmetadata', onMeta, { once: true });
      });
    }

    async function _safePlayBrowserVideo(videoEl) {
      for (var attempt = 0; attempt < 3; attempt++) {
        try {
          var p = videoEl.play();
          if (p && typeof p.then === 'function') await p;
          return;
        } catch (ePlay) {
          var msg = (ePlay && ePlay.message) ? String(ePlay.message) : String(ePlay);
          if (msg.indexOf('interrupted') >= 0 && attempt < 2) {
            await new Promise(function (r) {
              requestAnimationFrame(function () { requestAnimationFrame(r); });
            });
            continue;
          }
          throw ePlay;
        }
      }
    }

    async function startBrowserCaptureAuto() {
      var v = document.getElementById('browserCamVideo');
      if (!v) return;
      if (_browserLocalCaptureSkip) return;
      if (_browserPushTimer) return;
      if (_browserCaptureStarting) return;
      _browserCaptureStarting = true;
      var sessionAtStart = _browserCaptureSession;
      _previewHintBrowserErr('');
      if (!window.isSecureContext) {
        var loc = '';
        try { loc = String(window.location && window.location.href ? window.location.href : ''); } catch (e0) { loc = ''; }
        _previewHintBrowserErr(
          'Webcam: contexto no seguro (usa HTTPS o localhost). '
          + (loc ? 'URL: ' + loc.replace(/</g, '') : '')
        );
        _browserCaptureStarting = false;
        return;
      }
      var intervalMs = _effectiveBrowserPushMs();
      var facing = _effectiveBrowserFacing();
      var stream = null;
      try {
        stream = await _getUserMediaCompat({
          video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false
        });
      } catch (e1) {
        try {
          stream = await _getUserMediaCompat({ video: true, audio: false });
        } catch (e2) {
          if (_isGumNoLocalCameraErr(e2) || _isGumNoLocalCameraErr(e1)) {
            _browserLocalCaptureSkip = true;
            _browserCaptureStarting = false;
            return;
          }
          var m2 = (e2 && e2.message) ? e2.message : String(e2);
          _previewHintBrowserErr('Webcam: ' + m2 + ' (permisos / HTTPS / localhost).');
          _browserCaptureStarting = false;
          return;
        }
      }
      try {
        if (sessionAtStart !== _browserCaptureSession) {
          try {
            if (stream) stream.getTracks().forEach(function (t) { t.stop(); });
          } catch (eDrop) {}
          _browserCaptureStarting = false;
          return;
        }
        _browserStream = stream;
        v.srcObject = stream;
        v.setAttribute('playsinline', '');
        v.muted = true;
        await _waitBrowserVideoMetadata(v);
        if (sessionAtStart !== _browserCaptureSession) {
          try {
            if (stream) stream.getTracks().forEach(function (t) { t.stop(); });
          } catch (eDrop2) {}
          try { v.srcObject = null; } catch (eSo) {}
          _browserStream = null;
          _browserCaptureStarting = false;
          return;
        }
        await _safePlayBrowserVideo(v);
        if (sessionAtStart !== _browserCaptureSession) {
          try {
            if (stream) stream.getTracks().forEach(function (t) { t.stop(); });
          } catch (eDrop3) {}
          try { v.srcObject = null; } catch (eSo2) {}
          _browserStream = null;
          _browserCaptureStarting = false;
          return;
        }
        var canvas = document.createElement('canvas');
        var ctx2d = canvas.getContext('2d', { alpha: false });
        if (!ctx2d) {
          _previewHintBrowserErr('Webcam: canvas 2D no disponible.');
          stopBrowserPushFromNav();
          return;
        }
        var capW = 0;
        var capH = 0;
        var failStreak = 0;
        var pushBusy = false;
        _browserPushTimer = setInterval(function () {
          if (!v.videoWidth) return;
          if (pushBusy) return;
          var vw = v.videoWidth;
          var vh = v.videoHeight;
          if (vw !== capW || vh !== capH) {
            capW = vw;
            capH = vh;
            canvas.width = vw;
            canvas.height = vh;
          }
          ctx2d.drawImage(v, 0, 0);
          pushBusy = true;
          canvas.toBlob(function (blob) {
            if (!_browserPushTimer) {
              pushBusy = false;
              return;
            }
            if (!blob) {
              pushBusy = false;
              return;
            }
            try {
              if (_browserJpegAbort) try { _browserJpegAbort.abort(); } catch (eab) {}
              _browserJpegAbort = typeof AbortController !== 'undefined' ? new AbortController() : null;
            } catch (eac) {
              _browserJpegAbort = null;
            }
            var sig = (_browserJpegAbort && _browserJpegAbort.signal) ? _browserJpegAbort.signal : undefined;
            fetch('/worker/client_frame' + _qCam(), {
              method: 'POST',
              body: blob,
              headers: { 'Content-Type': 'image/jpeg' },
              signal: sig,
              cache: 'no-store'
            })
              .then(function (res) {
                if (!res.ok) {
                  return res.text().then(function (t) {
                    var detail = (t || '').trim() || (res.status + ' ' + res.statusText);
                    try {
                      var j = JSON.parse(t);
                      if (j && j.detail != null) {
                        if (typeof j.detail === 'string') detail = j.detail;
                        else if (Array.isArray(j.detail)) {
                          detail = j.detail.map(function (x) { return (x && x.msg) ? x.msg : String(x); }).join('; ');
                        } else detail = JSON.stringify(j.detail);
                      }
                    } catch (ignore) {}
                    throw new Error(detail.length > 600 ? detail.slice(0, 600) + '…' : detail);
                  });
                }
                failStreak = 0;
                _previewHintBrowserErr('');
              })
              .catch(function (err) {
                var nm = err && err.name ? String(err.name) : '';
                if (nm === 'AbortError') return;
                failStreak += 1;
                if (failStreak === 1 || failStreak % 12 === 0) {
                  _previewHintBrowserErr('Envío JPEG: ' + (err && err.message ? err.message : String(err)));
                }
              })
              .finally(function () {
                pushBusy = false;
              });
          }, 'image/jpeg', 0.82);
        }, intervalMs);
        _scheduleBrowserSoftRestart();
        _browserCaptureStarting = false;
      } catch (err) {
        _previewHintBrowserErr('Webcam: ' + (err && err.message ? err.message : String(err)));
        stopBrowserPushFromNav();
      }
    }

    function ensureBrowserCaptureMatchesWorker(data) {
      if (!data || !data.running || data.video_source !== 'browser') {
        stopBrowserPushFromNav();
        return;
      }
      if (_browserIsVisualizationMode()) {
        stopBrowserPushFromNav();
        return;
      }
      startBrowserCaptureAuto();
    }

    function maybeAutoStartWorkerForBrowserMode(data) {
      if (!data || data.running) return;
      if (_activeProfileVideoSource() !== 'browser') return;
      if (_browserIsVisualizationMode()) return;
      var cid = _activeCamId();
      if (_browserAutoStartedByCam[cid]) return;
      _browserAutoStartedByCam[cid] = true;
      startWorker().then(function (sw) {
        if (!sw || !sw.ok) delete _browserAutoStartedByCam[cid];
      });
    }

    function _clearInferAuxForCamera(messageSec, messageTer) {
      var preSec = document.getElementById('inferAuxSecondary');
      var preTer = document.getElementById('inferAuxTertiary');
      var cobIn = document.getElementById('inferAutoCob');
      var upcIn = document.getElementById('inferAutoUpc');
      if (preSec) preSec.textContent = messageSec || '';
      if (preTer) preTer.textContent = messageTer || '';
      if (cobIn) cobIn.value = '';
      if (upcIn) upcIn.value = '';
      _inferProdLogSig = null;
      _nextProductVerifyAt = 0;
      highlightNetsuiteRowsByCodes();
    }

    function _notifyInferCooldown(ms) {
      var ms0 = Math.max(500, Math.min(30000, ms != null ? Number(ms) : 2000));
      var sec = ms0 / 1000;
      fetch('/worker/infer_cooldown' + _qCam() + '&seconds=' + encodeURIComponent(String(sec)), {
        method: 'POST',
        credentials: 'same-origin'
      }).catch(function () {});
    }

    async function loadStatus() {
      _inferProductLogCamResetIfNeeded();
      var data = {};
      try {
        const res = await fetch('/worker/status' + _qCam());
        try { data = await res.json(); } catch (j) { data = {}; }
        if (!res.ok) {
          var det = data.detail;
          if (Array.isArray(det)) {
            det = det.map(function (x) { return (x && (x.msg || x.message)) ? (x.msg || x.message) : String(x); }).join('; ');
          }
          if (_ipcamStatusDebugEnabled()) {
            console.warn('[Vision Ganon status HTTP]', res.status, _activeCamId(), typeof det === 'string' ? det : data);
          }
          var ph = document.getElementById('previewHint');
          if (ph) ph.textContent = typeof det === 'string' ? det : ('Estado HTTP ' + res.status);
          var preInf = document.getElementById('ipcamInferLastResponse');
          if (preInf) preInf.textContent = '';
          disconnectVideoStreams();
          stopBrowserPushFromNav();
          _clearInferAuxForCamera('Sin datos del flujo secundario para esta cámara.', 'Sin datos del flujo terciario para esta cámara.');
          _renderVideoModeBanner({ running: false });
          _refreshMultiPreviewGridIfNeeded();
          return;
        }
      } catch (e) {
        if (_ipcamStatusDebugEnabled()) {
          console.warn('[Vision Ganon status red]', _activeCamId(), e && e.message ? e.message : String(e));
        }
        disconnectVideoStreams();
        var preInf2 = document.getElementById('ipcamInferLastResponse');
        if (preInf2) preInf2.textContent = '';
        _clearInferAuxForCamera('Sin datos del flujo secundario para esta cámara.', 'Sin datos del flujo terciario para esta cámara.');
        _refreshMultiPreviewGridIfNeeded();
        return;
      }
      if (data.browser_push_interval_ms != null) {
        _cachedBrowserPushMs = _clampBrowserPushMs(data.browser_push_interval_ms);
      }
      if (data.video_source === 'browser' && data.browser_facing_mode != null && data.browser_facing_mode !== '') {
        _cachedBrowserFacingMode = String(data.browser_facing_mode).toLowerCase() === 'environment' ? 'environment' : 'user';
      }
      var preSec = document.getElementById('inferAuxSecondary');
      var preTer = document.getElementById('inferAuxTertiary');
      var cobIn = document.getElementById('inferAutoCob');
      var upcIn = document.getElementById('inferAutoUpc');
      if (data.running) {
        _validationTick = data.infer_last_at != null ? String(data.infer_last_at) : '';
        connectVideoStreams();
        const fps = typeof data.fps === 'number' ? data.fps.toFixed(1) : '?';
        const rps = typeof data.infer_rps === 'number' ? data.infer_rps.toFixed(2) : '?';
        var hint = 'MJPEG · captura ~' + fps + ' fps · detección ~' + rps + ' req/s (último 1 s)';
        if (data.video_source && data.video_source !== 'rtsp') {
          hint += ' · vídeo: ' + String(data.video_source);
          if (data.video_device_index != null && data.video_device_index !== '') {
            hint += ' #' + String(data.video_device_index);
          }
        }
        if (data.infer_last_error) hint += ' · ver logs si hay error';
        if (data.video_source === 'browser') {
          if (_browserIsVisualizationMode()) {
            hint += ' · modo de uso: Visualización (no envía JPEG; otro equipo puede estar en Escaneo)';
          } else {
            hint += ' · modo de uso: Escaneo (webcam del cliente, ~' + String(_cachedBrowserPushMs) + ' ms entre JPEG)';
            if (_browserLocalCaptureSkip) {
              hint += ' · sin cámara local; el MJPEG puede venir de otra pestaña o equipo';
            }
          }
        }
        var ph = document.getElementById('previewHint');
        if (ph) {
          ph.textContent = hint;
          ph.className = 'small text-muted mt-2 mb-0';
        }
        var inferLayout = String(data.infer_project_layout || 'split').toLowerCase();
        if (inferLayout !== 'unique') inferLayout = 'split';
        var secPreview = data.infer_secondary_preview != null ? String(data.infer_secondary_preview) : '';
        var terPreview = data.infer_tertiary_preview != null ? String(data.infer_tertiary_preview) : '';
        var secFlow = '';
        var terFlow = '';
        if (inferLayout !== 'unique') {
          secFlow = data.infer_flow_url_secondary != null ? String(data.infer_flow_url_secondary).trim() : '';
          terFlow = data.infer_flow_url_tertiary != null ? String(data.infer_flow_url_tertiary).trim() : '';
        }
        if (_ipcamStatusDebugEnabled()) {
          console.log('[Vision Ganon status]', _activeCamId(), {
            running: true,
            video_source: data.video_source,
            infer_layout: inferLayout,
            sec_cfg: !!secFlow,
            ter_cfg: !!terFlow,
            primary_gate_ok: !!data.infer_primary_gate_ok,
            primary_has_items: !!data.infer_primary_has_items,
            cob_len: String(data.infer_extracted_cob || '').length,
            upc_len: String(data.infer_extracted_upc || '').length,
            infer_err: data.infer_last_error || null,
            sec_preview_len: secPreview.length,
            ter_preview_len: terPreview.length
          });
        }
        _inferEval.primaryReady = !!data.infer_primary_has_items;
        _inferEval.primaryGateOk = !!data.infer_primary_gate_ok;
        if (inferLayout === 'unique') {
          if (preSec) {
            preSec.textContent = secPreview || 'Modo único: aún sin vista previa OCR (section ocr) en esta inferencia.';
          }
          if (preTer) {
            preTer.textContent = terPreview || 'Modo único: aún sin vista previa código de barras (section barcode) en esta inferencia.';
          }
        } else {
          if (preSec) preSec.textContent = secPreview || (secFlow ? 'Flujo secundario configurado; esperando respuesta…' : 'Esta cámara no tiene flujo secundario configurado.');
          if (preTer) preTer.textContent = terPreview || (terFlow ? 'Flujo terciario configurado; esperando respuesta…' : 'Esta cámara no tiene flujo terciario configurado.');
        }
        var auxRow = document.getElementById('ipcamAuxFlowPanels');
        if (auxRow) {
          if (inferLayout === 'unique' || secFlow || terFlow) {
            auxRow.classList.remove('d-none');
            auxRow.setAttribute('aria-hidden', 'false');
          } else {
            auxRow.classList.add('d-none');
            auxRow.setAttribute('aria-hidden', 'true');
          }
        }
        _inferEval.secFlow = !!secFlow;
        _inferEval.terFlow = !!terFlow;
        _inferEval.secError = !!(secFlow && /^\\s*ERROR:/i.test(secPreview || ''));
        _inferEval.terError = !!(terFlow && /^\\s*ERROR:/i.test(terPreview || ''));
        _inferEval.secEmpty = !!(secFlow && !data.infer_extracted_cob && !_inferEval.secError);
        _inferEval.terEmpty = !!(terFlow && !data.infer_extracted_upc && !_inferEval.terError);
        if (cobIn) cobIn.value = data.infer_extracted_cob != null ? String(data.infer_extracted_cob) : '';
        if (upcIn) upcIn.value = data.infer_extracted_upc != null ? String(data.infer_extracted_upc) : '';
        var cobVal = cobIn ? String(cobIn.value || '') : '';
        var upcVal = upcIn ? String(upcIn.value || '') : '';
        var sigPair = JSON.stringify([cobVal, upcVal]);
        if (_inferProdLogSig !== null && sigPair !== _inferProdLogSig) {
          var ts = new Date().toLocaleTimeString('es-ES', { hour12: false });
          var line = ts + ' · producto: ' + (cobVal || '(vacío)') + ' · UPC: ' + (upcVal || '(vacío)')
            + ' · gate=' + (data.infer_primary_gate_ok ? 'sí' : 'no')
            + ' · ítems=' + (data.infer_primary_has_items ? 'sí' : 'no');
          _inferProductLogPush(line);
        }
        _inferProdLogSig = sigPair;
        highlightNetsuiteRowsByCodes();
        ensureBrowserCaptureMatchesWorker(data);
        var preLast = document.getElementById('ipcamInferLastResponse');
        if (preLast) {
          var rawPrev = data.infer_last_result_preview != null ? String(data.infer_last_result_preview) : '';
          if (data.infer_last_error && String(data.infer_last_error).trim() !== '') {
            preLast.textContent = 'Error última inferencia: ' + String(data.infer_last_error);
            if (rawPrev) preLast.textContent += String.fromCharCode(10, 10) + rawPrev;
          } else {
            preLast.textContent = rawPrev || '(aún sin respuesta JSON; espera un ciclo de detección.)';
          }
        }
      } else {
        _inferProdLogSig = null;
        _validationTick = '';
        var preLastStop = document.getElementById('ipcamInferLastResponse');
        if (preLastStop) preLastStop.textContent = '(Worker detenido para esta cámara.)';
        disconnectVideoStreams();
        stopBrowserPushFromNav();
        var ph2 = document.getElementById('previewHint');
        if (ph2) {
          ph2.textContent = 'Worker detenido (foto estática / placeholder).';
          ph2.className = 'small text-muted mt-2 mb-0';
        }
        _inferEval.secFlow = false;
        _inferEval.terFlow = false;
        _inferEval.primaryReady = false;
        _inferEval.primaryGateOk = false;
        _inferEval.secError = false;
        _inferEval.terError = false;
        _inferEval.secEmpty = false;
        _inferEval.terEmpty = false;
        _clearInferAuxForCamera('Worker detenido para esta cámara.', 'Worker detenido para esta cámara.');
        var auxRowStop = document.getElementById('ipcamAuxFlowPanels');
        if (auxRowStop) {
          auxRowStop.classList.add('d-none');
          auxRowStop.setAttribute('aria-hidden', 'true');
        }
        maybeAutoStartWorkerForBrowserMode(data);
      }
      var uwrap = document.getElementById('ipcamBrowserUsageWrap');
      var usel = document.getElementById('ipcamBrowserUsageMode');
      if (uwrap && usel) {
        var showU = String(data.video_source || _cachedActiveCamVideoSource || '') === 'browser';
        if (showU) {
          uwrap.classList.remove('d-none');
          var cur = _browserUsageMode();
          if (usel.value !== cur) usel.value = cur;
        } else {
          uwrap.classList.add('d-none');
        }
      }
      _renderVideoModeBanner(data);
      _refreshMultiPreviewGridIfNeeded();
    }

    async function startWorker() {
      var cid = _activeCamId();
      const res = await fetch('/api/cameras/' + encodeURIComponent(cid) + '/start', { method: 'POST' });
      var data = {};
      try { data = await res.json(); } catch (e) { data = {}; }
      loadStatus();
      if (res.status === 409) {
        return { ok: true, status: res.status };
      }
      if (res.status === 404) {
        var d404 = data.detail;
        if (typeof d404 !== 'string') d404 = 'No hay perfil para esta cámara.';
        return { ok: false, status: 404, detail: d404 + ' Créalo o edítalo en Cámaras.' };
      }
      if (!res.ok) {
        var det = data.detail;
        if (Array.isArray(det)) {
          det = det.map(function (x) { return (x && (x.msg || x.message)) ? (x.msg || x.message) : String(x); }).join('; ');
        }
        if (typeof det !== 'string') det = det ? String(det) : '';
        return { ok: false, status: res.status, detail: det || 'Error al iniciar el worker' };
      }
      return { ok: true, status: res.status };
    }

    async function stopWorker() {
      const res = await fetch('/worker/stop' + _qCam(), { method: 'POST' });
      await res.json();
      loadStatus();
    }

    async function restartActiveCamera() {
      var cid = _activeCamId();
      var ph = document.getElementById('previewHint');
      if (!cid) {
        if (ph) {
          ph.textContent = 'No hay cámara activa en marcha para reiniciar.';
          ph.className = 'small text-warning mt-2 mb-0';
        }
        return;
      }
      if (ph) {
        ph.textContent = 'Reiniciando cámara ' + cid + '…';
        ph.className = 'small text-warning mt-2 mb-0';
      }
      try {
        await fetch('/api/cameras/' + encodeURIComponent(cid) + '/stop', { method: 'POST' });
        const rs = await fetch('/api/cameras/' + encodeURIComponent(cid) + '/start', { method: 'POST' });
        var j = {};
        try { j = await rs.json(); } catch (e) { j = {}; }
        if (!rs.ok && rs.status !== 409) {
          var det = j && j.detail != null ? String(j.detail) : ('HTTP ' + rs.status);
          if (ph) {
            ph.textContent = 'No se pudo reiniciar ' + cid + ': ' + det;
            ph.className = 'small text-danger mt-2 mb-0';
          }
        } else if (ph) {
          ph.textContent = 'Cámara reiniciada: ' + cid;
          ph.className = 'small text-success mt-2 mb-0';
        }
      } catch (e2) {
        if (ph) {
          ph.textContent = 'Error reiniciando ' + cid + ': ' + (e2 && e2.message ? e2.message : String(e2));
          ph.className = 'small text-danger mt-2 mb-0';
        }
      }
      _refreshVisibleCameras().then(function () { loadStatus(); });
    }

    (function () {
      try {
        var s = localStorage.getItem('ipcam_buscar_documentnumber');
        var inp = document.getElementById('inferenciaDocumento');
        if (s !== null && inp) inp.value = s;
      } catch (e) {}
      _focusTransactionInput(true);
    })();
    (function () {
      var form = document.getElementById('formInferenciaBuscar');
      if (!form) return;
      form.addEventListener('submit', function (e) {
        e.preventDefault();
        _focusTransactionInput(true);
        buscarDocumentoNetsuite(e);
      });
    })();
    (function () {
      _refreshVisibleCameras()
        .then(function () {
          return loadStatus();
        })
        .then(function () {
          try {
            if (sessionStorage.getItem('ipcam_after_reload_buscar') === '1') {
              sessionStorage.removeItem('ipcam_after_reload_buscar');
              return buscarDocumentoNetsuite(null, { noPostReload: true });
            }
          } catch (eR) {}
          return Promise.resolve();
        });
    })();
    setInterval(loadStatus, 500);
    _applySkuUpcVisibility();
    _applyInferProductLogVisibility();
    (function () {
      var cobEl = document.getElementById('inferAutoCob');
      var upcEl = document.getElementById('inferAutoUpc');
      if (!cobEl || !upcEl) return;
      function onInferCodeInput() {
        highlightNetsuiteRowsByCodes();
      }
      cobEl.addEventListener('input', onInferCodeInput);
      upcEl.addEventListener('input', onInferCodeInput);
    })();
    _focusTransactionInput(true);
    try {
      document.addEventListener('keydown', function (e) {
        if (!e) return;
        var t = e.target;
        if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT')) return;
        if (t && t.isContentEditable) return;
        // si el lector escribe "como teclado", garantizamos que el foco esté en Transacción
        _focusTransactionInput(true);
      }, { capture: true });
    } catch (eK) {}
    try {
      window.addEventListener('storage', function (e) {
        if (e && e.key === 'ipcam_show_sku_upc') _applySkuUpcVisibility();
        if (e && e.key === 'ipcam_show_infer_product_logs') _applyInferProductLogVisibility();
        if (e && e.key === 'ipcam_sku_o0_alternatives') highlightNetsuiteRowsByCodes();
        if (e && e.key === 'ipcam_browser_soft_restart_minutes' && _browserPushTimer) {
          _clearBrowserSoftRestartTimer();
          _scheduleBrowserSoftRestart();
        }
      });
    } catch (eSt) {}
    (function () {
      var b = document.getElementById('ipcamInferProductLogClear');
      if (!b) return;
      b.addEventListener('click', function () { _inferProductLogClear(); });
    })();
    (function () {
      var usel = document.getElementById('ipcamBrowserUsageMode');
      if (!usel) return;
      usel.addEventListener('change', function () {
        _setBrowserUsageMode(usel.value);
        stopBrowserPushFromNav();
        loadStatus();
      });
    })();
  </script>
"""

_CONFIG_JS = """
  <script>
    (function () {
      var cb = document.getElementById('ipcamPrefShowSkuUpc');
      if (!cb) return;
      function readPref() {
        try {
          var v = localStorage.getItem('ipcam_show_sku_upc');
          if (v === null || v === '') return true;
          return v !== '0';
        } catch (e) { return true; }
      }
      function writePref(on) {
        try { localStorage.setItem('ipcam_show_sku_upc', on ? '1' : '0'); } catch (e2) {}
      }
      cb.checked = readPref();
      cb.addEventListener('change', function () {
        writePref(!!cb.checked);
      });
    })();
    (function () {
      var cb2 = document.getElementById('ipcamPrefShowInferProductLogs');
      if (!cb2) return;
      function readPref2() {
        try {
          var v = localStorage.getItem('ipcam_show_infer_product_logs');
          if (v === null || v === '') return true;
          return v !== '0';
        } catch (e) { return true; }
      }
      function writePref2(on) {
        try { localStorage.setItem('ipcam_show_infer_product_logs', on ? '1' : '0'); } catch (e2) {}
      }
      cb2.checked = readPref2();
      cb2.addEventListener('change', function () {
        writePref2(!!cb2.checked);
      });
    })();
    (function () {
      var cb3 = document.getElementById('ipcamPrefSkuO0Alternatives');
      if (!cb3) return;
      function readPref3() {
        try {
          return localStorage.getItem('ipcam_sku_o0_alternatives') === '1';
        } catch (e) { return false; }
      }
      function writePref3(on) {
        try { localStorage.setItem('ipcam_sku_o0_alternatives', on ? '1' : '0'); } catch (e2) {}
      }
      cb3.checked = readPref3();
      cb3.addEventListener('change', function () {
        writePref3(!!cb3.checked);
      });
    })();
    (function () {
      var inp = document.getElementById('ipcamPrefBrowserSoftRestartMin');
      if (!inp) return;
      function readMin() {
        try {
          var v = localStorage.getItem('ipcam_browser_soft_restart_minutes');
          if (v === null || v === '') return 1;
          var n = parseInt(String(v), 10);
          if (isNaN(n)) return 1;
          return Math.max(1, Math.min(120, n));
        } catch (e) {
          return 1;
        }
      }
      function writeMin(n) {
        try { localStorage.setItem('ipcam_browser_soft_restart_minutes', String(n)); } catch (e2) {}
      }
      inp.value = String(readMin());
      inp.addEventListener('change', function () {
        var n = parseInt(String(inp.value), 10);
        if (isNaN(n)) n = 1;
        n = Math.max(1, Math.min(120, n));
        inp.value = String(n);
        writeMin(n);
      });
    })();
    (function () {
      var tabGlobal = document.getElementById('ipcam-tab-global');
      var tabInfer = document.getElementById('ipcam-tab-infer');
      var tabsEl = document.getElementById('ipcamConfigTabs');
      if (!tabGlobal || !tabInfer || !tabsEl || !window.bootstrap || !bootstrap.Tab) return;
      function showTab(btn) {
        try { bootstrap.Tab.getOrCreateInstance(btn).show(); } catch (e) { try { new bootstrap.Tab(btn).show(); } catch (e2) {} }
      }
      function applyHash() {
        var h = String(location.hash || '').toLowerCase();
        if (h === '#inferencia') showTab(tabInfer);
        else if (h === '#global') showTab(tabGlobal);
      }
      applyHash();
      window.addEventListener('hashchange', applyHash);
      tabsEl.addEventListener('shown.bs.tab', function (ev) {
        var t = ev.target;
        if (!t || t.tagName !== 'BUTTON') return;
        var path = '/config';
        if (t.id === 'ipcam-tab-global') path += '#global';
        else if (t.id === 'ipcam-tab-infer') path += '#inferencia';
        try { history.replaceState(null, '', path); } catch (e3) {}
      });
    })();
    (function () {
      var loadingEl = document.getElementById('ipcamConfigCamerasLoading');
      var tableWrap = document.getElementById('ipcamConfigCamerasTableWrap');
      var tbody = document.getElementById('ipcamConfigCamerasBody');
      var errEl = document.getElementById('ipcamConfigCamerasError');
      var emptyEl = document.getElementById('ipcamConfigCamerasEmpty');
      if (!tbody) return;
      function setVisible(el, on) {
        if (!el) return;
        if (on) el.classList.remove('d-none');
        else el.classList.add('d-none');
      }
      function showError(msg) {
        setVisible(loadingEl, false);
        setVisible(tableWrap, false);
        setVisible(emptyEl, false);
        if (errEl) {
          errEl.textContent = msg || 'Error al cargar cámaras';
          setVisible(errEl, true);
        }
      }
      async function saveEnabledInfer(cameraId, on) {
        var res = await fetch('/api/cameras', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ id: cameraId, enabled_infer: !!on })
        });
        if (!res.ok) {
          var det = '';
          try {
            var j = await res.json();
            det = (j && j.detail) ? (typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)) : '';
          } catch (e2) {}
          throw new Error(det || ('HTTP ' + res.status));
        }
      }
      function renderRow(c) {
        var tr = document.createElement('tr');
        var tdName = document.createElement('td');
        var strong = document.createElement('strong');
        strong.textContent = c.name ? String(c.name) : String(c.id);
        tdName.appendChild(strong);
        var sub = document.createElement('div');
        sub.className = 'small text-muted font-monospace';
        sub.textContent = String(c.id);
        tdName.appendChild(sub);
        var tdRun = document.createElement('td');
        tdRun.className = 'text-center';
        var badge = document.createElement('span');
        badge.className = 'badge ' + (c.running ? 'text-bg-success' : 'text-bg-secondary');
        badge.textContent = c.running ? 'En marcha' : 'Parado';
        tdRun.appendChild(badge);
        var tdVis = document.createElement('td');
        tdVis.className = 'text-center';
        var wrap = document.createElement('div');
        wrap.className = 'form-check form-switch d-inline-block mb-0';
        var inp = document.createElement('input');
        inp.className = 'form-check-input';
        inp.type = 'checkbox';
        inp.role = 'switch';
        inp.id = 'ipcamCfgCamVis_' + String(c.id).replace(/[^a-zA-Z0-9._-]/g, '_');
        inp.checked = c.enabled_infer !== false;
        inp.title = 'Mostrar en Detección de artículos';
        inp.addEventListener('change', function () {
          var want = !!inp.checked;
          inp.disabled = true;
          saveEnabledInfer(c.id, want).then(function () {
            c.enabled_infer = want;
            inp.disabled = false;
          }).catch(function (ex) {
            inp.checked = !want;
            inp.disabled = false;
            alert('No se pudo guardar: ' + (ex && ex.message ? ex.message : String(ex)));
          });
        });
        wrap.appendChild(inp);
        tdVis.appendChild(wrap);
        tr.appendChild(tdName);
        tr.appendChild(tdRun);
        tr.appendChild(tdVis);
        tbody.appendChild(tr);
      }
      async function loadCameras() {
        setVisible(errEl, false);
        setVisible(emptyEl, false);
        setVisible(tableWrap, false);
        setVisible(loadingEl, true);
        tbody.innerHTML = '';
        try {
          var res = await fetch('/api/cameras');
          var data = await res.json();
          if (!res.ok) throw new Error('HTTP ' + res.status);
          var list = (data && data.cameras) ? data.cameras : [];
          setVisible(loadingEl, false);
          if (!list.length) {
            setVisible(emptyEl, true);
            return;
          }
          list.sort(function (a, b) {
            var na = (a && a.name) ? String(a.name) : '';
            var nb = (b && b.name) ? String(b.name) : '';
            return na.localeCompare(nb, undefined, { sensitivity: 'base' });
          });
          list.forEach(renderRow);
          setVisible(tableWrap, true);
        } catch (e) {
          showError(e && e.message ? e.message : String(e));
        }
      }
      loadCameras();
    })();
  </script>
"""

_CAMERAS_MAIN = """
  <main class="container-fluid py-4 px-3">
    <h1 class="h4 mb-2">Cámaras en paralelo</h1>
    <p class="text-muted small mb-4">
      Cada cámara tiene su propio perfil persistente (<code>backend/data/cameras.json</code>) y un worker de detección de artículos.
      En <strong>Detección de artículos</strong>, elige la cámara con un clic en las <strong>miniaturas</strong> del panel de vista.
    </p>
    <div class="card shadow-sm border-0 mb-4">
      <div class="card-header py-2 small text-muted">Añadir o actualizar perfil</div>
      <div class="card-body">
        <form id="formCamUpsert" class="row g-3">
          <div class="col-12 col-md-4">
            <label class="form-label small">id (<code>a-z</code>, números, <code>.</code>, <code>_</code>, <code>-</code>)</label>
            <input type="text" class="form-control form-control-sm" id="camId" autocomplete="off" placeholder="Ej. modulo-entrada" required />
          </div>
          <div class="col-12 col-md-4">
            <label class="form-label small">Nombre</label>
            <input type="text" class="form-control form-control-sm" id="camName" autocomplete="off" placeholder="Ej. Puerta norte" />
          </div>
          <div class="col-12">
            <label class="form-label small mb-1">Inferencia Solomon</label>
            <div class="d-flex flex-wrap gap-3 mb-1">
              <div class="form-check form-check-inline m-0">
                <input class="form-check-input" type="radio" name="camInferLayout" id="camInferLayoutSplit" value="split" checked />
                <label class="form-check-label small" for="camInferLayoutSplit">Primario + secundario + terciario</label>
              </div>
              <div class="form-check form-check-inline m-0">
                <input class="form-check-input" type="radio" name="camInferLayout" id="camInferLayoutUnique" value="unique" />
                <label class="form-check-label small" for="camInferLayoutUnique">Project ID único</label>
              </div>
            </div>
            <p class="form-text small mb-0">En <strong>único</strong> solo se llama a un flujo; secundario y terciario quedan desactivados y no se guardan.</p>
          </div>
          <div class="col-12" id="ipcamCamSplitFlows">
            <div class="row g-3">
          <div class="col-12 col-md-4">
            <label class="form-label small">Project ID primario</label>
            <input type="text" class="form-control form-control-sm" id="camProj" autocomplete="off" placeholder="__DEF_PROJ__" />
          </div>
          <div class="col-12 col-md-4" id="ipcamCamProjSecWrap">
            <label class="form-label small">Project ID secundario (opcional)</label>
            <input type="text" class="form-control form-control-sm" id="camProjSec" autocomplete="off" placeholder="Vacío → no se llama" />
          </div>
          <div class="col-12 col-md-4" id="ipcamCamProjTerWrap">
            <label class="form-label small">Project ID terciario (opcional)</label>
            <input type="text" class="form-control form-control-sm" id="camProjTer" autocomplete="off" placeholder="Vacío → no se llama" />
          </div>
            </div>
          </div>
          <div class="col-12 col-md-4 d-none" id="ipcamCamUniqueWrap">
            <label class="form-label small">Project ID único</label>
            <input type="text" class="form-control form-control-sm" id="camProjUnique" autocomplete="off" placeholder="__DEF_PROJ__" />
          </div>
          <div class="col-12 col-md-6">
            <label class="form-label small">URL base API Solomon</label>
            <input type="text" class="form-control form-control-sm" id="camBase" autocomplete="off" placeholder="__DEF_BASE__" />
          </div>
          <div class="col-12 col-md-6">
            <label class="form-label small">RTSP (si origen RTSP)</label>
            <input type="text" class="form-control form-control-sm" id="camRtsp" autocomplete="off" placeholder="rtsp://…" />
          </div>
          <div class="col-12 col-md-4">
            <label class="form-label small">Origen vídeo</label>
            <select id="camVs" class="form-select form-select-sm">
              <option value="rtsp">RTSP</option>
              <option value="webcam">Webcam servidor</option>
              <option value="barcode_scanner">Escáner UVC servidor</option>
              <option value="browser">Navegador (JPEG)</option>
            </select>
          </div>
          <div class="col-6 col-md-2">
            <label class="form-label small">USB índ.</label>
            <input type="number" id="camUsb" class="form-control form-control-sm" min="0" max="63" value="0" />
          </div>
          <div class="col-6 col-md-2">
            <label class="form-label small">Barcode índ.</label>
            <input type="number" id="camBc" class="form-control form-control-sm" min="0" max="63" value="0" />
          </div>
          <div class="col-12 col-md-3">
            <label class="form-label small">Intervalo JPEG navegador (ms)</label>
            <input type="number" id="camBrowserMs" class="form-control form-control-sm" min="10" max="500" value="45" />
            <p class="form-text mb-0 small">10–500. Solo modo «Navegador».</p>
          </div>
          <div class="col-12 col-md-4" id="ipcamCamFacingWrap">
            <label class="form-label small">Cámara en el navegador (frontal / trasera)</label>
            <select id="camBrowserFacing" class="form-select form-select-sm">
              <option value="user">Frontal (user)</option>
              <option value="environment">Trasera (environment)</option>
            </select>
            <p class="form-text mb-0 small">Se guarda con <strong>Guardar perfil</strong>. Solo se usa cuando el origen de vídeo es «Navegador (JPEG)»; si cambias este valor, reinicia el worker de esa cámara para que el navegador vuelva a abrir la cámara.</p>
          </div>
          <div class="col-12 col-md-6">
            <label class="form-label small">Usuario Solomon</label>
            <input type="text" class="form-control form-control-sm" id="camUser" autocomplete="username" placeholder="admin" />
          </div>
          <div class="col-12 col-md-6">
            <label class="form-label small">Contraseña Solomon</label>
            <input type="password" class="form-control form-control-sm" id="camPass" autocomplete="current-password" placeholder="vacío ok" />
          </div>
          <div class="col-12 col-md-4 d-flex align-items-end gap-3 flex-wrap">
            <div class="form-check">
              <input class="form-check-input" type="checkbox" id="camAutoStart" checked />
              <label class="form-check-label small" for="camAutoStart">auto_start</label>
            </div>
            <div class="form-check">
              <input class="form-check-input" type="checkbox" id="camVerifySsl" />
              <label class="form-check-label small" for="camVerifySsl">verify_ssl</label>
            </div>
            <div class="form-check">
              <input class="form-check-input" type="checkbox" id="camOverlayRand" />
              <label class="form-check-label small" for="camOverlayRand">ROI colores aleatorios</label>
            </div>
          </div>
          <div class="col-12">
            <button type="submit" class="btn btn-primary btn-sm">Guardar perfil</button>
            <span id="camUpsertMsg" class="small text-muted ms-2"></span>
          </div>
        </form>
      </div>
    </div>
    <div class="card shadow-sm border-0">
      <div class="card-header py-2 d-flex justify-content-between align-items-center">
        <span class="small text-muted">Perfiles registrados</span>
        <button type="button" class="btn btn-sm btn-outline-secondary" id="camListReload">Actualizar lista</button>
      </div>
      <div class="card-body p-0">
        <div class="table-responsive">
          <table class="table table-sm table-striped mb-0 align-middle">
            <thead><tr><th>id</th><th>nombre</th><th>vídeo</th><th>Project IDs</th><th>Estado</th><th></th></tr></thead>
            <tbody id="camTableBody"></tbody>
          </table>
        </div>
      </div>
    </div>
  </main>
"""


_CAMERAS_JS = """
  <script>
    function _camToggleBrowserFacingRow() {
      var vs = document.getElementById('camVs');
      var wrap = document.getElementById('ipcamCamFacingWrap');
      var sel = document.getElementById('camBrowserFacing');
      if (!vs || !wrap || !sel) return;
      var ok = vs.value === 'browser';
      if (ok) {
        wrap.classList.remove('opacity-50', 'text-muted');
        sel.removeAttribute('disabled');
      } else {
        wrap.classList.add('opacity-50', 'text-muted');
        sel.setAttribute('disabled', 'disabled');
      }
    }
    function _camToggleInferLayout() {
      var u = document.getElementById('camInferLayoutUnique');
      var splitW = document.getElementById('ipcamCamSplitFlows');
      var uniqW = document.getElementById('ipcamCamUniqueWrap');
      var pri = document.getElementById('camProj');
      var sec = document.getElementById('camProjSec');
      var ter = document.getElementById('camProjTer');
      var uniq = document.getElementById('camProjUnique');
      if (!u || !splitW || !uniqW) return;
      var isUnique = u.checked;
      if (isUnique) {
        splitW.classList.add('d-none');
        uniqW.classList.remove('d-none');
        if (pri) { pri.setAttribute('disabled', 'disabled'); }
        if (sec) { sec.setAttribute('disabled', 'disabled'); }
        if (ter) { ter.setAttribute('disabled', 'disabled'); }
        if (uniq) uniq.removeAttribute('disabled');
      } else {
        splitW.classList.remove('d-none');
        uniqW.classList.add('d-none');
        if (pri) pri.removeAttribute('disabled');
        if (sec) sec.removeAttribute('disabled');
        if (ter) ter.removeAttribute('disabled');
        if (uniq) { uniq.setAttribute('disabled', 'disabled'); }
      }
    }
    function camEscape(s) {
      var t = document.createElement('textarea');
      t.textContent = s == null ? '' : String(s);
      return t.innerHTML;
    }
    async function camerasRefreshTable() {
      var tb = document.getElementById('camTableBody');
      tb.innerHTML = '<tr><td colspan="6" class="small text-muted p-3">Cargando…</td></tr>';
      try {
        var res = await fetch('/api/cameras');
        var data = await res.json();
        var list = (data && data.cameras) ? data.cameras : [];
        tb.innerHTML = '';
        if (!list.length) {
          tb.innerHTML = '<tr><td colspan="6" class="small text-muted p-3">Sin cámaras (usa el formulario).</td></tr>';
          return;
        }
        list.forEach(function (c) {
          var tr = document.createElement('tr');
          var run = c.running ? '<span class="badge bg-success">en marcha</span>' : '<span class="badge bg-secondary">parada</span>';
          var projCell = '—';
          var lay = String(c.infer_project_layout || 'split').toLowerCase();
          if (lay === 'unique') {
            var uq = c.unique_project_id != null && String(c.unique_project_id).trim() !== ''
              ? String(c.unique_project_id).trim()
              : (c.project_id != null ? String(c.project_id) : '');
            projCell = uq ? ('<span class="badge bg-info text-dark me-1">único</span>' + camEscape(uq)) : '—';
          } else {
            var projBits = [];
            if (c.project_id) projBits.push(camEscape(String(c.project_id)));
            if (c.secondary_project_id) projBits.push(camEscape(String(c.secondary_project_id)));
            if (c.tertiary_project_id) projBits.push(camEscape(String(c.tertiary_project_id)));
            projCell = projBits.length ? projBits.join(' · ') : '—';
          }
          tr.innerHTML =
            '<td><code>' + camEscape(c.id) + '</code></td>'
            + '<td class="small">' + camEscape(c.name) + '</td>'
            + '<td class="small"><code>' + camEscape(c.video_source) + '</code></td>'
            + '<td class="small text-break"><code>' + projCell + '</code></td>'
            + '<td>' + run + '</td>'
            + '<td class="text-nowrap small">'
            + '<button type="button" class="btn btn-sm btn-outline-secondary me-1 cam-load" data-id="' + camEscape(c.id) + '" title="Cargar perfil en el formulario superior">Editar</button>'
            + '<button type="button" class="btn btn-sm btn-outline-primary me-1 cam-start" data-id="' + camEscape(c.id) + '">Iniciar</button>'
            + '<button type="button" class="btn btn-sm btn-outline-warning me-1 cam-stop" data-id="' + camEscape(c.id) + '">Detener</button>'
            + '<button type="button" class="btn btn-sm btn-outline-danger cam-del" data-id="' + camEscape(c.id) + '">Eliminar</button>'
            + '</td>';
          tb.appendChild(tr);
        });
      } catch (e) {
        tb.innerHTML = '<tr><td colspan="6" class="text-danger small p-3">' + camEscape(String(e.message || e)) + '</td></tr>';
      }
      tb.querySelectorAll('.cam-load').forEach(function (b) {
        b.addEventListener('click', function () { camerasLoadIntoForm(b.getAttribute('data-id')); });
      });
      tb.querySelectorAll('.cam-start').forEach(function (b) {
        b.addEventListener('click', function () { camerasCtl(b.getAttribute('data-id'), 'start'); });
      });
      tb.querySelectorAll('.cam-stop').forEach(function (b) {
        b.addEventListener('click', function () { camerasCtl(b.getAttribute('data-id'), 'stop'); });
      });
      tb.querySelectorAll('.cam-del').forEach(function (b) {
        b.addEventListener('click', function () { camerasDel(b.getAttribute('data-id')); });
      });
    }
    async function camerasLoadIntoForm(id) {
      if (!id) return;
      var msg = document.getElementById('camUpsertMsg');
      if (msg) {
        msg.textContent = 'Cargando perfil…';
        msg.classList.remove('text-danger');
      }
      try {
        var res = await fetch('/api/cameras/' + encodeURIComponent(id));
        var p = {};
        try { p = await res.json(); } catch (j) { p = {}; }
        if (!res.ok) {
          if (msg) {
            msg.textContent = (p.detail && String(p.detail)) || ('HTTP ' + res.status);
            msg.classList.add('text-danger');
          }
          return;
        }
        document.getElementById('camId').value = p.id != null ? String(p.id) : '';
        document.getElementById('camName').value = p.name != null ? String(p.name) : '';
        document.getElementById('camRtsp').value = p.rtsp_url != null ? String(p.rtsp_url) : '';
        var vs = p.video_source != null ? String(p.video_source) : 'rtsp';
        if (['rtsp', 'webcam', 'barcode_scanner', 'browser'].indexOf(vs) < 0) vs = 'rtsp';
        document.getElementById('camVs').value = vs;
        document.getElementById('camUsb').value = p.usb_camera_index != null ? String(p.usb_camera_index) : '0';
        document.getElementById('camBc').value = p.barcode_camera_index != null ? String(p.barcode_camera_index) : '0';
        var bmp = parseInt(String(p.browser_push_interval_ms != null ? p.browser_push_interval_ms : 45), 10);
        if (isNaN(bmp)) bmp = 45;
        document.getElementById('camBrowserMs').value = String(Math.max(10, Math.min(500, bmp)));
        document.getElementById('camBase').value = p.base_url != null ? String(p.base_url) : '';
        document.getElementById('camProj').value = p.project_id != null ? String(p.project_id) : '';
        document.getElementById('camProjSec').value = p.secondary_project_id != null ? String(p.secondary_project_id) : '';
        document.getElementById('camProjTer').value = p.tertiary_project_id != null ? String(p.tertiary_project_id) : '';
        var lay = String(p.infer_project_layout || 'split').toLowerCase();
        var isU = lay === 'unique';
        document.getElementById('camInferLayoutUnique').checked = isU;
        document.getElementById('camInferLayoutSplit').checked = !isU;
        var uqv = '';
        if (p.unique_project_id != null && String(p.unique_project_id).trim() !== '') uqv = String(p.unique_project_id).trim();
        else if (isU && p.project_id) uqv = String(p.project_id);
        document.getElementById('camProjUnique').value = uqv;
        _camToggleInferLayout();
        document.getElementById('camUser').value = p.username != null ? String(p.username) : '';
        document.getElementById('camPass').value = '';
        document.getElementById('camVerifySsl').checked = !!p.verify_ssl;
        document.getElementById('camOverlayRand').checked = !!p.overlay_random_colors;
        document.getElementById('camAutoStart').checked = p.auto_start !== false;
        var bf = (p.browser_facing_mode != null && String(p.browser_facing_mode).toLowerCase() === 'environment') ? 'environment' : 'user';
        document.getElementById('camBrowserFacing').value = bf;
        _camToggleBrowserFacingRow();
        try {
          document.getElementById('formCamUpsert').scrollIntoView({ behavior: 'smooth', block: 'start' });
        } catch (eScroll) {}
        if (msg) {
          msg.textContent = 'Perfil cargado en el formulario (revisa y pulsa Guardar si cambias algo).';
          msg.classList.remove('text-danger');
        }
      } catch (e) {
        if (msg) {
          msg.textContent = String(e.message || e);
          msg.classList.add('text-danger');
        }
      }
    }
    async function camerasCtl(id, op) {
      try {
        var res = await fetch('/api/cameras/' + encodeURIComponent(id) + '/' + op, { method: 'POST' });
        var txt = await res.text();
        if (!res.ok) {
          try { var j = JSON.parse(txt); alert(j.detail || txt); } catch (x) { alert(txt.slice(0, 400)); }
        }
      } catch (e) { alert(String(e)); }
      camerasRefreshTable();
    }
    async function camerasDel(id) {
      if (!confirm('Eliminar perfil "' + id + '"?')) return;
      await fetch('/api/cameras/' + encodeURIComponent(id), { method: 'DELETE' });
      camerasRefreshTable();
    }
    document.addEventListener('DOMContentLoaded', function () {
      document.getElementById('camListReload').addEventListener('click', camerasRefreshTable);
      document.getElementById('formCamUpsert').addEventListener('submit', async function (e) {
        e.preventDefault();
        var msg = document.getElementById('camUpsertMsg');
        msg.textContent = '';
        var bmp = parseInt(document.getElementById('camBrowserMs').value, 10);
        if (isNaN(bmp)) bmp = 45;
        bmp = Math.max(10, Math.min(500, bmp));
        var layout = document.getElementById('camInferLayoutUnique').checked ? 'unique' : 'split';
        var body = {
          id: document.getElementById('camId').value.trim(),
          name: document.getElementById('camName').value.trim(),
          rtsp_url: document.getElementById('camRtsp').value.trim(),
          video_source: document.getElementById('camVs').value,
          usb_camera_index: parseInt(document.getElementById('camUsb').value, 10),
          barcode_camera_index: parseInt(document.getElementById('camBc').value, 10),
          base_url: document.getElementById('camBase').value.trim(),
          infer_project_layout: layout,
          verify_ssl: document.getElementById('camVerifySsl').checked,
          overlay_random_colors: document.getElementById('camOverlayRand').checked,
          auto_start: document.getElementById('camAutoStart').checked,
          browser_push_interval_ms: bmp,
          browser_facing_mode: document.getElementById('camBrowserFacing').value === 'environment' ? 'environment' : 'user'
        };
        if (layout === 'unique') {
          body.unique_project_id = document.getElementById('camProjUnique').value.trim();
          body.project_id = body.unique_project_id;
          body.secondary_project_id = '';
          body.tertiary_project_id = '';
        } else {
          body.project_id = document.getElementById('camProj').value.trim();
          body.secondary_project_id = document.getElementById('camProjSec').value.trim();
          body.tertiary_project_id = document.getElementById('camProjTer').value.trim();
        }
        var cu = document.getElementById('camUser').value.trim();
        if (cu !== '') body.username = cu;
        var cp = document.getElementById('camPass').value.trim();
        if (cp !== '') body.password = cp;
        try {
          var res = await fetch('/api/cameras', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body)
          });
          if (!res.ok) {
            var j = await res.json().catch(function () { return {}; });
            msg.textContent = (j.detail && String(j.detail)) || ('HTTP ' + res.status);
            msg.classList.add('text-danger');
          } else {
            msg.textContent = 'Guardado.';
            msg.classList.remove('text-danger');
          }
        } catch (err) {
          msg.textContent = String(err.message || err);
          msg.classList.add('text-danger');
        }
        camerasRefreshTable();
      });
      var camVs = document.getElementById('camVs');
      if (camVs) {
        camVs.addEventListener('change', _camToggleBrowserFacingRow);
        _camToggleBrowserFacingRow();
      }
      var rSplit = document.getElementById('camInferLayoutSplit');
      var rUniq = document.getElementById('camInferLayoutUnique');
      if (rSplit) rSplit.addEventListener('change', _camToggleInferLayout);
      if (rUniq) rUniq.addEventListener('change', _camToggleInferLayout);
      _camToggleInferLayout();
      camerasRefreshTable();
    });
  </script>
"""


_CONFIG_MAIN = """
  <main class="container-fluid py-4">
    <div class="row justify-content-center">
      <div class="col-12 col-lg-10 col-xl-8">
        <div class="card shadow-sm border-0">
          <div class="card-body p-4">
            <h1 class="h4 mb-3">Configuración</h1>
            <p class="text-muted small mb-3">Preferencias guardadas en este navegador (<code>localStorage</code>) salvo que se indique lo contrario. Los perfiles de cámara y credenciales Solomon siguen en <a href="/cameras" class="fw-semibold">Cámaras</a>.</p>
            <ul class="nav nav-tabs mb-3" id="ipcamConfigTabs" role="tablist">
              <li class="nav-item" role="presentation">
                <button class="nav-link active" id="ipcam-tab-global" data-bs-toggle="tab" data-bs-target="#ipcam-pane-global" type="button" role="tab" aria-controls="ipcam-pane-global" aria-selected="true">Configuración global</button>
              </li>
              <li class="nav-item" role="presentation">
                <button class="nav-link" id="ipcam-tab-infer" data-bs-toggle="tab" data-bs-target="#ipcam-pane-infer" type="button" role="tab" aria-controls="ipcam-pane-infer" aria-selected="false">Detección de artículos</button>
              </li>
            </ul>
            <div class="tab-content" id="ipcamConfigTabContent">
              <div class="tab-pane fade show active" id="ipcam-pane-global" role="tabpanel" aria-labelledby="ipcam-tab-global" tabindex="0">
                <p class="text-muted mb-3 small">
                  Ajustes que pueden compartirse entre <strong>módulos</strong> de la aplicación (hoy la detección de artículos con vídeo en navegador; otros módulos futuros podrán leer la misma clave).
                </p>
                <h2 class="h6 mb-2">Navegador · este dispositivo</h2>
                <div class="row g-3 align-items-end mb-3">
                  <div class="col-12 col-sm-6 col-md-4">
                    <label for="ipcamPrefBrowserSoftRestartMin" class="form-label small mb-1">Reinicio suave del escaneo (minutos)</label>
                    <input type="number" class="form-control form-control-sm" id="ipcamPrefBrowserSoftRestartMin" min="1" max="120" step="1" value="1" />
                    <p class="form-text mb-0 small">En modo <strong>Escaneo</strong> con vídeo «Navegador», cada tantos minutos se corta y reabre la captura para evitar que el navegador pierda fps. Clave: <code class="user-select-all">ipcam_browser_soft_restart_minutes</code>.</p>
                  </div>
                </div>
              </div>
              <div class="tab-pane fade" id="ipcam-pane-infer" role="tabpanel" aria-labelledby="ipcam-tab-infer" tabindex="0">
                <p class="text-muted mb-3">
                  La configuración de <strong>Solomon</strong> (URLs, Project IDs, modo <strong>único</strong> frente a <strong>primario + secundario + terciario</strong>, origen de vídeo, RTSP, credenciales, etc.) está solo en el perfil de cada cámara en <a href="/cameras" class="fw-semibold">Cámaras</a>.
                  En <a href="/" class="fw-semibold">Detección de artículos</a>, la cámara elegida en las <strong>miniaturas</strong> determina qué perfil (y qué modo) usa el worker vía <code>/worker/status</code>.
                </p>
                <ul class="small mb-4">
                  <li>Edita credenciales Solomon, RTSP y origen de vídeo en <a href="/cameras" class="fw-semibold">Cámaras</a>; reinicia el worker si hace falta aplicar cambios.</li>
                  <li>Las preferencias de apariencia (SKU/UPC, registro, etc.) se guardan en este <strong>navegador</strong>; la visibilidad por cámara se guarda en el perfil del servidor.</li>
                </ul>
                <h2 class="h6 mb-2">Cámaras visibles en este módulo</h2>
                <p class="small text-muted mb-2">
                  Activa o desactiva cada cámara para <strong>Detección de artículos</strong>. Las desactivadas no aparecen en el panel de miniaturas (aunque sigan en marcha desde <a href="/cameras">Cámaras</a>).
                </p>
                <div id="ipcamConfigCamerasWrap" class="mb-4">
                  <p class="small text-muted mb-0" id="ipcamConfigCamerasLoading">Cargando cámaras…</p>
                  <div class="table-responsive d-none" id="ipcamConfigCamerasTableWrap">
                    <table class="table table-sm table-hover align-middle mb-0">
                      <thead class="table-light">
                        <tr>
                          <th scope="col">Cámara</th>
                          <th scope="col" class="text-center" style="width:7rem;">Worker</th>
                          <th scope="col" class="text-center" style="width:8rem;">Visible</th>
                        </tr>
                      </thead>
                      <tbody id="ipcamConfigCamerasBody"></tbody>
                    </table>
                  </div>
                  <p class="small text-danger mb-0 d-none" id="ipcamConfigCamerasError"></p>
                  <p class="small text-muted mb-0 d-none" id="ipcamConfigCamerasEmpty">No hay cámaras registradas. <a href="/cameras">Añade un perfil</a>.</p>
                </div>
                <hr class="border-secondary-subtle my-4" />
                <h2 class="h6 mb-2">Apariencia en la página Detección de artículos</h2>
                <div class="form-check mb-2">
                  <input class="form-check-input" type="checkbox" id="ipcamPrefShowSkuUpc" checked />
                  <label class="form-check-label" for="ipcamPrefShowSkuUpc">Mostrar campos Producto y UPC</label>
                </div>
                <p class="small text-muted mb-3">
                  Si desmarcas la casilla, los campos se ocultan en pantalla, pero la detección <strong>sigue escribiendo</strong> Producto y UPC en esos inputs y la validación con el documento sigue igual.
                </p>
                <div class="form-check mb-2">
                  <input class="form-check-input" type="checkbox" id="ipcamPrefShowInferProductLogs" checked />
                  <label class="form-check-label" for="ipcamPrefShowInferProductLogs">Mostrar registro de detección Producto / UPC</label>
                </div>
                <p class="small text-muted mb-3">
                  Si lo desmarcas, se oculta el panel de líneas de texto (no afecta al worker). Las mismas líneas siguen registrándose en el worker para <code>/worker/logs</code>.
                </p>
                <div class="form-check mb-2">
                  <input class="form-check-input" type="checkbox" id="ipcamPrefSkuO0Alternatives" />
                  <label class="form-check-label" for="ipcamPrefSkuO0Alternatives">Producto (SKU): tolerar O/0 y B/8 en la validación con la tabla</label>
                </div>
                <p class="small text-muted mb-4">
                  Si la visión confunde <strong>O</strong> con <strong>0</strong> o <strong>B</strong> con <strong>8</strong>, al comparar con la columna Producto de NetSuite se prueban todas las combinaciones en esas posiciones (como máximo 6 posiciones ambiguas → hasta 64 variantes por cadena). No afecta al UPC. Clave: <code class="user-select-all">ipcam_sku_o0_alternatives</code> (<code>1</code> activo).
                </p>
                <a href="/cameras" class="btn btn-primary">Ir a Cámaras</a>
                <a href="/" class="btn btn-outline-secondary ms-2">Detección de artículos</a>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  </main>
"""


@app.get("/", response_class=HTMLResponse)
def ui() -> str:
    return _shell_html(
        title="Detección de artículos · Vision Ganon",
        navbar_blurb="Detección de artículos · RTSP + Solomon",
        main_inner=_HOME_MAIN,
        dashboard_js=_HOME_DASHBOARD_JS,
    )


@app.get("/admin", response_class=HTMLResponse)
def admin_ui() -> str:
    return _shell_html(
        title="Administración · Licencias",
        navbar_blurb="Administración · licencias Solomon",
        main_inner=ADMIN_MAIN,
        dashboard_js=ADMIN_JS,
    )


@app.get("/config", response_class=HTMLResponse)
def config_ui() -> str:
    return _shell_html(
        title="Configuración · Vision Ganon",
        navbar_blurb="Preferencias del navegador y del módulo",
        main_inner=_CONFIG_MAIN,
        dashboard_js=_CONFIG_JS,
    )


@app.get("/cameras", response_class=HTMLResponse)
def cameras_ui() -> str:
    main_inner = (
        _CAMERAS_MAIN.replace("__DEF_PROJ__", SOLOMON_DEFAULT_PROJECT_ID)
        .replace("__DEF_BASE__", SOLOMON_BASE_URL)
    )
    return _shell_html(
        title="Cámaras · Vision Ganon",
        navbar_blurb="Registro de cámaras · multi-worker",
        main_inner=main_inner,
        dashboard_js=_CAMERAS_JS,
    )


@app.get("/worker/status")
def worker_status(camera_id: Optional[str] = Query(None)) -> dict:
    cid, w = _effective_status_camera(camera_id)
    q = (camera_id or "").strip() or "(vacío→resuelto)"
    if w:
        d = w.snapshot().__dict__
        _throttled_status_log(
            f"up:{cid}",
            "status ok camera_id=%s query=%s running=1 video=%s sec_cfg=%s ter_cfg=%s "
            "gate_ok=%s has_items=%s cob_len=%s upc_len=%s infer_err=%r",
            cid,
            q,
            d.get("video_source"),
            bool(d.get("infer_flow_url_secondary")),
            bool(d.get("infer_flow_url_tertiary")),
            d.get("infer_primary_gate_ok"),
            d.get("infer_primary_has_items"),
            len(str(d.get("infer_extracted_cob") or "")),
            len(str(d.get("infer_extracted_upc") or "")),
            (str(d.get("infer_last_error") or "")[:120] or None),
        )
        return d
    prof = camera_manager.get_profile(cid)
    if prof:
        _throttled_status_log(
            f"stopped:{cid}",
            "status camera_id=%s query=%s running=0 (perfil existe, worker detenido)",
            cid,
            q,
        )
        return _stopped_worker_view(cid)
    _status_log.warning("status 404 camera_id=%s query=%s (sin perfil)", cid, q)
    raise HTTPException(status_code=404, detail=f"No existe la cámara {cid}")


@app.get("/worker/logs")
def worker_logs(limit: int = 300, camera_id: Optional[str] = Query(None)) -> dict:
    """Últimas líneas de log del worker de inferencia (para la UI)."""
    if limit < 1:
        limit = 1
    if limit > 2000:
        limit = 2000
    cid, w = _effective_status_camera(camera_id)
    if w:
        return {"lines": w.get_ui_logs(limit)}
    lines: List[str] = []
    prof = camera_manager.get_profile(cid)
    if prof:
        lines.append(f"[{cid}] Worker detenido (sin líneas hasta iniciar esta cámara).")
        return {"lines": lines}
    raise HTTPException(status_code=404, detail=f"No existe la cámara {cid}")


@app.post("/worker/client_frame")
async def worker_client_frame(request: Request, camera_id: Optional[str] = Query(None)) -> dict:
    """
    Recibe un JPEG crudo (cuerpo binario). Solo acepta frames si el worker está en marcha
    y video_source=browser (captura desde getUserMedia en el cliente).
    Query `camera_id` identifica la cámara destino si hay varias.
    """
    body = await request.body()
    if len(body) > 6 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="JPEG demasiado grande (máx. 6 MB)")
    cid, w = _effective_status_camera(camera_id)
    st = w.snapshot() if w else None
    if not w or not st or not st.running:
        raise HTTPException(
            status_code=400,
            detail=f"La cámara {cid} no está en marcha (modo navegador requiere worker activo).",
        )
    # OpenCV/decodificación no debe bloquear el event loop (congestiona status, stop/start y la propia UI).
    result = await run_in_threadpool(w.push_client_jpeg, body)
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=result.get("error", "rechazado"))
    return {"ok": True, "width": result.get("width"), "height": result.get("height")}


@app.post("/worker/infer_cooldown")
def worker_infer_cooldown(
    camera_id: Optional[str] = Query(None),
    seconds: float = Query(2.0, ge=0.1, le=30.0),
) -> dict:
    """
    Pausa el hilo de inferencia del worker durante `seconds` (no afecta MJPEG ni recepción de frames).
    La UI lo llama tras validación «incorrecto» para no saturar la API.
    """
    cid, w = _effective_status_camera(camera_id)
    if not w:
        prof = camera_manager.get_profile(cid)
        if prof:
            raise HTTPException(
                status_code=400,
                detail=f"La cámara {cid} no está en marcha (sin worker activo).",
            )
        raise HTTPException(status_code=404, detail=f"No existe la cámara {cid}")
    st = w.snapshot()
    if not st.running:
        raise HTTPException(
            status_code=400,
            detail=f"La cámara {cid} no está en marcha.",
        )
    w.set_infer_cooldown_sec(seconds)
    return {"ok": True, "camera_id": cid, "seconds": seconds}


@app.post("/worker/netsuite_listing_hold")
def worker_netsuite_listing_hold(
    camera_id: Optional[str] = Query(None),
    hold: int = Query(1, ge=0, le=1),
) -> dict:
    """
    Pausa el POST v2 de inferencia mientras la UI espera NetSuite.
    Con hold=0 se reanuda; con hold=1 se pausa (no afecta MJPEG ni recepción de JPEG en navegador).
    """
    cid, w = _effective_status_camera(camera_id)
    if not w:
        prof = camera_manager.get_profile(cid)
        if prof:
            raise HTTPException(
                status_code=400,
                detail=f"La cámara {cid} no está en marcha (sin worker activo).",
            )
        raise HTTPException(status_code=404, detail=f"No existe la cámara {cid}")
    st = w.snapshot()
    if not st.running:
        raise HTTPException(
            status_code=400,
            detail=f"La cámara {cid} no está en marcha.",
        )
    w.set_infer_hold_for_netsuite_listing(bool(hold))
    return {"ok": True, "camera_id": cid, "hold": bool(hold)}


@app.get("/preview.jpg")
def preview_jpg(camera_id: Optional[str] = Query(None)) -> Response:
    w = _pick_preview_worker(camera_id)
    frame = w.latest_jpeg() if w else None
    body = frame if frame is not None else get_preview_placeholder_jpeg()
    return Response(
        content=body,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/preview_infer_input.jpg")
def preview_infer_input_jpg(camera_id: Optional[str] = Query(None)) -> Response:
    """Último JPEG enviado en multipart a la API (frame RTSP sin overlay)."""
    w = _pick_preview_worker(camera_id)
    buf = w.latest_infer_input_jpeg() if w else None
    body = buf if buf is not None else get_infer_input_placeholder_jpeg()
    return Response(
        content=body,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/preview_infer_panel.jpg")
def preview_infer_panel_jpg(camera_id: Optional[str] = Query(None)) -> Response:
    """JPEG del último POST: enmascarado si la respuesta aportó máscaras; si no, el crudo enviado."""
    w = _pick_preview_worker(camera_id)
    buf = w.latest_infer_panel_jpeg() if w else None
    body = buf if buf is not None else get_infer_input_placeholder_jpeg()
    return Response(
        content=body,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/preview_masked.jpg")
def preview_masked_jpg(camera_id: Optional[str] = Query(None)) -> Response:
    """Último frame en el que la API devolvió máscaras decodificadas (no es vídeo en vivo)."""
    w = _pick_preview_worker(camera_id)
    buf = w.latest_masked_jpeg() if w else None
    if buf is None:
        raise HTTPException(
            status_code=404,
            detail="Sin captura enmascarada aún (revisa infer_last_mask_hint en /worker/status?camera_id=…)",
        )
    return Response(content=buf, media_type="image/jpeg")


def _mjpeg_frame_generator(
    get_jpeg: Callable[[], Optional[bytes]],
    placeholder_fn: Callable[[], bytes],
    sleep_sec: float = 0.04,
) -> Iterator[bytes]:
    while True:
        blob = get_jpeg() or placeholder_fn()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + blob
            + b"\r\n"
        )
        time.sleep(sleep_sec)


@app.get("/preview.mjpeg")
def preview_mjpeg(camera_id: Optional[str] = Query(None)) -> StreamingResponse:
    def _latest() -> Optional[bytes]:
        w = _pick_preview_worker(camera_id)
        return w.latest_jpeg() if w else None

    return StreamingResponse(
        _mjpeg_frame_generator(_latest, get_preview_placeholder_jpeg),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.get("/preview_raw.mjpeg")
def preview_raw_mjpeg(camera_id: Optional[str] = Query(None)) -> StreamingResponse:
    """Vídeo RTSP sin overlay (misma resolución que el vivo)."""

    def _latest_raw() -> Optional[bytes]:
        w = _pick_preview_worker(camera_id)
        return w.latest_raw_jpeg() if w else None

    return StreamingResponse(
        _mjpeg_frame_generator(_latest_raw, get_preview_placeholder_jpeg),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.post("/worker/start")
def start_worker(payload: StartWorkerRequest) -> dict:
    try:
        cid = sanitize_camera_id((payload.camera_id or IPC_DEFAULT_CAMERA_ID).strip())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    prof = _profile_from_start_request(cid, payload)
    camera_manager.upsert_profile(prof)
    try:
        camera_manager.stop(cid)
    except Exception:  # noqa: BLE001
        pass
    try:
        state = camera_manager.start(cid)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        msg = str(exc)
        code = 409 if "ya está" in msg.lower() or "already running" in msg.lower() else 400
        raise HTTPException(status_code=code, detail=msg) from exc
    return state.__dict__


@app.post("/worker/stop")
def stop_worker(camera_id: Optional[str] = Query(None)) -> dict:
    if _sanitize_opt_cam(camera_id):
        cid = _sanitize_opt_cam(camera_id)
        assert cid is not None
        st = camera_manager.stop(cid)
        if st is None:
            return _stopped_worker_view(cid)
        return st.__dict__
    st = camera_manager.stop(IPC_DEFAULT_CAMERA_ID)
    if st is not None:
        return st.__dict__
    return _stopped_worker_view(IPC_DEFAULT_CAMERA_ID)
