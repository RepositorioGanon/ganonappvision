import json
import logging
import os
import random
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import mask_inference, solomon_client
from .mask_inference import MaskLayer

log = logging.getLogger("ipcam.worker")

# Login por defecto cuando no hay Bearer ni credenciales en el perfil (mismo criterio que `main.py`).
_DEFAULT_INFER_LOGIN_USER = os.environ.get("SOLOMON_DEFAULT_USER", "admin")
_DEFAULT_INFER_LOGIN_PASSWORD = os.environ.get("SOLOMON_DEFAULT_PASSWORD", "admin")

_preview_placeholder_jpeg: Optional[bytes] = None
_infer_input_placeholder_jpeg: Optional[bytes] = None

_COB_TOKEN_RE = re.compile(r"(?i)\b(COB\d+)\b")


def _word_field_raw(obj: dict) -> Any:
    """Valor del campo word / Word (clave tolerante a mayúsculas)."""
    if "word" in obj:
        return obj["word"]
    for k, v in obj.items():
        if isinstance(k, str) and k.lower() == "word":
            return v
    return None


def _flatten_word_field_values(obj: Any, depth: int = 0, max_depth: int = 16) -> List[str]:
    """
    Recorre el JSON de inferencia y reúne todos los valores bajo claves `word`
    (listas de strings o un string), incluyendo anidados en data/result.
    """
    out: List[str] = []
    if depth > max_depth or obj is None:
        return out
    if isinstance(obj, dict):
        w = _word_field_raw(obj)
        if w is not None:
            if isinstance(w, list):
                for item in w:
                    if isinstance(item, str) and item.strip():
                        out.append(item)
                    elif isinstance(item, (int, float)) and not isinstance(item, bool):
                        s = str(int(item)) if isinstance(item, float) and item == int(item) else str(item)
                        out.append(s)
            elif isinstance(w, str) and w.strip():
                out.append(w)
        for v in obj.values():
            out.extend(_flatten_word_field_values(v, depth + 1, max_depth))
    elif isinstance(obj, list):
        for el in obj:
            out.extend(_flatten_word_field_values(el, depth + 1, max_depth))
    return out


def extract_cob_token_from_inference_word(data: Any) -> str:
    """Token tipo COB5001 en cualquier `word` anidado en la respuesta."""
    for text in _flatten_word_field_values(data):
        m = _COB_TOKEN_RE.search(text)
        if m:
            return m.group(1).upper()
    return ""


def extract_full_word_text(data: Any) -> str:
    """Concatena el contenido completo de campos `word` para mostrar contexto cuando no hay SKU token."""
    vals = _flatten_word_field_values(data)
    if not vals:
        return ""
    joined = " | ".join(v.strip() for v in vals if isinstance(v, str) and v.strip())
    return joined[:400]


def extract_upc_from_inference_word(data: Any) -> str:
    """Primer UPC/EAN: string solo dígitos 8–14, o subcadena de 8–14 dígitos en `word`."""
    for text in _flatten_word_field_values(data):
        s = text.strip()
        if re.fullmatch(r"\d{8,14}", s):
            return s
    for text in _flatten_word_field_values(data):
        m = re.search(r"\d{8,14}", text)
        if m:
            return m.group(0)
    return ""


def _detection_item_has_gate_classes(item: Dict[str, Any]) -> bool:
    class_ids = item.get("class_ids")
    class_field = item.get("class")
    has_class_ids = isinstance(class_ids, list) and len(class_ids) > 0
    has_class_field = isinstance(class_field, list) and len(class_field) > 0
    return bool(has_class_ids or has_class_field)


def _split_unique_flow_sections(
    raw_items: List[Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Ítems con `section`: label (primario/máscara), barcode (UPC), ocr (SKU)."""
    label_items: List[Dict[str, Any]] = []
    barcode_items: List[Dict[str, Any]] = []
    ocr_items: List[Dict[str, Any]] = []
    for it in raw_items:
        if not isinstance(it, dict) or "section" not in it:
            continue
        sec = str(it.get("section") or "").strip().lower()
        if sec == "label":
            label_items.append(it)
        elif sec == "barcode":
            barcode_items.append(it)
        elif sec == "ocr":
            ocr_items.append(it)
    return label_items, barcode_items, ocr_items


def _primary_gate_and_sections_unique(
    raw_items: List[Any],
) -> Tuple[bool, List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Modo único: gate como primario priorizando `section=label`;
    si no basta, otros ítems con `section` con clases, luego texto UPC/SKU en barcode/ocr.
    """
    lab, bar, ocr = _split_unique_flow_sections(raw_items)
    gate = False
    for item in lab:
        if _detection_item_has_gate_classes(item):
            gate = True
            break
    if not gate:
        sectioned = [it for it in raw_items if isinstance(it, dict) and "section" in it]
        for item in sectioned:
            if _detection_item_has_gate_classes(item):
                gate = True
                break
    if not gate:
        for b in bar:
            if extract_upc_from_inference_word(b):
                gate = True
                break
    if not gate:
        for o in ocr:
            if extract_cob_token_from_inference_word(o) or extract_full_word_text(o):
                gate = True
                break
    return gate, lab, bar, ocr


def _cob_upc_from_unique_sections(
    ocr_items: List[Dict[str, Any]], barcode_items: List[Dict[str, Any]]
) -> Tuple[str, str]:
    """SKU desde section=ocr; UPC desde section=barcode (misma heurística que flujos auxiliares)."""
    new_cob = ""
    for o in ocr_items:
        new_cob = extract_cob_token_from_inference_word(o)
        if new_cob:
            break
    if not new_cob and ocr_items:
        new_cob = extract_full_word_text(ocr_items[0])
    new_upc = ""
    for b in barcode_items:
        new_upc = extract_upc_from_inference_word(b)
        if new_upc:
            break
    return new_cob, new_upc


def _clip_infer_log_value(s: str, max_len: int = 160) -> str:
    t = (s or "").strip()
    if len(t) <= max_len:
        return t
    return t[: max_len - 1] + "…"


def _env_truthy(name: str, default: str = "") -> bool:
    v = (os.environ.get(name, default) or "").strip().lower()
    return v in ("1", "true", "yes", "on")


def _infer_result_preview_max_chars() -> int:
    try:
        n = int((os.environ.get("IPCAM_INFER_RESULT_PREVIEW_MAX", "32000") or "32000").strip())
    except ValueError:
        return 32000
    return max(500, min(n, 500_000))


def _infer_preview_str_max() -> int:
    try:
        n = int((os.environ.get("IPCAM_INFER_PREVIEW_STR_MAX", "2000") or "2000").strip())
    except ValueError:
        return 2000
    return max(32, min(n, 50_000))


def _infer_preview_list_max() -> int:
    try:
        n = int((os.environ.get("IPCAM_INFER_PREVIEW_LIST_MAX", "50") or "50").strip())
    except ValueError:
        return 50
    return max(10, min(n, 500))


def _infer_redact_preview_kwargs() -> Dict[str, Any]:
    return {"max_str": _infer_preview_str_max(), "max_items": _infer_preview_list_max()}


def _unique_section_preview_json(items: List[Dict[str, Any]], max_len: int = 4000) -> str:
    if not items:
        return ""
    try:
        red = mask_inference.redact_for_preview({"data": items}, **_infer_redact_preview_kwargs())
        return json.dumps(red, ensure_ascii=False, indent=2)[:max_len]
    except Exception:  # noqa: BLE001
        return ""


def enrich_inference_with_class_names(flow_data: Any, class_id_to_name: Optional[Dict[Any, Any]] = None) -> Any:
    """
    Replica la idea de server_alt.js:
    - Lee class_ids[] por detección.
    - Agrega class: [{id, name}] en cada item.
    - Si no hay mapa, name = id en texto.
    """
    if not isinstance(flow_data, dict):
        return flow_data

    data_arr = flow_data.get("data")
    if not isinstance(data_arr, list):
        return flow_data

    cmap = class_id_to_name if isinstance(class_id_to_name, dict) else {}
    out_items: List[Any] = []
    for item in data_arr:
        if not isinstance(item, dict):
            out_items.append(item)
            continue
        class_ids = item.get("class_ids")
        if not isinstance(class_ids, list):
            out_items.append(item)
            continue
        cls = []
        for cid in class_ids:
            name = cmap.get(cid)
            if name is None:
                name = cmap.get(str(cid))
            if name is None and isinstance(cid, str):
                try:
                    name = cmap.get(int(cid))
                except ValueError:
                    name = None
            if name is None:
                name = str(cid)
            cls.append({"id": cid, "name": str(name)})
        obj = dict(item)
        obj["class"] = cls
        out_items.append(obj)

    out = dict(flow_data)
    out["data"] = out_items
    return out


def get_infer_input_placeholder_jpeg() -> bytes:
    """JPEG cuando aún no se ha ejecutado ninguna inferencia (no hay bytes multipart)."""
    global _infer_input_placeholder_jpeg
    if _infer_input_placeholder_jpeg is None:
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        img[:] = (50, 42, 42)
        msg = "Aun no hay envio a inferencia (esperando 1ª llamada)"
        cv2.putText(
            img,
            msg,
            (22, 175),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        _infer_input_placeholder_jpeg = buf.tobytes() if ok else b""
    return _infer_input_placeholder_jpeg


def get_preview_placeholder_jpeg() -> bytes:
    """JPEG estático para MJPEG / preview cuando aún no hay frame RTSP."""
    global _preview_placeholder_jpeg
    if _preview_placeholder_jpeg is None:
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        img[:] = (45, 45, 45)
        msg = "Sin video RTSP — pulsa Iniciar o revisa la URL"
        cv2.putText(
            img,
            msg,
            (28, 170),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (210, 210, 210),
            1,
            cv2.LINE_AA,
        )
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        _preview_placeholder_jpeg = buf.tobytes() if ok else b""
    return _preview_placeholder_jpeg


@dataclass
class WorkerState:
    camera_id: str = ""
    camera_name: str = ""
    running: bool = False
    rtsp_url: str = ""
    video_source: str = "rtsp"  # rtsp | webcam | barcode_scanner | browser
    video_device_index: Optional[int] = None  # índice OpenCV si webcam o escáner UVC
    last_error: str = ""
    frames_read: int = 0
    fps: float = 0.0
    started_at: Optional[float] = None
    updated_at: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    # Inferencia (solo metadatos; nunca token ni password)
    infer_enabled: bool = False
    infer_base_url: str = ""
    infer_flow_url: Optional[str] = None
    infer_mode: str = ""
    infer_model_id: Optional[str] = None
    infer_tool_name: Optional[str] = None
    infer_interval_sec: float = 0.0  # 0 = secuencial (sin pacing por tiempo)
    infer_calls: int = 0
    infer_rps: float = 0.0  # POST completados en la última ventana de 1 s (ver _refresh_infer_rps)
    infer_last_at: Optional[float] = None
    infer_last_error: str = ""
    infer_last_result_preview: str = ""
    infer_last_mask_hint: str = ""
    infer_primary_has_items: bool = False
    infer_primary_gate_ok: bool = False
    infer_has_masked_snapshot: bool = False
    infer_last_input_available: bool = False
    infer_flow_url_secondary: Optional[str] = None
    infer_flow_url_tertiary: Optional[str] = None
    infer_secondary_preview: str = ""
    infer_tertiary_preview: str = ""
    infer_primary_project_json: str = ""
    infer_secondary_project_json: str = ""
    infer_tertiary_project_json: str = ""
    infer_primary_project_url: str = ""
    infer_secondary_project_url: str = ""
    infer_tertiary_project_url: str = ""
    infer_extracted_cob: str = ""
    infer_extracted_upc: str = ""
    infer_overlay_random_colors: bool = False
    infer_hold_for_netsuite_listing: bool = False
    browser_push_interval_ms: int = 45  # solo modo navegador; expuesto para la UI cliente
    browser_facing_mode: str = "user"  # user=frontal | environment=trasera (solo modo navegador)
    infer_project_layout: str = "split"  # split | unique (perfil persistido)


@dataclass
class InferenceStartConfig:
    enabled: bool = False
    base_url: str = "https://localhost:5000"  # meta-proxy; coincide con main.SOLOMON_BASE_URL
    username: Optional[str] = None
    email: Optional[str] = None
    password: Optional[str] = None
    token: Optional[str] = None
    model_id: Optional[str] = None
    tool_name: Optional[str] = None
    flow_url: Optional[str] = None
    flow_url_secondary: Optional[str] = None
    flow_url_tertiary: Optional[str] = None
    interval_sec: float = 0.3  # conservado en API; el worker ya no lo usa (inferencia secuencial).
    verify_ssl: bool = False
    return_data: bool = True
    overlay_random_colors: bool = False  # Si True: un color BGR aleatorio por capa ROI (inferencia nueva = nuevos tonos).
    browser_push_interval_ms: int = 45  # perfil de cámara → estado del worker (cliente navegador)
    browser_facing_mode: str = "user"  # solo navegador: user=frontal, environment=trasera (getUserMedia)
    # Copiado del perfil: "split" (primario+aux) o "unique" (un solo flow, sin sec/ter).
    infer_project_layout: str = "split"


def _clamp_browser_push_ms(n: Any) -> int:
    try:
        v = int(n)
    except (TypeError, ValueError):
        v = 45
    return max(10, min(500, v))


def _normalize_browser_facing_mode(raw: Any) -> str:
    if str(raw or "").strip().lower() == "environment":
        return "environment"
    return "user"


def _normalize_video_source(raw: Optional[str]) -> str:
    s = (raw or "rtsp").strip().lower()
    if s in ("rtsp", "webcam", "barcode_scanner", "browser"):
        return s
    return "rtsp"


def _open_video_capture(
    rtsp_url: str,
    video_source: str,
    usb_camera_index: int,
    barcode_camera_index: int,
) -> Tuple[cv2.VideoCapture, str]:
    """
    Abre la fuente de vídeo. Webcam y escáner-imagen UVC usan índice OpenCV (0 = típicamente /dev/video0 en Linux).
    Los escáneres solo-teclado (HID) no producen vídeo; aquí se asume cámara/lector con salida de vídeo.
    """
    src = _normalize_video_source(video_source)
    if src == "rtsp":
        url = (rtsp_url or "").strip() or "rtsp://127.0.0.1:8554/cam"
        cap = cv2.VideoCapture(url)
        return cap, url
    idx = usb_camera_index if src == "webcam" else barcode_camera_index
    if idx < 0:
        idx = 0
    if hasattr(cv2, "CAP_V4L2"):
        try:
            cap_try = cv2.VideoCapture(idx, cv2.CAP_V4L2)
            if cap_try.isOpened():
                return cap_try, f"usb:{idx}"
            cap_try.release()
        except Exception:  # noqa: BLE001
            pass
    cap = cv2.VideoCapture(idx)
    return cap, f"usb:{idx}"


def _random_overlay_bgr_palette(n: int) -> List[Tuple[float, float, float]]:
    """Colores por capa; BGR intensidad mínima ~40 para que se note sobre el vídeo."""
    return [
        (
            float(random.randint(40, 255)),
            float(random.randint(40, 255)),
            float(random.randint(40, 255)),
        )
        for _ in range(max(0, n))
    ]


class RtspWorker:
    def __init__(self, *, camera_id: str = "default", camera_name: str = "") -> None:
        self._camera_id = (camera_id or "default").strip() or "default"
        self._camera_name = (camera_name or "").strip() or self._camera_id
        self._state = WorkerState(camera_id=self._camera_id, camera_name=self._camera_name)
        self._lock = threading.Lock()
        self._video_source: str = "rtsp"  # copia del modo activo (p. ej. push JPEG en browser)
        self._thread: Optional[threading.Thread] = None
        self._infer_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._latest_jpeg: Optional[bytes] = None
        self._latest_raw_jpeg: Optional[bytes] = None
        self._infer_latest_frame: Optional[Any] = None  # último BGR del RTSP (ref.; copia en hilo infer)
        self._infer_cfg: Optional[InferenceStartConfig] = None
        self._infer_token: Optional[str] = None
        self._mask_layers: List[MaskLayer] = []
        self._mask_layer_colors: Optional[List[Tuple[float, float, float]]] = None
        self._mask_layers_wh: Optional[Tuple[int, int]] = None  # (ancho, alto) del frame al inferir
        self._last_masked_jpeg: Optional[bytes] = None
        self._last_infer_input_jpeg: Optional[bytes] = None
        self._infer_ts_window: Deque[float] = deque()
        self._ui_logs: Deque[str] = deque(maxlen=400)
        self._aux_sec_busy = False
        self._aux_ter_busy = False
        self._resolved_flow_input: Dict[str, str] = {}
        self._resolved_flow_url: Dict[str, str] = {}
        self._flow_class_map: Dict[str, Dict[Any, str]] = {}
        self._client_frame_ts: Deque[float] = deque(maxlen=90)
        self._client_push_lock = threading.Lock()
        self._last_client_accept_ts: float = 0.0
        self._infer_cooldown_until: float = 0.0
        self._infer_unique_label_items: Optional[List[Dict[str, Any]]] = None

    def set_infer_hold_for_netsuite_listing(self, hold: bool) -> None:
        """Pausa el hilo de inferencia v2 mientras la UI espera el listado NetSuite (items[])."""
        with self._lock:
            self._state.infer_hold_for_netsuite_listing = bool(hold)
            self._state.updated_at = time.time()

    def set_infer_cooldown_sec(self, seconds: float) -> None:
        """No ejecuta inferencia hasta dentro de `seconds` desde este momento."""
        if seconds <= 0:
            return
        sec = min(max(float(seconds), 0.05), 30.0)
        with self._lock:
            self._infer_cooldown_until = time.time() + sec

    def _append_ui_log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] [{self._camera_id}] {msg}"
        with self._lock:
            self._ui_logs.append(line)

    def get_ui_logs(self, limit: int = 300) -> List[str]:
        with self._lock:
            lines = list(self._ui_logs)
        if limit > 0 and len(lines) > limit:
            return lines[-limit:]
        return lines

    def _spawn_aux_infer_if_free(
        self, role: str, fu: str, jpeg: bytes, cfg: InferenceStartConfig
    ) -> None:
        """POST v2 en un hilo daemon; no bloquea el ciclo del flujo principal."""
        busy_attr = "_aux_sec_busy" if role == "secondary" else "_aux_ter_busy"
        with self._lock:
            if getattr(self, busy_attr):
                skip = True
            else:
                setattr(self, busy_attr, True)
                skip = False
        if skip:
            self._append_ui_log(f"{role}: omitido (petición anterior en curso)")
            return
        payload = bytes(jpeg)

        def job() -> None:
            try:
                tok: Optional[str] = None
                with self._lock:
                    tok = self._infer_token
                if not tok:
                    return
                flow_url, class_map = self._resolve_flow_runtime(role, fu, cfg, tok)
                short = flow_url[:56] + ("…" if len(flow_url) > 56 else "")
                self._append_ui_log(f"{role}: POST async Flow-Url {short}")
                if _env_truthy("IPCAM_INFER_LOG_REQUEST"):
                    bu = (cfg.base_url or "").rstrip("/")
                    self._append_ui_log(
                        f"infer request ({role}): POST {bu}/v2/sol_server/inference | "
                        f"Flow-Url={flow_url} | multipart files=frame.jpg image/jpeg bytes={len(payload)} "
                        f"verify_ssl={cfg.verify_ssl}"
                    )
                data = solomon_client.infer_workflow_v2(
                    cfg.base_url,
                    tok,
                    payload,
                    flow_url,
                    verify_ssl=cfg.verify_ssl,
                )
                if isinstance(data, dict):
                    data = enrich_inference_with_class_names(data, class_map)
                if not class_map:
                    self._append_ui_log(f"{role}: class map vacío (name caerá en id)")
                preview = ""
                pv_max = _infer_result_preview_max_chars()
                if isinstance(data, dict):
                    red = mask_inference.redact_for_preview(data, **_infer_redact_preview_kwargs())
                    preview = json.dumps(red, ensure_ascii=False, indent=2)[:pv_max]
                else:
                    preview = f"<binario {len(data)} bytes>"[:pv_max]
                new_cob = ""
                new_upc = ""
                if isinstance(data, dict):
                    if role == "secondary":
                        cob = extract_cob_token_from_inference_word(data)
                        new_cob = cob or extract_full_word_text(data)
                    else:
                        new_upc = extract_upc_from_inference_word(data)
                prod_line: Optional[str] = None
                upc_line: Optional[str] = None
                with self._lock:
                    if not self._state.running:
                        return
                    if role == "secondary":
                        self._state.infer_secondary_preview = preview
                        old_cob = self._state.infer_extracted_cob
                        self._state.infer_extracted_cob = new_cob
                        if new_cob != old_cob:
                            prod_line = (
                                f'infer producto: "{_clip_infer_log_value(new_cob)}"'
                                if new_cob
                                else "infer producto: (vacío)"
                            )
                    else:
                        self._state.infer_tertiary_preview = preview
                        old_upc = self._state.infer_extracted_upc
                        self._state.infer_extracted_upc = new_upc
                        if new_upc != old_upc:
                            upc_line = (
                                f'infer UPC: "{_clip_infer_log_value(new_upc)}"'
                                if new_upc
                                else "infer UPC: (vacío)"
                            )
                    self._state.updated_at = time.time()
                if prod_line:
                    self._append_ui_log(prod_line)
                if upc_line:
                    self._append_ui_log(upc_line)
                self._append_ui_log(f"{role}: OK async")
            except Exception as exc:  # noqa: BLE001
                err = str(exc)[:4000]
                self._append_ui_log(f"{role}: error async {exc}")
                prod_cleared = False
                upc_cleared = False
                with self._lock:
                    if self._state.running:
                        if role == "secondary":
                            self._state.infer_secondary_preview = f"ERROR: {err}"
                            prod_cleared = bool((self._state.infer_extracted_cob or "").strip())
                            self._state.infer_extracted_cob = ""
                        else:
                            self._state.infer_tertiary_preview = f"ERROR: {err}"
                            upc_cleared = bool((self._state.infer_extracted_upc or "").strip())
                            self._state.infer_extracted_upc = ""
                        self._state.updated_at = time.time()
                if prod_cleared:
                    self._append_ui_log("infer producto: (vacío tras error secundario)")
                if upc_cleared:
                    self._append_ui_log("infer UPC: (vacío tras error terciario)")
            finally:
                with self._lock:
                    setattr(self, busy_attr, False)

        threading.Thread(
            target=job,
            daemon=True,
            name=f"ipcam-aux-{role}",
        ).start()

    def _resolve_flow_runtime(
        self,
        role: str,
        configured_flow: str,
        cfg: InferenceStartConfig,
        token: str,
    ) -> Tuple[str, Dict[Any, str]]:
        """
        Igual que server_alt.js:
        - Si viene /ruta => se usa directo (sin class map de proyecto).
        - Si viene algo sin slash, se trata como projectId y se resuelve por /v3/project.
        """
        raw = (configured_flow or "").strip()
        if not raw:
            raise RuntimeError(f"{role}: flow vacío")
        with self._lock:
            prev = self._resolved_flow_input.get(role)
            if prev == raw and self._resolved_flow_url.get(role):
                return self._resolved_flow_url[role], self._flow_class_map.get(role, {})

        resolved = raw
        class_map: Dict[Any, str] = {}
        if not raw.startswith("/"):
            try:
                project_url = f"{cfg.base_url.rstrip('/')}/v3/sol_server/project/{raw}"
                self._append_ui_log(f"{role}: GET {project_url}")
                flow_url, class_map, project_json = solomon_client.resolve_flow_and_class_map_from_project(
                    cfg.base_url,
                    token,
                    raw,
                    verify_ssl=cfg.verify_ssl,
                )
                self._append_ui_log(f"{role}: project_json={project_json}")
                with self._lock:
                    if role == "primary":
                        self._state.infer_primary_project_json = project_json
                        self._state.infer_primary_project_url = project_url
                    elif role == "secondary":
                        self._state.infer_secondary_project_json = project_json
                        self._state.infer_secondary_project_url = project_url
                    elif role == "tertiary":
                        self._state.infer_tertiary_project_json = project_json
                        self._state.infer_tertiary_project_url = project_url
                if not flow_url:
                    raise RuntimeError(f"{role}: sin flow_url para projectId={raw}")
                resolved = str(flow_url).strip()
                self._append_ui_log(
                    f"{role}: projectId {raw} => {resolved[:42]}{'…' if len(resolved) > 42 else ''}"
                )
                self._append_ui_log(f"{role}: class_name cargadas={len(class_map)}")
            except Exception as exc:  # noqa: BLE001
                self._append_ui_log(f"{role}: error resolviendo projectId {raw}: {exc}")
                raise
        with self._lock:
            self._resolved_flow_input[role] = raw
            self._resolved_flow_url[role] = resolved
            self._flow_class_map[role] = class_map
            if raw.startswith("/"):
                if role == "primary":
                    self._state.infer_primary_project_json = "Flow directo (/...) sin request a /v3/sol_server/project."
                    self._state.infer_primary_project_url = ""
                elif role == "secondary":
                    self._state.infer_secondary_project_json = "Flow directo (/...) sin request a /v3/sol_server/project."
                    self._state.infer_secondary_project_url = ""
                elif role == "tertiary":
                    self._state.infer_tertiary_project_json = "Flow directo (/...) sin request a /v3/sol_server/project."
                    self._state.infer_tertiary_project_url = ""
        return resolved, class_map

    def _refresh_infer_rps_locked(self) -> None:
        """Asume self._lock; cuenta inferencias terminadas en el último segundo."""
        now = time.time()
        while self._infer_ts_window and self._infer_ts_window[0] < now - 1.0:
            self._infer_ts_window.popleft()
        self._state.infer_rps = float(len(self._infer_ts_window))

    def start(
        self,
        rtsp_url: str,
        inference: Optional[InferenceStartConfig] = None,
        *,
        video_source: str = "rtsp",
        usb_camera_index: int = 0,
        barcode_camera_index: int = 0,
    ) -> WorkerState:
        with self._lock:
            if self._state.running:
                raise RuntimeError(f"Worker {self._camera_id} ya está en ejecución")

            self._infer_ts_window.clear()
            self._stop_event.clear()
            self._infer_cfg = inference
            self._infer_token = None
            vid_src = _normalize_video_source(video_source)
            self._video_source = vid_src
            self._client_frame_ts.clear()
            usb_i = max(0, int(usb_camera_index))
            bar_i = max(0, int(barcode_camera_index))
            dev_idx: Optional[int] = None
            if vid_src == "webcam":
                dev_idx = usb_i
            elif vid_src == "barcode_scanner":
                dev_idx = bar_i
            elif vid_src == "browser":
                dev_idx = None
            if inference and inference.enabled:
                if inference.token and inference.token.strip():
                    self._infer_token = inference.token.strip()
                else:
                    login_pw = (inference.password or "").strip() or _DEFAULT_INFER_LOGIN_PASSWORD
                    login_user = (inference.username or "").strip() or _DEFAULT_INFER_LOGIN_USER
                    log.info("Login Solomon en %s …", inference.base_url)
                    self._infer_token = solomon_client.login(
                        inference.base_url,
                        password=login_pw,
                        username=login_user,
                        email=inference.email,
                        verify_ssl=inference.verify_ssl,
                    )
                    log.info("Login OK (token len=%s)", len(self._infer_token))

            infer_enabled = bool(inference and inference.enabled)
            mode = ""
            if infer_enabled and inference:
                fu = (inference.flow_url or "").strip()
                mode = "v2_workflow" if fu else "single"
            fu_sec = (
                (inference.flow_url_secondary or "").strip() or None
                if inference
                else None
            )
            fu_ter = (
                (inference.flow_url_tertiary or "").strip() or None
                if inference
                else None
            )
            bpush_ms = (
                _clamp_browser_push_ms(inference.browser_push_interval_ms)
                if inference
                else 45
            )
            bf_mode = _normalize_browser_facing_mode(
                inference.browser_facing_mode if inference else "user"
            )
            snap_layout = "split"
            if inference:
                snap_layout = str(
                    getattr(inference, "infer_project_layout", None) or "split"
                ).strip().lower()
                if snap_layout not in ("split", "unique"):
                    snap_layout = "split"
            self._state = WorkerState(
                camera_id=self._camera_id,
                camera_name=self._camera_name,
                running=True,
                rtsp_url=rtsp_url,
                video_source=vid_src,
                video_device_index=dev_idx,
                browser_push_interval_ms=bpush_ms,
                browser_facing_mode=bf_mode,
                started_at=time.time(),
                updated_at=time.time(),
                infer_enabled=infer_enabled,
                infer_base_url=(inference.base_url if inference else "") or "",
                infer_flow_url=(inference.flow_url or "").strip() or None if inference else None,
                infer_flow_url_secondary=fu_sec,
                infer_flow_url_tertiary=fu_ter,
                infer_mode=mode,
                infer_model_id=inference.model_id if inference else None,
                infer_tool_name=inference.tool_name if inference else None,
                infer_interval_sec=0.0,
                infer_secondary_preview="",
                infer_tertiary_preview="",
                infer_primary_project_json="",
                infer_secondary_project_json="",
                infer_tertiary_project_json="",
                infer_primary_project_url="",
                infer_secondary_project_url="",
                infer_tertiary_project_url="",
                infer_extracted_cob="",
                infer_extracted_upc="",
                infer_overlay_random_colors=bool(
                    inference.overlay_random_colors if inference else False
                ),
                infer_hold_for_netsuite_listing=False,
                infer_project_layout=snap_layout,
            )
            self._ui_logs.clear()
            self._aux_sec_busy = False
            self._aux_ter_busy = False
            self._resolved_flow_input.clear()
            self._resolved_flow_url.clear()
            self._flow_class_map.clear()
            self._infer_thread = None
            _safe_tid = re.sub(r"[^a-zA-Z0-9._-]+", "-", self._camera_id)[:40]
            if infer_enabled and inference is not None:
                self._infer_thread = threading.Thread(
                    target=self._infer_loop,
                    args=(inference,),
                    daemon=True,
                    name=f"infer-{_safe_tid}",
                )
                self._infer_thread.start()
            self._thread = threading.Thread(
                target=self._run,
                args=(rtsp_url, inference, vid_src, usb_i, bar_i),
                daemon=True,
                name=f"video-{_safe_tid}",
            )
            self._thread.start()
            log.info(
                "Vídeo worker: modo=%s | RTSP/USB = hardware del SERVIDOR; browser = JPEG desde el NAVEGADOR (sin abrir cámara en servidor)",
                vid_src,
            )
            return WorkerState(**self._state.__dict__)

    def stop(self) -> WorkerState:
        with self._lock:
            if not self._state.running:
                return WorkerState(**self._state.__dict__)
            self._stop_event.set()

        if self._infer_thread and self._infer_thread.is_alive():
            self._infer_thread.join(timeout=120)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)

        with self._lock:
            self._state.running = False
            self._state.updated_at = time.time()
            self._video_source = "rtsp"
            self._client_frame_ts.clear()
            self._latest_jpeg = None
            self._latest_raw_jpeg = None
            self._infer_cfg = None
            self._infer_token = None
            self._mask_layers = []
            self._mask_layer_colors = None
            self._mask_layers_wh = None
            self._last_masked_jpeg = None
            self._last_infer_input_jpeg = None
            self._infer_latest_frame = None
            self._infer_thread = None
            self._infer_ts_window.clear()
            self._infer_cooldown_until = 0.0
            self._state.infer_hold_for_netsuite_listing = False
            self._state.infer_rps = 0.0
            self._state.infer_has_masked_snapshot = False
            self._state.infer_last_input_available = False
            self._state.infer_secondary_preview = ""
            self._state.infer_tertiary_preview = ""
            self._state.infer_primary_project_json = ""
            self._state.infer_secondary_project_json = ""
            self._state.infer_tertiary_project_json = ""
            self._state.infer_primary_project_url = ""
            self._state.infer_secondary_project_url = ""
            self._state.infer_tertiary_project_url = ""
            self._aux_sec_busy = False
            self._aux_ter_busy = False
            self._resolved_flow_input.clear()
            self._resolved_flow_url.clear()
            self._flow_class_map.clear()
            self._ui_logs.clear()
            return WorkerState(**self._state.__dict__)

    def snapshot(self) -> WorkerState:
        with self._lock:
            self._refresh_infer_rps_locked()
            return WorkerState(**self._state.__dict__)

    def latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def latest_raw_jpeg(self) -> Optional[bytes]:
        """Último frame RTSP codificado sin overlay (para MJPEG crudo)."""
        with self._lock:
            return self._latest_raw_jpeg

    def latest_masked_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._last_masked_jpeg

    def latest_infer_input_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._last_infer_input_jpeg

    def latest_infer_panel_jpeg(self) -> Optional[bytes]:
        """JPEG del último envío; si la respuesta ya se aplicó con máscaras, devuelve esa versión."""
        with self._lock:
            if self._last_masked_jpeg is not None:
                return self._last_masked_jpeg
            return self._last_infer_input_jpeg

    def push_client_jpeg(self, jpeg_bytes: bytes) -> Dict[str, Any]:
        """
        Modo video_source=browser: el navegador envía JPEG (getUserMedia + canvas).
        Decodifica con OpenCV y actualiza los mismos buffers que el bucle RTSP/USB.
        """
        max_bytes = 6 * 1024 * 1024
        if not jpeg_bytes or len(jpeg_bytes) < 32:
            return {"ok": False, "error": "cuerpo vacío o demasiado pequeño"}
        if len(jpeg_bytes) > max_bytes:
            return {"ok": False, "error": f"JPEG demasiado grande (máx. {max_bytes // (1024 * 1024)} MB)"}
        with self._lock:
            if not self._state.running:
                return {"ok": False, "error": "worker no está en ejecución"}
            if self._video_source != "browser":
                return {"ok": False, "error": "el worker no está en modo navegador (video_source)"}
            # Backpressure: si ya estamos procesando un JPEG previo, descartamos el nuevo.
            # Esto evita encolar trabajo OpenCV indefinidamente cuando el cliente empuja más rápido.
            target_ms = int(self._state.browser_push_interval_ms or 45)

        if not self._client_push_lock.acquire(blocking=False):
            return {"ok": True, "dropped": True, "reason": "busy"}
        try:
            now0 = time.time()
            min_gap = max(0.005, (max(10, min(500, target_ms)) / 1000.0) * 0.6)
            if now0 - self._last_client_accept_ts < min_gap:
                return {"ok": True, "dropped": True, "reason": "throttle"}

            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                return {"ok": False, "error": "no se pudo decodificar JPEG"}
            h, w = frame.shape[:2]
            ok_raw_buf, jpg_raw_buf = cv2.imencode(
                ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
            )
            infer = self._infer_cfg
            display = frame
            if (
                infer
                and infer.enabled
                and self._mask_layers
                and self._mask_layers_wh == (w, h)
            ):
                display = mask_inference.apply_mask_layers(
                    frame, self._mask_layers, self._mask_layer_colors
                )
            ok_jpg, jpg = cv2.imencode(".jpg", display, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            now = time.time()
            with self._lock:
                self._client_frame_ts.append(now)
                span = max(now - self._client_frame_ts[0], 1e-6) if self._client_frame_ts else 1.0
                fps_push = min(len(self._client_frame_ts) / span, 120.0)
                self._state.frames_read += 1
                self._state.width = w
                self._state.height = h
                self._state.fps = float(fps_push)
                self._state.last_error = ""
                self._state.updated_at = now
                if ok_jpg:
                    self._latest_jpeg = jpg.tobytes()
                if ok_raw_buf:
                    self._latest_raw_jpeg = jpg_raw_buf.tobytes()
                if infer and infer.enabled:
                    self._infer_latest_frame = frame.copy()
                self._last_client_accept_ts = now
            return {"ok": True, "width": w, "height": h}
        finally:
            self._client_push_lock.release()

    def _infer_once(self, frame_bgr: Any, jpeg: bytes, cfg: InferenceStartConfig) -> None:
        assert self._infer_token
        with self._lock:
            self._last_infer_input_jpeg = bytes(jpeg)
            self._state.infer_last_input_available = True
            self._last_masked_jpeg = None
            self._state.infer_has_masked_snapshot = False
            self._infer_unique_label_items = None
        try:
            flow = (cfg.flow_url or "").strip()
            primary_gate_ok = False
            if flow:
                sec = (cfg.flow_url_secondary or "").strip() if cfg.flow_url_secondary else ""
                ter = (cfg.flow_url_tertiary or "").strip() if cfg.flow_url_tertiary else ""
                is_unique = getattr(cfg, "infer_project_layout", "") == "unique"

                flow_url, class_map = self._resolve_flow_runtime("primary", flow, cfg, self._infer_token)
                self._append_ui_log("v2: flujo principal (sync)")
                if is_unique:
                    self._append_ui_log("unique: una sola inferencia (sections label / barcode / ocr)")
                short_p = flow_url[:56] + ("…" if len(flow_url) > 56 else "")
                self._append_ui_log(f"primary: POST Flow-Url {short_p}")
                if _env_truthy("IPCAM_INFER_LOG_REQUEST"):
                    bu = (cfg.base_url or "").rstrip("/")
                    self._append_ui_log(
                        f"infer request: POST {bu}/v2/sol_server/inference | "
                        f"Flow-Url={flow_url} | multipart files=frame.jpg image/jpeg bytes={len(jpeg)} "
                        f"verify_ssl={cfg.verify_ssl}"
                    )
                out = solomon_client.infer_workflow_v2(
                    cfg.base_url,
                    self._infer_token,
                    jpeg,
                    flow_url,
                    verify_ssl=cfg.verify_ssl,
                )
                if isinstance(out, dict):
                    out = enrich_inference_with_class_names(out, class_map)
                if not class_map:
                    self._append_ui_log("primary: class map vacío (name caerá en id)")
                self._append_ui_log("primary: OK")

                raw_items: List[Any] = []
                label_sec: List[Dict[str, Any]] = []
                barcode_sec: List[Dict[str, Any]] = []
                ocr_sec: List[Dict[str, Any]] = []
                if isinstance(out, dict):
                    raw_items, _ = mask_inference.extract_v2_detection_items(out)
                if raw_items:
                    if is_unique:
                        primary_gate_ok, label_sec, barcode_sec, ocr_sec = _primary_gate_and_sections_unique(
                            raw_items
                        )
                    else:
                        for item in raw_items:
                            if not isinstance(item, dict):
                                continue
                            class_ids = item.get("class_ids")
                            class_field = item.get("class")
                            has_class_ids = isinstance(class_ids, list) and len(class_ids) > 0
                            has_class_field = isinstance(class_field, list) and len(class_field) > 0
                            if has_class_ids or has_class_field:
                                primary_gate_ok = True
                                break

                if primary_gate_ok:
                    jpeg_aux = bytes(jpeg)
                    if is_unique:
                        new_cob, new_upc = _cob_upc_from_unique_sections(ocr_sec, barcode_sec)
                        prod_line: Optional[str] = None
                        upc_line: Optional[str] = None
                        with self._lock:
                            if self._state.running:
                                self._state.infer_secondary_preview = _unique_section_preview_json(ocr_sec)
                                self._state.infer_tertiary_preview = _unique_section_preview_json(barcode_sec)
                                old_cob = self._state.infer_extracted_cob
                                old_upc = self._state.infer_extracted_upc
                                self._state.infer_extracted_cob = new_cob
                                self._state.infer_extracted_upc = new_upc
                                if new_cob != old_cob:
                                    prod_line = (
                                        f'infer producto (unique/ocr): "{_clip_infer_log_value(new_cob)}"'
                                        if new_cob
                                        else "infer producto (unique/ocr): (vacío)"
                                    )
                                if new_upc != old_upc:
                                    upc_line = (
                                        f'infer UPC (unique/barcode): "{_clip_infer_log_value(new_upc)}"'
                                        if new_upc
                                        else "infer UPC (unique/barcode): (vacío)"
                                    )
                                self._state.updated_at = time.time()
                        if prod_line:
                            self._append_ui_log(prod_line)
                        if upc_line:
                            self._append_ui_log(upc_line)
                    else:
                        if sec:
                            self._spawn_aux_infer_if_free("secondary", sec, jpeg_aux, cfg)
                        if ter:
                            self._spawn_aux_infer_if_free("tertiary", ter, jpeg_aux, cfg)
                else:
                    omit_msg = "Omitido: primario sin resultados/clases."
                    had_prod_upc = False
                    with self._lock:
                        old_cob = self._state.infer_extracted_cob
                        old_upc = self._state.infer_extracted_upc
                        had_prod_upc = bool(
                            (old_cob or "").strip() or (old_upc or "").strip()
                        )
                        if sec:
                            self._state.infer_secondary_preview = omit_msg
                        if ter:
                            self._state.infer_tertiary_preview = omit_msg
                        if is_unique:
                            self._state.infer_secondary_preview = omit_msg
                            self._state.infer_tertiary_preview = omit_msg
                        self._state.infer_extracted_cob = ""
                        self._state.infer_extracted_upc = ""
                        self._state.updated_at = time.time()
                    if had_prod_upc:
                        self._append_ui_log(
                            "infer producto/upc: limpiados (primario sin clases en detección)"
                        )
                self._infer_unique_label_items = (
                    list(label_sec) if (is_unique and label_sec) else None
                )
            else:
                had_prod_upc = False
                with self._lock:
                    old_cob2 = self._state.infer_extracted_cob
                    old_upc2 = self._state.infer_extracted_upc
                    had_prod_upc = bool(
                        (old_cob2 or "").strip() or (old_upc2 or "").strip()
                    )
                    self._state.infer_secondary_preview = ""
                    self._state.infer_tertiary_preview = ""
                    self._state.infer_primary_project_json = ""
                    self._state.infer_secondary_project_json = ""
                    self._state.infer_tertiary_project_json = ""
                    self._state.infer_primary_project_url = ""
                    self._state.infer_secondary_project_url = ""
                    self._state.infer_tertiary_project_url = ""
                    self._state.infer_extracted_cob = ""
                    self._state.infer_extracted_upc = ""
                    self._state.infer_primary_gate_ok = False
                if had_prod_upc:
                    self._append_ui_log(
                        "infer producto/upc: limpiados (sin flow_url principal en perfil)"
                    )
                if _env_truthy("IPCAM_INFER_LOG_REQUEST"):
                    bu = (cfg.base_url or "").rstrip("/")
                    self._append_ui_log(
                        f"infer request: POST {bu}/sol_server/inference/single | "
                        f"Model-Id={cfg.model_id!r} Tool-Name={cfg.tool_name!r} Return-Data={cfg.return_data} | "
                        f"multipart files=frame.jpg image/jpeg bytes={len(jpeg)} verify_ssl={cfg.verify_ssl}"
                    )
                out = solomon_client.infer_single_jpeg(
                    cfg.base_url,
                    self._infer_token,
                    jpeg,
                    model_id=cfg.model_id,
                    tool_name=cfg.tool_name,
                    return_data=cfg.return_data,
                    verify_ssl=cfg.verify_ssl,
                )

            preview = ""
            mask_hint = ""
            if isinstance(out, dict):
                redacted = mask_inference.redact_for_preview(out, **_infer_redact_preview_kwargs())
                preview = json.dumps(redacted, ensure_ascii=False, indent=2)
                preview = preview[: _infer_result_preview_max_chars()]
                # Lista de detecciones: data[] u otras formas (ver extract_v2_detection_items).
                if frame_bgr is not None:
                    raw_items, path_hint = mask_inference.extract_v2_detection_items(out)
                    if not raw_items:
                        mask_hint = (path_hint or "Sin detecciones en JSON")[:500]
                        if path_hint.startswith("data es []"):
                            self._mask_layers = []
                            self._mask_layer_colors = None
                            self._mask_layers_wh = None
                            self._last_masked_jpeg = None
                    else:
                        if not out.get("result"):
                            log.warning(
                                "Inferencia: result=%s pero hay %s ítems; overlay solo ROI",
                                out.get("result"),
                                len(raw_items),
                            )
                        layers: List[MaskLayer] = []
                        try:
                            items_for_layers = raw_items
                            if self._infer_unique_label_items:
                                items_for_layers = self._infer_unique_label_items
                            layers, roi_hint = mask_inference.decode_v2_roi_layers(items_for_layers)
                            parts = [p for p in (path_hint, roi_hint) if p]
                            mask_hint = " | ".join(parts)[:500]
                            if layers:
                                self._mask_layers = layers
                                self._mask_layer_colors = (
                                    _random_overlay_bgr_palette(len(layers))
                                    if cfg.overlay_random_colors
                                    else None
                                )
                                self._mask_layers_wh = (
                                    int(frame_bgr.shape[1]),
                                    int(frame_bgr.shape[0]),
                                )
                                vis = mask_inference.apply_mask_layers(
                                    frame_bgr, layers, self._mask_layer_colors
                                )
                                ok_vis, buf = cv2.imencode(
                                    ".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88]
                                )
                                if ok_vis:
                                    self._last_masked_jpeg = buf.tobytes()
                                log.info(
                                    "Overlay ROI | %s capa(s) | %s",
                                    len(layers),
                                    (mask_hint[:160] + "…") if len(mask_hint) > 160 else mask_hint,
                                )
                        except Exception as exc:  # noqa: BLE001
                            layers = []
                            mask_hint = (path_hint + " | overlay ROI error: " + str(exc))[:500]
                            log.exception("Fallo overlay ROI: %s", exc)
                        if not layers:
                            # No hubo rois válidos: limpiar overlay para no dejar la última posición pintada.
                            self._mask_layers = []
                            self._mask_layer_colors = None
                            self._mask_layers_wh = None
                            self._last_masked_jpeg = None
            else:
                preview = f"<binario {len(out)} bytes>"

            with self._lock:
                self._state.infer_calls += 1
                self._state.infer_last_at = time.time()
                self._infer_ts_window.append(self._state.infer_last_at)
                self._refresh_infer_rps_locked()
                self._state.infer_last_error = ""
                self._state.infer_last_result_preview = preview
                self._state.infer_last_mask_hint = mask_hint[:500]
                self._state.infer_primary_has_items = bool(
                    isinstance(out, dict)
                    and isinstance(out.get("data"), list)
                    and len(out.get("data")) > 0
                )
                self._state.infer_primary_gate_ok = bool(primary_gate_ok if flow else False)
                self._state.infer_has_masked_snapshot = self._last_masked_jpeg is not None
                self._state.updated_at = time.time()
        except Exception as exc:  # noqa: BLE001
            log.warning("Inferencia error: %s", exc)
            self._append_ui_log(f"infer: fallo {exc}")
            with self._lock:
                self._state.infer_calls += 1
                self._state.infer_last_at = time.time()
                self._infer_ts_window.append(self._state.infer_last_at)
                self._refresh_infer_rps_locked()
                self._state.infer_last_error = str(exc)[:2000]
                self._state.infer_last_result_preview = ""
                self._state.infer_last_mask_hint = ""
                self._state.infer_primary_has_items = False
                self._state.infer_primary_gate_ok = False
                self._state.infer_has_masked_snapshot = self._last_masked_jpeg is not None
                self._state.updated_at = time.time()

    def _infer_loop(self, inference: InferenceStartConfig) -> None:
        """POST secuencial en segundo plano; no bloquea lectura RTSP ni MJPEG."""
        assert inference.enabled
        while not self._stop_event.is_set():
            if not self._infer_token:
                time.sleep(0.05)
                continue
            with self._lock:
                fr = self._infer_latest_frame
                jpg = self._latest_raw_jpeg
                if fr is None or jpg is None:
                    fr_copy = None
                else:
                    # Copia bajo lock: evita que RTSP reescriba el buffer de OpenCV antes del copy.
                    fr_copy = fr.copy()
            if fr_copy is None:
                time.sleep(0.002)
                continue
            with self._lock:
                cd_until = self._infer_cooldown_until
                hold_ns = self._state.infer_hold_for_netsuite_listing
            now = time.time()
            if now < cd_until:
                time.sleep(min(0.05, cd_until - now))
                continue
            if hold_ns:
                time.sleep(0.05)
                continue
            self._infer_once(fr_copy, jpg, inference)

    def _run_browser_capture_loop(self, inference: Optional[InferenceStartConfig]) -> None:
        """Sin VideoCapture: los frames llegan por push_client_jpeg desde el navegador."""
        if not inference or not inference.enabled:
            self._mask_layers = []
            self._mask_layer_colors = None
            self._mask_layers_wh = None
        while not self._stop_event.is_set():
            time.sleep(0.08)

    def _run(
        self,
        rtsp_url: str,
        inference: Optional[InferenceStartConfig],
        video_source: str,
        usb_camera_index: int,
        barcode_camera_index: int,
    ) -> None:
        if video_source == "browser":
            self._run_browser_capture_loop(inference)
            return
        cap, opened_as = _open_video_capture(
            rtsp_url, video_source, usb_camera_index, barcode_camera_index
        )
        if not cap.isOpened():
            try:
                cap.release()
            except Exception:  # noqa: BLE001
                pass
            with self._lock:
                kind = "RTSP" if video_source == "rtsp" else "USB (webcam / escáner UVC)"
                self._state.last_error = f"No se pudo abrir vídeo ({kind}): {opened_as}"
                self._state.running = False
                self._state.updated_at = time.time()
            return

        if video_source in ("webcam", "barcode_scanner"):
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:  # noqa: BLE001
                pass

        if not inference or not inference.enabled:
            self._mask_layers = []
            self._mask_layer_colors = None
            self._mask_layers_wh = None

        t0 = time.time()
        count = 0

        usb_low_latency = video_source in ("webcam", "barcode_scanner")
        read_fail_streak = 0
        next_rtsp_reopen_at = 0.0
        rtsp_reopen_backoff_sec = 1.0

        while not self._stop_event.is_set():
            if usb_low_latency:
                for _ in range(2):
                    if not cap.grab():
                        break
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    ok, frame = cap.read()
            else:
                ok, frame = cap.read()
            now = time.time()
            if not ok or frame is None:
                read_fail_streak += 1
                with self._lock:
                    self._state.last_error = "Fallo al leer frame de la fuente de vídeo"
                    self._state.updated_at = now
                # RTSP suele quedarse "congelado" tras reinicios de cámara/NVR:
                # reabrimos el socket automáticamente tras una racha de fallos.
                if (
                    video_source == "rtsp"
                    and read_fail_streak >= 15
                    and now >= next_rtsp_reopen_at
                ):
                    try:
                        cap.release()
                    except Exception:  # noqa: BLE001
                        pass
                    cap2, opened_as2 = _open_video_capture(
                        rtsp_url, video_source, usb_camera_index, barcode_camera_index
                    )
                    if cap2.isOpened():
                        cap = cap2
                        read_fail_streak = 0
                        rtsp_reopen_backoff_sec = 1.0
                        with self._lock:
                            self._state.last_error = ""
                            self._state.updated_at = time.time()
                        self._append_ui_log(f"RTSP reconectado: {opened_as2}")
                    else:
                        try:
                            cap2.release()
                        except Exception:  # noqa: BLE001
                            pass
                        next_rtsp_reopen_at = now + rtsp_reopen_backoff_sec
                        rtsp_reopen_backoff_sec = min(rtsp_reopen_backoff_sec * 1.8, 10.0)
                        self._append_ui_log(
                            f"RTSP sin señal; reintento en {rtsp_reopen_backoff_sec:.1f}s"
                        )
                time.sleep(0.2)
                continue
            read_fail_streak = 0

            h, w = frame.shape[:2]
            ok_raw_buf, jpg_raw_buf = cv2.imencode(
                ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
            )
            display = frame
            if (
                inference
                and inference.enabled
                and self._mask_layers
                and self._mask_layers_wh == (w, h)
            ):
                display = mask_inference.apply_mask_layers(
                    frame, self._mask_layers, self._mask_layer_colors
                )
            ok_jpg, jpg = cv2.imencode(".jpg", display, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            count += 1
            elapsed = max(now - t0, 1e-6)

            with self._lock:
                self._state.frames_read += 1
                self._state.width = w
                self._state.height = h
                self._state.fps = count / elapsed
                self._state.last_error = ""
                self._state.updated_at = now
                if ok_jpg:
                    self._latest_jpeg = jpg.tobytes()
                if ok_raw_buf:
                    self._latest_raw_jpeg = jpg_raw_buf.tobytes()
                if inference and inference.enabled:
                    self._infer_latest_frame = frame

            time.sleep(0.001)

        cap.release()
