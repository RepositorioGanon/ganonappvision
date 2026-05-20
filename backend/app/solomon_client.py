"""
Cliente mínimo para META-aivi / Solomon Inference Server v2 (OpenAPI embebido en inference_server_v2_API.html).

Rutas usadas:
  POST {base}/sol_server/login                 (JSON)
  POST {base}/sol_server/inference/single       (multipart files)
  POST {base}/v2/sol_server/inference           (multipart files + header Flow-Url)
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, Optional, Tuple, Union

import requests

log = logging.getLogger("ipcam.solomon")


def _infer_log_request_env() -> bool:
    return os.environ.get("IPCAM_INFER_LOG_REQUEST", "").strip().lower() in ("1", "true", "yes", "on")


class SolomonAPIError(Exception):
    def __init__(self, message: str, *, status_code: Optional[int] = None, body: Optional[str] = None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


def _join(base: str, path: str) -> str:
    return f"{base.rstrip('/')}/{path.lstrip('/')}"


def login(
    base_url: str,
    *,
    password: str,
    username: Optional[str] = None,
    email: Optional[str] = None,
    verify_ssl: bool = True,
    timeout: float = 15.0,
) -> str:
    url = _join(base_url, "/sol_server/login")
    payload: Dict[str, str] = {"password": password}
    if username:
        payload["username"] = username
    if email:
        payload["email"] = email
    log.info("POST %s (login user=%s email=%s)", url, bool(username), bool(email))
    r = requests.post(url, json=payload, verify=verify_ssl, timeout=timeout)
    if not r.ok:
        raise SolomonAPIError(
            f"Login falló HTTP {r.status_code}",
            status_code=r.status_code,
            body=r.text[:2000],
        )
    data = r.json()
    if not data.get("result"):
        raise SolomonAPIError(
            f"Login rechazado: {data.get('message', data)}",
            status_code=r.status_code,
            body=json.dumps(data)[:2000],
        )
    token = data.get("token")
    if not token:
        raise SolomonAPIError("Respuesta de login sin token", body=json.dumps(data)[:2000])
    return str(token)


def infer_single_jpeg(
    base_url: str,
    token: str,
    jpeg_bytes: bytes,
    *,
    model_id: Optional[str] = None,
    tool_name: Optional[str] = None,
    return_data: bool = True,
    job_id: Optional[str] = None,
    threshold: Optional[str] = None,
    iou_threshold: Optional[str] = None,
    verify_ssl: bool = True,
    timeout: float = 30.0,
) -> Union[Dict[str, Any], bytes]:
    """
    Envía un JPEG como inferencia de imagen única.
    Con Return-Data: true suele responder application/json (InferenceResponse).
    """
    url = _join(base_url, "/sol_server/inference/single")
    headers: Dict[str, str] = {"Authorization": f"Bearer {token}"}
    if return_data:
        headers["Return-Data"] = "true"
    if model_id:
        headers["Model-Id"] = str(model_id)
    if tool_name:
        headers["Tool-Name"] = str(tool_name)
    if job_id:
        headers["Job-Id"] = str(job_id)
    if threshold is not None:
        headers["Threshold"] = str(threshold)
    if iou_threshold is not None:
        headers["Iou-Threshold"] = str(iou_threshold)

    files = {"files": ("frame.jpg", jpeg_bytes, "image/jpeg")}
    log.info("POST %s single (model_id=%s tool=%s bytes=%s)", url, model_id, tool_name, len(jpeg_bytes))
    if _infer_log_request_env():
        log.warning(
            "infer request (single): POST %s | Model-Id=%s Tool-Name=%s Return-Data=%s | "
            "multipart files=frame.jpg image/jpeg bytes=%s verify_ssl=%s",
            url,
            model_id,
            tool_name,
            return_data,
            len(jpeg_bytes),
            verify_ssl,
        )
    r = requests.post(url, headers=headers, files=files, verify=verify_ssl, timeout=timeout)
    if not r.ok:
        raise SolomonAPIError(
            f"Inferencia falló HTTP {r.status_code}",
            status_code=r.status_code,
            body=r.text[:2000],
        )
    ct = (r.headers.get("content-type") or "").lower()
    if "application/json" in ct:
        return r.json()
    return r.content


def infer_workflow_v2(
    base_url: str,
    token: str,
    jpeg_bytes: bytes,
    flow_url: str,
    *,
    verify_ssl: bool = True,
    timeout: float = 60.0,
) -> Union[Dict[str, Any], bytes]:
    """POST /v2/sol_server/inference con header Flow-Url (ej. /test_xxxx)."""
    url = _join(base_url, "/v2/sol_server/inference")
    fu = flow_url.strip()
    if not fu.startswith("/"):
        fu = "/" + fu
    headers: Dict[str, str] = {"Authorization": f"Bearer {token}", "Flow-Url": fu}
    files = {"files": ("frame.jpg", jpeg_bytes, "image/jpeg")}
    log.info("POST %s v2 Flow-Url=%s jpeg=%sB verify_ssl=%s", url, fu, len(jpeg_bytes), verify_ssl)
    if _infer_log_request_env():
        log.warning(
            "infer request (v2): POST %s | Flow-Url=%s | multipart files=frame.jpg image/jpeg bytes=%s verify_ssl=%s",
            url,
            fu,
            len(jpeg_bytes),
            verify_ssl,
        )
    r = requests.post(url, headers=headers, files=files, verify=verify_ssl, timeout=timeout)
    if not r.ok:
        raise SolomonAPIError(
            f"Inferencia v2 falló HTTP {r.status_code}",
            status_code=r.status_code,
            body=r.text[:2000],
        )
    ct = (r.headers.get("content-type") or "").lower()
    if "application/json" in ct:
        data = r.json()
        log.info(
            "v2 resp result=%s message=%s data_items=%s",
            data.get("result"),
            (data.get("message") or "")[:120],
            len(data.get("data") or []) if isinstance(data.get("data"), list) else "n/a",
        )
        return data
    log.info("v2 resp content-type=%s len=%s", ct, len(r.content))
    return r.content


def get_server_version(
    base_url: str,
    token: str,
    *,
    verify_ssl: bool = True,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """GET /sol_server/version — licencia nativa Solomon (max_connections, tools, etc.)."""
    url = _join(base_url, "/sol_server/version")
    headers: Dict[str, str] = {"Authorization": f"Bearer {token}"}
    log.info("GET %s (version/license)", url)
    r = requests.get(url, headers=headers, verify=verify_ssl, timeout=timeout)
    if not r.ok:
        raise SolomonAPIError(
            f"version falló HTTP {r.status_code}",
            status_code=r.status_code,
            body=r.text[:2000],
        )
    return r.json()


def get_devices(
    base_url: str,
    token: str,
    *,
    verify_ssl: bool = True,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """GET /sol_server/device — dispositivos registrados en Solomon."""
    url = _join(base_url, "/sol_server/device")
    headers: Dict[str, str] = {"Authorization": f"Bearer {token}"}
    log.info("GET %s (devices)", url)
    r = requests.get(url, headers=headers, verify=verify_ssl, timeout=timeout)
    if not r.ok:
        raise SolomonAPIError(
            f"device falló HTTP {r.status_code}",
            status_code=r.status_code,
            body=r.text[:2000],
        )
    return r.json()


def resolve_flow_and_class_map_from_project(
    base_url: str,
    token: str,
    project_id: str,
    *,
    verify_ssl: bool = True,
    timeout: float = 20.0,
) -> Tuple[Optional[str], Dict[Any, str], str]:
    """
    Resuelve flow_url y mapa class_id->name desde:
      GET /v3/sol_server/project/{project_id}
    """
    pid = str(project_id).strip()
    if not pid:
        return None, {}, ""
    url = _join(base_url, f"/v3/sol_server/project/{pid}")
    headers: Dict[str, str] = {
        "Authorization": f"Bearer {token}",
        "User-Agent": "Mozilla/5.0",
    }
    log.info("GET %s (project_id=%s)", url, pid)
    r = requests.get(url, headers=headers, verify=verify_ssl, timeout=timeout)
    if not r.ok:
        raise SolomonAPIError(
            f"Proyecto {pid} falló HTTP {r.status_code}",
            status_code=r.status_code,
            body=r.text[:2000],
        )
    payload = r.json()
    raw_preview = json.dumps(payload, ensure_ascii=False)[:3000]
    data = payload.get("data") if isinstance(payload, dict) else None
    project_rule = data.get("project_rule") if isinstance(data, dict) else None
    if not isinstance(project_rule, dict) or not project_rule:
        return None, {}, raw_preview
    # En algunos proyectos hay más de un estado en project_rule; tomamos:
    # - flow_url: el primero válido
    # - class_map: unión de todos los class_name disponibles
    flow_url: Optional[str] = None
    class_map: Dict[Any, str] = {}
    for state in project_rule.values():
        if not isinstance(state, dict):
            continue
        if flow_url is None:
            fu = state.get("flow_url")
            if fu is not None and str(fu).strip():
                flow_url = str(fu).strip()
        client = state.get("client")
        config = client.get("config") if isinstance(client, dict) else None
        class_name_arr = config.get("class_name") if isinstance(config, dict) else None
        if not isinstance(class_name_arr, list):
            continue
        for item in class_name_arr:
            if not isinstance(item, dict):
                continue
            cid = item.get("class_id")
            if cid is None:
                continue
            name = item.get("name")
            final_name = str(name) if name is not None else str(cid)
            # Guardamos con ambas llaves (int y str) para evitar mismatch de tipo.
            class_map[cid] = final_name
            class_map[str(cid)] = final_name

    return flow_url, class_map, raw_preview
