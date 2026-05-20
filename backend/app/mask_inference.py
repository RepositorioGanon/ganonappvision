"""
Decodificación de `masks` devuelto por META-aivi v2 y overlay sobre frame BGR.

El campo `masks` en JSON suele llegar como string (bytes en codepoints 0-255).
`masks_shape_list` describe [altura, anchura] del mapa (coincide con el ROI).
"""

from __future__ import annotations

import base64
import binascii
import logging
import re
import zlib
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

log = logging.getLogger("ipcam.mask")

# (x1, y1, x2, y2, máscara uint8 th×tw alineada al ROI)
MaskLayer = Tuple[int, int, int, int, np.ndarray]


def masks_field_to_bytes(masks: Any) -> bytes:
    if masks is None:
        return b""
    if isinstance(masks, (bytes, bytearray)):
        return bytes(masks)
    if isinstance(masks, str):
        s = masks.strip()
        # A veces el servidor manda base64 ASCII en JSON.
        if len(s) >= 32 and re.fullmatch(r"[A-Za-z0-9+/=\s]+", s):
            try:
                dec = base64.b64decode(s, validate=False)
                if len(dec) >= 16:
                    return dec
            except (binascii.Error, ValueError):
                pass
        return masks.encode("latin-1")
    if isinstance(masks, list):
        try:
            return bytes(int(x) & 0xFF for x in masks)
        except (TypeError, ValueError):
            return str(masks).encode("utf-8", errors="replace")
    return str(masks).encode("utf-8", errors="replace")


def _try_decode_dense(raw: bytes, h: int, w: int) -> Optional[np.ndarray]:
    n = h * w
    # META-aivi suele mandar H×W bytes; a veces vienen bytes de relleno al final (p. ej. 21002 vs 137*153=20961).
    if len(raw) >= n:
        chunk = raw[:n]
        try:
            return np.frombuffer(chunk, dtype=np.uint8).copy().reshape(h, w)
        except ValueError:
            pass
    if len(raw) >= n * 4:
        chunk = raw[: n * 4]
        arr = np.frombuffer(chunk, dtype=np.float32).reshape(h, w)
        m = (arr > 0.5).astype(np.uint8) * 255
        if m.max() == 0 and arr.max() > 0:
            m = ((arr - arr.min()) / (arr.max() - arr.min() + 1e-6) * 255).astype(np.uint8)
        return m
    if n % 8 == 0 and len(raw) >= n // 8:
        chunk = raw[: n // 8]
        bits = np.unpackbits(np.frombuffer(chunk, dtype=np.uint8), bitorder="big")
        bits = bits[:n].reshape(h, w)
        return (bits * 255).astype(np.uint8)
    return None


def try_decode_mask(raw: bytes, h: int, w: int) -> Optional[np.ndarray]:
    if h <= 0 or w <= 0 or not raw:
        return None
    m = _try_decode_dense(raw, h, w)
    if m is not None:
        return m
    if raw.startswith(b"\x78\x9c") or raw.startswith(b"\x78\x01") or raw.startswith(b"\x78\xda"):
        try:
            dec = zlib.decompress(raw)
            log.info("masks: zlib decompress %s -> %s bytes", len(raw), len(dec))
            return try_decode_mask(dec, h, w)
        except zlib.error as exc:
            log.warning("masks: zlib fallo: %s", exc)
    try:
        dec = base64.b64decode(raw, validate=False)
        if dec and len(dec) != len(raw):
            log.info("masks: probando base64 %s -> %s bytes", len(raw), len(dec))
            return try_decode_mask(dec, h, w)
    except Exception:  # noqa: BLE001
        pass
    log.warning(
        "masks: no decode; esperado ~%s bytes (HxW=%sx%s), got %s, head_hex=%s",
        h * w,
        h,
        w,
        len(raw),
        raw[:24].hex(),
    )
    return None


def _parse_shape(entry: Any) -> Optional[Tuple[int, int]]:
    if entry is None:
        return None
    if isinstance(entry, (list, tuple)) and len(entry) >= 2:
        return int(entry[0]), int(entry[1])
    return None


def _first_roi_list(det: Dict[str, Any]) -> Optional[List[Any]]:
    """Acepta rois [[x1,y1,x2,y2]] o roi [x1,y1,x2,y2] plano."""
    r = det.get("rois") or det.get("roi") or det.get("ROIS") or det.get("bbox_xyxy")
    if r is None:
        return None
    if isinstance(r, list) and len(r) >= 4 and not isinstance(r[0], (list, tuple, dict)):
        return [r[:4]]
    if isinstance(r, list) and r and isinstance(r[0], (list, tuple)):
        return r
    return None


def extract_v2_detection_items(out: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str]:
    """
    Obtiene la lista de dicts con detecciones/máscaras desde distintas formas de JSON.
    Devuelve (items, mensaje vacío o diagnóstico si no hubo lista usable).
    """
    data = out.get("data")
    if isinstance(data, list):
        items = [x for x in data if isinstance(x, dict)]
        if not data:
            return [], "data es [] (sin detecciones en esta respuesta)"
        if not items:
            return [], f"data tiene {len(data)} elementos pero ninguno es objeto {{}} (revisa formato API)"
        return items, ""
    if isinstance(data, dict):
        for key in ("detections", "items", "results", "objects", "regions", "outputs"):
            inner = data.get(key)
            if isinstance(inner, list):
                items = [x for x in inner if isinstance(x, dict)]
                if items:
                    return items, f"origen: data['{key}'] ({len(items)} ítems)"
    for alt in ("results", "detections", "predictions", "items", "output", "outputs"):
        v = out.get(alt)
        if isinstance(v, list) and v:
            items = [x for x in v if isinstance(x, dict)]
            if items:
                return items, f"origen: raíz['{alt}'] ({len(items)} ítems)"
    keys = ", ".join(sorted(str(k) for k in out.keys())[:24])
    return [], f"No hay lista de detecciones reconocida (claves: {keys})"


def _blend_mask_roi(
    out: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    m: np.ndarray,
    bgr: Tuple[float, float, float] = (0.0, 255.0, 0.0),
) -> None:
    roi = out[y1:y2, x1:x2]
    if roi.shape[:2] != m.shape[:2]:
        return
    # Igual que mask-logic.js (charCodeAt === 1): el servidor manda bytes 0/1, no 0..255.
    mask_bin = (m > 0).astype(np.float32)
    color = np.array(bgr, dtype=np.float32)
    a = 0.42
    roi_f = roi.astype(np.float32)
    for c in range(3):
        roi_f[:, :, c] = roi_f[:, :, c] * (1.0 - a * mask_bin) + color[c] * (a * mask_bin)
    out[y1:y2, x1:x2] = np.clip(roi_f, 0, 255).astype(np.uint8)


def decode_v2_mask_layers(data: List[Dict[str, Any]]) -> Tuple[List[MaskLayer], str]:
    """
    Decodifica `data[]` de inferencia v2 en capas reutilizables (copias de máscara).
    Sirve para pintar el mismo overlay en cada frame RTSP hasta la próxima inferencia.
    """
    layers: List[MaskLayer] = []
    hints: List[str] = []
    for idx, det in enumerate(data):
        rois = _first_roi_list(det)
        if not rois or len(rois[0]) < 4:
            hints.append(f"#{idx} sin roi/rois")
            continue
        x1, y1, x2, y2 = (
            int(rois[0][0]),
            int(rois[0][1]),
            int(rois[0][2]),
            int(rois[0][3]),
        )
        shapes = det.get("masks_shape_list") or det.get("mask_shape_list") or det.get("masks_shape") or []
        if isinstance(shapes, (list, tuple)) and len(shapes) >= 2 and not isinstance(shapes[0], (list, tuple)):
            shp = _parse_shape(shapes)
        else:
            shp = _parse_shape(shapes[0] if shapes else None)
        if not shp:
            hints.append(f"#{idx} sin masks_shape_list")
            continue
        mh, mw = shp
        raw = masks_field_to_bytes(det.get("masks"))
        m = try_decode_mask(raw, mh, mw)
        if m is None and mh > 0 and mw > 0 and mh != mw:
            m = try_decode_mask(raw, mw, mh)
            if m is not None:
                mh, mw = mw, mh
                hints.append(f"#{idx} shape interpretado como WxH ({mw}x{mh})")
        if m is None:
            hints.append(f"#{idx} mask decode fail len={len(raw)} shape={mh}x{mw}")
            continue
        tw, th = x2 - x1, y2 - y1
        if tw <= 0 or th <= 0:
            hints.append(f"#{idx} roi invalido")
            continue
        if (m.shape[1], m.shape[0]) != (tw, th):
            m = cv2.resize(m, (tw, th), interpolation=cv2.INTER_NEAREST)
        layers.append((x1, y1, x2, y2, m.copy()))
        hints.append(f"#{idx} ok roi=({x1},{y1})-({x2},{y2}) mask={mw}x{mh} raw={len(raw)}B")
    return layers, "; ".join(hints) if hints else "sin detecciones"


def decode_v2_roi_layers(data: List[Dict[str, Any]]) -> Tuple[List[MaskLayer], str]:
    """
    Fallback: genera capas usando solo ROI cuando no se pudo decodificar `masks`.
    La máscara de cada ROI es un bloque lleno (menos preciso, pero útil).
    """
    layers: List[MaskLayer] = []
    hints: List[str] = []
    for idx, det in enumerate(data):
        rois = _first_roi_list(det)
        if not rois:
            hints.append(f"#{idx} sin roi/rois")
            continue
        for i, roi_coords in enumerate(rois):
            if not isinstance(roi_coords, (list, tuple)) or len(roi_coords) < 4:
                hints.append(f"#{idx}-{i} roi coords invalid")
                continue
            x1, y1, x2, y2 = (
                int(roi_coords[0]),
                int(roi_coords[1]),
                int(roi_coords[2]),
                int(roi_coords[3]),
            )
            tw, th = x2 - x1, y2 - y1
            if tw <= 0 or th <= 0:
                hints.append(f"#{idx}-{i} roi invalido")
                continue
            m = np.full((th, tw), 255, dtype=np.uint8)
            layers.append((x1, y1, x2, y2, m))
            hints.append(f"#{idx}-{i} roi-only ({x1},{y1})-({x2},{y2})")
    return layers, "; ".join(hints) if hints else "sin rois"


def apply_mask_layers(
    bgr: np.ndarray,
    layers: List[MaskLayer],
    layer_colors: Optional[List[Tuple[float, float, float]]] = None,
) -> np.ndarray:
    """Pinta capas decodificadas sobre una copia de `bgr` (vídeo en vivo)."""
    out = bgr.copy()
    H, W = bgr.shape[:2]
    default_bgr: Tuple[float, float, float] = (0.0, 255.0, 0.0)
    for li, layer in enumerate(layers):
        x1, y1, x2, y2, m = layer
        if x1 >= W or y1 >= H or x2 <= 0 or y2 <= 0 or x2 <= x1 or y2 <= y1:
            continue
        x1c, y1c = max(0, x1), max(0, y1)
        x2c, y2c = min(W, x2), min(H, y2)
        if x2c <= x1c or y2c <= y1c:
            continue
        if x1c != x1 or y1c != y1 or x2c != x2 or y2c != y2:
            mx1, my1 = x1c - x1, y1c - y1
            mx2, my2 = mx1 + (x2c - x1c), my1 + (y2c - y1c)
            mc = m[my1:my2, mx1:mx2]
        else:
            mc = m
        bgr_c = default_bgr
        if layer_colors is not None and li < len(layer_colors):
            bgr_c = layer_colors[li]
        _blend_mask_roi(out, x1c, y1c, x2c, y2c, mc, bgr=bgr_c)
    return out


def overlay_v2_data_on_frame(bgr: np.ndarray, data: List[Dict[str, Any]]) -> Tuple[np.ndarray, str]:
    """
    Pinta cada máscara en su ROI (verde semitransparente).
    Devuelve (frame_anotado, mensaje de diagnóstico corto).
    """
    layers, hint = decode_v2_mask_layers(data)
    return apply_mask_layers(bgr, layers), hint


def redact_for_preview(obj: Any, max_str: int = 120, *, max_items: int = 50) -> Any:
    """Quita blobs binarios del JSON para mostrar en UI / logs."""
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if k == "masks":
                b = masks_field_to_bytes(v)
                out[k] = f"<binary {len(b)} bytes, preview head={b[:8].hex()}>"
            else:
                out[k] = redact_for_preview(v, max_str, max_items=max_items)
        return out
    if isinstance(obj, list):
        cap = max(1, int(max_items))
        return [redact_for_preview(x, max_str, max_items=max_items) for x in obj[:cap]]
    if isinstance(obj, str) and len(obj) > max_str:
        return obj[:max_str] + "…"
    return obj
