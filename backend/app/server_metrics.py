"""Métricas del host: CPU, RAM (psutil o /proc en Linux), GPU NVIDIA (nvidia-smi)."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger("ipcam.metrics")

_cache: Dict[str, Any] = {}
_cache_ts: float = 0.0
_CACHE_SEC = 2.0


def _linux_meminfo_percent() -> Tuple[float, float, float]:
    """RAM % y MB usados / totales desde /proc/meminfo (valores en kiB)."""
    mem: Dict[str, int] = {}
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                key = parts[0][:-1]
                try:
                    mem[key] = int(parts[1])
                except ValueError:
                    continue
    total_kb = float(mem.get("MemTotal", 0))
    if total_kb <= 0:
        return 0.0, 0.0, 0.0
    avail_kb = float(mem.get("MemAvailable", mem.get("MemFree", 0)))
    used_kb = max(0.0, total_kb - avail_kb)
    pct = (used_kb / total_kb) * 100.0
    return pct, used_kb / 1024.0, total_kb / 1024.0


def _linux_cpu_jiffies() -> Tuple[int, int]:
    """(idle, total) jiffies de la línea agregada ``cpu`` en /proc/stat."""
    with open("/proc/stat", encoding="utf-8") as f:
        line = f.readline()
    parts = line.split()
    if not parts or parts[0] != "cpu" or len(parts) < 5:
        return 0, 0
    total = 0
    for x in parts[1:]:
        try:
            total += int(x)
        except ValueError:
            continue
    try:
        idle = int(parts[4])
    except (ValueError, IndexError):
        idle = 0
    return idle, total


def _linux_cpu_percent(interval: float = 0.1) -> float:
    idle1, total1 = _linux_cpu_jiffies()
    time.sleep(interval)
    idle2, total2 = _linux_cpu_jiffies()
    dt = total2 - total1
    didle = idle2 - idle1
    if dt <= 0:
        return 0.0
    usage = (1.0 - (didle / dt)) * 100.0
    return max(0.0, min(100.0, usage))


def _parse_nvidia_csv_line(line: str) -> Optional[List[str]]:
    s = line.strip()
    if not s:
        return None
    parts: List[str] = []
    for raw in s.split(","):
        t = raw.strip().replace("%", "").replace("MiB", "").replace("MB", "").strip()
        if t.upper() in ("N/A", "[N/A]"):
            parts.append("")
        else:
            parts.append(t)
    return parts if parts else None


def _nvidia_gpu_stats() -> Dict[str, Optional[float]]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"gpu_percent": None, "gpu_vram_percent": None}
    try:
        out = subprocess.run(
            [
                smi,
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.5,
        )
        if out.returncode != 0 or not (out.stdout or "").strip():
            return {"gpu_percent": None, "gpu_vram_percent": None}
        line = out.stdout.strip().splitlines()[0]
        parts = _parse_nvidia_csv_line(line)
        if not parts or len(parts) < 3:
            return {"gpu_percent": None, "gpu_vram_percent": None}
        try:
            gpu_u = float(parts[0]) if parts[0] else None
        except ValueError:
            gpu_u = None
        try:
            mem_used = float(parts[1]) if parts[1] else None
            mem_total = float(parts[2]) if parts[2] else None
            if mem_used is None or mem_total is None or mem_total <= 0:
                vram_pct = None
            else:
                vram_pct = (mem_used / mem_total) * 100.0
        except (ValueError, TypeError, ZeroDivisionError):
            vram_pct = None
        return {"gpu_percent": gpu_u, "gpu_vram_percent": vram_pct}
    except (subprocess.SubprocessError, FileNotFoundError, ValueError, OSError, IndexError):
        return {"gpu_percent": None, "gpu_vram_percent": None}


def get_server_metrics() -> Dict[str, Any]:
    """CPU %, RAM %, GPU % (NVIDIA); cache corto. Funciona sin psutil en Linux vía /proc."""
    global _cache, _cache_ts
    now = time.time()
    if now - _cache_ts < _CACHE_SEC and _cache:
        return dict(_cache)

    cpu_p: Optional[float] = None
    ram_pct: Optional[float] = None
    used_mb: Optional[float] = None
    total_mb: Optional[float] = None
    source = "none"
    err_note: Optional[str] = None

    try:
        import psutil

        vm = psutil.virtual_memory()
        cpu_p = float(psutil.cpu_percent(interval=0.12))
        ram_pct = float(vm.percent)
        used_mb = round(vm.used / (1024 * 1024), 0)
        total_mb = round(vm.total / (1024 * 1024), 0)
        source = "psutil"
    except ImportError:
        err_note = "psutil_no_instalado"
    except Exception as exc:  # noqa: BLE001
        log.warning("psutil métricas: %s", exc)
        err_note = "psutil_error"

    use_proc = os.path.isfile("/proc/meminfo") and os.path.isfile("/proc/stat")
    if (cpu_p is None or ram_pct is None) and use_proc:
        try:
            if ram_pct is None:
                rp, um, tm = _linux_meminfo_percent()
                ram_pct = rp
                used_mb = round(um, 0)
                total_mb = round(tm, 0)
            if cpu_p is None:
                cpu_p = _linux_cpu_percent(0.1)
            source = "proc" if source == "none" else source + "+proc"
        except Exception as exc:  # noqa: BLE001
            log.warning("métricas /proc: %s", exc)
            if err_note is None:
                err_note = "proc_error"

    gpu_d = _nvidia_gpu_stats()

    ok = cpu_p is not None and ram_pct is not None
    payload: Dict[str, Any] = {
        "ok": ok,
        "source": source if ok else (err_note or "unavailable"),
        "error": None if ok else (err_note or "metrics_unavailable"),
        "cpu_percent": round(cpu_p, 1) if cpu_p is not None else None,
        "ram_percent": round(ram_pct, 1) if ram_pct is not None else None,
        "ram_used_mb": used_mb,
        "ram_total_mb": total_mb,
        "gpu_percent": round(gpu_d["gpu_percent"], 1) if gpu_d["gpu_percent"] is not None else None,
        "gpu_vram_percent": round(gpu_d["gpu_vram_percent"], 1)
        if gpu_d["gpu_vram_percent"] is not None
        else None,
        "ts": now,
    }

    _cache = payload
    _cache_ts = now
    return dict(payload)
