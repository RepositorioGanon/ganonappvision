#!/usr/bin/env bash
# Arranca FastAPI con HTTPS (certificado autofirmado para desarrollo).
# Uso:
#   ./run_https.sh
#   TLS_SAN_IP=192.168.1.42 ./run_https.sh   # IP del SERVIDOR (donde corre este script), la misma que pones en la otra PC
#   AUTO_TLS_SAN=0 ./run_https.sh            # no intentar detectar IP LAN al crear el cert
#   PORT=3443 RELOAD=0 ./run_https.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PORT="${PORT:-3000}"
mkdir -p "$ROOT/certs"
KEY="$ROOT/certs/dev.key"
PEM="$ROOT/certs/dev.pem"

# IP típica por la que otras PCs llegan al servidor (no la IP del cliente).
_detect_lan_ip() {
  local ip=""
  if command -v ip >/dev/null 2>&1; then
    ip=$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{ for (i = 1; i <= NF; i++) if ($i == "src") { print $(i + 1); exit } }' || true)
  fi
  if [[ -z "$ip" ]]; then
    ip=$(hostname -I 2>/dev/null | awk '{ print $1 }' || true)
  fi
  if [[ "$ip" == 127.* ]]; then
    ip=""
  fi
  printf '%s' "$ip"
}

if [[ ! -f "$KEY" || ! -f "$PEM" ]]; then
  echo "[ipcam] Generando certificado TLS autofirmado (solo desarrollo)…"
  if [[ -z "${TLS_SAN_IP:-}" && "${AUTO_TLS_SAN:-1}" != "0" ]]; then
    DET=$(_detect_lan_ip)
    if [[ -n "$DET" ]]; then
      TLS_SAN_IP="$DET"
      echo "[ipcam] Incluyendo en el cert la IP LAN de ESTE equipo (servidor): ${TLS_SAN_IP}"
      echo "[ipcam] En la otra PC abre: https://${TLS_SAN_IP}:${PORT} (abre el puerto ${PORT}/tcp en el firewall si hace falta)."
    else
      echo "[ipcam] No se detectó IP LAN; puedes forzar: TLS_SAN_IP=192.168.x.x ./run_https.sh"
    fi
  fi
  SAN="DNS:localhost,IP:127.0.0.1"
  if [[ -n "${TLS_SAN_IP:-}" ]]; then
    SAN="${SAN},IP:${TLS_SAN_IP}"
  fi
  openssl req -x509 -newkey rsa:2048 -sha256 -days 825 -nodes \
    -keyout "$KEY" -out "$PEM" \
    -subj "/CN=ipcam-dev/O=ipcam-local" \
    -addext "subjectAltName=${SAN}"
  echo "[ipcam] Listo: $PEM"
  echo "[ipcam] El navegador avisará de certificado no confiable: en dev, acepta la excepción."
fi

if [[ -x "$ROOT/.venv/bin/uvicorn" ]]; then
  UV=("$ROOT/.venv/bin/uvicorn")
elif command -v uvicorn >/dev/null 2>&1; then
  UV=(uvicorn)
else
  UV=(python3 -m uvicorn)
fi
EXTRA=()
[[ "${RELOAD:-1}" == "1" ]] && EXTRA+=(--reload)
exec "${UV[@]}" app.main:app --host 0.0.0.0 --port "$PORT" \
  --ssl-keyfile "$KEY" --ssl-certfile "$PEM" "${EXTRA[@]}" "$@"
