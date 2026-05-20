# IPCAM 2.0 - MVP RTSP + OpenCV + MediaMTX

Este MVP te deja validar de entrada:

- Conectividad `RTSP` con `MediaMTX`
- Lectura de frames con `OpenCV`
- API de control del worker (`start/stop/status`) con `FastAPI`

## 1) Levantar MediaMTX

```bash
docker compose up -d
```

MediaMTX queda escuchando en:

- `rtsp://localhost:8554/<path>`
- `http://localhost:8888` (HLS)

## 2) Levantar backend FastAPI

### HTTP (rápido; la webcam del navegador suele estar bloqueada salvo localhost)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 3000 --reload
```

### HTTPS (desarrollo, autofirmado — para `getUserMedia` desde otro equipo en la red)

Genera `backend/certs/dev.pem` / `dev.key` si no existen y arranca Uvicorn con TLS en el puerto **3000** (o el que pongas en `PORT`). Uvicorn usa `--host 0.0.0.0`, así que **acepta conexiones desde otras PCs en la LAN**.

```bash
cd backend
source .venv/bin/activate   # o crea el venv como arriba
chmod +x run_https.sh
./run_https.sh
```

**Desde otra PC en la misma red:** en el navegador de esa PC entra por **`https://IP_DEL_SERVIDOR:3000`** (la IP del equipo donde ejecutas `run_https.sh`, no la de la laptop cliente). Si el firewall del servidor bloquea el puerto, abre **TCP 3000** (o el `PORT` que uses).

La primera vez, el script intenta **detectar la IP LAN del servidor** y meterla en el certificado (menos avisos del navegador). Si falla o cambias de red:

```bash
rm -f certs/dev.pem certs/dev.key
TLS_SAN_IP=192.168.1.42 ./run_https.sh
```

(`TLS_SAN_IP` es siempre la IP **del servidor** vista desde la LAN.)

- `AUTO_TLS_SAN=0` — no autodetectar IP al crear el cert.
- `PORT=3443`, `RELOAD=0` — sin `--reload`.

El navegador marcará el certificado como no confiable: en desarrollo, acepta la excepción.

## 3) Probar endpoints

### Estado

```bash
curl http://localhost:3000/worker/status
```

### Arrancar worker con stream RTSP

```bash
curl -X POST http://localhost:3000/worker/start \
  -H "Content-Type: application/json" \
  -d '{
    "rtsp_url": "rtsp://localhost:8554/cam",
    "inference_port": "http://localhost:9000/infer"
  }'
```

### Detener worker

```bash
curl -X POST http://localhost:3000/worker/stop
```

## 4) Cómo publicar un stream de prueba

Si quieres meter un video local a MediaMTX como fuente RTSP:

```bash
ffmpeg -re -stream_loop -1 -i /ruta/video.mp4 \
  -c copy -f rtsp rtsp://localhost:8554/cam
```

Luego el worker puede conectarse a `rtsp://localhost:8554/cam`.

## Siguiente paso recomendado

Integrar llamada real al servicio de inferencia dentro de `backend/app/worker.py` (en el placeholder), enviando JPEG/base64 o frame binario y recibiendo cajas/labels/confianza para overlay.
