"""Kamera-Stream für den DartCounter (läuft auf dem Raspberry Pi).

Der Pi nimmt nur noch auf und schickt das Bild als MJPEG ins Netz. Erkennung,
Spiel und Oberfläche laufen auf dem PC (siehe ../pc).

    python3 camera_stream.py            # Port 8090

Endpunkte:
  GET /stream.mjpg   laufender MJPEG-Strom (multipart/x-mixed-replace)
  GET /snapshot.jpg  letztes Einzelbild
  GET /status        JSON: Kamera, Auflösung, Bilder pro Sekunde, Clients
  GET /              kleine Vorschauseite

Einstellungen per Umgebungsvariable (siehe dartcam-stream.service):
  STREAM_PORT=8090  STREAM_WIDTH=1280  STREAM_HEIGHT=720  STREAM_FPS=15  STREAM_QUALITY=85
"""

from __future__ import annotations

import io
import json
import os
import signal
import threading
import time
from http import server
from socketserver import ThreadingMixIn

PORT = int(os.getenv("STREAM_PORT", "8090"))
WIDTH = int(os.getenv("STREAM_WIDTH", "1280"))
HEIGHT = int(os.getenv("STREAM_HEIGHT", "720"))
FPS = float(os.getenv("STREAM_FPS", "15"))
QUALITY = int(os.getenv("STREAM_QUALITY", "85"))
BOUNDARY = "FRAME"

INDEX_HTML = """<!doctype html><html lang="de"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Dart-Kamera</title>
<style>body{margin:0;background:#0f1115;color:#e8eaf0;font-family:system-ui,sans-serif;text-align:center}
img{max-width:100%;height:auto;border-radius:12px;margin-top:12px}p{color:#9aa3b2}</style></head>
<body><h2>Dart-Kamera (Raspberry Pi)</h2><img src="/stream.mjpg" alt="Kamerabild">
<p>Die Auswertung läuft auf dem PC (DartCounter).</p></body></html>"""


class FrameBuffer(io.BufferedIOBase):
    """Nimmt fertige JPEGs vom Encoder an und verteilt sie an alle Clients."""

    def __init__(self):
        self.frame = None
        self.count = 0
        self.condition = threading.Condition()
        self._times = []

    def write(self, buf):
        with self.condition:
            self.frame = bytes(buf)
            self.count += 1
            now = time.time()
            self._times = [t for t in self._times if now - t < 2.0] + [now]
            self.condition.notify_all()
        return len(buf)

    @property
    def fps(self):
        times = self._times
        if len(times) < 2:
            return 0.0
        return round((len(times) - 1) / max(times[-1] - times[0], 1e-3), 1)

    def wait_next(self, last_count, timeout=5.0):
        with self.condition:
            self.condition.wait_for(lambda: self.count != last_count, timeout)
            return self.count, self.frame


class Camera:
    """Picamera2 mit Hardware-MJPEG-Encoder (fällt auf Software-JPEG zurück)."""

    def __init__(self, output: FrameBuffer):
        from picamera2 import Picamera2
        from picamera2.outputs import FileOutput

        self.picam = Picamera2()
        config = self.picam.create_video_configuration(
            main={"size": (WIDTH, HEIGHT)},
            controls={"FrameRate": FPS},
            buffer_count=4,
        )
        self.picam.configure(config)
        try:
            from picamera2.encoders import MJPEGEncoder
            self.encoder = MJPEGEncoder(bitrate=int(WIDTH * HEIGHT * FPS * 0.6))
            self.encoder_name = "MJPEG (Hardware)"
        except Exception:  # pragma: no cover - ältere picamera2
            from picamera2.encoders import JpegEncoder
            self.encoder = JpegEncoder(q=QUALITY)
            self.encoder_name = "JPEG (Software)"
        self.picam.start_recording(self.encoder, FileOutput(output))
        props = self.picam.camera_properties
        self.model = props.get("Model", "unbekannt")

    def close(self):
        try:
            self.picam.stop_recording()
            self.picam.close()
        except Exception:
            pass


class StreamingServer(ThreadingMixIn, server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def make_handler(buffer: FrameBuffer, info: dict, clients: dict):
    class Handler(server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # ruhig bleiben, das journal nicht fluten
            pass

        def _send(self, code, body: bytes, content_type: str):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send(200, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/status":
                status = {**info, "fps": buffer.fps, "frames": buffer.count,
                          "clients": clients["n"], "ok": buffer.frame is not None}
                self._send(200, json.dumps(status).encode("utf-8"), "application/json")
            elif path == "/snapshot.jpg":
                _, frame = buffer.wait_next(-1 if buffer.frame is None else buffer.count - 1, 5.0)
                if frame is None:
                    self._send(503, b"Kamera liefert kein Bild", "text/plain; charset=utf-8")
                else:
                    self._send(200, frame, "image/jpeg")
            elif path == "/stream.mjpg":
                self._stream()
            else:
                self._send(404, b"nicht gefunden", "text/plain; charset=utf-8")

        def _stream(self):
            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
            self.end_headers()
            clients["n"] += 1
            count = buffer.count
            try:
                while True:
                    count, frame = buffer.wait_next(count, 5.0)
                    if frame is None:
                        continue
                    self.wfile.write(f"--{BOUNDARY}\r\n".encode())
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode())
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                pass
            finally:
                clients["n"] -= 1

    return Handler


def main():
    buffer = FrameBuffer()
    camera = None
    while camera is None:
        try:
            camera = Camera(buffer)
        except Exception as exc:
            print(f"[stream] Kamera nicht verfügbar ({exc}), neuer Versuch in 10 s", flush=True)
            time.sleep(10)
    info = {"camera": camera.model, "encoder": camera.encoder_name,
            "width": WIDTH, "height": HEIGHT, "target_fps": FPS}
    clients = {"n": 0}
    httpd = StreamingServer(("0.0.0.0", PORT), make_handler(buffer, info, clients))
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=httpd.shutdown).start())
    print(f"[stream] {camera.model} {WIDTH}x{HEIGHT} @ {FPS:g} fps, {camera.encoder_name}, "
          f"http://0.0.0.0:{PORT}/stream.mjpg", flush=True)
    try:
        httpd.serve_forever()
    finally:
        camera.close()
        httpd.server_close()


if __name__ == "__main__":
    main()
