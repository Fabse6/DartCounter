"""Kamera-Dienst: liest Bilder, erkennt Pfeile und meldet sie an die Dart-App.

Läuft in der PC-App (app.py startet ihn per start() im Hintergrund) und lauscht nur
lokal (Standard 127.0.0.1:8001). Die Dart-App reicht die Endpunkte an die Oberfläche durch.
Die Bilder kommen als MJPEG-Strom vom Raspberry Pi (pi/camera_stream.py).

Endpunkte:
  GET  /status                 Zustand der Kamera und der letzten Erkennung
  GET  /snapshot.jpg?overlay=1 aktuelles Bild, optional mit Feldgrenzen
  GET  /debug.jpg              letzte Auswertung (Kontur + Spitze)
  GET  /score?x=..&y=..        welches Feld liegt an Bildpunkt x/y (Kalibriertest)
  GET  /config                 Einstellungen + Feldbeschreibungen
  POST /config                 {"key": value, ...}
  POST /calibration            {"points": [[x,y] x4], "refine": true} Reihenfolge 20, 6, 3, 11;
                               refine = automatisch am Bild feinjustieren
  POST /calibration/refine     gespeicherte Kalibrierung am aktuellen Bild feinjustieren
  POST /reset                  Referenzbild zurücksetzen (Scheibe gilt als leer)
  POST /frame                  JPEG-Bild vom Browser/Handy (Ersatz, wenn der Pi keine Bilder schickt)
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
import urllib.request
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from . import autocal, geometry
from .camera import BROWSER_FRAMES, CameraError, open_camera
from .config import Config
from .detector import DartDetector, draw_board_overlay
from .tipnet import TipNet

CAMERA_KEYS = {"usb_device", "width", "height", "stream_url"}
MAX_FRAME_BYTES = 8 * 1024 * 1024
HEARTBEAT_SECONDS = 5
# Aufzeichnung der letzten Würfe (leer = aus)
_record_env = os.getenv("DARTCAM_RECORD_DIR", str(Path(__file__).with_name("records")))
RECORD_DIR = Path(_record_env) if _record_env else None
RECORD_KEEP = 60
AUTO_REFINE_DELAY = 2.0          # Sekunden nach dem Takeout
AUTO_REFINE_MAX_SHIFT_MM = 35.0  # größere Sprünge nur per Hand
ROTATE_CODES = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


class CameraService:
    def __init__(self, config: Config):
        self.config = config
        self.lock = threading.RLock()
        self.tipnet = TipNet()
        if self.tipnet.available:
            print(f"[dartcam] TipNet geladen: {self.tipnet.path.name}")
        else:
            print(f"[dartcam] TipNet nicht aktiv ({self.tipnet.error})")
        self.detector = DartDetector(config.values, tipnet=self._tipnet_if_enabled())
        self.camera = None
        self.camera_error = "Kamera wird gestartet …"
        self.calibration_warning = None
        self.latest_frame = None
        self.reopen_camera = False
        self.events = queue.Queue(maxsize=100)
        self.running = True
        self.measured_fps = 0.0
        self._refine_due = time.time() + 20.0  # einmal kurz nach dem Start
        self._refining = False
        self.last_auto_refine = None
        self._apply_calibration()

    # ----------------------------------------------------------- Kalibrierung

    def _apply_calibration(self, frame_shape=None):
        points = self.config.get("calibration_points")
        self.calibration_warning = None
        if not points:
            self.detector.set_homography(None)
            return
        size = self.config.get("calibration_size")
        if frame_shape is not None and size and (size[0], size[1]) != (frame_shape[1], frame_shape[0]):
            self.calibration_warning = (
                f"Kalibrierung wurde bei {size[0]}x{size[1]} gemacht, Kamera liefert "
                f"{frame_shape[1]}x{frame_shape[0]}. Bitte neu kalibrieren."
            )
            self.detector.set_homography(None)
            return
        try:
            self.detector.set_homography(geometry.homography_from_calibration(points))
        except ValueError as exc:
            self.calibration_warning = str(exc)
            self.detector.set_homography(None)

    def calibrate(self, points, refine=True):
        h = geometry.homography_from_calibration(points)  # wirft ValueError bei Unsinn
        with self.lock:
            frame = self.latest_frame
        info = {"refined": False}
        if refine and frame is not None:
            info = self._refine(frame, h)
            if info["refined"]:
                h = info.pop("h")
                points = autocal.calibration_points_from_h(h)
            info.pop("h", None)
        with self.lock:
            size = None
            if frame is not None:
                size = [int(frame.shape[1]), int(frame.shape[0])]
            self.config.update({"calibration_points": points, "calibration_size": size})
            self.detector.set_homography(h)
            self.calibration_warning = None
            self.detector.reset()
        return info

    def refine_calibration(self):
        """Gespeicherte Kalibrierung am aktuellen Bild nachjustieren (z. B. Handy leicht verrutscht)."""
        points = self.config.get("calibration_points")
        if not points:
            raise ValueError("Noch nicht kalibriert – erst die 4 Punkte setzen.")
        with self.lock:
            if self.latest_frame is None:
                raise ValueError("Noch kein Kamerabild.")
        info = self.calibrate(points, refine=True)
        if not info.get("refined"):
            raise ValueError(info.get("reason") or "Feinjustierung nicht möglich.")
        return info

    @staticmethod
    def _refine(frame, h):
        try:
            result = autocal.refine_homography(frame, h)
        except Exception as exc:  # Feinjustierung ist nur ein Extra
            print(f"[dartcam] Feinjustierung fehlgeschlagen: {exc}")
            return {"refined": False, "reason": str(exc)}
        print(f"[dartcam] Feinjustierung: {result['score_before']} -> {result['score']}, "
              f"{result['shift_mm']} mm, ok={result['ok']} {result['reason'] or ''}")
        return {"refined": bool(result["ok"]), "h": result["h"], "score": result["score"],
                "score_before": result["score_before"], "shift_mm": result["shift_mm"],
                "reason": result["reason"]}

    # ------------------------------------------------------------ Schleifen

    def capture_loop(self):
        last_frame_shape = None
        while self.running:
            if self.camera is None or self.reopen_camera:
                self._close_camera()
                self.reopen_camera = False
                try:
                    cfg = self.config.values
                    self.camera = open_camera(cfg["camera_source"], cfg["usb_device"], cfg["width"], cfg["height"],
                                              cfg.get("stream_url", ""))
                    self.camera_error = None
                    print(f"[dartcam] Kamera geöffnet: {self.camera.name}")
                except CameraError as exc:
                    if self.camera_error != str(exc):
                        print(f"[dartcam] {exc}")
                    self.camera_error = str(exc)
                    if self.config.get("camera_source") != "browser":  # Browser wartet schon selbst
                        time.sleep(5)
                    continue

            started = time.time()
            try:
                frame = self.camera.read()
            except CameraError as exc:
                print(f"[dartcam] {exc}")
                self.camera_error = str(exc)
                self._close_camera()
                time.sleep(2)
                continue

            rotation = int(self.config.get("rotation"))
            if rotation:
                frame = cv2.rotate(frame, ROTATE_CODES[rotation])

            with self.lock:
                self.latest_frame = frame
                if frame.shape != last_frame_shape:
                    last_frame_shape = frame.shape
                    self._apply_calibration(frame.shape)
                events = self.detector.process(frame)
                if self.detector.homography_tracked:
                    self.detector.homography_tracked = False
                    self._save_tracked_calibration(frame.shape)
                for event in events:
                    print(f"[dartcam] Ereignis: {event.get('type')} {event.get('label', '')}")
                    self._queue_event(event)
                if any(e.get("type") == "dart" for e in events):
                    self._record()
                if any(e.get("type") == "takeout" for e in events):
                    self._refine_due = time.time() + AUTO_REFINE_DELAY
                self._maybe_auto_refine(frame)

            elapsed = time.time() - started
            target = 1.0 / max(1, int(self.config.get("fps")))
            time.sleep(max(0.0, target - elapsed))
            total = time.time() - started
            self.measured_fps = round(0.8 * self.measured_fps + 0.2 * (1.0 / max(total, 1e-3)), 1)

    def _maybe_auto_refine(self, frame):
        """Nach dem Pfeileziehen (Scheibe leer, ruhig) die Kalibrierung im Hintergrund nachführen.

        Das Handy rutscht beim Spielen langsam ab (gemessen: einige mm in wenigen Minuten).
        Aufgerufen mit gehaltenem Lock.
        """
        if (self._refine_due is None or time.time() < self._refine_due or self._refining
                or self.config.get("auto_refine") != "an" or not self.config.get("calibration_points")):
            return
        if self.detector.darts_in_board or self.detector.moving or self.detector.h is None:
            if self.detector.darts_in_board:
                self._refine_due = None  # schon wieder geworfen, nächster Takeout
            return
        self._refine_due = None
        self._refining = True
        threading.Thread(target=self._auto_refine, args=(frame.copy(), self.detector.h.copy()),
                         name="auto-refine", daemon=True).start()

    def _save_tracked_calibration(self, frame_shape):
        """Vom Detektor nachgeführte Kalibrierung speichern (Kamera ist etwas verrutscht)."""
        points = autocal.calibration_points_from_h(self.detector.h)
        self.config.update({"calibration_points": points,
                            "calibration_size": [int(frame_shape[1]), int(frame_shape[0])]})

    def _auto_refine(self, frame, h):
        try:
            result = autocal.refine_homography(frame, h)
            info = {"time": time.time(), "ok": bool(result["ok"]), "score": result["score"],
                    "score_before": result["score_before"], "shift_mm": result["shift_mm"],
                    "reason": result["reason"]}
            if result["ok"] and result["shift_mm"] > AUTO_REFINE_MAX_SHIFT_MM:
                info.update(ok=False, reason=f"Verschiebung {result['shift_mm']} mm zu groß")
            with self.lock:
                # Inzwischen geworfen? Dann verwerfen, Referenzbild passt nicht mehr.
                if info["ok"] and self.detector.darts_in_board == 0:
                    # Inzwischen nachgeführte Kamerabewegung auf das Ergebnis übertragen
                    new_h = result["h"] @ np.linalg.inv(h) @ self.detector.h
                    points = autocal.calibration_points_from_h(new_h)
                    self.config.update({"calibration_points": points,
                                        "calibration_size": [int(frame.shape[1]), int(frame.shape[0])]})
                    self.detector.set_homography(new_h)
                elif info["ok"]:
                    info.update(ok=False, reason="inzwischen geworfen")
                self.last_auto_refine = info
            print(f"[dartcam] Auto-Nachjustieren: {info['score_before']} -> {info['score']}, "
                  f"{info['shift_mm']} mm, ok={info['ok']} {info['reason'] or ''}")
        except Exception as exc:
            print(f"[dartcam] Auto-Nachjustieren fehlgeschlagen: {exc}")
        finally:
            self._refining = False

    def _record(self):
        """Referenz + Bild jedes Wurfs speichern (die letzten RECORD_KEEP), zum Nachtunen."""
        if not RECORD_DIR:
            return
        reference, frame = self.detector.last_pair or (None, None)
        if reference is None or frame is None:
            return
        try:
            RECORD_DIR.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
            cv2.imwrite(str(RECORD_DIR / f"{stamp}_ref.jpg"), reference, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(RECORD_DIR / f"{stamp}_cur.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            detection = dict(self.detector.last_detection or {})
            detection.pop("contour", None)
            detection["calibration_points"] = self.config.get("calibration_points")
            (RECORD_DIR / f"{stamp}.json").write_text(json.dumps(detection), encoding="utf-8")
            files = sorted(RECORD_DIR.glob("*.json"))
            for old in files[:-RECORD_KEEP]:
                for suffix in (".json", "_ref.jpg", "_cur.jpg"):
                    old.with_name(old.stem + suffix).unlink(missing_ok=True)
        except OSError as exc:
            print(f"[dartcam] Aufzeichnung fehlgeschlagen: {exc}")

    def _close_camera(self):
        if self.camera is not None:
            self.camera.close()
            self.camera = None

    def _queue_event(self, event):
        try:
            self.events.put_nowait(event)
        except queue.Full:
            pass

    def sender_loop(self):
        """Schickt Ereignisse sofort und alle paar Sekunden einen Status an die App."""
        last_heartbeat = 0.0
        while self.running:
            try:
                event = self.events.get(timeout=1.0)
            except queue.Empty:
                event = None
            if event is not None:
                self._post({**event, "status": self.status(brief=True)})
            if time.time() - last_heartbeat >= HEARTBEAT_SECONDS:
                last_heartbeat = time.time()
                self._post({"type": "status", "status": self.status(brief=True)})

    def _post(self, payload):
        url = self.config.get("app_url").rstrip("/") + "/api/camera/event"
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(request, timeout=2).read()
        except Exception:
            pass  # App läuft (noch) nicht, nächster Versuch beim nächsten Ereignis/Heartbeat

    # ------------------------------------------------------------- Zustand

    def status(self, brief=False):
        detection = dict(self.detector.last_detection or {})
        detection.pop("contour", None)
        result = {
            "camera_ok": self.camera is not None and self.camera_error is None,
            "camera_source": self.config.get("camera_source"),
            "camera_name": getattr(self.camera, "name", None),
            "error": self.camera_error,
            "calibrated": self.detector.calibrated,
            "calibration_warning": self.calibration_warning,
            "darts_in_board": self.detector.darts_in_board,
            "auto_refine": self.last_auto_refine,
            "tipnet": "aktiv" if self.detector.tipnet is not None else (self.tipnet.error or "aus"),
        }
        if not brief:
            result["fps"] = self.measured_fps
            result["last_detection"] = detection or None
            result["calibration_points"] = self.config.get("calibration_points")
            if self.latest_frame is not None:
                result["frame_size"] = [int(self.latest_frame.shape[1]), int(self.latest_frame.shape[0])]
        return result

    def update_config(self, changes):
        old_rotation = int(self.config.get("rotation"))
        changed = self.config.update(changes)
        new_rotation = int(self.config.get("rotation"))
        if new_rotation != old_rotation:
            self._rotate_calibration(old_rotation, new_rotation)
        with self.lock:
            self.detector.update_config(self.config.values)
            self.detector.tipnet = self._tipnet_if_enabled()
            if CAMERA_KEYS & changed.keys():
                self.reopen_camera = True
        return changed

    def _tipnet_if_enabled(self):
        if self.config.get("ml_tip") == "an" and self.tipnet.available:
            return self.tipnet
        return None

    def _rotate_calibration(self, old, new):
        """Kalibrierpunkte mitdrehen, damit nach 'Bild drehen' nicht neu kalibriert werden muss."""
        points, size = self.config.get("calibration_points"), self.config.get("calibration_size")
        if not points or not size:
            return
        width, height = size
        for _ in range(((new - old) % 360) // 90):  # je 90° im Uhrzeigersinn
            points = [[height - 1 - y, x] for x, y in points]
            width, height = height, width
        with self.lock:
            self.config.update({"calibration_points": points, "calibration_size": [width, height]})
            self.latest_frame = None
            self.detector.reset()

    def reset(self):
        with self.lock:
            self.detector.reset()

    def push_browser_frame(self, data: bytes):
        """JPEG vom Browser entgegennehmen. Zu große Bilder auf width x height verkleinern."""
        if self.config.get("camera_source") not in ("browser", "auto", "stream"):
            raise ValueError('Kameraquelle erlaubt keine Handy-Bilder (CAMERA_SOURCE in dartcam/config.py).')
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Bild konnte nicht gelesen werden.")
        max_w, max_h = int(self.config.get("width")), int(self.config.get("height"))
        h, w = frame.shape[:2]
        scale = min(max(max_w, max_h) / max(w, h), 1.0)
        if scale < 1.0:
            frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        BROWSER_FRAMES.push(frame)

    def snapshot_jpeg(self, overlay=False):
        with self.lock:
            if self.latest_frame is None:
                return None
            image = self.latest_frame.copy()
            if overlay and self.detector.h_inv is not None:
                draw_board_overlay(image, self.detector.h_inv)
        return _jpeg(image)

    def debug_jpeg(self):
        with self.lock:
            image = self.detector.render_debug()
        return _jpeg(image) if image is not None else None

    def score_at_pixel(self, x, y):
        with self.lock:
            if self.detector.h is None:
                raise ValueError("Noch nicht kalibriert.")
            mm = geometry.apply_homography(self.detector.h, (x, y))
        return {"x_mm": round(float(mm[0]), 1), "y_mm": round(float(mm[1]), 1),
                **geometry.score_from_mm(float(mm[0]), float(mm[1]))}


def _jpeg(image):
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buffer.tobytes() if ok else None


def make_handler(service: CameraService):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # Zugriffe nicht ins Journal schreiben
            pass

        def _send(self, status, body: bytes, content_type="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status, payload):
            self._send(status, json.dumps(payload).encode("utf-8"))

        def _image(self, data):
            if data is None:
                self._json(503, {"detail": service.camera_error or "Noch kein Bild vorhanden."})
            else:
                self._send(200, data, "image/jpeg")

        def _body(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8") or "{}")

        def do_GET(self):
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if url.path == "/status":
                self._json(200, service.status())
            elif url.path == "/config":
                self._json(200, service.config.public())
            elif url.path == "/snapshot.jpg":
                self._image(service.snapshot_jpeg(overlay=query.get("overlay", ["0"])[0] == "1"))
            elif url.path == "/debug.jpg":
                self._image(service.debug_jpeg())
            elif url.path == "/score":
                try:
                    self._json(200, service.score_at_pixel(float(query["x"][0]), float(query["y"][0])))
                except (KeyError, ValueError) as exc:
                    self._json(400, {"detail": str(exc)})
            else:
                self._json(404, {"detail": "Nicht gefunden"})

        def do_POST(self):
            url = urlparse(self.path)
            if url.path == "/frame":
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length <= MAX_FRAME_BYTES:
                    self._json(400, {"detail": "Bild fehlt oder ist zu groß."})
                    return
                try:
                    service.push_browser_frame(self.rfile.read(length))
                    self._json(200, {"status": "ok", "camera_ok": service.camera_error is None})
                except ValueError as exc:
                    self._json(409, {"detail": str(exc)})
                return
            try:
                body = self._body()
                if url.path == "/config":
                    changed = service.update_config(body)
                    self._json(200, {"status": "ok", "changed": changed, **service.config.public()})
                elif url.path == "/calibration":
                    info = service.calibrate(body.get("points"), refine=bool(body.get("refine", True)))
                    self._json(200, {"status": "ok", **info})
                elif url.path == "/calibration/refine":
                    self._json(200, {"status": "ok", **service.refine_calibration()})
                elif url.path == "/reset":
                    service.reset()
                    self._json(200, {"status": "ok"})
                else:
                    self._json(404, {"detail": "Nicht gefunden"})
            except (ValueError, TypeError) as exc:
                self._json(400, {"detail": str(exc)})

    return Handler


def start(host=None, port=None):
    """Erkennung im Hintergrund starten (für die PC-App). Liefert (service, server)."""
    host = host or os.getenv("DARTCAM_HOST", "127.0.0.1")
    port = int(port or os.getenv("DARTCAM_PORT", "8001"))
    service = CameraService(Config())
    threading.Thread(target=service.capture_loop, name="capture", daemon=True).start()
    threading.Thread(target=service.sender_loop, name="sender", daemon=True).start()
    server = ThreadingHTTPServer((host, port), make_handler(service))
    threading.Thread(target=server.serve_forever, name="dartcam-http", daemon=True).start()
    print(f"[dartcam] Erkennung läuft auf http://{host}:{port}")
    return service, server


def main():
    host = os.getenv("DARTCAM_HOST", "127.0.0.1")
    port = int(os.getenv("DARTCAM_PORT", "8001"))
    service = CameraService(Config())
    threading.Thread(target=service.capture_loop, name="capture", daemon=True).start()
    threading.Thread(target=service.sender_loop, name="sender", daemon=True).start()
    server = ThreadingHTTPServer((host, port), make_handler(service))
    print(f"[dartcam] Kamera-Dienst läuft auf http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        service.running = False
        server.server_close()
        service._close_camera()
