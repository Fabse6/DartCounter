"""Kamera-Quellen: MJPEG-Stream vom Raspberry Pi (Standard, siehe ../pi), Pi Camera direkt
(Picamera2), USB-Webcam (V4L2) oder die Kamera eines Handys/Browsers, die Bilder per HTTP schickt."""

from __future__ import annotations

import os
import threading
import time
import urllib.request

import cv2
import numpy as np


class CameraError(RuntimeError):
    pass


class PiCamera:
    name = "Pi Camera (Picamera2)"

    def __init__(self, width, height):
        try:
            from picamera2 import Picamera2
        except Exception as exc:  # nicht installiert oder kein Pi
            raise CameraError(f"Picamera2 nicht verfügbar: {exc}")
        try:
            self.cam = Picamera2()
            config = self.cam.create_video_configuration(main={"size": (width, height), "format": "RGB888"})
            self.cam.configure(config)
            self.cam.start()
        except Exception as exc:
            raise CameraError(f"Pi-Kamera konnte nicht gestartet werden: {exc}")

    def read(self):
        try:
            # "RGB888" liefert bei Picamera2 die Bytes in BGR-Reihenfolge, passt also für OpenCV
            return self.cam.capture_array("main")
        except Exception as exc:
            raise CameraError(f"Pi-Kamera liefert kein Bild: {exc}")

    def close(self):
        try:
            self.cam.stop()
            self.cam.close()
        except Exception:
            pass


class UsbCamera:
    name = "USB-Webcam"

    def __init__(self, device, width, height):
        if not os.path.exists(f"/dev/video{int(device)}"):
            raise CameraError(f"USB-Kamera /dev/video{device} nicht gefunden.")
        self.cap = cv2.VideoCapture(int(device), cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(int(device))
        if not self.cap.isOpened():
            raise CameraError(f"USB-Kamera /dev/video{device} nicht gefunden.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, _ = self.cap.read()
        if not ok:
            self.cap.release()
            raise CameraError(f"USB-Kamera /dev/video{device} liefert kein Bild.")
        self.name = f"USB-Webcam /dev/video{device}"

    def read(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise CameraError("USB-Kamera liefert kein Bild.")
        return frame

    def close(self):
        self.cap.release()


class StreamCamera:
    """Liest den MJPEG-Strom des Raspberry Pi (pi/camera_stream.py) in einem eigenen Thread.

    Es wird immer nur das neueste Bild behalten: Rechnet die Auswertung einmal länger,
    stauen sich keine alten Bilder an (kein Nachlaufen).
    """

    name = "Raspberry-Pi-Kamera (Stream)"

    def __init__(self, url: str, wait: float = 6.0):
        self.url = url
        self.frames = BrowserFrames()
        self.error = None
        self.running = True
        self._response = None
        self.seq = 0
        self.thread = threading.Thread(target=self._reader, name="mjpeg", daemon=True)
        self.thread.start()
        if self.frames.wait_newer(0, wait) is None:
            self.close()
            raise CameraError(f"Kein Bild vom Raspberry Pi ({url}): {self.error or 'Zeitüberschreitung'}. "
                              "Läuft dort der Dienst dartcam-stream?")
        self.name = f"Raspberry-Pi-Kamera ({url.split('/')[2]})"

    def _reader(self):
        while self.running:
            try:
                self._response = urllib.request.urlopen(self.url, timeout=5)
                stream = self._response
                while self.running:
                    # Teil-Kopf lesen: "--FRAME", "Content-Type: ...", "Content-Length: N", Leerzeile
                    length = None
                    while True:
                        line = stream.readline()
                        if not line:
                            raise ConnectionError("Stream beendet")
                        line = line.strip()
                        if line.lower().startswith(b"content-length:"):
                            length = int(line.split(b":", 1)[1])
                        elif not line and length is not None:
                            break
                    jpeg = stream.read(length)
                    if len(jpeg) != length:
                        raise ConnectionError("Stream abgebrochen")
                    self.error = None
                    self.frames.push(jpeg)  # dekodiert wird erst in read(), nur das neueste Bild
            except Exception as exc:  # Netz weg, Pi neu gestartet ...
                self.error = str(exc)
                time.sleep(1.0)
            finally:
                try:
                    if self._response is not None:
                        self._response.close()
                except Exception:
                    pass

    def read(self):
        result = self.frames.wait_newer(self.seq, 5.0)
        if result is None:
            raise CameraError(f"Raspberry Pi schickt keine Bilder mehr ({self.error or 'Zeitüberschreitung'}).")
        self.seq, jpeg = result
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise CameraError("Bild vom Raspberry Pi ist beschädigt.")
        return frame

    def close(self):
        self.running = False
        try:
            if self._response is not None:
                self._response.close()
        except Exception:
            pass


class BrowserFrames:
    """Letztes Bild, das ein Browser (Seite /dart/camera/handy) geschickt hat."""

    def __init__(self):
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self.received_at = 0.0

    def push(self, frame):
        with self._cond:
            self._frame = frame
            self._seq += 1
            self.received_at = time.time()
            self._cond.notify_all()

    def wait_newer(self, seq: int, timeout: float):
        """(seq, frame) des nächsten Bilds nach `seq`, oder None nach `timeout` Sekunden."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq > seq, timeout)
            if self._seq > seq:
                return self._seq, self._frame
            return None

    @property
    def seq(self):
        return self._seq


BROWSER_FRAMES = BrowserFrames()
BROWSER_HINT = "Warte auf Bilder vom Handy: Seite /dart/camera/handy öffnen (HTTPS, Port 8443)."


class BrowserCamera:
    name = "Handy-/Browser-Kamera"

    def __init__(self, frames: BrowserFrames = BROWSER_FRAMES, wait: float = 5.0):
        self.frames = frames
        self.wait = wait
        # Ein frisches Bild (jünger als 2 s) sofort verwenden, sonst auf das nächste warten
        self.seq = frames.seq - 1 if time.time() - frames.received_at < 2.0 else frames.seq
        if frames.wait_newer(self.seq, wait) is None:
            raise CameraError(BROWSER_HINT)

    def read(self):
        result = self.frames.wait_newer(self.seq, self.wait)
        if result is None:
            raise CameraError("Das Handy schickt keine Bilder mehr. " + BROWSER_HINT)
        self.seq, frame = result
        return frame

    def close(self):
        pass


def open_camera(source: str, usb_device: int, width: int, height: int, stream_url: str = ""):
    if source == "browser":
        return BrowserCamera()
    errors = []
    if source in ("stream", "auto") and stream_url:
        try:
            return StreamCamera(stream_url)
        except CameraError as exc:
            errors.append(str(exc))
            if source == "stream":
                # Handy als Ersatz, falls es gerade Bilder schickt
                try:
                    return BrowserCamera(wait=1.0)
                except CameraError:
                    raise CameraError(str(exc))
    if source in ("auto", "picamera"):
        try:
            return PiCamera(width, height)
        except CameraError as exc:
            errors.append(str(exc))
            if source == "picamera":
                raise
    if source in ("auto", "usb"):
        try:
            return UsbCamera(usb_device, width, height)
        except CameraError as exc:
            errors.append(str(exc))
    if source == "auto":
        # Keine Kamera am Pi: Handy-Kamera als Ersatz, falls das Handy gerade Bilder schickt
        try:
            return BrowserCamera(wait=2.0)
        except CameraError:
            errors.append("Kein Handy verbunden")
    raise CameraError("Keine Kamera gefunden. " + " | ".join(errors))
