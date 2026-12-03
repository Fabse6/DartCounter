"""Konfiguration des Kamera-Dienstes (JSON-Datei, über die Web-UI änderbar)."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

CONFIG_PATH = Path(os.getenv("DARTCAM_CONFIG", Path(__file__).with_name("config.json")))

# ======================================================================
#  KAMERA UMSCHALTEN
#  "stream"   = Kamera am Raspberry Pi, der nur den MJPEG-Strom schickt (pi/camera_stream.py).
#               Adresse: Einstellung "Stream-Adresse" (stream_url). Standard.
#  "browser"  = Kamera des Handys/Tablets: auf dem Gerät die Seite
#               https://<pc>:8443/dart/camera/handy öffnen, sie schickt die Bilder.
#  "auto"     = erst Stream, dann Kamera direkt an diesem Rechner (Pi-Kamera, USB-Webcam),
#               zuletzt das Handy (falls verbunden)
#  "picamera" / "usb" = nur diese Kamera
#  (Die Umgebungsvariable DARTCAM_SOURCE überschreibt diesen Wert.)
# ======================================================================
CAMERA_SOURCE = "stream"
CAMERA_SOURCES = ("stream", "browser", "auto", "picamera", "usb")

CAMERA_SIDES = ("auto", "top", "bottom", "left", "right", "bottom-left", "bottom-right", "top-left", "top-right")
ROTATIONS = ("0", "90", "180", "270")

# key: (Standardwert, Beschreibung für die UI)
FIELDS = [
    {"key": "stream_url", "default": "http://raspberrypi:8090/stream.mjpg", "type": "str",
     "label": "Stream-Adresse (Raspberry Pi)", "help": "MJPEG-Strom der Kamera am Pi, z. B. "
                                                       "http://192.168.2.212:8090/stream.mjpg"},
    {"key": "usb_device", "default": 0, "type": "int", "min": 0, "max": 9,
     "label": "USB-Gerät", "help": "Nummer von /dev/videoN für USB-Webcams."},
    {"key": "width", "default": 1280, "type": "int", "min": 320, "max": 4056,
     "label": "Breite (px)", "help": "Nach Änderung bitte neu kalibrieren."},
    {"key": "height", "default": 720, "type": "int", "min": 240, "max": 3040,
     "label": "Höhe (px)", "help": "Nach Änderung bitte neu kalibrieren."},
    {"key": "fps", "default": 10, "type": "int", "min": 1, "max": 30,
     "label": "Bilder pro Sekunde", "help": "Wie oft ein Bild ausgewertet wird."},
    {"key": "rotation", "default": "0", "type": "select", "options": list(ROTATIONS),
     "label": "Bild drehen (Grad)", "help": "Dreht das Kamerabild im Uhrzeigersinn, z. B. 180, wenn das Handy "
                                            "kopfüber über der Scheibe hängt. Die Kalibrierung wird mitgedreht."},
    {"key": "camera_side", "default": "auto", "type": "select", "options": list(CAMERA_SIDES),
     "label": "CAMERA_SIDE", "help": "auto = Kameraposition wird aus der Kalibrierung berechnet (empfohlen, "
                                     "auch für eine Kamera schräg von oben). Sonst: wo die Kamera von vorne "
                                     "gesehen hängt, z. B. top = über der Scheibe."},
    {"key": "blur_kernel", "default": 5, "type": "int", "min": 1, "max": 31,
     "label": "Weichzeichner (ungerade)", "help": "Glättet Rauschen vor dem Differenzbild."},
    {"key": "diff_threshold", "default": 30, "type": "int", "min": 1, "max": 255,
     "label": "Differenz-Schwelle", "help": "Ab welcher Helligkeitsänderung ein Pixel als verändert gilt."},
    {"key": "motion_pixels", "default": 40, "type": "int", "min": 1, "max": 1000000,
     "label": "Bewegungs-Schwelle (px)", "help": "So viele veränderte Pixel zwischen zwei Bildern gelten "
                                                 "als Bewegung (z. B. ein ankommender Pfeil)."},
    {"key": "calm_frames", "default": 6, "type": "int", "min": 1, "max": 100,
     "label": "Ruhige Bilder", "help": "So viele ruhige Bilder in Folge, bevor ausgewertet wird."},
    {"key": "min_dart_area", "default": 120, "type": "int", "min": 1, "max": 100000,
     "label": "Min. Pfeilfläche (px)", "help": "Kleinere Änderungen sind Rauschen."},
    {"key": "max_dart_area", "default": 25000, "type": "int", "min": 1, "max": 1000000,
     "label": "Max. Pfeilfläche (px)", "help": "Größere Änderungen sind kein einzelner Pfeil."},
    {"key": "tip_offset_mm", "default": 0.0, "type": "float", "min": -30.0, "max": 30.0, "step": 0.5,
     "label": "Spitzen-Korrektur (mm)", "help": "Verlängert die erkannte Spitze entlang des Pfeils "
                                                "(positiv = weiter Richtung Kamera)."},
    {"key": "tip_search_threshold", "default": 18, "type": "int", "min": 0, "max": 255,
     "label": "Schaft-Suche: Schwelle", "help": "Vom erkannten Pfeil aus wird Richtung Spitze nach dünnen "
                                                "Änderungen (Schaft, Spitze) gesucht. Kleiner = empfindlicher."},
    {"key": "tip_search_px", "default": 120, "type": "int", "min": 0, "max": 600,
     "label": "Schaft-Suche: max. Länge (px)", "help": "So weit darf die Spitze über den erkannten Fleck hinaus "
                                                       "verlängert werden. 0 = aus."},
    {"key": "auto_refine", "default": "an", "type": "select", "options": ["an", "aus"],
     "label": "Automatisch nachjustieren", "help": "Nach jedem Pfeileziehen (Scheibe leer) wird die Kalibrierung "
                                                   "am Bild nachgeführt – das Handy rutscht beim Spielen leicht."},
    {"key": "ml_tip", "default": "an", "type": "select", "options": ["an", "aus"],
     "label": "Spitze per neuronalem Netz", "help": "TipNet (dartcam/models/tipnet.onnx) verfeinert die Spitze. "
                                                    "Ohne Modelldatei wird automatisch klassisch gerechnet."},
    {"key": "ml_min_confidence", "default": 0.2, "type": "float", "min": 0.0, "max": 1.0, "step": 0.05,
     "label": "Netz: Mindest-Sicherheit", "help": "Ist das Netz unsicherer, gilt die klassische Spitze."},
    {"key": "takeout_motion", "default": 0.05, "type": "float", "min": 0.0, "max": 1.0, "step": 0.005,
     "label": "Takeout-Bewegung (Anteil)", "help": "So große Bewegung (Hand vor der Scheibe) "
                                                   "bei steckenden Pfeilen gilt als Pfeile ziehen."},
    {"key": "takeout_empty_area", "default": 120, "type": "int", "min": 0, "max": 1000000,
     "label": "Takeout: Rest zur leeren Scheibe (px)", "help": "Sieht die Scheibe wieder fast so aus wie "
                                                               "ohne Pfeile, gilt das als Takeout."},
    {"key": "board_mask_radius_mm", "default": 225.0, "type": "float", "min": 170.0, "max": 400.0, "step": 1,
     "label": "Auswertebereich (mm)", "help": "Nur innerhalb dieses Radius um das Bull wird gesucht."},
    {"key": "app_url", "default": "http://127.0.0.1:8000", "type": "str",
     "label": "Adresse der Dart-App", "help": "Hierhin schickt der Dienst erkannte Würfe."},
]

DEFAULTS = {field["key"]: field["default"] for field in FIELDS}
# Nicht über das Formular, sondern über die Kalibrierung gesetzt
DEFAULTS["calibration_points"] = None
DEFAULTS["calibration_size"] = None


def camera_source() -> str:
    """Kameraquelle aus CAMERA_SOURCE (oder DARTCAM_SOURCE), nicht über die Web-UI änderbar."""
    source = os.getenv("DARTCAM_SOURCE", CAMERA_SOURCE).strip().lower()
    if source not in CAMERA_SOURCES:
        print(f"[dartcam] Unbekannte Kameraquelle {source!r}, nutze 'auto'.")
        source = "auto"
    return source


class Config:
    def __init__(self, path: Path = CONFIG_PATH):
        self.path = Path(path)
        self._lock = threading.Lock()
        self.values = dict(DEFAULTS)
        self.load()
        self.values["camera_source"] = camera_source()

    def load(self):
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"[dartcam] Config {self.path} nicht lesbar ({exc}), nutze Standardwerte.")
            return
        if isinstance(data, dict):
            for key, value in data.items():
                if key in DEFAULTS:
                    try:
                        self.values[key] = validate_value(key, value)
                    except ValueError as exc:
                        print(f"[dartcam] Config-Wert {key} ignoriert: {exc}")

    def save(self):
        with self._lock:
            tmp = self.path.with_suffix(".tmp")
            stored = {k: v for k, v in self.values.items() if k != "camera_source"}
            tmp.write_text(json.dumps(stored, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)

    def get(self, key):
        return self.values[key]

    def update(self, changes: dict) -> dict:
        """Prüft und übernimmt Änderungen. Wirft ValueError bei ungültigen Werten."""
        validated = {key: validate_value(key, value) for key, value in (changes or {}).items()}
        self.values.update(validated)
        self.save()
        return validated

    def public(self) -> dict:
        return {"values": dict(self.values), "fields": FIELDS}


_FIELD_BY_KEY = {field["key"]: field for field in FIELDS}


def validate_value(key, value):
    if key == "calibration_points":
        if value is None:
            return None
        if (not isinstance(value, list) or len(value) != 4
                or not all(isinstance(p, (list, tuple)) and len(p) == 2 for p in value)):
            raise ValueError("calibration_points braucht 4 Punkte [x, y].")
        return [[float(p[0]), float(p[1])] for p in value]
    if key == "calibration_size":
        if value is None:
            return None
        return [int(value[0]), int(value[1])]

    field = _FIELD_BY_KEY.get(key)
    if field is None:
        raise ValueError(f"Unbekannte Einstellung: {key}")
    kind = field["type"]
    try:
        if kind == "int":
            value = int(value)
        elif kind == "float":
            value = float(value)
        elif kind in ("str", "select"):
            value = str(value).strip()
    except (TypeError, ValueError):
        raise ValueError(f"{field['label']}: ungültiger Wert.")
    if kind == "select" and value not in field["options"]:
        raise ValueError(f"{field['label']}: erlaubt sind {', '.join(field['options'])}.")
    if "min" in field and value < field["min"]:
        raise ValueError(f"{field['label']}: mindestens {field['min']}.")
    if "max" in field and value > field["max"]:
        raise ValueError(f"{field['label']}: höchstens {field['max']}.")
    if key == "blur_kernel" and value % 2 == 0:
        value += 1
    return value
