"""TipNet: kleines neuronales Netz, das die Pfeilspitze im Kamerabild genau findet.

Ablauf: Die klassische Erkennung (Differenzbild, Schaft-Suche) liefert eine grobe Spitze
und die Pfeilrichtung. Daraus wird ein Ausschnitt gebildet, der so gedreht ist, dass der
Pfeil immer nach oben zeigt. Das Netz bekommt Ausschnitt aus aktuellem Bild + Referenzbild
(6 Kanäle) und liefert eine Heatmap, wo die Spitze sitzt.

Trainiert wird mit synthetischen Bildern (tools/tipnet), ausgeführt mit OpenCV-DNN (ONNX),
also ohne PyTorch – das läuft auch auf einem Raspberry Pi Zero 2.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

CROP_MM = 110.0      # Kantenlänge des Ausschnitts, gemessen auf der Scheibe (mm)
COARSE_MM = 190.0    # Stufe 1: großer Ausschnitt (grob suchen)
FINE_MM = 105.0      # Stufe 2: kleiner Ausschnitt um das Ergebnis von Stufe 1 (genau)
TRAIN_MM_RANGE = (95.0, 210.0)  # das Netz lernt alle Maßstäbe dazwischen
CROP_PX = 160        # nur Standard, wenn kein Maßstab bekannt ist
CROP_PX_RANGE = (80, 520)
INPUT_PX = 128       # Kantenlänge am Netzeingang
STRIDE = 4           # Heatmap = INPUT_PX / STRIDE
HEATMAP_PX = INPUT_PX // STRIDE
ANCHOR_Y = 0.72      # grobe Spitze sitzt unten im Ausschnitt: meist liegt die echte Spitze weiter vorne
MODEL_PATH = Path(__file__).with_name("models") / "tipnet.onnx"


def crop_params(h, anchor, frame_size, fallback_direction=None, crop_mm=CROP_MM):
    """Ausrichtung und Größe des Ausschnitts aus der Kalibrierung (für Live-Betrieb und Training gleich).

    Richtung: Jeder Pfeil zeigt im Bild vom Fluchtpunkt der Scheibennormalen weg, die Spitze
    liegt also auf der Seite zum Fluchtpunkt hin. Dieser Punkt ist das Bild des Scheibenpunkts
    unter der Kamera. Das ist viel robuster als die Achse aus der Kontur (große Flights!).
    Größe: CROP_MM auf der Scheibe, umgerechnet mit dem örtlichen Maßstab.
    """
    from . import geometry  # lokal, damit tipnet ohne Zyklus importierbar bleibt
    h = np.asarray(h, dtype=float)
    h_inv = np.linalg.inv(h)
    width, height = frame_size
    anchor = np.asarray(anchor, dtype=float)
    foot = geometry.camera_foot_point(h, width, height)
    vanish = geometry.apply_homography(h_inv, foot)
    direction = vanish - anchor
    if np.linalg.norm(direction) < 20.0:
        direction = fallback_direction if fallback_direction is not None else np.array([0.0, -1.0])
    # örtlicher Maßstab (Pixel pro mm) um den Anker
    center = geometry.apply_homography(h, anchor)
    px = geometry.apply_homography(h_inv, np.array([center, center + [1.0, 0.0], center + [0.0, 1.0]]))
    ax, ay = px[1] - px[0]
    bx, by = px[2] - px[0]
    scale = math.sqrt(abs(ax * by - ay * bx))
    crop_px = float(np.clip(crop_mm * scale, *CROP_PX_RANGE))
    return np.asarray(direction, dtype=float), crop_px


def crop_matrix(anchor, direction, crop_px=CROP_PX) -> np.ndarray:
    """2x3-Affinmatrix Bild -> Ausschnitt. `anchor` landet unten mittig (ANCHOR_Y), `direction` zeigt nach oben."""
    u = np.asarray(direction, dtype=float)
    u = u / max(np.linalg.norm(u), 1e-9)
    s = INPUT_PX / float(crop_px)
    rot = np.array([[-u[1], u[0]], [-u[0], -u[1]]])  # dreht u auf (0, -1)
    center = np.array([INPUT_PX / 2.0, INPUT_PX * ANCHOR_Y])
    a = s * rot
    b = center - a @ np.asarray(anchor, dtype=float)
    return np.hstack([a, b[:, None]])


def make_input(current, reference, anchor, direction, crop_px=CROP_PX):
    """`reference` ist das weichgezeichnete Referenzbild (detector.reference_color).

    Netzeingang (1, 6, 128, 128) float32 und die Affinmatrix."""
    m = crop_matrix(anchor, direction, crop_px)
    size = (INPUT_PX, INPUT_PX)
    current = cv2.GaussianBlur(current, (3, 3), 0)  # wie das Referenzbild (detector._soften)
    cur = cv2.warpAffine(current, m, size, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    ref = cv2.warpAffine(reference, m, size, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    stacked = np.concatenate([cur, ref], axis=2).transpose(2, 0, 1)
    return stacked[None].astype(np.float32) / 255.0 - 0.5, m


def stack_uint8(current, reference, anchor, direction, crop_px=CROP_PX):
    """Wie make_input, aber als uint8 (6, 128, 128) – zum Speichern von Trainingsdaten."""
    m = crop_matrix(anchor, direction, crop_px)
    size = (INPUT_PX, INPUT_PX)
    current = cv2.GaussianBlur(current, (3, 3), 0)  # wie das Referenzbild (detector._soften)
    cur = cv2.warpAffine(current, m, size, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    ref = cv2.warpAffine(reference, m, size, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    return np.concatenate([cur, ref], axis=2).transpose(2, 0, 1).copy(), m


def decode_heatmap(logits: np.ndarray):
    """Heatmap-Logits (H, W) -> (x, y) im Ausschnitt (Eingangspixel) und Konfidenz 0..1."""
    flat = logits.reshape(-1).astype(np.float64)
    prob = np.exp(flat - flat.max())
    prob /= prob.sum()
    prob = prob.reshape(logits.shape)
    iy, ix = np.unravel_index(int(np.argmax(prob)), prob.shape)
    y0, y1 = max(iy - 1, 0), min(iy + 2, prob.shape[0])
    x0, x1 = max(ix - 1, 0), min(ix + 2, prob.shape[1])
    window = prob[y0:y1, x0:x1]
    confidence = float(window.sum())
    ys, xs = np.mgrid[y0:y1, x0:x1]
    cy = float((window * ys).sum() / max(confidence, 1e-12))
    cx = float((window * xs).sum() / max(confidence, 1e-12))
    # Heatmap-Zelle -> Eingangspixel (Zellmitte)
    return np.array([(cx + 0.5) * STRIDE, (cy + 0.5) * STRIDE]), confidence


def crop_to_image(point, m) -> np.ndarray:
    a, b = m[:, :2], m[:, 2]
    return np.linalg.solve(a, np.asarray(point, dtype=float) - b)


class TipNet:
    """Lädt das ONNX-Modell (falls vorhanden) und verfeinert damit die Spitze."""

    def __init__(self, path: Path = MODEL_PATH):
        self.path = Path(path)
        self.net = None
        self.error = None
        if not self.path.exists():
            self.error = f"Modell fehlt: {self.path.name}"
            return
        try:
            self.net = cv2.dnn.readNetFromONNX(str(self.path))
        except cv2.error as exc:
            self.error = f"Modell nicht ladbar: {exc}"

    @property
    def available(self) -> bool:
        return self.net is not None

    def refine(self, current, reference, h, anchor, frame_size, fallback_direction=None):
        """Zweistufig: grob im großen Ausschnitt, dann genau im kleinen.

        Liefert (Punkt, Konfidenz, Infos) oder None.
        """
        if self.net is None or reference is None:
            return None
        direction, crop_px = crop_params(h, anchor, frame_size, fallback_direction, COARSE_MM)
        coarse, coarse_conf = self.predict(current, reference, anchor, direction, crop_px)
        direction, crop_px = crop_params(h, coarse, frame_size, direction, FINE_MM)
        fine, fine_conf = self.predict(current, reference, coarse, direction, crop_px)
        info = {"coarse_px": [round(float(v), 1) for v in coarse], "coarse_confidence": round(float(coarse_conf), 3)}
        return fine, fine_conf, info

    def predict(self, current, reference, anchor, direction, crop_px=CROP_PX):
        """Spitze (x, y) im Kamerabild und Konfidenz, oder None."""
        if self.net is None or reference is None:
            return None
        blob, m = make_input(current, reference, anchor, direction, crop_px)
        self.net.setInput(blob)
        logits = self.net.forward()[0, 0]
        point, confidence = decode_heatmap(logits)
        return crop_to_image(point, m), confidence
