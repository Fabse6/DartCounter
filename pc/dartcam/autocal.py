"""Automatische Feinjustierung der Kalibrierung.

Die 4 angeklickten Punkte sind gerade bei einer Kamera schräg von oben oft ein paar
Millimeter daneben. Hier wird das Kamerabild mit einer gerenderten Dartscheibe
verglichen (rote/grüne Ringe, helle/dunkle Segmente) und die Homographie per
ECC (cv2.findTransformECC) so verschoben, dass beides deckungsgleich ist.

Die Startlösung muss grob stimmen (Segmente nicht um ein ganzes Feld verdreht).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from . import geometry

TEMPLATE_RADIUS_MM = 185.0   # Vorlage bis knapp über den Doppelring hinaus
COMPARE_RADIUS_MM = 176.0    # verglichen wird nur innerhalb dieses Radius
MAX_SHIFT_MM = 35.0          # weiter darf ein Kalibrierpunkt nicht wandern
MIN_SCORE = 0.45             # Mindest-Korrelation nach dem Abgleich

# (mm pro Vorlagen-Pixel, Weichzeichner) von grob nach fein
LEVELS = ((2.0, 9), (1.0, 5), (0.6, 3))

# Weiße/cremefarbene Segmente (grüne Ringe); alle anderen sind schwarz (rote Ringe)
LIGHT_SEGMENTS = {1, 4, 6, 15, 17, 19, 16, 11, 9, 5}


def feature_image(frame) -> np.ndarray:
    """Kamerabild -> Merkmalsbild 0..1: Ringe (farbig) 1.0, helle Segmente 0.5, Schwarz 0."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
    s, v = hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    colored = np.clip((s - 0.30) / 0.25, 0.0, 1.0) * np.clip((v - 0.20) / 0.20, 0.0, 1.0)
    light = np.clip((v - 0.35) / 0.25, 0.0, 1.0) * (1.0 - colored)
    return (colored + 0.5 * light).astype(np.float32)


def _template(mm_per_px: float):
    """Gerenderte Scheibe (Vorlage) und Vergleichsmaske. Pixel (0,0) = (-R, +R) mm."""
    size = int(round(2 * TEMPLATE_RADIUS_MM / mm_per_px)) + 1
    coords = (np.arange(size) * mm_per_px) - TEMPLATE_RADIUS_MM
    x_mm, y_mm = np.meshgrid(coords, -coords)
    r = np.hypot(x_mm, y_mm)
    angle = np.degrees(np.arctan2(y_mm, x_mm))
    index = (((90.0 - angle) % 360.0 + 9.0) % 360.0 // 18.0).astype(int) % 20
    numbers = np.asarray(geometry.SEGMENT_ORDER)[index]
    light = np.isin(numbers, list(LIGHT_SEGMENTS))

    template = np.where(light, 0.5, 0.0).astype(np.float32)
    rings = ((r > geometry.R_TREBLE_INNER) & (r <= geometry.R_TREBLE_OUTER)) | \
            ((r > geometry.R_DOUBLE_INNER) & (r <= geometry.R_DOUBLE_OUTER)) | \
            (r <= geometry.R_OUTER_BULL)
    template[rings] = 1.0
    template[r > geometry.R_DOUBLE_OUTER] = 0.0
    mask = (r <= COMPARE_RADIUS_MM).astype(np.uint8) * 255
    return template, mask, size


def _mm_to_template(mm_per_px: float) -> np.ndarray:
    s = 1.0 / mm_per_px
    return np.array([[s, 0.0, TEMPLATE_RADIUS_MM * s],
                     [0.0, -s, TEMPLATE_RADIUS_MM * s],
                     [0.0, 0.0, 1.0]])


def _correlation(a, b, mask) -> float:
    m = mask > 0
    if m.sum() < 100:
        return 0.0
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    denom = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denom) if denom > 1e-9 else 0.0


def match_score(feature, h) -> float:
    """Wie gut passt die Kalibrierung zum Bild? (Korrelation -1..1 auf der feinsten Stufe)"""
    mm_per_px, blur = LEVELS[-1]
    template, mask, size = _template(mm_per_px)
    template = cv2.GaussianBlur(template, (blur, blur), 0)
    warped = cv2.warpPerspective(feature, _mm_to_template(mm_per_px) @ np.asarray(h, dtype=float),
                                 (size, size), flags=cv2.INTER_LINEAR)
    return _correlation(template, cv2.GaussianBlur(warped, (blur, blur), 0), mask)


def refine_homography(frame, h_initial) -> dict:
    """Verbessert H (Pixel -> mm). Liefert {"h", "score", "score_before", "shift_mm", "ok", "reason"}."""
    feature = feature_image(frame)
    h = np.asarray(h_initial, dtype=float)
    score_before = match_score(feature, h)

    for mm_per_px, blur in LEVELS:
        template, mask, size = _template(mm_per_px)
        template = cv2.GaussianBlur(template, (blur, blur), 0)
        a = _mm_to_template(mm_per_px)
        image_to_template = a @ h
        warped = cv2.warpPerspective(feature, image_to_template, (size, size), flags=cv2.INTER_LINEAR)
        warped = cv2.GaussianBlur(warped, (blur, blur), 0)

        # ECC sucht W mit warped(W * x) ≈ template(x), W: Vorlage -> entzerrtes Bild
        warp = np.eye(3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
        try:
            _, warp = cv2.findTransformECC(template, warped, warp, cv2.MOTION_HOMOGRAPHY, criteria, mask, 1)
        except cv2.error:
            return {"ok": False, "h": h_initial, "score": score_before, "score_before": score_before,
                    "shift_mm": 0.0, "reason": "Abgleich hat nicht konvergiert"}
        # Bild -> Vorlage neu: W^-1 * (A * H)  =>  H_neu = A^-1 * W^-1 * A * H
        h = np.linalg.inv(a) @ np.linalg.inv(warp.astype(float)) @ image_to_template
        h = h / h[2, 2]
    score = match_score(feature, h)

    # Wie weit sind die Kalibrierpunkte gewandert? (in mm, gemessen mit der alten Lösung)
    targets = np.asarray(geometry.CALIBRATION_TARGETS_MM)
    new_px = geometry.apply_homography(np.linalg.inv(h), targets)
    moved_mm = geometry.apply_homography(np.asarray(h_initial, dtype=float), new_px)
    shift = float(np.max(np.linalg.norm(moved_mm - targets, axis=1)))

    result = {"h": h, "score": round(float(score), 3), "score_before": round(float(score_before), 3),
              "shift_mm": round(shift, 1), "ok": True, "reason": None}
    if score < MIN_SCORE:
        result.update(ok=False, reason=f"Scheibe nicht sicher erkannt (Übereinstimmung {score:.2f})")
    elif shift > MAX_SHIFT_MM:
        result.update(ok=False, reason=f"Abweichung zu groß ({shift:.0f} mm) – bitte Punkte genauer setzen")
    elif score < score_before:
        result.update(ok=False, reason="Keine Verbesserung")
    if not result["ok"]:
        result["h"] = np.asarray(h_initial, dtype=float)
    return result


def calibration_points_from_h(h) -> list[list[float]]:
    """Bildpunkte der Kalibrierpunkte 20/6/3/11 zu einer Homographie (Pixel -> mm)."""
    pts = geometry.apply_homography(np.linalg.inv(np.asarray(h, dtype=float)),
                                    np.asarray(geometry.CALIBRATION_TARGETS_MM))
    return [[round(float(x), 2), round(float(y), 2)] for x, y in pts]
