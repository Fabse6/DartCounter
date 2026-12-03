"""Board-Geometrie: Homographie und Feldberechnung.

Nur numpy wird benötigt (kein OpenCV), damit sich alles ohne Kamera testen lässt.

Koordinatensystem der Scheibe (Millimeter):
    Ursprung = Bull-Mitte, x nach rechts, y nach OBEN (die 20 liegt bei +y).
"""

from __future__ import annotations

import math

import numpy as np

from .fields import make_segment

# Standardmaße (WDF/BDO), Radien in mm
R_INNER_BULL = 6.35
R_OUTER_BULL = 15.9
R_TREBLE_INNER = 99.0
R_TREBLE_OUTER = 107.0
R_DOUBLE_INNER = 162.0
R_DOUBLE_OUTER = 170.0

RING_RADII = (
    R_INNER_BULL,
    R_OUTER_BULL,
    R_TREBLE_INNER,
    R_TREBLE_OUTER,
    R_DOUBLE_INNER,
    R_DOUBLE_OUTER,
)

# Segmente im Uhrzeigersinn, beginnend oben bei der 20
SEGMENT_ORDER = (20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5)

# Kalibrierpunkte: äußere Kante des Doppelrings, jeweils mittig im Segment.
CALIBRATION_NUMBERS = (20, 6, 3, 11)
CALIBRATION_TARGETS_MM = (
    (0.0, R_DOUBLE_OUTER),    # 20 oben
    (R_DOUBLE_OUTER, 0.0),    # 6 rechts
    (0.0, -R_DOUBLE_OUTER),   # 3 unten
    (-R_DOUBLE_OUTER, 0.0),   # 11 links
)


# --------------------------------------------------------------------------
# Homographie
# --------------------------------------------------------------------------

def compute_homography(src_points, dst_points) -> np.ndarray:
    """Berechnet die 3x3-Homographie H mit dst ~ H * src (DLT, >= 4 Punkte)."""
    src = np.asarray(src_points, dtype=float)
    dst = np.asarray(dst_points, dtype=float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 4:
        raise ValueError("Es werden mindestens 4 Punktpaare (x, y) benötigt.")

    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    a = np.asarray(rows, dtype=float)
    _, singular_values, vt = np.linalg.svd(a)
    # Bei 4 Punkten in degenerierter Lage (3 auf einer Linie) gibt es keine eindeutige Lösung
    if singular_values[-2] < 1e-9 * max(singular_values[0], 1.0):
        raise ValueError("Die Kalibrierpunkte liegen ungünstig (z. B. auf einer Linie).")
    h = vt[-1].reshape(3, 3)
    if abs(h[2, 2]) < 1e-12:
        raise ValueError("Homographie ist nicht stabil berechenbar.")
    return h / h[2, 2]


def apply_homography(h: np.ndarray, points) -> np.ndarray:
    """Wendet H auf Punkte an. Akzeptiert (x, y) oder eine Liste von Punkten."""
    pts = np.asarray(points, dtype=float)
    single = pts.ndim == 1
    pts = pts.reshape(-1, 2)
    homogeneous = np.hstack([pts, np.ones((len(pts), 1))])
    mapped = homogeneous @ np.asarray(h, dtype=float).T
    w = mapped[:, 2:3]
    w[np.abs(w) < 1e-12] = 1e-12
    result = mapped[:, :2] / w
    return result[0] if single else result


def homography_from_calibration(image_points) -> np.ndarray:
    """Bildpunkte (Pixel) der Kalibrierpunkte 20/6/3/11 -> H (Pixel -> mm)."""
    pts = np.asarray(image_points, dtype=float)
    if pts.shape != (4, 2):
        raise ValueError("Es werden genau 4 Kalibrierpunkte (20, 6, 3, 11) benötigt.")
    return compute_homography(pts, CALIBRATION_TARGETS_MM)


def camera_from_homography(h: np.ndarray, width: int, height: int):
    """Lochkamera (K, R, t) aus der Kalibrierung: Bildpunkt ~ K (R X + t), X in mm (z = vor der Scheibe).

    Annahmen: quadratische Pixel, Bildmitte = optische Achse, unbekannte Brennweite.
    None, wenn die Kamera (fast) frontal schaut und sich die Brennweite nicht bestimmen lässt.
    """
    try:
        g = np.linalg.inv(np.asarray(h, dtype=float))  # mm -> Pixel
    except np.linalg.LinAlgError:
        return None
    shift = np.array([[1.0, 0.0, -width / 2.0], [0.0, 1.0, -height / 2.0], [0.0, 0.0, 1.0]])
    g = shift @ g
    g = g / np.linalg.norm(g)
    g1, g2, g3 = g[:, 0], g[:, 1], g[:, 2]

    size = float(max(width, height))
    candidates = []
    den = g1[2] * g2[2]
    if abs(den) > 1e-12:
        candidates.append(-(g1[0] * g2[0] + g1[1] * g2[1]) / den)
    den = g1[2] ** 2 - g2[2] ** 2
    if abs(den) > 1e-12:
        candidates.append((g2[0] ** 2 + g2[1] ** 2 - g1[0] ** 2 - g1[1] ** 2) / den)
    # Nur plausible Brennweiten (etwa 10° bis 150° Bildwinkel)
    candidates = [c for c in candidates if (0.25 * size) ** 2 < c < (6.0 * size) ** 2]
    if not candidates:
        return None
    f = math.sqrt(float(np.median(candidates)))

    k_inv = np.diag([1.0 / f, 1.0 / f, 1.0])
    a1, a2, a3 = k_inv @ g1, k_inv @ g2, k_inv @ g3
    n1, n2 = np.linalg.norm(a1), np.linalg.norm(a2)
    if n1 < 1e-12 or n2 < 1e-12:
        return None
    scale = (n1 + n2) / 2.0
    r1, r2, t = a1 / n1, a2 / n2, a3 / scale
    if t[2] < 0:  # Scheibe muss vor der Kamera liegen
        r1, r2, t = -r1, -r2, -t
    r3 = np.cross(r1, r2)
    rotation = np.stack([r1, r2, r3], axis=1)
    center = -rotation.T @ t
    if center[2] < 0:  # z soll "vor der Scheibe" bedeuten
        rotation = rotation @ np.diag([1.0, 1.0, -1.0])
    k = np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])
    return k, rotation, t


def project_points(camera, points_mm) -> np.ndarray:
    """3D-Punkte (mm, z vor der Scheibe) -> Bildpunkte, mit einer Kamera aus camera_from_homography."""
    k, rotation, t = camera
    pts = np.asarray(points_mm, dtype=float).reshape(-1, 3)
    cam = pts @ rotation.T + t
    uv = cam @ k.T
    return uv[:, :2] / uv[:, 2:3]


def estimate_camera_position(h: np.ndarray, width: int, height: int):
    """Schätzt die Kameraposition (mm, Scheiben-Koordinaten) aus der Kalibrierung.

    Liefert (x, y, z) - z ist der Abstand vor der Scheibe - oder None (frontale Kamera).
    Gebraucht wird vor allem (x, y): der Punkt der Scheibenebene direkt "unter" der Kamera.
    Von dort aus gesehen zeigt jeder Pfeil im entzerrten Bild radial nach außen,
    die Spitze ist also immer das Ende, das näher an diesem Punkt liegt.
    """
    camera = camera_from_homography(h, width, height)
    if camera is None:
        return None
    _, rotation, t = camera
    center = -rotation.T @ t
    return float(center[0]), float(center[1]), float(center[2])


def camera_foot_point(h: np.ndarray, width: int, height: int):
    """Punkt der Scheibenebene (mm) direkt vor/unter der Kamera.

    Fallback bei frontaler Kamera: der Scheibenpunkt in der Bildmitte.
    """
    position = estimate_camera_position(h, width, height)
    if position is not None:
        return np.array(position[:2])
    return apply_homography(h, (width / 2.0, height / 2.0))


# --------------------------------------------------------------------------
# Feldberechnung
# --------------------------------------------------------------------------

def segment_number_at_angle(angle_deg: float) -> int:
    """Segmentzahl zu einem Winkel (mathematisch, 0° = rechts, gegen den Uhrzeigersinn)."""
    clockwise_from_top = (90.0 - angle_deg) % 360.0
    index = int(((clockwise_from_top + 9.0) % 360.0) // 18.0)
    return SEGMENT_ORDER[index % 20]


def score_from_mm(x_mm: float, y_mm: float) -> dict:
    """Feld für einen Punkt auf der Scheibe (mm, Bull = 0/0, 20 oben)."""
    r = math.hypot(x_mm, y_mm)
    if r <= R_INNER_BULL:
        return make_segment(25, 2)
    if r <= R_OUTER_BULL:
        return make_segment(25, 1)
    if r > R_DOUBLE_OUTER:
        return make_segment(0, 0)

    number = segment_number_at_angle(math.degrees(math.atan2(y_mm, x_mm)))
    if R_TREBLE_INNER < r <= R_TREBLE_OUTER:
        multiplier = 3
    elif R_DOUBLE_INNER < r <= R_DOUBLE_OUTER:
        multiplier = 2
    else:
        multiplier = 1
    return make_segment(number, multiplier)


# --------------------------------------------------------------------------
# Hilfen für das Overlay
# --------------------------------------------------------------------------

def circle_mm(radius: float, steps: int = 120) -> np.ndarray:
    angles = np.linspace(0, 2 * np.pi, steps, endpoint=False)
    return np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)


def segment_boundary_lines_mm() -> list[np.ndarray]:
    """Die 20 Trennlinien zwischen den Segmenten (vom Outer-Bull bis zum Doppelring)."""
    lines = []
    for k in range(20):
        angle = math.radians(90.0 - 9.0 - 18.0 * k)
        direction = np.array([math.cos(angle), math.sin(angle)])
        lines.append(np.stack([direction * R_OUTER_BULL, direction * R_DOUBLE_OUTER]))
    return lines


def segment_label_positions_mm(radius: float = 190.0) -> list[tuple[int, np.ndarray]]:
    positions = []
    for k, number in enumerate(SEGMENT_ORDER):
        angle = math.radians(90.0 - 18.0 * k)
        positions.append((number, np.array([radius * math.cos(angle), radius * math.sin(angle)])))
    return positions
