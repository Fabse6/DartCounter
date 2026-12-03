"""Synthetische Trainingsbilder: 3D-Pfeile in Kamerabilder einer Dartscheibe rendern (Kamera von oben).

Jedes Beispiel besteht aus Referenzbild (Scheibe vor dem Wurf, evtl. mit Pfeilen) und aktuellem
Bild (+ ein neuer Pfeil). Daraus wird genau wie im Live-Betrieb mit der klassischen Erkennung
eine grobe Spitze bestimmt und der gedrehte Ausschnitt gebildet. Label = echte Spitze.

Hintergründe:
  - echte, leere Kamerabilder deiner Scheibe (backgrounds/), mit ihrer Kalibrierung
  - dieselbe Scheibe entzerrt und aus zufälligen Kamerapositionen "von oben" neu projiziert
  - prozedural gezeichnete Scheiben (andere Farben/Texturen, für Robustheit)

Aufruf (erzeugt .npz-Dateien):
    python3 tools/tipnet/synth.py --out data/tipnet --count 24000 --workers 12
    python3 tools/tipnet/synth.py --preview vorschau.jpg     # ein paar Beispiele ansehen
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dartcam import geometry, tipnet  # noqa: E402
from dartcam.config import DEFAULTS  # noqa: E402
from dartcam.detector import DartDetector  # noqa: E402

W, H = 720, 1280
BG_DIR = Path(__file__).with_name("backgrounds")
TEX_MM_PER_PX = 0.5
TEX_RADIUS_MM = 240.0
LIGHT_SEGMENTS = {1, 4, 6, 15, 17, 19, 16, 11, 9, 5}


# ---------------------------------------------------------------------------
# Scheiben-Texturen (Draufsicht, mm)
# ---------------------------------------------------------------------------

def _tex_to_mm():
    s = TEX_MM_PER_PX
    return np.array([[s, 0, -TEX_RADIUS_MM], [0, -s, TEX_RADIUS_MM], [0, 0, 1.0]])


def texture_from_photo(image, h_img_to_mm):
    """Foto entzerren: Draufsicht der Scheibe (mm-Raster)."""
    size = int(2 * TEX_RADIUS_MM / TEX_MM_PER_PX)
    img_to_tex = np.linalg.inv(_tex_to_mm()) @ h_img_to_mm
    return cv2.warpPerspective(image, img_to_tex, (size, size), borderMode=cv2.BORDER_REFLECT)


def procedural_texture(rng):
    """Dartscheibe zeichnen: Sisal-Rauschen, Drähte, Zahlenring, zufällige Farbtöne."""
    size = int(2 * TEX_RADIUS_MM / TEX_MM_PER_PX)
    coords = np.arange(size) * TEX_MM_PER_PX - TEX_RADIUS_MM
    x, y = np.meshgrid(coords, -coords)
    r = np.hypot(x, y)
    ang = np.degrees(np.arctan2(y, x))
    idx = (((90.0 - ang) % 360.0 + 9.0) % 360.0 // 18.0).astype(int) % 20
    light = np.isin(np.asarray(geometry.SEGMENT_ORDER)[idx], list(LIGHT_SEGMENTS))

    def jitter(color, amount=18):
        return np.clip(np.asarray(color, float) + rng.normal(0, amount, 3), 0, 255)

    cream, black = jitter((175, 205, 220)), jitter((35, 35, 35), 10)
    red, green = jitter((45, 40, 190)), jitter((70, 165, 40))
    surround = jitter((25, 25, 25), 15)
    tex = np.where(light[..., None], cream, black).astype(np.float32)
    rings = ((r > 99) & (r <= 107)) | ((r > 162) & (r <= 170))
    tex[rings & light] = green
    tex[rings & ~light] = red
    tex[r <= 15.9] = green
    tex[r <= 6.35] = red
    tex[r > 170] = surround
    noise = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 1.2)
    tex *= (1.0 + 0.12 * noise)[..., None]
    # Drähte
    wire = jitter((190, 190, 190), 20)
    img = np.clip(tex, 0, 255).astype(np.uint8)
    to_px = lambda p: (int(round((p[0] + TEX_RADIUS_MM) / TEX_MM_PER_PX * 16)),
                       int(round((TEX_RADIUS_MM - p[1]) / TEX_MM_PER_PX * 16)))
    for radius in geometry.RING_RADII:
        cv2.circle(img, to_px((0, 0)), int(radius / TEX_MM_PER_PX * 16), wire.tolist(), 1, cv2.LINE_AA, 4)
    for line in geometry.segment_boundary_lines_mm():
        cv2.line(img, to_px(line[0]), to_px(line[1]), wire.tolist(), 1, cv2.LINE_AA, 4)
    for number, pos in geometry.segment_label_positions_mm(186.0):
        c = to_px(pos)
        cv2.putText(img, str(number), (c[0] // 16 - 14, c[1] // 16 + 10), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1, (230, 230, 230), 3, cv2.LINE_AA)
    return img


def random_camera(rng):
    """Kamera schräg über der Scheibe (Handy oben am Surround), Blick auf die Scheibe."""
    center = np.array([rng.uniform(-150, 150), rng.uniform(150, 420), rng.uniform(150, 380)])
    target = np.array([rng.uniform(-50, 50), rng.uniform(-60, 40), 0.0])
    z = target - center
    z /= np.linalg.norm(z)
    up = np.array([0.0, 1.0, 0.0])  # Scheiben-"oben"
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    if rng.random() < 0.5:           # Handy kopfüber oder gedreht
        x, y = -x, -y
    roll = math.radians(rng.normal(0, 6))
    x, y = math.cos(roll) * x + math.sin(roll) * y, -math.sin(roll) * x + math.cos(roll) * y
    rotation = np.stack([x, y, z])
    dist = np.linalg.norm(center - target)
    f = rng.uniform(0.75, 1.1) * dist * W / 420.0
    k = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    return k, rotation, -rotation @ center


def camera_homography(camera):
    """Board (mm, z=0) -> Bild."""
    k, rotation, t = camera
    return k @ np.column_stack([rotation[:, 0], rotation[:, 1], t])


def wall_background(rng):
    base = np.clip(rng.normal((150, 160, 170), 35), 30, 235)
    img = np.empty((H, W, 3), np.float32)
    img[:] = base
    noise = cv2.GaussianBlur(rng.normal(0, 1, (H // 4, W // 4)).astype(np.float32), (0, 0), 2)
    img *= (1 + 0.15 * cv2.resize(noise, (W, H)))[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


class Backgrounds:
    def __init__(self):
        self.photos = []
        for entry in json.loads((BG_DIR / "backgrounds.json").read_text()):
            image = cv2.imread(str(BG_DIR / entry["file"]))
            h = geometry.homography_from_calibration(entry["calibration_points"])
            self.photos.append((image, h))
        self.textures = [texture_from_photo(img, h) for img, h in self.photos]

    def sample(self, rng):
        """(Bild, Kamera, H Bild->mm)."""
        mode = rng.random()
        if mode < 0.35 and self.photos:
            image, h = self.photos[rng.integers(len(self.photos))]
            camera = geometry.camera_from_homography(h, W, H)
            return image.copy(), camera, h
        camera = random_camera(rng)
        board_to_img = camera_homography(camera)
        tex = self.textures[rng.integers(len(self.textures))] if mode < 0.8 else procedural_texture(rng)
        if mode < 0.8:
            tex = _color_jitter(tex, rng, 0.08)
        warp = board_to_img @ _tex_to_mm()
        image = wall_background(rng)
        cv2.warpPerspective(tex, warp, (W, H), dst=image, borderMode=cv2.BORDER_TRANSPARENT)
        h = np.linalg.inv(board_to_img)
        return image, camera, h / h[2, 2]


def _color_jitter(img, rng, amount):
    gains = rng.uniform(1 - amount, 1 + amount, 3)
    return np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 3D-Pfeil
# ---------------------------------------------------------------------------

def _random_color(rng, kind):
    if kind == "metal":
        g = rng.uniform(80, 190)
        tint = rng.normal(0, 8, 3) if rng.random() < 0.85 else np.array([-30, 10, 30])  # selten "gold"
        return np.clip(g + tint, 0, 255)
    if kind == "steel":
        return np.clip(rng.uniform(150, 215) + rng.normal(0, 5, 3), 0, 255)
    if rng.random() < 0.25:  # schwarz / weiß / grau
        return np.full(3, rng.choice([25, 40, 200, 230, 120])) + rng.normal(0, 6, 3)
    hsv = np.uint8([[[rng.integers(0, 180), rng.integers(140, 256), rng.integers(110, 256)]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(float)


def random_dart(rng):
    """Bauteile eines Pfeils als Rotationsprofile (s entlang Achse ab Scheibe, r) + Flights."""
    point = rng.uniform(4, 20)
    barrel = rng.uniform(36, 55)
    shaft = rng.uniform(26, 48)
    br = rng.uniform(2.9, 4.0)
    taper = rng.uniform(0.55, 0.85)
    parts = []
    s = 0.0
    parts.append({"profile": [(0, 0.35), (point * 0.3, 1.0), (point, 1.15)], "color": _random_color(rng, "steel"),
                  "shine": 0.7, "knurl": 0})
    s = point
    prof = [(s, br * taper), (s + barrel * 0.18, br), (s + barrel * 0.7, br), (s + barrel, br * rng.uniform(0.6, 0.9))]
    parts.append({"profile": prof, "color": _random_color(rng, "metal"), "shine": 0.6,
                  "knurl": int(rng.integers(0, 3)) * rng.uniform(1.2, 3.0)})
    s += barrel
    sr = rng.uniform(1.9, 2.6)
    shaft_color = _random_color(rng, "shaft")
    parts.append({"profile": [(s, sr * 1.15), (s + 3, sr), (s + shaft, sr * 0.95)], "color": shaft_color,
                  "shine": 0.35, "knurl": 0})
    flight_len = rng.uniform(28, 40)
    flight = {
        "start": s + shaft - rng.uniform(6, 14),
        "length": flight_len,
        "width": rng.uniform(10, 19),
        "shape": rng.choice(["standard", "slim", "kite", "pear"]),
        "phase": rng.uniform(0, math.pi / 2),
        "color": shaft_color if rng.random() < 0.4 else _random_color(rng, "flight"),
        "color2": _random_color(rng, "flight"),
        "two_tone": rng.random() < 0.35,
        "edge": rng.uniform(0.0, 0.6),
    }
    return {"parts": parts, "flight": flight, "length": s + shaft + flight_len * 0.6}


def dart_axis(rng):
    """Richtung, in die der Pfeil aus der Scheibe ragt (z = zur Kamera/Spielerseite)."""
    tx = rng.normal(0, 0.28)
    ty = rng.normal(0.22, 0.28)  # meist mit dem Ende nach oben, oft deutlich schräg
    d = np.array([tx, ty, 1.0])
    return d / np.linalg.norm(d)


def _frame(d):
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(d, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(d, e1)


def flight_wing(flight, k):
    """Umriss eines Flügels im (s, r)-System."""
    L, Wd = flight["length"], flight["width"]
    shapes = {
        "standard": [(0, 1.5), (0.3, 0.9), (1.0, 1.0), (1.0, 0.12)],
        "slim": [(0, 1.5), (0.35, 0.65), (1.0, 0.7), (1.0, 0.12)],
        "kite": [(0, 1.5), (0.55, 1.0), (1.0, 0.55), (1.0, 0.12)],
        "pear": [(0, 1.5), (0.25, 0.7), (0.75, 1.0), (1.0, 0.8), (1.0, 0.12)],
    }
    out = []
    for fs, fr in shapes[flight["shape"]]:
        r = fr * Wd if fr > 0.2 else 1.5
        out.append((flight["start"] + fs * L, r if fs > 0 else 1.5))
    return out


def dart_polygons(dart, tip, d, light):
    """Liste (Tiefe-Hilfspunkt 3D, Polygon 3D, Farbe BGR) für Rendering und Schatten."""
    e1, e2 = _frame(d)
    polys = []
    n_around = 10
    for part in dart["parts"]:
        prof = part["profile"]
        # feiner unterteilen (Rändelung)
        fine = []
        for (s0, r0), (s1, r1) in zip(prof[:-1], prof[1:]):
            steps = max(1, int((s1 - s0) / 2.0))
            for i in range(steps):
                a = i / steps
                fine.append((s0 + a * (s1 - s0), r0 + a * (r1 - r0)))
        fine.append(prof[-1])
        for i, ((s0, r0), (s1, r1)) in enumerate(zip(fine[:-1], fine[1:])):
            ring = 1.0
            if part["knurl"] and (i % 2 == 0):
                ring = 0.72
            for j in range(n_around):
                a0 = 2 * math.pi * j / n_around
                a1 = 2 * math.pi * (j + 1) / n_around
                n0 = math.cos(a0) * e1 + math.sin(a0) * e2
                n1 = math.cos(a1) * e1 + math.sin(a1) * e2
                quad = [tip + d * s0 + n0 * r0, tip + d * s0 + n1 * r0, tip + d * s1 + n1 * r1, tip + d * s1 + n0 * r1]
                normal = (n0 + n1) / np.linalg.norm(n0 + n1)
                diffuse = max(0.0, float(normal @ -light))
                spec = diffuse ** 12 * part["shine"]
                shade = (0.35 + 0.65 * diffuse) * ring
                color = np.clip(part["color"] * shade + 255 * spec, 0, 255)
                polys.append((np.mean(quad, axis=0), np.array(quad), color, normal))
    fl = dart["flight"]
    wing = flight_wing(fl, 0)
    for k in range(4):
        ang = fl["phase"] + k * math.pi / 2
        n = math.cos(ang) * e1 + math.sin(ang) * e2
        pts = np.array([tip + d * s + n * r for s, r in wing])
        normal = np.cross(d, n)
        diffuse = abs(float(normal @ light))
        color = fl["color2"] if (fl["two_tone"] and k % 2) else fl["color"]
        color = np.clip(color * (0.45 + 0.55 * diffuse), 0, 255)
        polys.append((pts.mean(axis=0), pts, color, None))
    return polys


def _project(camera, pts):
    return geometry.project_points(camera, pts)


def render_darts(image, camera, darts, light, rng, shadow_strength):
    """Pfeile (mit Schatten) ins Bild zeichnen. darts: Liste (dart, tip3d, axis)."""
    k, rotation, t = camera
    # Schatten auf die Scheibe (z = 0), weich
    shadow = np.zeros(image.shape[:2], np.uint8)
    all_polys = []
    for dart, tip, d in darts:
        polys = dart_polygons(dart, tip, d, light)
        all_polys += polys
        for _, pts, _, _ in polys:
            ground = pts - np.outer(pts[:, 2] / light[2], light)
            uv = _project(camera, ground)
            cv2.fillConvexPoly(shadow, np.round(uv * 16).astype(np.int32), 255, cv2.LINE_AA, 4)
    if shadow_strength > 0:
        sigma = rng.uniform(1.5, 6)
        soft = cv2.GaussianBlur(shadow, (0, 0), sigma).astype(np.float32) / 255.0
        image = (image.astype(np.float32) * (1 - shadow_strength * soft[..., None])).astype(np.uint8)
    # Painter: weit weg zuerst
    depths = [float((rotation @ c + t)[2]) for c, _, _, _ in all_polys]
    for i in np.argsort(depths)[::-1]:
        _, pts, color, _ = all_polys[i]
        uv = _project(camera, pts)
        cv2.fillConvexPoly(image, np.round(uv * 16).astype(np.int32), color.tolist(), cv2.LINE_AA, 4)
    return image


def photometric(image, rng, params):
    gain, gamma, noise, blur, quality = params
    levels = np.arange(256, dtype=np.float32) / 255.0
    lut = np.stack([np.clip(np.clip(levels * g, 0, 1) ** gamma * 255, 0, 255) for g in gain], axis=1)
    img = cv2.LUT(image, lut.astype(np.uint8).reshape(256, 1, 3))
    if blur > 0.3:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    noise_img = np.empty(img.shape, np.int16)
    cv2.randn(noise_img, 0, float(noise))
    img = cv2.add(img.astype(np.int16), noise_img, dtype=cv2.CV_16S)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def random_tip_mm(rng):
    r = 170 * math.sqrt(rng.uniform(0, 1.08))  # ein paar knapp daneben
    a = rng.uniform(0, 2 * math.pi)
    return np.array([r * math.cos(a), r * math.sin(a), 0.0])


# ---------------------------------------------------------------------------
# Beispiel erzeugen
# ---------------------------------------------------------------------------

def make_sample(rng, backgrounds, detector_cache):
    image, camera, h = backgrounds.sample(rng)
    if camera is None:
        return None
    light = np.array([rng.normal(0, 0.4), rng.normal(-0.5, 0.3), -1.0])
    light /= np.linalg.norm(light)
    shadow_strength = rng.uniform(0.0, 0.45)

    new_dart = random_dart(rng)
    new = (new_dart, random_tip_mm(rng), dart_axis(rng))
    old = []
    same_set = rng.random() < 0.6  # oft gleiche Pfeile, dicht beieinander (Gruppierung)
    for _ in range(rng.integers(0, 3)):
        dart = new_dart if same_set else random_dart(rng)
        if rng.random() < 0.65:
            tip = new[1] + np.array([*rng.normal(0, 22, 2), 0.0])
        else:
            tip = random_tip_mm(rng)
        old.append((dart, tip, dart_axis(rng)))

    base_params = (rng.uniform(0.75, 1.25, 3), rng.uniform(0.85, 1.15), rng.uniform(1, 5),
                   rng.uniform(0, 1.2), rng.uniform(55, 95))
    ref_scene = render_darts(image.copy(), camera, old, light, rng, shadow_strength) if old else image.copy()
    cur_scene = render_darts(image.copy(), camera, old + [new], light, rng, shadow_strength)
    # Kamera wackelt minimal, Belichtung schwankt
    shift = rng.normal(0, 0.35, 2)
    cur_scene = cv2.warpAffine(cur_scene, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), (W, H),
                               borderMode=cv2.BORDER_REPLICATE)
    ref = photometric(ref_scene, rng, base_params)
    gain2 = base_params[0] * rng.uniform(0.97, 1.03)
    cur = photometric(cur_scene, rng, (gain2,) + base_params[1:])

    tip_px = _project(camera, new[1][None])[0]

    detector = DartDetector({**DEFAULTS}, h)
    gray_ref = detector._prepare(ref)
    gray_cur = detector._prepare(cur)
    mask = detector._mask_for(gray_cur.shape)
    detector.frame_size = (W, H)
    found = detector.locate(cur, gray_cur, gray_ref, detector._soften(ref), mask)
    tip = found["tip"]

    if tip is not None and rng.random() < 0.4:
        anchor = np.array(tip["tip_px"], dtype=float)
        source = 1
    else:  # irgendwo auf dem Pfeil (wie eine schlechte klassische Erkennung: Schaft, Flight, Rand)
        dart, tip3d, axis = new
        e1, e2 = _frame(axis)
        along = rng.uniform(-12, dart["length"])
        side = rng.normal(0, 7) * (e1 if rng.random() < 0.5 else e2)
        anchor = _project(camera, (tip3d + axis * along + side)[None])[0]
        source = 0
    crop_mm = rng.uniform(*tipnet.TRAIN_MM_RANGE)
    direction, crop_px = tipnet.crop_params(h, anchor, (W, H), crop_mm=crop_mm)
    ang = math.radians(rng.normal(0, 5))  # Kalibrierfehler
    c, sn = math.cos(ang), math.sin(ang)
    direction = np.array([c * direction[0] - sn * direction[1], sn * direction[0] + c * direction[1]])
    crop_px *= rng.uniform(0.9, 1.1)
    stacked, m = tipnet.stack_uint8(cur, detector._soften(ref), anchor, direction, crop_px)
    label = m[:, :2] @ tip_px + m[:, 2]
    if not (4 <= label[0] < tipnet.INPUT_PX - 4 and 4 <= label[1] < tipnet.INPUT_PX - 4):
        return None
    classic = None
    if tip is not None:
        classic = m[:, :2] @ np.array(tip["tip_px"]) + m[:, 2]
    return {"x": stacked, "y": label.astype(np.float32), "source": source,
            "classic": classic if classic is not None else np.array([-1.0, -1.0]),
            "debug": (ref, cur, tip_px, tip)}


def _worker(args):
    seed, count, out = args
    rng = np.random.default_rng(seed)
    backgrounds = Backgrounds()
    xs, ys, classic, sources = [], [], [], []
    while len(xs) < count:
        sample = make_sample(rng, backgrounds, None)
        if sample is None:
            continue
        xs.append(sample["x"])
        ys.append(sample["y"])
        classic.append(sample["classic"])
        sources.append(sample["source"])
    np.savez(out, x=np.stack(xs), y=np.stack(ys), classic=np.stack(classic).astype(np.float32),
             source=np.array(sources, np.uint8))
    return out


def preview(path, n=8, seed=0):
    rng = np.random.default_rng(seed)
    backgrounds = Backgrounds()
    tiles = []
    while len(tiles) < n:
        s = make_sample(rng, backgrounds, None)
        if s is None:
            continue
        cur = s["x"][:3].transpose(1, 2, 0).copy()
        ref = s["x"][3:].transpose(1, 2, 0).copy()
        cur = cv2.resize(cur, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        ref = cv2.resize(ref, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        y = tuple(int(v * 2) for v in s["y"])
        cv2.circle(cur, y, 6, (0, 255, 255), 1)
        if s["classic"][0] >= 0:
            cv2.circle(cur, tuple(int(v * 2) for v in s["classic"]), 4, (255, 0, 255), 1)
        tiles.append(np.vstack([cur, ref]))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, n, 4)]
    cv2.imwrite(path, np.vstack(rows))
    # zusätzlich ein volles Bild
    ref, cur, tip_px, _ = s["debug"]
    full = cur.copy()
    cv2.circle(full, tuple(int(v) for v in tip_px), 8, (0, 255, 255), 2)
    cv2.imwrite(str(Path(path).with_name(Path(path).stem + "_full.jpg")), np.hstack([ref, full]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "data" / "tipnet"))
    parser.add_argument("--count", type=int, default=24000)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--chunk", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--preview")
    args = parser.parse_args()
    if args.preview:
        preview(args.preview, seed=args.seed)
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(args.seed * 100000 + i, args.chunk, str(out / f"chunk_{args.seed}_{i:04d}.npz"))
            for i in range(math.ceil(args.count / args.chunk))]
    from multiprocessing import Pool
    with Pool(args.workers) as pool:
        for done, path in enumerate(pool.imap_unordered(_worker, jobs), 1):
            print(f"{done}/{len(jobs)} {path}", flush=True)


if __name__ == "__main__":
    main()
