"""Pfeil-Erkennung mit einer Kamera (OpenCV).

Ablauf pro Bild:
  1. Graustufen + Weichzeichner.
  2. Bewegung = Differenz zum vorherigen Bild. Solange es "unruhig" ist, wird gewartet.
  3. Ist es nach einer Bewegung wieder `calm_frames` Bilder ruhig, wird ausgewertet:
       - Takeout: Es stecken Pfeile UND (die Bewegung war groß, z. B. Hand vor der Scheibe,
         ODER die Scheibe sieht wieder aus wie ohne Pfeile).
       - Neuer Pfeil: Differenz zum letzten ruhigen Bild (Referenz) enthält eine Kontur
         passender Größe. Mit fitLine wird die Pfeilachse im Bild angelegt; Spitze ist das
         Ende, das (entzerrt auf der Scheibe) näher an der Kamera liegt (siehe find_tip).
  4. Danach wird das aktuelle Bild zur neuen Referenz.
"""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

from . import geometry

# Richtung zur Kamera im Scheiben-Koordinatensystem (x rechts, y oben).
# "auto" (Standard) schätzt die Kameraposition stattdessen aus der Kalibrierung.
DART_LENGTH_MM = 110.0  # so weit ragt ein Pfeil etwa aus der Scheibe

SIDE_VECTORS = {
    "bottom": (0.0, -1.0),
    "top": (0.0, 1.0),
    "left": (-1.0, 0.0),
    "right": (1.0, 0.0),
    "bottom-left": (-0.7071, -0.7071),
    "bottom-right": (0.7071, -0.7071),
    "top-left": (-0.7071, 0.7071),
    "top-right": (0.7071, 0.7071),
}


class DartDetector:
    def __init__(self, config: dict, homography=None, tipnet=None):
        self.cfg = dict(config)
        self.tipnet = tipnet  # optional: tipnet.TipNet
        self.h = None
        self.h_inv = None
        self.board_mask = None
        self.board_area = 1     # Pixel der Scheibe (ohne erweiterten Suchbereich)
        self.frame_size = None  # (Breite, Höhe) des zuletzt verarbeiteten Bilds
        self._foot = None
        self._next_dart_id = 1
        self.set_homography(homography)
        self.reset()
        self.last_pair = None           # (Referenz, Bild) der letzten Auswertung
        self.last_detection = None      # Infos zur letzten Auswertung (für die Debug-Seite)
        self.last_debug_frame = None    # BGR-Bild der letzten Auswertung
        self.homography_tracked = False # Kalibrierung wurde nachgeführt (service.py speichert sie)

    # ------------------------------------------------------------------ Setup

    def update_config(self, config: dict):
        self.cfg = dict(config)
        self.board_mask = None  # Radius kann sich geändert haben

    def set_homography(self, homography):
        if homography is None:
            self.h = self.h_inv = None
        else:
            self.h = np.asarray(homography, dtype=float)
            self.h_inv = np.linalg.inv(self.h)
        self.board_mask = None
        self._foot = None

    @property
    def calibrated(self) -> bool:
        return self.h is not None

    def reset(self):
        """Referenzbild verwerfen. Das nächste Bild gilt als 'leere Scheibe'."""
        self.reference = None
        self.reference_color = None  # Farbbild zur Referenz, für die Suche nach dünnen Schäften
        self.empty_reference = None
        self.empty_reference_color = None
        self.board_darts = []  # steckende Pfeile: Lage, Bild davor, unsicher? (für Nachmessen)
        self.previous = None
        self.moving = False
        self.calm_count = 0
        self.motion_peak = 0.0
        self.darts_in_board = 0

    # ------------------------------------------------------------- Hilfen

    def _prepare(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        k = int(self.cfg.get("blur_kernel", 5))
        if k > 1:
            k += (k + 1) % 2
            gray = cv2.GaussianBlur(gray, (k, k), 0)
        return gray

    def _mask_for(self, shape):
        if self.board_mask is not None and self.board_mask.shape == shape[:2]:
            return self.board_mask
        mask = np.zeros(shape[:2], dtype=np.uint8)
        if self.h_inv is None:
            mask[:] = 255
            self.board_area = mask.size
        else:
            radius = float(self.cfg.get("board_mask_radius_mm", 225.0))
            polygon = geometry.apply_homography(self.h_inv, geometry.circle_mm(radius, 180))
            cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 255)
            self.board_area = cv2.countNonZero(mask)
            # Bei schräger Kamera landen Schaft und Flight im Bild neben der Scheibe
            # (von der Kamera weg). Diesen Bereich mit auswerten, sonst fehlt der Pfeil.
            position = geometry.estimate_camera_position(self.h, shape[1], shape[0])
            if position is not None:
                foot, distance = np.array(position[:2]), position[2]
                factor = min(3.0, distance / max(distance - DART_LENGTH_MM, 1e-6)) if distance > DART_LENGTH_MM else 3.0
                ring = geometry.circle_mm(geometry.R_DOUBLE_OUTER, 180)
                shadow = foot + (ring - foot) * factor
                hull = cv2.convexHull(np.vstack([ring, shadow]).astype(np.float32)).reshape(-1, 2)
                polygon = geometry.apply_homography(self.h_inv, hull)
                cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 255)
        self.board_mask = mask
        return mask

    def _diff_mask(self, a, b, mask):
        diff = cv2.absdiff(a, b)
        _, binary = cv2.threshold(diff, int(self.cfg["diff_threshold"]), 255, cv2.THRESH_BINARY)
        return cv2.bitwise_and(binary, mask)

    def _set_reference(self, gray, frame):
        self.reference = gray
        self.reference_color = self._soften(frame)

    def _set_empty(self, gray, frame):
        self.empty_reference = gray
        self.empty_reference_color = self._soften(frame)

    ALIGN_SCALE = 0.25      # Ausrichtung auf verkleinertem Bild (schnell, trotzdem Subpixel)
    ALIGN_MAX_SHIFT = 25.0  # px; mehr ist kein Wackeln mehr, dann lieber nichts tun
    ALIGN_MIN_CORRELATION = 0.85

    def _align_warp(self, image, gray):
        """Affine Verschiebung, die `image` (alte Referenz) deckungsgleich auf `gray` legt, oder None.

        Die Kamera wackelt beim Einschlag oft um Bruchteile eines Pixels. Schon 0,5 px machen
        im Differenzbild jeden Draht und jede Zahl zu "Änderung" und verdecken den Pfeil.
        """
        if image is None or image.shape != gray.shape or not int(self.cfg.get("align_reference", 1)):
            return None
        s = self.ALIGN_SCALE
        small_ref = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        small_cur = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            cc, warp = cv2.findTransformECC(small_cur, small_ref, warp, cv2.MOTION_AFFINE,
                                            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4), None, 3)
        except cv2.error:
            return None
        if cc < self.ALIGN_MIN_CORRELATION:
            return None
        warp = warp.astype(np.float64)
        warp[:, 2] /= s
        shift = float(np.hypot(*warp[:, 2]))
        if shift > self.ALIGN_MAX_SHIFT or np.abs(warp[:, :2] - np.eye(2)).max() > 0.02:
            return None
        return warp

    def _track_homography(self, warp):
        """Kalibrierung der Kamerabewegung nachführen.

        Ein Scheibenpunkt, der im alten Bild bei warp(x) lag, liegt jetzt bei x:
        h_neu(x) = h_alt(warp(x)). So wandert die Kalibrierung mit, auch wenn die
        Kamera über viele Würfe langsam verrutscht.
        """
        if self.h is None or not int(self.cfg.get("track_calibration", 1)):
            return
        board_mask, area = self.board_mask, self.board_area
        self.set_homography(self.h @ np.vstack([warp, [0.0, 0.0, 1.0]]))
        # Maske nur bei spürbarer Bewegung neu berechnen (teuer auf dem Pi)
        self._tracked_px = getattr(self, "_tracked_px", 0.0) + float(np.hypot(*warp[:, 2]))
        if self._tracked_px < 4.0 and board_mask is not None:
            self.board_mask, self.board_area = board_mask, area
        else:
            self._tracked_px = 0.0
        self.homography_tracked = True

    @staticmethod
    def _warp(image, warp):
        size = (image.shape[1], image.shape[0])
        return cv2.warpAffine(image, warp, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)

    def _align_references(self, gray):
        """Referenz (und leere Referenz) auf das aktuelle Bild ausrichten. Liefert die Verschiebung in px."""
        warp = self._align_warp(self.reference, gray)
        shift = 0.0
        if warp is not None:
            shift = float(np.hypot(*warp[:, 2]))
            if shift > 0.15:
                self.reference = self._warp(self.reference, warp)
                if self.reference_color is not None:
                    self.reference_color = self._warp(self.reference_color, warp)
                self._track_homography(warp)
        if self.darts_in_board > 0 and self.empty_reference is not None:
            warp_empty = self._align_warp(self.empty_reference, gray)
            if warp_empty is not None:
                self.empty_reference = self._warp(self.empty_reference, warp_empty)
                if self.empty_reference_color is not None:
                    self.empty_reference_color = self._warp(self.empty_reference_color, warp_empty)
        return shift

    @staticmethod
    def _soften(frame):
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        return cv2.GaussianBlur(frame, (3, 3), 0)

    def _sensitive_mask(self, frame, reference_color, mask):
        """Empfindliche Farbdifferenz (ohne Aufräumen), damit auch dünne Schäfte/Spitzen sichtbar sind."""
        if reference_color is None:
            return None
        current = self._soften(frame)
        if current.shape != reference_color.shape:
            return None
        diff = cv2.absdiff(current, reference_color).max(axis=2)
        _, binary = cv2.threshold(diff, int(self.cfg.get("tip_search_threshold", 18)), 255, cv2.THRESH_BINARY)
        return cv2.bitwise_and(binary, mask)

    def _extend_tip(self, tip, tail, sensitive):
        """Vom erkannten Ende weiter Richtung Spitze laufen, solange (dünne) Änderungen da sind.

        Die großen Flights ändern das Bild stark, Schaft und Spitze kaum (dünn, ähnliche Farbe
        wie die Scheibe). Ohne diese Suche landet die Spitze oft am Flight, also zu weit hinten.
        """
        max_steps = int(self.cfg.get("tip_search_px", 120))
        direction = tip - tail
        length = np.linalg.norm(direction)
        if sensitive is None or max_steps <= 0 or length < 1e-6:
            return tip, 0
        u = direction / length
        normal = np.array([-u[1], u[0]])
        height, width = sensitive.shape
        offsets = [normal * k for k in (-3, -2, -1, 0, 1, 2, 3)]
        last_hit, gap = 0, 6
        for step in range(1, max_steps + 1):
            center = tip + u * step
            hit = False
            for off in offsets:
                x, y = int(round(center[0] + off[0])), int(round(center[1] + off[1]))
                if 0 <= x < width and 0 <= y < height and sensitive[y, x]:
                    hit = True
                    break
            if hit:
                last_hit = step
            elif step - last_hit > gap:
                break
        return tip + u * last_hit, last_hit

    def _clean(self, binary):
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    # --------------------------------------------------------------- Ablauf

    def process(self, frame) -> list[dict]:
        """Verarbeitet ein Kamerabild und liefert erkannte Ereignisse."""
        gray = self._prepare(frame)
        mask = self._mask_for(gray.shape)
        self.frame_size = (int(gray.shape[1]), int(gray.shape[0]))

        if self.reference is None or self.reference.shape != gray.shape:
            self.reset()
            self._set_reference(gray, frame)
            self._set_empty(gray, frame)
            self.previous = gray
            return []

        mask_pixels = max(1, self.board_area)  # Anteil bezogen auf die Scheibe selbst
        moved_pixels = cv2.countNonZero(self._diff_mask(gray, self.previous, mask))
        motion = moved_pixels / mask_pixels  # Anteil, für die Takeout-Erkennung
        self.previous = gray

        if moved_pixels > int(self.cfg["motion_pixels"]):
            self.moving = True
            self.calm_count = 0
            self.motion_peak = max(self.motion_peak, motion)
            return []

        self.calm_count += 1
        if not self.moving:
            # Langsame Lichtänderungen nachführen, wenn sich nichts tut
            if self.calm_count % 150 == 0:
                self._align_references(gray)
                drift = cv2.countNonZero(self._diff_mask(gray, self.reference, mask))
                if drift < int(self.cfg["min_dart_area"]):
                    self._set_reference(gray, frame)
                    if self.darts_in_board == 0:
                        self._set_empty(gray, frame)
            return []
        if self.calm_count < int(self.cfg["calm_frames"]):
            return []

        peak = self.motion_peak
        self.moving = False
        self.motion_peak = 0.0
        return self._evaluate(frame, gray, mask, peak)

    def _evaluate(self, frame, gray, mask, motion_peak) -> list[dict]:
        info = {"time": time.time(), "motion_peak": round(motion_peak, 4), "darts_in_board": self.darts_in_board}
        info["aligned_px"] = round(self._align_references(gray), 2)

        # --- Takeout
        if self.darts_in_board > 0:
            empty_area = cv2.countNonZero(self._clean(self._diff_mask(gray, self.empty_reference, mask)))
            info["empty_area"] = empty_area
            # Bild sieht eher wie die leere Scheibe aus als wie vorher mit Pfeilen? Dann gezogen.
            # (Nur Bewegung reicht nicht: Ein Einschlag schüttelt die Kamera oft kräftig.)
            since_reference = cv2.countNonZero(self._clean(self._diff_mask(gray, self.reference, mask)))
            info["since_reference_area"] = since_reference
            if empty_area <= int(self.cfg["takeout_empty_area"]):
                return self._takeout(frame, gray, info)
            # Nur ein Pfeil gezogen (die anderen stecken noch)? Dann verdeckte Pfeile nachmessen.
            removal = self._detect_removal(frame, gray, mask, info)
            if removal is not None:
                return removal
            if motion_peak >= float(self.cfg["takeout_motion"]) and empty_area < 0.5 * since_reference:
                return self._takeout(frame, gray, info)

        # --- Neuer Pfeil?
        reference_color = self.reference_color
        before_gray = self.reference
        found = self.locate(frame, gray, self.reference, reference_color, mask)
        changed, contour, area = found["changed"], found["contour"], found["area"]
        info["changed_area"] = changed
        info["contour_area"] = round(area, 1)
        info["contour"] = contour.reshape(-1, 2).tolist() if contour is not None else None

        self.last_pair = (reference_color, frame)  # für die Aufzeichnung (service.py)
        self._set_reference(gray, frame)  # in jedem Fall neue Referenz = letztes ruhiges Bild

        if area < int(self.cfg["min_dart_area"]):
            if self.darts_in_board == 0:
                self._set_empty(gray, frame)
            info.update(result="nichts" if changed == 0 else "zu klein")
            self._remember(frame, info)
            return []
        if area > int(self.cfg["max_dart_area"]):
            if self.darts_in_board == 0:
                self._set_empty(gray, frame)
            info.update(result="zu groß (keine Wertung)")
            self._remember(frame, info)
            return []

        self.darts_in_board += 1
        tip = found["tip"]
        if tip.get("segment") is not None and self.tipnet is not None:
            tip = self._apply_tipnet(tip, frame, reference_color)
        info.update(tip)
        if tip.get("segment") is None:
            info["result"] = "Pfeil erkannt, aber nicht kalibriert"
            self._remember(frame, info)
            return []

        dart = self._remember_dart(found, tip, before_gray, reference_color)
        info.update(dart_id=dart["id"], uncertain=dart["uncertain"], occluders=dart["occluders"],
                    occlusion_px=dart["occlusion_px"])
        info["result"] = f"Pfeil: {tip['segment']['label']}" + (" (unsicher)" if dart["uncertain"] else "")
        self._remember(frame, info)
        return [{
            "type": "dart",
            **tip["segment"],
            "x_mm": tip["tip_mm"][0],
            "y_mm": tip["tip_mm"][1],
            "tip_px": tip["tip_px"],
            "area": round(area, 1),
            "dart_id": dart["id"],
            "uncertain": dart["uncertain"],
            "occluders": dart["occluders"],
        }]

    # ------------------------------------------------- verdeckte Pfeile nachmessen

    OCCLUSION_TIP_PX = 15     # Spitze so nah an einem steckenden Pfeil: evtl. verdeckt
    OCCLUDER_SEARCH_PX = 60   # diese Pfeile kommen als Verdecker in Frage
    BLOB_DILATE_PX = 5
    REMOVAL_MIN_SHARE = 0.5   # so viel der Änderung muss auf einem steckenden Pfeil liegen
    REMOVAL_MIN_EMPTY = 0.5   # ... und dort wieder wie die leere Scheibe aussehen

    def _takeout(self, frame, gray, info):
        self._set_reference(gray, frame)
        self._set_empty(gray, frame)
        self.darts_in_board = 0
        self.board_darts = []
        info.update(result="takeout")
        self._remember(frame, info)
        return [{"type": "takeout"}]

    def _blob_mask(self, found, shape):
        mask = np.zeros(shape[:2], np.uint8)
        if found.get("contour") is not None:
            cv2.drawContours(mask, [found["contour"]], -1, 255, thickness=cv2.FILLED)
        pixels = found.get("pixels")
        if pixels is not None and len(pixels):
            xs = np.clip(pixels[:, 0].astype(int), 0, shape[1] - 1)
            ys = np.clip(pixels[:, 1].astype(int), 0, shape[0] - 1)
            mask[ys, xs] = 255
        k = 2 * self.BLOB_DILATE_PX + 1
        return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

    def _remember_dart(self, found, tip, before_gray, before_color):
        """Neuen Pfeil merken und beurteilen, ob er (teilweise) verdeckt sein könnte."""
        mask = self._blob_mask(found, before_gray.shape)
        point = np.asarray(tip["tip_px"], dtype=float)
        distances = []
        for other in self.board_darts:
            ys, xs = np.nonzero(other["mask"])
            if len(xs):
                distances.append((float(np.min(np.hypot(xs - point[0], ys - point[1]))), other["id"]))
        distances.sort()
        nearest = distances[0][0] if distances else None
        uncertain = False
        if distances:
            net_unsure = self.tipnet is not None and tip.get("tip_source") != "Netz"
            uncertain = net_unsure or nearest < self.OCCLUSION_TIP_PX
        occluders = [i for d, i in distances if d < self.OCCLUDER_SEARCH_PX]
        if uncertain and not occluders:
            occluders = [distances[0][1]]
        dart = {"id": self._next_dart_id, "mask": mask, "before_gray": before_gray, "before_color": before_color,
                "uncertain": bool(uncertain), "occluders": occluders,
                "occlusion_px": None if nearest is None else round(nearest, 1)}
        self._next_dart_id += 1
        self.board_darts.append(dart)
        return dart

    def _detect_removal(self, frame, gray, mask, info):
        """Ist seit der Referenz genau ein steckender Pfeil verschwunden? Dann Ereignis 'removed'."""
        if not self.board_darts or self.empty_reference is None:
            return None
        binary = self._clean(self._diff_mask(gray, self.reference, mask))
        changed = cv2.countNonZero(binary)
        if changed < int(self.cfg["min_dart_area"]):
            return None
        best, best_share = None, 0.0
        for dart in self.board_darts:
            share = cv2.countNonZero(cv2.bitwise_and(binary, dart["mask"])) / changed
            if share > best_share:
                best, best_share = dart, share
        if best is None or best_share < self.REMOVAL_MIN_SHARE:
            return None
        region = cv2.bitwise_and(binary, best["mask"]) > 0
        empty_diff = cv2.absdiff(gray, self.empty_reference)[region]
        empty_share = float(np.mean(empty_diff <= int(self.cfg["diff_threshold"]))) if empty_diff.size else 0.0
        info.update(removal_share=round(best_share, 2), removal_empty=round(empty_share, 2))
        if empty_share < self.REMOVAL_MIN_EMPTY:
            return None

        others = [d for d in self.board_darts if d is not best]
        if others and not any(self._still_visible(d, gray) for d in others):
            return self._takeout(frame, gray, info)  # in Wahrheit alle auf einmal gezogen
        self.board_darts.remove(best)
        self.darts_in_board = max(0, self.darts_in_board - 1)
        remeasured, unresolved = [], []
        if best["uncertain"]:
            unresolved.append(best["id"])  # der unsichere Pfeil selbst ist raus: nicht mehr messbar
        remaining = {d["id"] for d in self.board_darts}
        for dart in self.board_darts:
            if not dart["uncertain"] or (dart["occluders"] and best["id"] not in dart["occluders"]):
                continue
            result = self._remeasure(dart, best, frame, gray, mask)
            if result is not None:
                dart["uncertain"] = False
                remeasured.append({"dart_id": dart["id"], **result})
            elif not (set(dart["occluders"]) & remaining):
                dart["uncertain"] = False
                unresolved.append(dart["id"])
        self._set_reference(gray, frame)
        info.update(result=f"Pfeil {best['id']} gezogen", removed_id=best["id"],
                    remeasured=remeasured, unresolved=unresolved)
        self._remember(frame, info)
        events = [{"type": "removed", "dart_id": best["id"], "remeasured": remeasured, "unresolved": unresolved}]
        if self.darts_in_board == 0:
            events += self._takeout(frame, gray, dict(info))
        return events

    def _still_visible(self, dart, gray):
        """Steckt dieser Pfeil noch, d. h. unterscheidet sich seine Fläche von der leeren Scheibe?"""
        region = dart["mask"] > 0
        if not region.any():
            return False
        diff = cv2.absdiff(gray, self.empty_reference)[region]
        return float(np.mean(diff > int(self.cfg["diff_threshold"]))) >= 0.15

    def _remeasure(self, dart, removed, frame, gray, mask):
        """Pfeil neu vermessen, nachdem der Pfeil `removed` (der ihn verdeckt hat) gezogen wurde.

        Vergleichsbild = Scheibe direkt vor diesem Pfeil, aber dort, wo der gezogene Pfeil
        steckte, die leere Scheibe, und dort, wo später geworfene Pfeile stecken, das jetzige
        Bild. Übrig bleibt im Differenzbild nur dieser Pfeil, jetzt ohne Verdeckung.
        """
        ref_gray, ref_color = dart["before_gray"], dart["before_color"]
        if ref_gray is None or ref_color is None or ref_gray.shape != gray.shape:
            return None
        warp = self._align_warp(ref_gray, gray)
        if warp is not None:
            ref_gray, ref_color = self._warp(ref_gray, warp), self._warp(ref_color, warp)
        ref_gray, ref_color = ref_gray.copy(), ref_color.copy()
        gone = removed["mask"] > 0
        ref_gray[gone] = self.empty_reference[gone]
        if self.empty_reference_color is not None:
            ref_color[gone] = self.empty_reference_color[gone]
        current_color = self._soften(frame)
        for other in self.board_darts:
            if other["id"] > dart["id"]:
                later = (other["mask"] > 0) & ~(dart["mask"] > 0)
                ref_gray[later] = gray[later]
                ref_color[later] = current_color[later]
        found = self.locate(frame, gray, ref_gray, ref_color, mask)
        tip = found["tip"]
        if tip is None or tip.get("segment") is None:
            return None
        if self.tipnet is not None:
            tip = self._apply_tipnet(tip, frame, ref_color)
            if tip.get("tip_source") != "Netz":
                return None
        return {**tip["segment"], "tip_px": tip["tip_px"], "x_mm": tip["tip_mm"][0], "y_mm": tip["tip_mm"][1]}

    def locate(self, frame, gray, reference_gray, reference_color, mask) -> dict:
        """Klassische Suche: größte Änderung zur Referenz und ihre Spitze (ohne Zustand zu ändern)."""
        binary = self._clean(self._diff_mask(gray, reference_gray, mask))
        changed = cv2.countNonZero(binary)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(contours, key=cv2.contourArea) if contours else None
        area = float(cv2.contourArea(contour)) if contour is not None else 0.0
        result = {"changed": changed, "contour": contour, "area": area, "tip": None}
        if contour is None or not int(self.cfg["min_dart_area"]) <= area <= int(self.cfg["max_dart_area"]):
            return result
        blob = np.zeros_like(binary)
        cv2.drawContours(blob, [contour], -1, 255, thickness=cv2.FILLED)
        blob = cv2.bitwise_and(blob, binary)
        ys, xs = np.nonzero(blob)
        pixels = np.stack([xs, ys], axis=1).astype(np.float64)
        gathered = self._gather_along_axis(binary, pixels)
        if gathered is not None:
            pixels = gathered
            result["gathered"] = int(len(pixels))
        result["pixels"] = pixels
        result["tip"] = self.find_tip(pixels, self._sensitive_mask(frame, reference_color, mask))
        return result

    def _apply_tipnet(self, tip, frame, reference_color):
        """Spitze mit dem neuronalen Netz verfeinern, wenn es sicher genug ist."""
        anchor = np.array(tip["tip_px"], dtype=float)
        classic_direction = anchor - np.array(tip["tail_px"], dtype=float)
        try:
            prediction = self.tipnet.refine(frame, reference_color, self.h, anchor, self.frame_size,
                                            classic_direction)
        except cv2.error as exc:
            print(f"[dartcam] TipNet-Fehler: {exc}")
            return tip
        if prediction is None:
            return tip
        point, confidence, extra = prediction
        tip = dict(tip)
        tip["tip_ml_coarse_px"] = extra["coarse_px"]
        tip["tip_classic_px"] = tip["tip_px"]
        tip["tip_ml_px"] = [round(float(point[0]), 1), round(float(point[1]), 1)]
        tip["tip_ml_confidence"] = round(float(confidence), 3)
        if confidence < float(self.cfg.get("ml_min_confidence", 0.3)):
            tip["tip_source"] = "klassisch (Netz unsicher)"
            return tip
        # Die Spitze muss auf dem Pfeil liegen, also auf veränderten Pixeln. Liegt der Netz-Punkt
        # auf unveränderter Scheibe (kommt bei ungewohnter Kameraperspektive vor), gilt klassisch.
        on_dart_net = self._changed_near(point, frame, reference_color)
        on_dart_classic = self._changed_near(tip["tip_classic_px"], frame, reference_color)
        tip["tip_ml_on_dart"] = on_dart_net
        if on_dart_net is not None and on_dart_net < self.ON_DART_MIN_PIXELS \
                and (on_dart_classic or 0) >= self.ON_DART_MIN_PIXELS:
            tip["tip_source"] = "klassisch (Netz neben dem Pfeil)"
            return tip
        mm = geometry.apply_homography(self.h, point)
        offset = float(self.cfg.get("tip_offset_mm", 0.0))
        tail_mm = geometry.apply_homography(self.h, np.array(tip["tail_px"], dtype=float))
        length = np.linalg.norm(mm - tail_mm)
        if offset and length > 1e-6:
            mm = mm + (mm - tail_mm) / length * offset
        tip.update(
            tip_px=tip["tip_ml_px"],
            tip_mm=[round(float(mm[0]), 2), round(float(mm[1]), 2)],
            segment=geometry.score_from_mm(float(mm[0]), float(mm[1])),
            tip_source="Netz",
        )
        return tip

    ON_DART_RADIUS_PX = 8
    ON_DART_MIN_PIXELS = 6

    def _changed_near(self, point, frame, reference_color):
        """Anzahl veränderter Pixel (empfindliche Differenz) um `point`, oder None ohne Referenz."""
        if reference_color is None or frame is None:
            return None
        current = self._soften(frame)
        if current.shape != reference_color.shape:
            return None
        r = self.ON_DART_RADIUS_PX
        x, y = int(round(point[0])), int(round(point[1]))
        h, w = current.shape[:2]
        x0, x1, y0, y1 = max(0, x - r), min(w, x + r + 1), max(0, y - r), min(h, y + r + 1)
        if x0 >= x1 or y0 >= y1:
            return 0
        diff = cv2.absdiff(current[y0:y1, x0:x1], reference_color[y0:y1, x0:x1]).max(axis=2)
        return int((diff > int(self.cfg.get("tip_search_threshold", 18))).sum())

    def vanishing_point(self):
        """Bildpunkt, auf den alle Pfeilachsen zulaufen (Fluchtpunkt der Scheibennormalen), oder None."""
        if self.cfg.get("camera_side", "auto") != "auto":
            return None
        foot = self.camera_foot()
        if foot is None or self.h_inv is None:
            return None
        width, height = self.frame_size
        if geometry.estimate_camera_position(self.h, width, height) is None:
            return None  # frontal: kein brauchbarer Fluchtpunkt
        return geometry.apply_homography(self.h_inv, np.asarray(foot, dtype=float))

    GATHER_BAND_PX = 6      # Mindest-Halbbreite des Suchkegels
    GATHER_CONE_DEG = 12.0  # Öffnungswinkel des Suchkegels (Pfeile stecken nicht genau senkrecht)
    GATHER_GAP_PX = 45      # so große Lücken im Schaft werden überbrückt
    GATHER_MAX_ANGLE_DEG = 35.0  # so weit darf die Pfeilachse von der Richtung zum Fluchtpunkt abweichen

    def _gather_along_axis(self, binary, pixels):
        """Abgerissene Teile desselben Pfeils einsammeln.

        Im Differenzbild zerfällt ein Pfeil oft in Flight + einzelne Stücke von Schaft und
        Barrel (Farbe ähnlich wie die Scheibe dahinter). Die größte Kontur ist dann nur der
        Flight und die Spitze würde dort gesucht. Von dort wird schrittweise Richtung Spitze
        (grob: Richtung Fluchtpunkt der Scheibennormalen) in einem schmalen Kegel weiter-
        gesucht; Lücken bis GATHER_GAP_PX werden überbrückt, die Achse wird mitgeführt.
        """
        vanish = self.vanishing_point()
        if vanish is None:
            return None
        ys, xs = np.nonzero(binary)
        if len(xs) == 0:
            return None
        allpix = np.stack([xs, ys], axis=1).astype(np.float64)
        to_vanish = vanish - pixels.mean(axis=0)
        if np.linalg.norm(to_vanish) < 1e-6:
            return None
        to_vanish /= np.linalg.norm(to_vanish)
        # Startachse: Kontur selbst, falls länglich und ungefähr Richtung Fluchtpunkt, sonst Fluchtpunkt
        axis = to_vanish
        if len(pixels) >= 20:
            vx, vy, _, _ = cv2.fitLine(pixels[::4].astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).flatten()
            own = np.array([vx, vy]) * (1 if vx * to_vanish[0] + vy * to_vanish[1] >= 0 else -1)
            spread = (pixels - pixels.mean(axis=0)) @ own
            if np.ptp(spread) > 3 * self.GATHER_BAND_PX and own @ to_vanish > math.cos(math.radians(self.GATHER_MAX_ANGLE_DEG)):
                axis = own
        # nur Pixel in einem breiten Streifen vor dem Flight betrachten (schneller)
        rel = allpix - pixels.mean(axis=0)
        strip = (rel @ to_vanish > -40) & (np.abs(rel @ np.array([-to_vanish[1], to_vanish[0]])) < 220)
        allpix = allpix[strip]
        if len(allpix) == 0:
            return None
        taken = np.zeros(len(allpix), bool)
        selected = pixels
        tan_cone = math.tan(math.radians(self.GATHER_CONE_DEG))
        shaft = np.empty((0, 2))
        for _ in range(40):
            # Spitze des bisher Gefundenen: weitester Punkt entlang der Achse (echter Pixel)
            proj = selected @ axis
            front = proj.max()
            near_front = selected[proj >= front - 3]
            end = near_front.mean(axis=0)
            end = end + axis * (front - end @ axis)
            normal = np.array([-axis[1], axis[0]])
            rel = allpix - end
            along = rel @ axis
            across = np.abs(rel @ normal)
            cand = ~taken & (along > -3) & (along <= self.GATHER_GAP_PX) & \
                (across <= self.GATHER_BAND_PX + tan_cone * np.maximum(along, 0))
            if not cand.any():
                break
            taken |= cand
            new = allpix[cand]
            selected = np.vstack([selected, new])
            shaft = np.vstack([shaft, new])
            if len(shaft) >= 25:  # Achse aus den Schaftstücken nachführen
                vx, vy, _, _ = cv2.fitLine(shaft[::max(1, len(shaft) // 800)].astype(np.float32),
                                           cv2.DIST_L2, 0, 0.01, 0.01).flatten()
                fitted = np.array([vx, vy])
                fitted *= 1 if fitted @ axis >= 0 else -1
                if np.ptp(shaft @ fitted) > 20 and fitted @ to_vanish > math.cos(math.radians(self.GATHER_MAX_ANGLE_DEG)):
                    axis = fitted
        if len(selected) <= len(pixels):
            return None
        return np.unique(selected, axis=0)

    def camera_foot(self):
        """Scheibenpunkt (mm) unter der Kamera, aus der Kalibrierung geschätzt (gecacht)."""
        if self.h is None or self.frame_size is None:
            return None
        if self._foot is None or self._foot[0] != self.frame_size:
            width, height = self.frame_size
            self._foot = (self.frame_size, geometry.camera_foot_point(self.h, width, height))
        return self._foot[1]

    def find_tip(self, pixels: np.ndarray, sensitive=None) -> dict:
        """Spitze aus den Pixeln einer Pfeil-Kontur (Bildkoordinaten).

        Die Pfeilachse wird im Kamerabild angelegt (dort ist der Pfeil unverzerrt;
        entzerrt würde der Flight bei steiler Kamera riesig gestreckt). Welches Ende die
        Spitze ist, entscheidet sich auf der Scheibe: Die Spitze steckt in der Scheibe,
        der Rest des Pfeils ragt Richtung Kamera und erscheint entzerrt deshalb immer
        auf der von der Kamera abgewandten Seite. Bei CAMERA_SIDE = auto wird die
        Kameraposition aus der Kalibrierung geschätzt, sonst die feste Richtung genommen.
        """
        sample = pixels[::max(1, len(pixels) // 2500)]  # Huber-Fit ist teuer, 2500 Punkte reichen
        vx, vy, x0, y0 = cv2.fitLine(sample.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
        if self.h is None:
            return {"line_px": [[float(x0), float(y0)], [float(vx), float(vy)]], "segment": None}

        direction = np.array([vx, vy], dtype=float)
        origin = np.array([x0, y0], dtype=float)
        # Ist nur der Flight zu sehen (breiter als lang), liegt die angepasste Achse quer.
        # Jede Pfeilachse zeigt im Bild ungefähr zum Fluchtpunkt: dann diese Richtung nehmen.
        vanish = self.vanishing_point()
        axis_replaced = False
        if vanish is not None:
            center = pixels.mean(axis=0)
            to_vanish = vanish - center
            if np.linalg.norm(to_vanish) > 1e-6:
                to_vanish /= np.linalg.norm(to_vanish)
                if abs(float(direction @ to_vanish)) < math.cos(math.radians(self.GATHER_MAX_ANGLE_DEG)):
                    direction, origin, axis_replaced = to_vanish, center, True
        projection = (pixels - origin) @ direction
        ends_px = [origin + direction * projection.min(), origin + direction * projection.max()]
        ends_mm = [geometry.apply_homography(self.h, p) for p in ends_px]

        side = self.cfg.get("camera_side", "auto")
        foot = self.camera_foot() if side == "auto" else None
        if foot is not None:
            # näher am Kamera-Fußpunkt = Spitze
            tip_index = 0 if np.linalg.norm(ends_mm[0] - foot) <= np.linalg.norm(ends_mm[1] - foot) else 1
        else:
            vector = np.array(SIDE_VECTORS.get(side, (0.0, 1.0)))
            tip_index = 0 if ends_mm[0] @ vector >= ends_mm[1] @ vector else 1
        tip_px, tail_px = ends_px[tip_index], ends_px[1 - tip_index]
        blob_tip_px = tip_px
        tip_px, extended = self._extend_tip(tip_px, tail_px, sensitive)
        tip = geometry.apply_homography(self.h, tip_px)
        tail = ends_mm[1 - tip_index]

        offset = float(self.cfg.get("tip_offset_mm", 0.0))
        length = np.linalg.norm(tip - tail)
        if offset and length > 1e-6:
            tip = tip + (tip - tail) / length * offset
            tip_px = geometry.apply_homography(self.h_inv, tip)

        result = {
            "tip_mm": [round(float(tip[0]), 2), round(float(tip[1]), 2)],
            "tip_px": [round(float(tip_px[0]), 1), round(float(tip_px[1]), 1)],
            "tail_px": [round(float(tail_px[0]), 1), round(float(tail_px[1]), 1)],
            "blob_tip_px": [round(float(blob_tip_px[0]), 1), round(float(blob_tip_px[1]), 1)],
            "tip_extended_px": int(extended),
            "axis_from_vanishing_point": axis_replaced,
            "segment": geometry.score_from_mm(float(tip[0]), float(tip[1])),
        }
        if foot is not None:
            result["camera_foot_mm"] = [round(float(foot[0]), 1), round(float(foot[1]), 1)]
        return result

    # ------------------------------------------------------------ Debug-Bild

    def _remember(self, frame, info):
        self.last_detection = info
        self.last_debug_frame = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    def render_debug(self):
        """Letzte Auswertung mit Kontur (grün), Pfeilachse (blau) und Spitze (gelb)."""
        if self.last_debug_frame is None:
            return None
        image = self.last_debug_frame.copy()
        info = self.last_detection or {}
        if self.h_inv is not None:
            draw_board_overlay(image, self.h_inv, thin=True)
        if info.get("contour"):
            cv2.drawContours(image, [np.asarray(info["contour"], dtype=np.int32).reshape(-1, 1, 2)], -1, (0, 255, 0), 2)
        if info.get("tip_px") and info.get("tail_px"):
            tip = tuple(int(v) for v in info["tip_px"])
            tail = tuple(int(v) for v in info["tail_px"])
            cv2.line(image, tail, tip, (255, 128, 0), 2)
            if info.get("tip_classic_px"):  # weiß: klassische Spitze, wenn das Netz übernommen hat
                cv2.circle(image, tuple(int(v) for v in info["tip_classic_px"]), 5, (255, 255, 255), 1)
            if info.get("blob_tip_px"):  # magenta: per Schaft-Suche verlängertes Stück
                blob_tip = tuple(int(v) for v in info["blob_tip_px"])
                cv2.line(image, blob_tip, tip, (255, 0, 255), 2)
            cv2.circle(image, tip, 7, (0, 255, 255), 2)
            cv2.circle(image, tip, 2, (0, 255, 255), -1)
        text = str(info.get("result", ""))
        cv2.putText(image, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
        return image


def draw_board_overlay(image, h_inv, thin=False):
    """Zeichnet die berechneten Feldgrenzen (mm -> Pixel) in ein Bild."""
    color = (0, 200, 255)
    width = 1 if thin else 2
    for radius in geometry.RING_RADII:
        pts = geometry.apply_homography(h_inv, geometry.circle_mm(radius, 180))
        cv2.polylines(image, [np.round(pts).astype(np.int32)], True, color, width, cv2.LINE_AA)
    for line in geometry.segment_boundary_lines_mm():
        pts = geometry.apply_homography(h_inv, line)
        cv2.line(image, tuple(np.round(pts[0]).astype(int)), tuple(np.round(pts[1]).astype(int)), color, width, cv2.LINE_AA)
    if not thin:
        for number, pos in geometry.segment_label_positions_mm():
            x, y = np.round(geometry.apply_homography(h_inv, pos)).astype(int)
            cv2.putText(image, str(number), (x - 12, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(image, str(number), (x - 12, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return image
