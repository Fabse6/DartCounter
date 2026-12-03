"""Kamera schräg von oben: Kameraposition, Spitzenwahl, Feinjustierung, Bild drehen.

Es wird eine synthetische Lochkamera ~30 cm über und ~25 cm vor der Scheibe simuliert.
"""

import tempfile
import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover
    cv2 = None

if cv2 is not None:
    from dartcam import autocal, geometry
    from dartcam.config import DEFAULTS, Config
    from dartcam.detector import DartDetector

W, H, F = 720, 1280, 900.0
CAMERA = (15.0, 300.0, 250.0)  # mm: leicht rechts, über der Scheibe, vor der Scheibe


def camera_matrix(center=CAMERA):
    """3x4-Projektionsmatrix einer Kamera bei `center`, die aufs Bull schaut (20 unten im Bild)."""
    c = np.asarray(center, dtype=float)
    z = -c / np.linalg.norm(c)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    r = np.stack([x, y, z])
    k = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
    return k @ np.hstack([r, (-r @ c)[:, None]])


def project(p, x, y, z=0.0):
    v = p @ np.array([x, y, z, 1.0])
    return v[:2] / v[2]


def board_to_image_h(p):
    return p[:, [0, 1, 3]]  # Scheibenebene z = 0


def render_board(p):
    """Farbige Dartscheibe (BGR) aus Kamerasicht."""
    mm_per_px = 0.5
    size = int(2 * autocal.TEMPLATE_RADIUS_MM / mm_per_px) + 1
    template, _, _ = autocal._template(mm_per_px)
    top = np.zeros((size, size, 3), np.uint8)
    top[:] = (30, 30, 30)
    top[template == 0.5] = (190, 220, 235)          # creme
    coords = np.arange(size) * mm_per_px - autocal.TEMPLATE_RADIUS_MM
    xs, ys = np.meshgrid(coords, -coords)
    ring = template == 1.0
    idx = (((90.0 - np.degrees(np.arctan2(ys, xs))) % 360 + 9) % 360 // 18).astype(int) % 20
    light = np.isin(np.asarray(geometry.SEGMENT_ORDER)[idx], list(autocal.LIGHT_SEGMENTS))
    top[ring & light] = (60, 160, 40)                # grün
    top[ring & ~light] = (40, 40, 200)               # rot
    template_to_mm = np.linalg.inv(autocal._mm_to_template(mm_per_px))
    warp = board_to_image_h(p) @ template_to_mm
    return cv2.warpPerspective(top, warp, (W, H), borderValue=(70, 80, 90))


@unittest.skipIf(cv2 is None, "OpenCV nicht installiert")
class TestTopView(unittest.TestCase):
    def setUp(self):
        self.p = camera_matrix()
        self.points = [project(self.p, *t) for t in geometry.CALIBRATION_TARGETS_MM]
        self.h = geometry.homography_from_calibration(self.points)

    def test_twenty_is_at_the_bottom_of_the_image(self):
        self.assertGreater(self.points[0][1], self.points[2][1])

    def test_camera_position_is_recovered(self):
        x, y, z = geometry.estimate_camera_position(self.h, W, H)
        self.assertAlmostEqual(x, CAMERA[0], delta=0.5)
        self.assertAlmostEqual(y, CAMERA[1], delta=0.5)
        self.assertAlmostEqual(z, CAMERA[2], delta=0.5)

    def test_frontal_camera_falls_back_to_image_center(self):
        frontal = geometry.homography_from_calibration([(400, 60), (740, 400), (400, 740), (60, 400)])
        self.assertIsNone(geometry.estimate_camera_position(frontal, 800, 800))
        np.testing.assert_allclose(geometry.camera_foot_point(frontal, 800, 800), (0, 0), atol=1e-6)

    def _throw(self, detector, board, tip_mm):
        """Pfeil steckt bei tip_mm, ragt 70 mm senkrecht aus der Scheibe (Richtung Kamera)."""
        frame = board.copy()
        tip = project(self.p, *tip_mm, 0.0)
        tail = project(self.p, *tip_mm, 70.0)
        cv2.line(frame, tuple(np.round(tip).astype(int)), tuple(np.round(tail).astype(int)), (255, 255, 255), 4)
        events = []
        for _ in range(6):
            events += detector.process(frame)
        return [e for e in events if e["type"] == "dart"]

    def test_auto_side_finds_tip_everywhere_on_the_board(self):
        board = np.full((H, W, 3), 60, np.uint8)
        for tip_mm, label in [((0, 103), "T20"), ((0, -103), "T3"), ((-103, 0), "T11"),
                              ((103, 0), "T6"), ((-60, -60), "S16"), ((0, 166), "D20")]:
            detector = DartDetector({**DEFAULTS, "calm_frames": 3, "camera_side": "auto"}, self.h)
            for _ in range(4):
                detector.process(board)
            darts = self._throw(detector, board, tip_mm)
            self.assertEqual(len(darts), 1, tip_mm)
            self.assertEqual(darts[0]["label"], label, tip_mm)
            self.assertLess(np.hypot(darts[0]["x_mm"] - tip_mm[0], darts[0]["y_mm"] - tip_mm[1]), 4.0)

    def test_thin_shaft_is_followed_to_the_tip(self):
        """Nur der Flight ist deutlich zu sehen, Schaft/Spitze dünn und kontrastarm."""
        board = np.full((H, W, 3), 60, np.uint8)
        for tip_mm, label in [((0, 103), "T20"), ((-50, 20), "S14"), ((30, -120), "S17")]:
            detector = DartDetector({**DEFAULTS, "calm_frames": 3}, self.h)
            for _ in range(4):
                detector.process(board)
            frame = board.copy()
            tip = project(self.p, *tip_mm, 0.0)
            mid = project(self.p, *tip_mm, 55.0)
            tail = project(self.p, *tip_mm, 95.0)
            cv2.line(frame, tuple(np.round(tip).astype(int)), tuple(np.round(mid).astype(int)), (95, 95, 95), 2)
            cv2.line(frame, tuple(np.round(mid).astype(int)), tuple(np.round(tail).astype(int)), (255, 120, 0), 14)
            events = []
            for _ in range(6):
                events += detector.process(frame)
            darts = [e for e in events if e["type"] == "dart"]
            self.assertEqual(len(darts), 1, tip_mm)
            self.assertEqual(darts[0]["label"], label, (tip_mm, darts[0]))
            self.assertLess(np.hypot(darts[0]["x_mm"] - tip_mm[0], darts[0]["y_mm"] - tip_mm[1]), 5.0)

    def test_broken_shaft_pieces_are_collected(self):
        """Differenzbild zerfällt: großer Flight, Schaft nur in einzelnen Stücken mit Lücken."""
        board = np.full((H, W, 3), 60, np.uint8)
        for tip_mm, label in [((0, 103), "T20"), ((40, -60), "S2"), ((-80, 10), "S11")]:
            detector = DartDetector({**DEFAULTS, "calm_frames": 3}, self.h)
            for _ in range(4):
                detector.process(board)
            frame = board.copy()
            pts = [project(self.p, *tip_mm, z) for z in (0.0, 20.0, 30.0, 50.0, 62.0, 80.0, 95.0, 120.0)]
            line = lambda a, b, c, t: cv2.line(frame, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), c, t)
            line(pts[0], pts[1], (230, 230, 230), 3)   # Spitze + Barrel-Anfang
            line(pts[2], pts[3], (230, 230, 230), 3)   # Barrel-Stück, Lücke davor
            line(pts[4], pts[5], (230, 230, 230), 3)   # Schaft-Stück
            line(pts[6], pts[7], (255, 120, 0), 30)    # Flight, sehr groß
            events = []
            for _ in range(6):
                events += detector.process(frame)
            darts = [e for e in events if e["type"] == "dart"]
            self.assertEqual(len(darts), 1, tip_mm)
            self.assertEqual(darts[0]["label"], label, (tip_mm, darts[0]))
            self.assertLess(np.hypot(darts[0]["x_mm"] - tip_mm[0], darts[0]["y_mm"] - tip_mm[1]), 5.0)

    def test_camera_wobble_is_compensated(self):
        """Kamera verrutscht beim Einschlag um 0,7 px: ohne Ausrichtung wird jede Kante zur Änderung."""
        board = render_board(self.p)
        detector = DartDetector({**DEFAULTS, "calm_frames": 3}, self.h)
        for _ in range(4):
            detector.process(board)
        shifted = cv2.warpAffine(board, np.float32([[1, 0, 0.3], [0, 1, 0.7]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
        frame = shifted.copy()
        tip, tail = project(self.p, 0, 103, 0.0), project(self.p, 0, 103, 70.0)
        cv2.line(frame, tuple(np.round(tip).astype(int)), tuple(np.round(tail).astype(int)), (255, 255, 255), 4)
        detector.process(shifted)  # Bewegung auslösen
        detector.process(np.zeros_like(board))
        events = []
        for _ in range(6):
            events += detector.process(frame)
        darts = [e for e in events if e["type"] == "dart"]
        self.assertEqual(len(darts), 1)
        self.assertEqual(darts[0]["label"], "T20")
        self.assertGreater(detector.last_detection["aligned_px"], 0.5)

    def _shifted(self, image, dx, dy):
        return cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H), borderMode=cv2.BORDER_REPLICATE)

    def _settle(self, detector, frame, n=6):
        events = []
        detector.process(np.zeros_like(frame))  # Bewegung
        for _ in range(n):
            events += detector.process(frame)
        return events

    def test_calibration_follows_drifting_camera(self):
        """Kamera rutscht bei jedem Wurf 2 px nach unten: die Kalibrierung wandert mit."""
        board = render_board(self.p)
        detector = DartDetector({**DEFAULTS, "calm_frames": 3}, self.h)
        for _ in range(4):
            detector.process(board)
        frame = board
        for step in range(1, 5):
            frame = self._shifted(board, 0.0, 2.0 * step)
            self._settle(detector, frame)
        moved = np.asarray(self.points) + [0.0, 8.0]
        targets = np.asarray(geometry.CALIBRATION_TARGETS_MM)
        error = np.linalg.norm(geometry.apply_homography(detector.h, moved) - targets, axis=1).max()
        self.assertLess(error, 1.0)
        self.assertTrue(detector.homography_tracked)

    def test_camera_shake_is_not_a_takeout(self):
        """Ein Einschlag schüttelt die Kamera kräftig (viel Bewegung) – trotzdem kein Takeout."""
        board = render_board(self.p)
        detector = DartDetector({**DEFAULTS, "calm_frames": 3}, self.h)
        for _ in range(4):
            detector.process(board)
        frame = board.copy()
        draw = lambda img, mm: cv2.line(img, tuple(np.round(project(self.p, *mm, 0.0)).astype(int)),
                                        tuple(np.round(project(self.p, *mm, 70.0)).astype(int)), (255, 255, 255), 4)
        draw(frame, (0, 103))
        self.assertEqual([e["type"] for e in self._settle(detector, frame)], ["dart"])
        second = frame.copy()
        draw(second, (-65, -47))
        second = self._shifted(second, 1.0, 3.0)  # Kamera hat sich dabei verschoben
        for _ in range(3):  # starkes Wackeln
            detector.process(self._shifted(second, 0, 12))
            detector.process(second)
        events = self._settle(detector, second)
        self.assertEqual([e["type"] for e in events], ["dart"], detector.last_detection)
        self.assertEqual(events[0]["label"], "S16")
        empty = self._shifted(board, 1.0, 3.0)
        self.assertEqual([e["type"] for e in self._settle(detector, empty)], ["takeout"])

    def test_wrong_fixed_side_picks_the_flight(self):
        board = np.full((H, W, 3), 60, np.uint8)
        detector = DartDetector({**DEFAULTS, "calm_frames": 3, "camera_side": "bottom"}, self.h)
        for _ in range(4):
            detector.process(board)
        self.assertNotEqual(self._throw(detector, board, (0, 103))[0]["label"], "T20")

    def test_refine_fixes_sloppy_clicks(self):
        frame = render_board(self.p)
        sloppy = [(x + dx, y + dy) for (x, y), (dx, dy) in zip(self.points, [(9, -6), (-7, 8), (6, 7), (-8, -9)])]
        h0 = geometry.homography_from_calibration(sloppy)
        result = autocal.refine_homography(frame, h0)
        self.assertTrue(result["ok"], result["reason"])
        self.assertGreater(result["score"], result["score_before"])
        targets = np.asarray(geometry.CALIBRATION_TARGETS_MM)
        error_before = np.linalg.norm(geometry.apply_homography(h0, np.asarray(self.points)) - targets, axis=1).max()
        error_after = np.linalg.norm(geometry.apply_homography(result["h"], np.asarray(self.points)) - targets,
                                     axis=1).max()
        self.assertGreater(error_before, 8.0)
        self.assertLess(error_after, 2.0)

    def test_refine_rejects_image_without_board(self):
        frame = np.random.default_rng(1).integers(0, 255, (H, W, 3), dtype=np.uint8)
        result = autocal.refine_homography(frame, self.h)
        self.assertFalse(result["ok"])
        np.testing.assert_allclose(result["h"], self.h)


@unittest.skipIf(cv2 is None, "OpenCV nicht installiert")
class TestAutoRefine(unittest.TestCase):
    def test_drifted_calibration_is_corrected_when_board_is_empty(self):
        from dartcam.service import CameraService
        p = camera_matrix()
        true_points = [project(p, *t) for t in geometry.CALIBRATION_TARGETS_MM]
        drifted = [[x + 4, y + 5] for x, y in true_points]  # Handy ist etwas gerutscht
        frame = render_board(p)
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(Path(tmp) / "config.json")
            config.update({"calibration_points": drifted, "calibration_size": [W, H]})
            service = CameraService(config)
            service._apply_calibration(frame.shape)
            service._auto_refine(frame, service.detector.h.copy())
            self.assertTrue(service.last_auto_refine["ok"], service.last_auto_refine)
            np.testing.assert_allclose(config.get("calibration_points"), true_points, atol=1.5)

    def test_not_applied_when_darts_were_thrown_meanwhile(self):
        from dartcam.service import CameraService
        p = camera_matrix()
        drifted = [[x + 4, y + 5] for x, y in (project(p, *t) for t in geometry.CALIBRATION_TARGETS_MM)]
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(Path(tmp) / "config.json")
            config.update({"calibration_points": drifted, "calibration_size": [W, H]})
            service = CameraService(config)
            frame = render_board(p)
            service._apply_calibration(frame.shape)
            service.detector.darts_in_board = 1
            service._auto_refine(frame, service.detector.h.copy())
            self.assertFalse(service.last_auto_refine["ok"])
            self.assertEqual(config.get("calibration_points"), drifted)


@unittest.skipIf(cv2 is None, "OpenCV nicht installiert")
class TestRotation(unittest.TestCase):
    def test_calibration_follows_rotation(self):
        from dartcam.service import CameraService
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(Path(tmp) / "config.json")
            config.update({"calibration_points": [[10, 20], [700, 30], [400, 1200], [5, 600]],
                           "calibration_size": [720, 1280]})
            service = CameraService(config)
            service.update_config({"rotation": "180"})
            self.assertEqual(config.get("calibration_size"), [720, 1280])
            self.assertEqual(config.get("calibration_points")[0], [709, 1259])
            service.update_config({"rotation": "270"})  # +90° im Uhrzeigersinn
            self.assertEqual(config.get("calibration_size"), [1280, 720])
            service.update_config({"rotation": "0"})
            self.assertEqual(config.get("calibration_points")[0], [10, 20])

    def test_rotated_frame_maps_points_like_rotate_calibration(self):
        frame = np.zeros((4, 6), np.uint8)
        frame[1, 2] = 255  # x=2, y=1
        rotated = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        ys, xs = np.nonzero(rotated)
        self.assertEqual((int(xs[0]), int(ys[0])), (4 - 1 - 1, 2))


if __name__ == "__main__":
    unittest.main()
