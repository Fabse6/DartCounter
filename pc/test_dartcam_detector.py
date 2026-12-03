"""Detektor-Test mit synthetischen Bildern (keine Kamera nötig, wird ohne OpenCV übersprungen)."""

import unittest

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover
    cv2 = None

if cv2 is not None:
    from dartcam import geometry
    from dartcam.config import DEFAULTS
    from dartcam.detector import DartDetector

# Bild 800x800, Bull in der Mitte, 2 px pro mm, y im Bild nach unten
SIZE = 800
CENTER = 400
SCALE = 2.0


def mm_to_px(x, y):
    return int(round(CENTER + x * SCALE)), int(round(CENTER - y * SCALE))


CALIBRATION_PX = [mm_to_px(*p) for p in [(0, 170), (170, 0), (0, -170), (-170, 0)]] if cv2 else None


def empty_board():
    frame = np.full((SIZE, SIZE, 3), 90, dtype=np.uint8)
    cv2.circle(frame, (CENTER, CENTER), int(170 * SCALE), (60, 60, 60), 2)
    return frame


def with_dart(frame, tip_mm, direction=(0, 1), length_mm=45):
    """Pfeil als dicke Linie. Spitze bei tip_mm, Schaft in `direction` (mm, weg von der Kamera)."""
    out = frame.copy()
    tail = (tip_mm[0] + direction[0] * length_mm, tip_mm[1] + direction[1] * length_mm)
    cv2.line(out, mm_to_px(*tip_mm), mm_to_px(*tail), (230, 230, 230), 5)
    return out


@unittest.skipIf(cv2 is None, "OpenCV nicht installiert")
class TestDartDetector(unittest.TestCase):
    def make_detector(self, **overrides):
        cfg = {**DEFAULTS, "calm_frames": 3, "camera_side": "bottom", **overrides}
        h = geometry.homography_from_calibration(CALIBRATION_PX)
        return DartDetector(cfg, h)

    def feed(self, detector, frame, times):
        events = []
        for _ in range(times):
            events += detector.process(frame)
        return events

    def throw(self, detector, frame):
        return self.feed(detector, frame, 6)

    def test_detects_dart_and_tip_towards_camera_side(self):
        detector = self.make_detector()
        board = empty_board()
        self.assertEqual(self.feed(detector, board, 5), [])

        events = self.throw(detector, with_dart(board, (0, 103)))  # Spitze im T20, Schaft nach oben
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "dart")
        self.assertEqual(events[0]["label"], "T20")
        self.assertEqual(detector.darts_in_board, 1)

    def test_camera_side_flips_tip(self):
        # Gleicher Pfeil, aber Kamera "oben": dann wäre das obere Ende die Spitze (außerhalb T20)
        detector = self.make_detector(camera_side="top")
        board = empty_board()
        self.feed(detector, board, 5)
        events = self.throw(detector, with_dart(board, (0, 103)))
        self.assertEqual(len(events), 1)
        self.assertNotEqual(events[0]["label"], "T20")
        self.assertGreater(events[0]["y_mm"], 130)

    def test_three_darts_then_takeout_resets_reference(self):
        detector = self.make_detector()
        board = empty_board()
        self.feed(detector, board, 5)

        frame = board
        labels = []
        for tip in [(0, 103), (-60, 0), (40, 0)]:
            frame = with_dart(frame, tip)
            labels += [e["label"] for e in self.throw(detector, frame) if e["type"] == "dart"]
        self.assertEqual(labels, ["T20", "S11", "S6"])
        self.assertEqual(detector.darts_in_board, 3)

        # Hand vor der Scheibe (große Bewegung), danach leere Scheibe
        hand = board.copy()
        cv2.rectangle(hand, (150, 150), (650, 650), (20, 20, 20), -1)
        events = self.feed(detector, hand, 1) + self.feed(detector, board, 6)
        self.assertEqual([e["type"] for e in events], ["takeout"])
        self.assertEqual(detector.darts_in_board, 0)

        # Nach dem Takeout wird ein neuer Pfeil wieder normal erkannt
        events = self.throw(detector, with_dart(board, (0, -166)))
        self.assertEqual([e["label"] for e in events], ["D3"])

    def test_noise_is_ignored(self):
        detector = self.make_detector()
        board = empty_board()
        self.feed(detector, board, 5)
        speck = board.copy()
        speck[400:403, 300:303] = 255
        self.assertEqual(self.throw(detector, speck), [])

    def test_not_calibrated_reports_nothing(self):
        detector = DartDetector({**DEFAULTS, "calm_frames": 3})
        board = empty_board()
        self.feed(detector, board, 5)
        self.assertEqual(self.throw(detector, with_dart(board, (0, 103))), [])
        self.assertIn("nicht kalibriert", detector.last_detection["result"])
        self.assertIsNotNone(detector.render_debug())


if __name__ == "__main__":
    unittest.main()
