"""TipNet: Ausschnitt-Geometrie, Heatmap-Auswertung und Einbindung in den Detektor."""

import unittest

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover
    cv2 = None

if cv2 is not None:
    from dartcam import geometry, tipnet
    from dartcam.config import DEFAULTS
    from dartcam.detector import DartDetector


@unittest.skipIf(cv2 is None, "OpenCV nicht installiert")
class TestCrop(unittest.TestCase):
    def test_anchor_lands_in_center_and_direction_points_up(self):
        anchor, direction = np.array([300.0, 500.0]), np.array([3.0, -4.0])
        m = tipnet.crop_matrix(anchor, direction)
        center = m[:, :2] @ anchor + m[:, 2]
        np.testing.assert_allclose(center, [tipnet.INPUT_PX / 2, tipnet.INPUT_PX * tipnet.ANCHOR_Y], atol=1e-9)
        ahead = m[:, :2] @ (anchor + direction / 5 * 10) + m[:, 2]  # 10 px Richtung Spitze
        scale = tipnet.INPUT_PX / tipnet.CROP_PX  # Standardgröße
        np.testing.assert_allclose(ahead - center, [0, -10 * scale], atol=1e-9)

    def test_crop_to_image_roundtrip(self):
        m = tipnet.crop_matrix([123.0, 456.0], [-1.0, 0.3])
        p = np.array([140.0, 470.0])
        q = m[:, :2] @ p + m[:, 2]
        np.testing.assert_allclose(tipnet.crop_to_image(q, m), p, atol=1e-9)

    def test_crop_contains_marked_pixel(self):
        img = np.zeros((400, 400, 3), np.uint8)
        cv2.circle(img, (210, 180), 3, (255, 255, 255), -1)
        anchor, direction = np.array([200.0, 200.0]), np.array([0.0, -1.0])
        x, m = tipnet.make_input(img, img, anchor, direction)
        self.assertEqual(x.shape, (1, 6, tipnet.INPUT_PX, tipnet.INPUT_PX))
        ys, xs = np.unravel_index(np.argmax(x[0, 0]), x.shape[2:])
        np.testing.assert_allclose(tipnet.crop_to_image((xs, ys), m), (210, 180), atol=2.0)

    def test_decode_heatmap_peak(self):
        logits = np.full((tipnet.HEATMAP_PX, tipnet.HEATMAP_PX), -10.0)
        logits[7, 20] = 10.0
        point, confidence = tipnet.decode_heatmap(logits)
        np.testing.assert_allclose(point, [(20 + 0.5) * tipnet.STRIDE, (7 + 0.5) * tipnet.STRIDE], atol=1e-6)
        self.assertGreater(confidence, 0.99)


class TestCropParams(unittest.TestCase):
    def test_direction_points_towards_camera_side_and_size_follows_scale(self):
        import test_dartcam_topview as tv
        p = tv.camera_matrix()
        h = geometry.homography_from_calibration([tv.project(p, *t) for t in geometry.CALIBRATION_TARGETS_MM])
        tip = tv.project(p, 0, 0, 0)
        flight = tv.project(p, 0, 0, 80)       # Pfeil ragt zur Kamera
        direction, crop_px = tipnet.crop_params(h, flight, (tv.W, tv.H))
        to_tip = (tip - flight) / np.linalg.norm(tip - flight)
        self.assertGreater(float(direction @ to_tip / np.linalg.norm(direction)), 0.97)
        near = tipnet.crop_params(h, tv.project(p, 0, 150, 0), (tv.W, tv.H))[1]
        far = tipnet.crop_params(h, tv.project(p, 0, -150, 0), (tv.W, tv.H))[1]
        self.assertGreater(near, far)  # nah an der Kamera größerer Ausschnitt


class FakeNet:
    """Tut so, als hätte das Netz die Spitze bei `point` gefunden."""

    def __init__(self, point, confidence):
        self.point, self.confidence = np.asarray(point, float), confidence
        self.calls = 0

    def refine(self, current, reference, h, anchor, frame_size, fallback_direction=None):
        self.calls += 1
        return self.point, self.confidence, {"coarse_px": list(self.point)}


@unittest.skipIf(cv2 is None, "OpenCV nicht installiert")
class TestDetectorIntegration(unittest.TestCase):
    SCALE, CENTER = 2.0, 400

    def mm_to_px(self, x, y):
        return int(round(self.CENTER + x * self.SCALE)), int(round(self.CENTER - y * self.SCALE))

    def run_throw(self, net, mark_net_point=True, **cfg):
        h = geometry.homography_from_calibration(
            [self.mm_to_px(*p) for p in [(0, 170), (170, 0), (0, -170), (-170, 0)]])
        detector = DartDetector({**DEFAULTS, "calm_frames": 3, "camera_side": "bottom", **cfg}, h, tipnet=net)
        board = np.full((800, 800, 3), 90, np.uint8)
        for _ in range(4):
            detector.process(board)
        frame = board.copy()
        cv2.line(frame, self.mm_to_px(0, 103), self.mm_to_px(0, 148), (230, 230, 230), 5)
        if mark_net_point and net is not None:  # dort, wo das Netz die Spitze sieht, ist auch etwas
            cv2.circle(frame, tuple(int(v) for v in net.point), 3, (200, 200, 200), -1)
        events = []
        for _ in range(6):
            events += detector.process(frame)
        return [e for e in events if e["type"] == "dart"][0], detector

    def test_confident_net_overrides_classic(self):
        net = FakeNet(self.mm_to_px(0, -103), 0.9)  # Netz sagt T3
        dart, detector = self.run_throw(net)
        self.assertEqual(net.calls, 1)
        self.assertEqual(dart["label"], "T3")
        self.assertEqual(detector.last_detection["tip_source"], "Netz")
        self.assertIsNotNone(detector.render_debug())

    def test_unsure_net_keeps_classic(self):
        net = FakeNet(self.mm_to_px(0, -103), 0.1)
        dart, detector = self.run_throw(net, ml_min_confidence=0.3)
        self.assertEqual(dart["label"], "T20")
        self.assertIn("unsicher", detector.last_detection["tip_source"])

    def test_net_point_off_the_dart_is_ignored(self):
        net = FakeNet(self.mm_to_px(0, -103), 0.9)  # Netz zeigt auf leere Scheibe
        dart, detector = self.run_throw(net, mark_net_point=False)
        self.assertEqual(dart["label"], "T20")
        self.assertIn("neben dem Pfeil", detector.last_detection["tip_source"])

    def test_without_net_classic(self):
        dart, _ = self.run_throw(None)
        self.assertEqual(dart["label"], "T20")


if __name__ == "__main__":
    unittest.main()
