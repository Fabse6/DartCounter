"""Tests für Feldberechnung und Homographie (ohne Kamera, ohne OpenCV)."""

import math
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

if np is not None:
    from dartcam import geometry
    from dartcam.geometry import score_from_mm


def polar(radius, segment_center_number):
    """Punkt in mm mittig in einem Segment bei gegebenem Radius."""
    index = geometry.SEGMENT_ORDER.index(segment_center_number)
    angle = math.radians(90 - 18 * index)
    return radius * math.cos(angle), radius * math.sin(angle)


@unittest.skipIf(np is None, "numpy nicht installiert")
class TestScoreFromMm(unittest.TestCase):
    def assertField(self, x, y, label, score):
        result = score_from_mm(x, y)
        self.assertEqual((result["label"], result["score"]), (label, score), f"bei ({x:.1f}, {y:.1f})")

    def test_bulls(self):
        self.assertField(0, 0, "Bull", 50)
        self.assertField(6.0, 0, "Bull", 50)
        self.assertField(0, -10, "25", 25)
        self.assertField(15.0, 0, "25", 25)

    def test_cardinal_segments(self):
        self.assertField(0, 50, "S20", 20)
        self.assertField(50, 0, "S6", 6)
        self.assertField(0, -50, "S3", 3)
        self.assertField(-50, 0, "S11", 11)

    def test_every_segment_single_treble_double(self):
        for number in geometry.SEGMENT_ORDER:
            with self.subTest(number=number):
                self.assertField(*polar(60, number), f"S{number}", number)
                self.assertField(*polar(103, number), f"T{number}", 3 * number)
                self.assertField(*polar(140, number), f"S{number}", number)
                self.assertField(*polar(166, number), f"D{number}", 2 * number)

    def test_outside_is_miss(self):
        self.assertField(0, 171, "Miss", 0)
        self.assertField(*polar(200, 5), "Miss", 0)

    def test_ring_boundaries(self):
        self.assertField(0, 98.9, "S20", 20)
        self.assertField(0, 99.1, "T20", 60)
        self.assertField(0, 106.9, "T20", 60)
        self.assertField(0, 107.1, "S20", 20)
        self.assertField(0, 162.1, "D20", 40)
        self.assertField(0, 169.9, "D20", 40)

    def test_segment_boundaries(self):
        # Grenze 20|1 liegt 9° rechts von oben
        r = 60
        for offset, expected in ((-0.5, "S20"), (0.5, "S1")):
            angle = math.radians(90 - 9 - offset)
            self.assertField(r * math.cos(angle), r * math.sin(angle), expected, int(expected[1:]))
        # Grenze 5|20 liegt 9° links von oben
        for offset, expected in ((-0.5, "S20"), (0.5, "S5")):
            angle = math.radians(90 + 9 + offset)
            self.assertField(r * math.cos(angle), r * math.sin(angle), expected, int(expected[1:]))

    def test_make_segment_validation(self):
        self.assertEqual(geometry.make_segment(25, 2)["score"], 50)
        self.assertEqual(geometry.make_segment(0, 3)["label"], "Miss")
        for bad in ((25, 3), (21, 1), (5, 4)):
            with self.assertRaises(ValueError):
                geometry.make_segment(*bad)


@unittest.skipIf(np is None, "numpy nicht installiert")
class TestHomography(unittest.TestCase):
    # Eine "echte" perspektivische Abbildung mm -> Pixel (schräg, verzerrt)
    TRUE_MM_TO_PX = None

    @classmethod
    def setUpClass(cls):
        cls.TRUE_MM_TO_PX = np.array([
            [1.8, 0.35, 640.0],
            [-0.12, -1.55, 380.0],
            [0.0004, -0.0011, 1.0],
        ])

    def to_px(self, mm_points):
        return geometry.apply_homography(self.TRUE_MM_TO_PX, mm_points)

    def test_identity(self):
        pts = [(0, 0), (1, 0), (0, 1), (1, 1)]
        h = geometry.compute_homography(pts, pts)
        np.testing.assert_allclose(h, np.eye(3), atol=1e-9)

    def test_maps_calibration_points_exactly(self):
        image_points = self.to_px(geometry.CALIBRATION_TARGETS_MM)
        h = geometry.homography_from_calibration(image_points)
        np.testing.assert_allclose(
            geometry.apply_homography(h, image_points), geometry.CALIBRATION_TARGETS_MM, atol=1e-6
        )

    def test_recovers_perspective_for_other_points(self):
        image_points = self.to_px(geometry.CALIBRATION_TARGETS_MM)
        h = geometry.homography_from_calibration(image_points)
        mm = np.array([(0, 0), (30, -80), (-120, 45), (101, 102), (0, 103)], dtype=float)
        np.testing.assert_allclose(geometry.apply_homography(h, self.to_px(mm)), mm, atol=1e-5)

    def test_full_pipeline_pixel_to_field(self):
        image_points = self.to_px(geometry.CALIBRATION_TARGETS_MM)
        h = geometry.homography_from_calibration(image_points)
        for mm, label in (((0, 103), "T20"), (polar(166, 6), "D6"), ((0, 0), "Bull"), (polar(60, 19), "S19")):
            with self.subTest(label=label):
                pixel = self.to_px(mm)
                x, y = geometry.apply_homography(h, pixel)
                self.assertEqual(score_from_mm(x, y)["label"], label)

    def test_inverse_roundtrip(self):
        image_points = self.to_px(geometry.CALIBRATION_TARGETS_MM)
        h = geometry.homography_from_calibration(image_points)
        pixel = np.array([[500.0, 300.0], [700.0, 420.0]])
        back = geometry.apply_homography(np.linalg.inv(h), geometry.apply_homography(h, pixel))
        np.testing.assert_allclose(back, pixel, atol=1e-6)

    def test_single_point_shape(self):
        h = np.eye(3)
        self.assertEqual(geometry.apply_homography(h, (3, 4)).shape, (2,))

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            geometry.homography_from_calibration([(0, 0), (1, 1), (2, 2)])
        with self.assertRaises(ValueError):  # alle Punkte auf einer Linie
            geometry.homography_from_calibration([(0, 0), (1, 1), (2, 2), (3, 3)])


if __name__ == "__main__":
    unittest.main()
