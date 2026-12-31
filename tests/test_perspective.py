
import unittest

import cv2
import numpy as np

from src.preprocessing.perspective import (
    order_points,
    four_point_transform,
    detect_document,
    correct_perspective,
)


class TestPerspective(unittest.TestCase):

    def setUp(self):
        self.image = np.zeros(
            (600, 800, 3),
            dtype=np.uint8
        )

        self.corners = np.array([
            [150, 100],
            [650, 120],
            [630, 500],
            [170, 480]
        ], dtype=np.float32)

        cv2.fillConvexPoly(
            self.image,
            self.corners.astype(np.int32),
            (255, 255, 255)
        )

        cv2.putText(
            self.image,
            "PRESCRIPTION",
            (230, 250),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 0, 0),
            3
        )

    def test_order_points(self):
        unordered = np.array([
            [650, 120],
            [150, 100],
            [170, 480],
            [630, 500]
        ], dtype=np.float32)

        result = order_points(unordered)

        self.assertEqual(result.shape, (4, 2))

        self.assertTrue(
            np.array_equal(result[0], [150, 100])
        )

    def test_four_point_transform(self):
        result = four_point_transform(
            self.image,
            self.corners
        )

        self.assertIsNotNone(result)
        self.assertEqual(len(result.shape), 3)
        self.assertGreater(result.shape[0], 0)
        self.assertGreater(result.shape[1], 0)

    def test_document_detection(self):
        result = detect_document(self.image)

        self.assertIsNotNone(result)
        self.assertEqual(result.shape, (4, 2))

    def test_automatic_correction(self):
        corrected, success = correct_perspective(
            self.image
        )

        self.assertTrue(success)
        self.assertIsNotNone(corrected)

    def test_invalid_image(self):
        with self.assertRaises(ValueError):
            detect_document(None)

    def test_invalid_corner_count(self):
        invalid_points = np.array([
            [10, 10],
            [100, 10],
            [100, 100]
        ], dtype=np.float32)

        with self.assertRaises(ValueError):
            order_points(invalid_points)


if __name__ == "__main__":
    unittest.main()
