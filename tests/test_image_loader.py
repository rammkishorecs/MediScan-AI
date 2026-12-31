
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.preprocessing.image_loader import (
    load_image,
    get_image_info,
)


class TestImageLoader(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.test_image_path = Path(
            "data/synthetic_samples/test_prescription.png"
        )

        cls.test_image_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Create a synthetic prescription-like test image.
        image = np.full(
            (800, 1200, 3),
            255,
            dtype=np.uint8
        )

        cv2.putText(
            image,
            "PRESCRIPTION TEST SAMPLE",
            (100, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 0),
            2
        )

        cv2.putText(
            image,
            "Medicine: SAMPLE",
            (100, 220),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 0),
            2
        )

        cv2.imwrite(
            str(cls.test_image_path),
            image
        )

    def test_load_valid_image(self):
        image = load_image(self.test_image_path)

        self.assertIsNotNone(image)
        self.assertEqual(image.shape, (800, 1200, 3))

    def test_image_information(self):
        image = load_image(self.test_image_path)
        info = get_image_info(image)

        self.assertEqual(info["width"], 1200)
        self.assertEqual(info["height"], 800)
        self.assertEqual(info["channels"], 3)

    def test_missing_image(self):
        with self.assertRaises(FileNotFoundError):
            load_image("data/missing_image.png")

    def test_unsupported_format(self):
        with self.assertRaises(ValueError):
            load_image("data/sample.pdf")


if __name__ == "__main__":
    unittest.main()
