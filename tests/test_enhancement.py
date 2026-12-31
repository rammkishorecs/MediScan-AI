
import unittest

import numpy as np

from src.preprocessing.enhancement import (
    convert_to_grayscale,
    remove_noise,
    improve_contrast,
    enhance_prescription,
)


class TestEnhancement(unittest.TestCase):

    def setUp(self):
        self.image = np.full(
            (800, 1200, 3),
            255,
            dtype=np.uint8
        )

        # Add synthetic dark handwriting-like marks.
        self.image[100:110, 100:500] = 0
        self.image[200:210, 150:600] = 40

    def test_grayscale_conversion(self):
        result = convert_to_grayscale(self.image)

        self.assertEqual(result.shape, (800, 1200))
        self.assertEqual(result.dtype, np.uint8)

    def test_gaussian_noise_removal(self):
        grayscale = convert_to_grayscale(self.image)
        result = remove_noise(grayscale, "gaussian")

        self.assertEqual(result.shape, grayscale.shape)

    def test_median_noise_removal(self):
        grayscale = convert_to_grayscale(self.image)
        result = remove_noise(grayscale, "median")

        self.assertEqual(result.shape, grayscale.shape)

    def test_unsupported_noise_method(self):
        with self.assertRaises(ValueError):
            remove_noise(self.image, "invalid")

    def test_contrast_enhancement(self):
        grayscale = convert_to_grayscale(self.image)
        result = improve_contrast(grayscale)

        self.assertEqual(result.shape, grayscale.shape)

    def test_complete_enhancement(self):
        result = enhance_prescription(self.image)

        self.assertEqual(result.shape, (800, 1200))
        self.assertEqual(result.dtype, np.uint8)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            enhance_prescription(None)


if __name__ == "__main__":
    unittest.main()
