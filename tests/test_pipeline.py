
import unittest
from pathlib import Path

import cv2

from src.preprocessing.pipeline import (
    preprocess_prescription,
    save_processed_image,
)


class TestPreprocessingPipeline(unittest.TestCase):

    def setUp(self):
        self.input_path = Path(
            "data/synthetic_samples/test_prescription.png"
        )

        self.output_path = Path(
            "data/processed/pipeline_test.png"
        )

    def test_complete_pipeline(self):
        processed, metadata = preprocess_prescription(
            self.input_path
        )

        self.assertIsNotNone(processed)
        self.assertEqual(len(processed.shape), 2)
        self.assertEqual(metadata["status"], "success")
        self.assertEqual(metadata["output_channels"], 1)

    def test_pipeline_without_perspective(self):
        processed, metadata = preprocess_prescription(
            self.input_path,
            apply_perspective=False
        )

        self.assertIsNotNone(processed)
        self.assertFalse(metadata["perspective_attempted"])
        self.assertFalse(metadata["perspective_corrected"])

    def test_save_processed_image(self):
        processed, _ = preprocess_prescription(
            self.input_path
        )

        saved_path = save_processed_image(
            processed,
            self.output_path
        )

        self.assertTrue(saved_path.exists())

        saved_image = cv2.imread(
            str(saved_path),
            cv2.IMREAD_GRAYSCALE
        )

        self.assertIsNotNone(saved_image)


if __name__ == "__main__":
    unittest.main()
