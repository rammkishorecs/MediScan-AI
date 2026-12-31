import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.recognition.ocr_interface import OCRInterface, OCRResult
from src.recognition.recognition_pipeline import (
    RecognitionPipelineResult,
    run_recognition_pipeline,
)


class DummyOCR(OCRInterface):

    def recognize(self, image_path: str) -> OCRResult:
        return OCRResult(
            text="Sample prescription text",
            confidence=0.95,
            engine="DummyOCR",
            status="success",
        )


class InvalidResultOCR(OCRInterface):

    def recognize(self, image_path: str):
        return "Invalid OCR result"


class LowConfidenceOCR(OCRInterface):

    def recognize(self, image_path: str) -> OCRResult:
        return OCRResult(
            text="Uncertain medicine text",
            confidence=0.30,
            engine="LowConfidenceOCR",
            status="success",
        )


class TestRecognitionPipeline(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

        self.test_dir = Path(self.temp_dir.name)
        self.image_path = self.test_dir / "test_prescription.png"
        self.processed_dir = self.test_dir / "processed"

        self.original_image = np.full(
            (300, 500, 3),
            255,
            dtype=np.uint8,
        )

        cv2.putText(
            self.original_image,
            "Sample Prescription",
            (30, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 0),
            2,
        )

        cv2.imwrite(
            str(self.image_path),
            self.original_image,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_successful_recognition_pipeline(self):
        result = run_recognition_pipeline(
            image_path=self.image_path,
            ocr_engine=DummyOCR(),
            processed_dir=self.processed_dir,
            apply_perspective=False,
        )

        self.assertIsInstance(
            result,
            RecognitionPipelineResult,
        )

        self.assertEqual(
            result.ocr_result.text,
            "Sample prescription text",
        )

        self.assertEqual(
            result.ocr_result.engine,
            "DummyOCR",
        )

        self.assertEqual(
            result.ocr_result.status,
            "success",
        )

        self.assertTrue(
            Path(result.processed_image_path).exists()
        )

        self.assertEqual(
            result.preprocessing_metadata["status"],
            "success",
        )

    def test_original_image_is_not_modified(self):
        run_recognition_pipeline(
            image_path=self.image_path,
            ocr_engine=DummyOCR(),
            processed_dir=self.processed_dir,
            apply_perspective=False,
        )

        image_after = cv2.imread(str(self.image_path))

        self.assertTrue(
            np.array_equal(
                self.original_image,
                image_after,
            )
        )

    def test_invalid_ocr_engine_is_rejected(self):
        with self.assertRaises(TypeError):
            run_recognition_pipeline(
                image_path=self.image_path,
                ocr_engine=object(),
                processed_dir=self.processed_dir,
                apply_perspective=False,
            )

    def test_invalid_ocr_result_is_rejected(self):
        with self.assertRaises(TypeError):
            run_recognition_pipeline(
                image_path=self.image_path,
                ocr_engine=InvalidResultOCR(),
                processed_dir=self.processed_dir,
                apply_perspective=False,
            )

    def test_high_confidence_result_still_requires_review(self):
        result = run_recognition_pipeline(
            image_path=self.image_path,
            ocr_engine=DummyOCR(),
            processed_dir=self.processed_dir,
            apply_perspective=False,
        )

        self.assertEqual(
            result.uncertainty_assessment.status,
            "recognized",
        )

        self.assertTrue(
            result.uncertainty_assessment.requires_review
        )

    def test_low_confidence_result_is_flagged(self):
        result = run_recognition_pipeline(
            image_path=self.image_path,
            ocr_engine=LowConfidenceOCR(),
            processed_dir=self.processed_dir,
            apply_perspective=False,
        )

        self.assertEqual(
            result.uncertainty_assessment.status,
            "low_confidence",
        )

        self.assertTrue(
            result.uncertainty_assessment.requires_review
        )


if __name__ == "__main__":
    unittest.main()