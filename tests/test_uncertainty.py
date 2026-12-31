import unittest

from src.recognition.ocr_interface import OCRResult
from src.recognition.uncertainty import assess_ocr_result


class TestUncertaintyAssessment(unittest.TestCase):

    def test_high_confidence_still_requires_review(self):
        result = OCRResult(
            text="T. oxetol 300",
            confidence=0.95,
            engine="DummyOCR",
            status="success",
        )

        assessment = assess_ocr_result(result)

        self.assertEqual(assessment.status, "recognized")
        self.assertTrue(assessment.requires_review)

    def test_low_confidence_requires_review(self):
        result = OCRResult(
            text="T. oxetol 300",
            confidence=0.45,
            engine="DummyOCR",
            status="success",
        )

        assessment = assess_ocr_result(result)

        self.assertEqual(assessment.status, "low_confidence")
        self.assertTrue(assessment.requires_review)

    def test_missing_confidence_requires_review(self):
        result = OCRResult(
            text="Sample text",
            confidence=None,
            engine="DummyOCR",
            status="success",
        )

        assessment = assess_ocr_result(result)

        self.assertEqual(
            assessment.status,
            "confidence_unavailable",
        )
        self.assertTrue(assessment.requires_review)

    def test_empty_text_is_unreadable(self):
        result = OCRResult(
            text="",
            confidence=0.90,
            engine="DummyOCR",
            status="success",
        )

        assessment = assess_ocr_result(result)

        self.assertEqual(assessment.status, "unreadable")
        self.assertTrue(assessment.requires_review)

    def test_whitespace_text_is_unreadable(self):
        result = OCRResult(
            text="   ",
            confidence=0.90,
            engine="DummyOCR",
            status="success",
        )

        assessment = assess_ocr_result(result)

        self.assertEqual(assessment.status, "unreadable")
        self.assertTrue(assessment.requires_review)

    def test_failed_recognition_requires_review(self):
        result = OCRResult(
            text="Sample text",
            confidence=0.90,
            engine="DummyOCR",
            status="failed",
        )

        assessment = assess_ocr_result(result)

        self.assertEqual(
            assessment.status,
            "recognition_failed",
        )
        self.assertTrue(assessment.requires_review)

    def test_invalid_confidence_above_one_is_rejected(self):
        result = OCRResult(
            text="Sample text",
            confidence=1.5,
            engine="DummyOCR",
            status="success",
        )

        with self.assertRaises(ValueError):
            assess_ocr_result(result)

    def test_invalid_negative_confidence_is_rejected(self):
        result = OCRResult(
            text="Sample text",
            confidence=-0.2,
            engine="DummyOCR",
            status="success",
        )

        with self.assertRaises(ValueError):
            assess_ocr_result(result)

    def test_invalid_threshold_is_rejected(self):
        result = OCRResult(
            text="Sample text",
            confidence=0.90,
            engine="DummyOCR",
            status="success",
        )

        with self.assertRaises(ValueError):
            assess_ocr_result(result, confidence_threshold=1.5)

    def test_invalid_result_type_is_rejected(self):
        with self.assertRaises(TypeError):
            assess_ocr_result("Invalid result")


if __name__ == "__main__":
    unittest.main()