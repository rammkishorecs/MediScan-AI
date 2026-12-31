
import unittest

from src.recognition.ocr_interface import (
    OCRInterface,
    OCRResult,
)


class DummyOCR(OCRInterface):

    def recognize(self, image_path: str) -> OCRResult:
        return OCRResult(
            text="Sample handwritten text",
            confidence=None,
            engine="DummyOCR",
            status="success"
        )


class TestOCRInterface(unittest.TestCase):

    def test_interface_implementation(self):
        engine = DummyOCR()

        result = engine.recognize("sample.png")

        self.assertEqual(
            result.text,
            "Sample handwritten text"
        )

        self.assertEqual(result.engine, "DummyOCR")
        self.assertEqual(result.status, "success")

    def test_interface_is_abstract(self):
        with self.assertRaises(TypeError):
            OCRInterface()

    def test_result_structure(self):
        result = OCRResult(
            text="Test",
            confidence=0.95,
            engine="TestOCR",
            status="success"
        )

        self.assertEqual(result.text, "Test")
        self.assertEqual(result.confidence, 0.95)


if __name__ == "__main__":
    unittest.main()
