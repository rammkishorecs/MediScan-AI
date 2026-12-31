
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.recognition.ocr_interface import OCRResult
from src.recognition.trocr_adapter import TrOCRAdapter
from src.recognition.paddleocr_adapter import PaddleOCRAdapter


class TestTrOCRAdapter(unittest.TestCase):
     
     
    def test_max_new_tokens_is_passed_to_model(self):
        from unittest.mock import MagicMock
        from PIL import Image
        from pathlib import Path
        from tempfile import TemporaryDirectory

        adapter = TrOCRAdapter.__new__(TrOCRAdapter)

        adapter.torch = MagicMock()
        adapter.device = "cpu"
        adapter.max_new_tokens = 128

        adapter.processor = MagicMock()
        adapter.processor.return_value.pixel_values.to.return_value = (
            MagicMock()
        )
        adapter.processor.batch_decode.return_value = ["Sample text"]

        adapter.model = MagicMock()
        adapter.model.generate.return_value = MagicMock()

        with TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "sample.png"

            Image.new(
                "RGB",
                (100, 50),
                "white",
            ).save(image_path)

            result = adapter.recognize(str(image_path))

        adapter.model.generate.assert_called_once()

        _, kwargs = adapter.model.generate.call_args

        self.assertEqual(kwargs["max_new_tokens"], 128)
        self.assertEqual(result.text, "Sample text")

     
    def test_default_max_new_tokens(self):
        from unittest.mock import patch, MagicMock

        with patch.dict(
            "sys.modules",
            {
                "torch": MagicMock(),
                "transformers": MagicMock(),
            },
        ):
            adapter = TrOCRAdapter.__new__(TrOCRAdapter)
            adapter.max_new_tokens = 64

            self.assertEqual(adapter.max_new_tokens, 64)

    def test_custom_max_new_tokens(self):
        adapter = TrOCRAdapter.__new__(TrOCRAdapter)
        adapter.max_new_tokens = 128

        self.assertEqual(adapter.max_new_tokens, 128)

    def test_invalid_max_new_tokens(self):
        invalid_values = [0, -1, 1.5, True, False]

        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TrOCRAdapter(max_new_tokens=value)


    def test_missing_image_raises_error(self):
        adapter = TrOCRAdapter.__new__(TrOCRAdapter)

        with self.assertRaises(FileNotFoundError):
            adapter.recognize("missing_image.png")

    def test_successful_recognition(self):
        adapter = TrOCRAdapter.__new__(TrOCRAdapter)

        adapter.device = "cpu"
        adapter.torch = MagicMock()
        adapter.processor = MagicMock()
        adapter.model = MagicMock()
        adapter.max_new_tokens = 64
        adapter.processor.return_value.pixel_values.to.return_value = (
            "mock_pixels"
        )
        adapter.model.generate.return_value = ["mock_ids"]
        adapter.processor.batch_decode.return_value = [
            "T. oxetol 300"
        ]

        fake_image = MagicMock()
        fake_image.__enter__.return_value = fake_image
        fake_image.convert.return_value = fake_image

        with patch(
            "src.recognition.trocr_adapter.Image.open",
            return_value=fake_image,
        ):
            with patch.object(Path, "is_file", return_value=True):
                result = adapter.recognize("sample.png")

        self.assertIsInstance(result, OCRResult)
        self.assertEqual(result.text, "T. oxetol 300")
        self.assertEqual(result.engine, "TrOCR")
        self.assertEqual(result.status, "success")
        self.assertIsNone(result.confidence)


class TestPaddleOCRAdapter(unittest.TestCase):

    def setUp(self):
        self.adapter = PaddleOCRAdapter.__new__(
            PaddleOCRAdapter
        )
        self.adapter.ocr = MagicMock()

    def test_missing_image_raises_error(self):
        with self.assertRaises(FileNotFoundError):
            self.adapter.recognize("missing_image.png")

    def test_successful_dictionary_recognition(self):
        self.adapter.ocr.predict.return_value = [
            {
                "rec_texts": [
                    "T. oxetol",
                    "300"
                ],
                "rec_scores": [
                    0.95,
                    0.90
                ]
            }
        ]

        with patch.object(Path, "is_file", return_value=True):
            result = self.adapter.recognize("sample.png")

        self.assertEqual(result.text, "T. oxetol 300")
        self.assertEqual(result.engine, "PaddleOCR")
        self.assertEqual(result.status, "success")
        self.assertAlmostEqual(result.confidence, 0.925)

    def test_nested_result_recognition(self):
        self.adapter.ocr.predict.return_value = [
            {
                "res": {
                    "rec_texts": ["Medicine", "300 mg"],
                    "rec_scores": [0.90, 0.80]
                }
            }
        ]

        with patch.object(Path, "is_file", return_value=True):
            result = self.adapter.recognize("sample.png")

        self.assertEqual(result.text, "Medicine 300 mg")
        self.assertAlmostEqual(result.confidence, 0.85)

    def test_object_json_result_recognition(self):
        result_object = MagicMock()
        result_object.json = {
            "res": {
                "rec_texts": ["Tablet", "twice daily"],
                "rec_scores": [0.95, 0.88]
            }
        }

        self.adapter.ocr.predict.return_value = [
            result_object
        ]

        with patch.object(Path, "is_file", return_value=True):
            result = self.adapter.recognize("sample.png")

        self.assertEqual(result.text, "Tablet twice daily")
        self.assertEqual(result.status, "success")

    def test_empty_result_returns_failed_status(self):
        self.adapter.ocr.predict.return_value = [
            {
                "rec_texts": [],
                "rec_scores": []
            }
        ]

        with patch.object(Path, "is_file", return_value=True):
            result = self.adapter.recognize("sample.png")

        self.assertEqual(result.text, "")
        self.assertEqual(result.status, "failed")
        self.assertIsNone(result.confidence)

    def test_missing_confidence_returns_none(self):
        self.adapter.ocr.predict.return_value = [
            {
                "rec_texts": ["Medicine", "300 mg"],
                "rec_scores": [0.95]
            }
        ]

        with patch.object(Path, "is_file", return_value=True):
            result = self.adapter.recognize("sample.png")

        self.assertEqual(result.text, "Medicine 300 mg")
        self.assertIsNone(result.confidence)


if __name__ == "__main__":
    unittest.main()
