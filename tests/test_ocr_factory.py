
import unittest
from unittest.mock import patch, MagicMock

from src.recognition.ocr_factory import create_ocr_engine


class TestOCRFactory(unittest.TestCase):

    @patch("src.recognition.ocr_factory.TrOCRAdapter")
    def test_create_trocr_engine(self, mock_trocr):
        mock_trocr.return_value = MagicMock()

        engine = create_ocr_engine("trocr")

        mock_trocr.assert_called_once_with()
        self.assertIsNotNone(engine)

    @patch("src.recognition.ocr_factory.PaddleOCRAdapter")
    def test_create_paddleocr_engine(self, mock_paddle):
        mock_paddle.return_value = MagicMock()

        engine = create_ocr_engine("paddleocr")

        mock_paddle.assert_called_once_with()
        self.assertIsNotNone(engine)

    @patch("src.recognition.ocr_factory.TrOCRAdapter")
    def test_engine_name_is_case_insensitive(self, mock_trocr):
        mock_trocr.return_value = MagicMock()

        create_ocr_engine("TrOCR")

        mock_trocr.assert_called_once_with()

    @patch("src.recognition.ocr_factory.PaddleOCRAdapter")
    def test_constructor_arguments_are_forwarded(self, mock_paddle):
        mock_paddle.return_value = MagicMock()

        create_ocr_engine("paddleocr", lang="en")

        mock_paddle.assert_called_once_with(lang="en")

    def test_unsupported_engine_raises_error(self):
        with self.assertRaises(ValueError):
            create_ocr_engine("unknown")

    def test_invalid_engine_type_raises_error(self):
        with self.assertRaises(TypeError):
            create_ocr_engine(123)


if __name__ == "__main__":
    unittest.main()
