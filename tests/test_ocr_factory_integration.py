
import unittest
from unittest.mock import patch, MagicMock

from src.recognition.ocr_interface import OCRResult
from src.recognition.recognition_pipeline import (
    run_recognition_with_engine,
    RecognitionPipelineResult,
)


class TestOCRFactoryIntegration(unittest.TestCase):

    @patch(
        "src.recognition.recognition_pipeline.run_recognition_pipeline"
    )
    @patch(
        "src.recognition.ocr_factory.TrOCRAdapter"
    )
    def test_trocr_factory_integration(
        self,
        mock_trocr,
        mock_pipeline,
    ):
        mock_trocr.return_value = MagicMock()
        mock_pipeline.return_value = MagicMock(
            spec=RecognitionPipelineResult
        )

        result = run_recognition_with_engine(
            image_path="sample.png",
            engine_name="trocr",
        )

        mock_trocr.assert_called_once_with()
        mock_pipeline.assert_called_once()
        self.assertIsNotNone(result)

    @patch(
        "src.recognition.recognition_pipeline.run_recognition_pipeline"
    )
    @patch(
        "src.recognition.ocr_factory.PaddleOCRAdapter"
    )
    def test_paddleocr_factory_integration(
        self,
        mock_paddle,
        mock_pipeline,
    ):
        mock_paddle.return_value = MagicMock()
        mock_pipeline.return_value = MagicMock(
            spec=RecognitionPipelineResult
        )

        result = run_recognition_with_engine(
            image_path="sample.png",
            engine_name="paddleocr",
            lang="en",
        )

        mock_paddle.assert_called_once_with(lang="en")
        mock_pipeline.assert_called_once()
        self.assertIsNotNone(result)

    @patch(
        "src.recognition.ocr_factory.TrOCRAdapter"
    )
    def test_unsupported_engine_is_rejected(self, mock_trocr):
        with self.assertRaises(ValueError):
            run_recognition_with_engine(
                image_path="sample.png",
                engine_name="unknown",
            )

        mock_trocr.assert_not_called()


if __name__ == "__main__":
    unittest.main()
