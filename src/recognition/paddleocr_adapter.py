
from pathlib import Path
from statistics import mean

from src.recognition.ocr_interface import OCRInterface, OCRResult


class PaddleOCRAdapter(OCRInterface):
    """
    Adapter for PaddleOCR 3.x.

    PaddleOCR is imported only when the adapter is initialized,
    keeping the local development environment lightweight.
    """

    def __init__(self, lang: str = "en"):
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise ImportError(
                "PaddleOCR dependencies are missing. "
                "Install PaddleOCR in the inference environment."
            ) from exc

        self.ocr = PaddleOCR(
            lang=lang,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )

    def recognize(self, image_path: str) -> OCRResult:
        """Recognise text and combine detected text regions."""

        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        results = self.ocr.predict(str(image_path))

        recognized_texts = []
        confidence_scores = []

        for item in results:
            # PaddleOCR 3.x may expose results through a
            # dictionary or through an object's .json property.
            if isinstance(item, dict):
                payload = item
            else:
                payload = getattr(item, "json", {})

            if not isinstance(payload, dict):
                continue

            # Some PaddleOCR results wrap recognition data
            # inside a nested "res" dictionary.
            if isinstance(payload.get("res"), dict):
                payload = payload["res"]

            texts = payload.get("rec_texts", [])
            scores = payload.get("rec_scores", [])

            if texts is None:
                texts = []

            if scores is None:
                scores = []

            recognized_texts.extend(
                str(text).strip()
                for text in texts
                if str(text).strip()
            )

            for score in scores:
                try:
                    confidence_scores.append(float(score))
                except (TypeError, ValueError):
                    continue

        combined_text = " ".join(recognized_texts).strip()

        confidence = None

        if (
            recognized_texts
            and len(confidence_scores) == len(recognized_texts)
            and all(0.0 <= score <= 1.0
                    for score in confidence_scores)
        ):
            confidence = mean(confidence_scores)

        return OCRResult(
            text=combined_text,
            confidence=confidence,
            engine="PaddleOCR",
            status="success" if combined_text else "failed",
        )
