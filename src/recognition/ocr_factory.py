
from src.recognition.trocr_adapter import TrOCRAdapter
from src.recognition.paddleocr_adapter import PaddleOCRAdapter


def create_ocr_engine(engine_name: str, **kwargs):
    """
    Create an OCR engine using a common selection interface.

    Supported engines:
        - trocr
        - paddleocr
    """

    if not isinstance(engine_name, str):
        raise TypeError("engine_name must be a string.")

    engine_name = engine_name.strip().lower()

    if engine_name == "trocr":
        return TrOCRAdapter(**kwargs)

    if engine_name == "paddleocr":
        return PaddleOCRAdapter(**kwargs)

    raise ValueError(
        f"Unsupported OCR engine: {engine_name}. "
        "Supported engines: trocr, paddleocr."
    )
