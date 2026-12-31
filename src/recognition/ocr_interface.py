
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class OCRResult:
    text: str
    confidence: float | None
    engine: str
    status: str


class OCRInterface(ABC):
    """Common interface for OCR recognition engines."""

    @abstractmethod
    def recognize(self, image_path: str) -> OCRResult:
        """Recognise text from an image."""
        pass
