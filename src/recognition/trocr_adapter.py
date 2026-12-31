
from pathlib import Path

from PIL import Image

from src.recognition.ocr_interface import OCRInterface, OCRResult


class TrOCRAdapter(OCRInterface):
    """
    Adapter for Microsoft's TrOCR handwritten text recognition model.

    PyTorch and Transformers are imported only when the adapter
    is initialized, keeping the local environment lightweight.
    """

    def __init__(
        self,
        model_name: str = "microsoft/trocr-base-handwritten",
        device: str | None = None,
        max_new_tokens: int = 64,
    ):
        if (
            not isinstance(max_new_tokens, int)
            or isinstance(max_new_tokens, bool)
            or max_new_tokens <= 0
        ):
            raise ValueError(
                "max_new_tokens must be a positive integer."
            )

        try:
            import torch
            from transformers import (
                TrOCRProcessor,
                VisionEncoderDecoderModel,
            )
        except ImportError as exc:
            raise ImportError(
                "TrOCR dependencies are missing. "
                "Install PyTorch and Transformers in the "
                "inference environment."
            ) from exc

        self.torch = torch
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.processor = TrOCRProcessor.from_pretrained(
            model_name
        )

        self.model = VisionEncoderDecoderModel.from_pretrained(
            model_name
        )

        self.model.to(self.device)
        self.model.eval()

        self.model_name = model_name
        self.max_new_tokens = max_new_tokens

    def recognize(self, image_path: str) -> OCRResult:
        """
        Recognise handwritten text from an image.

        Returns confidence=None because this adapter does not
        calculate a calibrated recognition confidence score.
        """

        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        with Image.open(image_path) as image:
            image = image.convert("RGB")

            pixel_values = self.processor(
                images=image,
                return_tensors="pt",
            ).pixel_values

        pixel_values = pixel_values.to(self.device)

        with self.torch.inference_mode():
            generated_ids = self.model.generate(
                pixel_values,
                max_new_tokens=self.max_new_tokens,
            )

        text = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
        )[0].strip()

        return OCRResult(
            text=text,
            confidence=None,
            engine="TrOCR",
            status="success" if text else "failed",
        )
