
from pathlib import Path

import cv2
import numpy as np


SUPPORTED_FORMATS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_image(image_path: str | Path) -> np.ndarray:
    """
    Load an image from disk and return it in OpenCV BGR format.

    Raises:
        FileNotFoundError: If the image does not exist.
        ValueError: If the format is unsupported or the image is invalid.
    """

    image_path = Path(image_path)

    if image_path.suffix.lower() not in SUPPORTED_FORMATS:
     raise ValueError(
        f"Unsupported image format: {image_path.suffix}"
    )

    if not image_path.exists():
     raise FileNotFoundError(
        f"Image file not found: {image_path}"
    )

    if not image_path.is_file():
     raise ValueError(
        f"The provided path is not a file: {image_path}"
    )

    try:
        image_bytes = np.fromfile(str(image_path), dtype=np.uint8)
        image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    except Exception as error:
        raise ValueError(
            f"Unable to read image: {error}"
        ) from error

    if image is None or image.size == 0:
        raise ValueError(
            "Invalid or corrupted image file."
        )

    if len(image.shape) != 3 or image.shape[2] != 3:
        raise ValueError(
            "Image must contain three colour channels."
        )

    return image


def get_image_info(image: np.ndarray) -> dict:
    """
    Return basic image properties.
    """

    if image is None or image.size == 0:
        raise ValueError("Invalid image supplied.")

    height, width = image.shape[:2]

    return {
        "width": width,
        "height": height,
        "channels": image.shape[2],
        "dtype": str(image.dtype),
        "shape": image.shape,
    }
