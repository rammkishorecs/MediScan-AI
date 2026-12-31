
from pathlib import Path

import cv2

from src.preprocessing.image_loader import load_image
from src.preprocessing.enhancement import enhance_prescription
from src.preprocessing.perspective import correct_perspective


def preprocess_prescription(
    image_path: str | Path,
    apply_perspective: bool = True
):
    """
    Complete prescription preprocessing pipeline.

    Returns:
        processed_image: Enhanced grayscale image.
        metadata: Processing information.
    """

    # 1. Load original image
    original = load_image(image_path)

    original_height, original_width = original.shape[:2]

    # 2. Optional perspective correction
    if apply_perspective:
        corrected, perspective_success = correct_perspective(
            original
        )
    else:
        corrected = original.copy()
        perspective_success = False

    # 3. Enhance image
    processed = enhance_prescription(corrected)

    metadata = {
        "original_width": original_width,
        "original_height": original_height,
        "processed_width": processed.shape[1],
        "processed_height": processed.shape[0],
        "perspective_attempted": apply_perspective,
        "perspective_corrected": perspective_success,
        "output_channels": 1,
        "status": "success"
    }

    return processed, metadata


def save_processed_image(
    image,
    output_path: str | Path
):
    """Save processed image without modifying the original."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    success = cv2.imwrite(
        str(output_path),
        image
    )

    if not success:
        raise RuntimeError(
            f"Unable to save processed image: {output_path}"
        )

    return output_path
