
import cv2
import numpy as np


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR image to grayscale."""

    if image is None or image.size == 0:
        raise ValueError("Invalid input image.")

    if len(image.shape) == 2:
        return image.copy()

    if len(image.shape) != 3 or image.shape[2] != 3:
        raise ValueError("Expected a three-channel BGR image.")

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def remove_noise(
    image: np.ndarray,
    method: str = "gaussian"
) -> np.ndarray:
    """Remove image noise using Gaussian or median filtering."""

    if image is None or image.size == 0:
        raise ValueError("Invalid input image.")

    if method == "gaussian":
        return cv2.GaussianBlur(image, (3, 3), 0)

    if method == "median":
        return cv2.medianBlur(image, 3)

    raise ValueError("Unsupported noise removal method.")


def improve_contrast(image: np.ndarray) -> np.ndarray:
    """Improve grayscale image contrast using CLAHE."""

    if image is None or image.size == 0:
        raise ValueError("Invalid input image.")

    if len(image.shape) != 2:
        raise ValueError("CLAHE requires a grayscale image.")

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    return clahe.apply(image)


def enhance_prescription(image: np.ndarray) -> np.ndarray:
    """Apply the complete basic enhancement pipeline."""

    grayscale = convert_to_grayscale(image)
    denoised = remove_noise(grayscale, method="gaussian")
    enhanced = improve_contrast(denoised)

    return enhanced
