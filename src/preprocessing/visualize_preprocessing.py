
from pathlib import Path

import cv2

from src.preprocessing.image_loader import load_image
from src.preprocessing.enhancement import (
    convert_to_grayscale,
    remove_noise,
    improve_contrast,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "synthetic_samples"
    / "test_prescription.png"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


def save_image(filename, image):
    output_path = OUTPUT_DIR / filename

    success = cv2.imwrite(str(output_path), image)

    if not success:
        raise RuntimeError(f"Could not save {output_path}")

    print(f"Saved: {output_path}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    original = load_image(INPUT_PATH)

    grayscale = convert_to_grayscale(original)

    denoised = remove_noise(
        grayscale,
        method="gaussian"
    )

    enhanced = improve_contrast(denoised)

    save_image("01_grayscale.png", grayscale)
    save_image("02_denoised.png", denoised)
    save_image("03_enhanced.png", enhanced)

    print("\nPreprocessing completed successfully.")

    print(f"Original dimensions: {original.shape}")
    print(f"Enhanced dimensions: {enhanced.shape}")


if __name__ == "__main__":
    main()