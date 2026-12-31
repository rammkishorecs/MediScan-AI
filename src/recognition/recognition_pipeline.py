from dataclasses import dataclass
from pathlib import Path

from src.preprocessing.pipeline import (
    preprocess_prescription,
    save_processed_image,
)
from src.recognition.ocr_interface import OCRInterface, OCRResult
from src.recognition.uncertainty import (
    UncertaintyAssessment,
    assess_ocr_result,
)


@dataclass
class RecognitionPipelineResult:
    """Stores the complete output of the recognition pipeline."""

    original_image_path: str
    processed_image_path: str
    preprocessing_metadata: dict
    ocr_result: OCRResult
    uncertainty_assessment: UncertaintyAssessment


def run_recognition_pipeline(
    image_path: str | Path,
    ocr_engine: OCRInterface,
    processed_dir: str | Path = "data/processed",
    apply_perspective: bool = True,
    confidence_threshold: float = 0.70,
) -> RecognitionPipelineResult:
    """
    Preprocess an image, recognise its text and assess uncertainty.

    The original prescription image is never modified.
    """

    image_path = Path(image_path)

    if not isinstance(ocr_engine, OCRInterface):
        raise TypeError(
            "ocr_engine must implement OCRInterface."
        )

    # Step 1: Preprocess the original image.
    processed_image, metadata = preprocess_prescription(
        image_path,
        apply_perspective=apply_perspective,
    )

    # Step 2: Save the processed image separately.
    processed_dir = Path(processed_dir)

    processed_path = (
        processed_dir / f"{image_path.stem}_processed.png"
    )

    save_processed_image(
        processed_image,
        processed_path,
    )

    # Step 3: Recognise the processed image.
    ocr_result = ocr_engine.recognize(
        str(processed_path)
    )

    if not isinstance(ocr_result, OCRResult):
        raise TypeError(
            "OCR engine must return an OCRResult object."
        )

    # Step 4: Assess OCR uncertainty.
    uncertainty = assess_ocr_result(
        ocr_result,
        confidence_threshold=confidence_threshold,
    )

    # Step 5: Return the complete result.
    return RecognitionPipelineResult(
        original_image_path=str(image_path),
        processed_image_path=str(processed_path),
        preprocessing_metadata=metadata,
        ocr_result=ocr_result,
        uncertainty_assessment=uncertainty,
    )

def run_recognition_with_engine(
    image_path: str | Path,
    engine_name: str,
    processed_dir: str | Path = "data/processed",
    apply_perspective: bool = True,
    confidence_threshold: float = 0.70,
    **engine_kwargs,
) -> RecognitionPipelineResult:
    """
    Create an OCR engine through the factory and run
    the existing recognition pipeline.
    """

    from src.recognition.ocr_factory import create_ocr_engine

    ocr_engine = create_ocr_engine(
        engine_name,
        **engine_kwargs,
    )

    return run_recognition_pipeline(
        image_path=image_path,
        ocr_engine=ocr_engine,
        processed_dir=processed_dir,
        apply_perspective=apply_perspective,
        confidence_threshold=confidence_threshold,
    )
