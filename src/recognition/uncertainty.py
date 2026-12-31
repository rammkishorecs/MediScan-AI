from dataclasses import dataclass

from src.recognition.ocr_interface import OCRResult


@dataclass
class UncertaintyAssessment:
    """Represents the reliability assessment of an OCR result."""

    status: str
    requires_review: bool
    reason: str


def assess_ocr_result(
    result: OCRResult,
    confidence_threshold: float = 0.70,
) -> UncertaintyAssessment:
    """
    Assess an OCR result for uncertainty.

    The threshold is an operational setting, not a medically
    validated confidence threshold.

    Returns:
        UncertaintyAssessment with status and review requirement.
    """

    if not isinstance(result, OCRResult):
        raise TypeError("result must be an OCRResult object.")

    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError(
            "confidence_threshold must be between 0 and 1."
        )

    if result.confidence is not None:
        if not 0.0 <= result.confidence <= 1.0:
            raise ValueError(
                "OCR confidence must be between 0 and 1."
            )

    if not result.text or not result.text.strip():
        return UncertaintyAssessment(
            status="unreadable",
            requires_review=True,
            reason="OCR returned empty text.",
        )

    if result.status.lower() != "success":
        return UncertaintyAssessment(
            status="recognition_failed",
            requires_review=True,
            reason="OCR engine did not report successful recognition.",
        )

    if result.confidence is None:
        return UncertaintyAssessment(
            status="confidence_unavailable",
            requires_review=True,
            reason="OCR engine did not provide a confidence score.",
        )

    if result.confidence < confidence_threshold:
        return UncertaintyAssessment(
            status="low_confidence",
            requires_review=True,
            reason="OCR confidence is below the configured threshold.",
        )

    return UncertaintyAssessment(
        status="recognized",
        requires_review=True,
        reason="Text recognized; professional verification is still required.",
    )