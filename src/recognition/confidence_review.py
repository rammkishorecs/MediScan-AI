
from dataclasses import dataclass


@dataclass(frozen=True)
class ConfidenceReview:
    """Classification confidence and human-review assessment."""

    predicted_class: str
    confidence: float | None
    status: str
    requires_review: bool
    reason: str
    threshold: float


def assess_classification_confidence(
    predicted_class: str,
    confidence: float | None,
    confidence_threshold: float = 0.80,
) -> ConfidenceReview:
    """
    Assess a medicine image-classification prediction.

    The threshold is an experimental operational setting.
    It is not a clinically validated safety threshold.

    Every prediction requires professional verification,
    including predictions with high model confidence.
    """

    if not isinstance(predicted_class, str):
        raise TypeError("predicted_class must be a string.")

    if not predicted_class.strip():
        raise ValueError("predicted_class cannot be empty.")

    if isinstance(confidence_threshold, bool):
        raise TypeError("confidence_threshold must be numeric.")

    if not isinstance(confidence_threshold, (int, float)):
        raise TypeError("confidence_threshold must be numeric.")

    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError(
            "confidence_threshold must be between 0 and 1."
        )

    if confidence is not None:
        if isinstance(confidence, bool):
            raise TypeError("confidence must be numeric.")

        if not isinstance(confidence, (int, float)):
            raise TypeError("confidence must be numeric.")

        if not 0.0 <= confidence <= 1.0:
            raise ValueError(
                "confidence must be between 0 and 1."
            )

    if confidence is None:
        return ConfidenceReview(
            predicted_class=predicted_class.strip(),
            confidence=None,
            status="confidence_unavailable",
            requires_review=True,
            reason="Classification confidence is unavailable.",
            threshold=float(confidence_threshold),
        )

    if confidence < confidence_threshold:
        return ConfidenceReview(
            predicted_class=predicted_class.strip(),
            confidence=float(confidence),
            status="review_required",
            requires_review=True,
            reason="Classification confidence is below the configured threshold.",
            threshold=float(confidence_threshold),
        )

    return ConfidenceReview(
        predicted_class=predicted_class.strip(),
        confidence=float(confidence),
        status="verification_required",
        requires_review=True,
        reason=(
            "Confidence meets the experimental threshold; "
            "professional verification is still required."
        ),
        threshold=float(confidence_threshold),
    )
