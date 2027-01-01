
import pytest

from src.recognition.confidence_review import (
    ConfidenceReview,
    assess_classification_confidence,
)


def test_high_confidence_requires_verification():
    result = assess_classification_confidence(
        "Paracetamol", 0.95
    )

    assert result.status == "verification_required"
    assert result.requires_review is True
    assert result.confidence == 0.95


def test_low_confidence_requires_review():
    result = assess_classification_confidence(
        "Fluconazole", 0.62
    )

    assert result.status == "review_required"
    assert result.requires_review is True


def test_confidence_unavailable_requires_review():
    result = assess_classification_confidence(
        "Esomeprazole", None
    )

    assert result.status == "confidence_unavailable"
    assert result.requires_review is True


def test_exact_threshold_requires_verification():
    result = assess_classification_confidence(
        "Baclofen", 0.80
    )

    assert result.status == "verification_required"


def test_custom_threshold():
    result = assess_classification_confidence(
        "Baclofen", 0.75, confidence_threshold=0.70
    )

    assert result.status == "verification_required"
    assert result.threshold == 0.70


def test_prediction_class_is_stripped():
    result = assess_classification_confidence(
        "  Paracetamol  ", 0.90
    )

    assert result.predicted_class == "Paracetamol"


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_invalid_confidence(confidence):
    with pytest.raises(ValueError):
        assess_classification_confidence(
            "Paracetamol", confidence
        )


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        assess_classification_confidence(
            "Paracetamol", 0.90, threshold
        )


def test_empty_class_name():
    with pytest.raises(ValueError):
        assess_classification_confidence("", 0.90)


def test_non_string_class_name():
    with pytest.raises(TypeError):
        assess_classification_confidence(123, 0.90)


def test_boolean_confidence_rejected():
    with pytest.raises(TypeError):
        assess_classification_confidence(
            "Paracetamol", True
        )


def test_boolean_threshold_rejected():
    with pytest.raises(TypeError):
        assess_classification_confidence(
            "Paracetamol", 0.90, True
        )


def test_result_is_immutable():
    result = assess_classification_confidence(
        "Paracetamol", 0.95
    )

    assert isinstance(result, ConfidenceReview)

    with pytest.raises(AttributeError):
        result.status = "approved"
