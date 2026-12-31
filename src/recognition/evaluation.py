
import re
from typing import List


def normalize_text(text: str) -> str:
    """Normalize text for consistent OCR evaluation."""
    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def levenshtein_distance(reference: str, prediction: str) -> int:
    """Calculate character-level edit distance."""
    rows = len(reference) + 1
    cols = len(prediction) + 1

    dp = [[0] * cols for _ in range(rows)]

    for i in range(rows):
        dp[i][0] = i

    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if reference[i - 1] == prediction[j - 1] else 1

            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    return dp[-1][-1]


def calculate_cer(reference: str, prediction: str) -> float:
    reference = normalize_text(reference)
    prediction = normalize_text(prediction)

    if not reference:
        return 0.0 if not prediction else float("inf")

    return levenshtein_distance(reference, prediction) / len(reference)


def calculate_wer(reference: str, prediction: str) -> float:
    reference_words = normalize_text(reference).split()
    prediction_words = normalize_text(prediction).split()

    if not reference_words:
        return 0.0 if not prediction_words else float("inf")

    distance = levenshtein_distance(
        reference_words,
        prediction_words
    )

    return distance / len(reference_words)


def exact_match(reference: str, prediction: str) -> bool:
    return normalize_text(reference) == normalize_text(prediction)
