
import csv
import argparse
from pathlib import Path
from collections import defaultdict

from src.recognition.evaluation import (
    calculate_cer,
    calculate_wer,
    exact_match,
    normalize_text,
    levenshtein_distance
)


def load_annotations(path):
    annotations = {}

    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        required = {"sample_id", "ground_truth", "verified"}

        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Invalid annotation CSV columns.")

        for row in reader:
            sample_id = (row["sample_id"] or "").strip()
            ground_truth = (row["ground_truth"] or "").strip()
            verified = (row["verified"] or "").strip().lower()

            if not sample_id:
                raise ValueError("Empty sample_id in annotations.")

            if sample_id in annotations:
                raise ValueError(f"Duplicate sample_id: {sample_id}")

            if verified not in {"true", "false"}:
                raise ValueError(
                    f"Invalid verification status for {sample_id}"
                )

            if verified != "true":
                raise ValueError(
                    f"Unverified ground truth for {sample_id}."
                )

            if not ground_truth:
                raise ValueError(
                    f"Empty ground truth for {sample_id}"
                )

            annotations[sample_id] = ground_truth

    return annotations


def load_predictions(path, annotations):
    predictions = []
    seen = set()

    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        required = {
            "sample_id",
            "model",
            "input_variant",
            "prediction"
        }

        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Invalid prediction CSV columns.")

        for row in reader:
            sample_id = (row["sample_id"] or "").strip()
            model = (row["model"] or "").strip()
            variant = (row["input_variant"] or "").strip()
            prediction = row["prediction"]

            if not sample_id or not model or not variant:
                raise ValueError(
                    "Prediction contains an empty identification field."
                )

            if prediction is None:
                raise ValueError(
                    f"Missing prediction for {sample_id}"
                )

            if sample_id not in annotations:
                raise ValueError(
                    f"No ground truth found for {sample_id}"
                )

            key = (sample_id, model, variant)

            if key in seen:
                raise ValueError(
                    f"Duplicate prediction: {key}"
                )

            seen.add(key)

            predictions.append({
                "sample_id": sample_id,
                "model": model,
                "input_variant": variant,
                "prediction": prediction
            })

    if not predictions:
        raise ValueError("No OCR predictions were provided.")

    return predictions


def evaluate_dataset(annotation_path, prediction_path, output_dir):

    annotations = load_annotations(annotation_path)

    predictions = load_predictions(
        prediction_path,
        annotations
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    detailed_results = []
    grouped_results = defaultdict(list)

    for row in predictions:

        sample_id = row["sample_id"]
        reference = annotations[sample_id]
        prediction = row["prediction"]

        normalized_reference = normalize_text(reference)
        normalized_prediction = normalize_text(prediction)

        char_errors = levenshtein_distance(
            normalized_reference,
            normalized_prediction
        )

        reference_words = normalized_reference.split()
        prediction_words = normalized_prediction.split()

        word_errors = levenshtein_distance(
            reference_words,
            prediction_words
        )

        cer_value = calculate_cer(reference, prediction)
        wer_value = calculate_wer(reference, prediction)

        result = {
            "sample_id": sample_id,
            "model": row["model"],
            "input_variant": row["input_variant"],
            "ground_truth": reference,
            "prediction": prediction,
            "CER": round(cer_value, 4),
            "WER": round(wer_value, 4),
            "exact_match": exact_match(reference, prediction)
        }

        detailed_results.append(result)

        key = (row["model"], row["input_variant"])

        grouped_results[key].append({
            "result": result,
            "char_errors": char_errors,
            "word_errors": word_errors,
            "reference_chars": len(normalized_reference),
            "reference_words": len(reference_words)
        })

    summary_results = []

    for (model, variant), records in grouped_results.items():

        count = len(records)

        macro_cer = sum(
            item["result"]["CER"] for item in records
        ) / count

        macro_wer = sum(
            item["result"]["WER"] for item in records
        ) / count

        total_char_errors = sum(
            item["char_errors"] for item in records
        )

        total_word_errors = sum(
            item["word_errors"] for item in records
        )

        total_reference_chars = sum(
            item["reference_chars"] for item in records
        )

        total_reference_words = sum(
            item["reference_words"] for item in records
        )

        corpus_cer = total_char_errors / total_reference_chars
        corpus_wer = total_word_errors / total_reference_words

        accuracy = sum(
            item["result"]["exact_match"] for item in records
        ) / count * 100

        summary_results.append({
            "model": model,
            "input_variant": variant,
            "sample_count": count,
            "macro_average_CER": round(macro_cer, 4),
            "macro_average_WER": round(macro_wer, 4),
            "corpus_CER": round(corpus_cer, 4),
            "corpus_WER": round(corpus_wer, 4),
            "exact_match_accuracy_percent": round(accuracy, 2)
        })

    detailed_path = output_dir / "detailed_results.csv"
    summary_path = output_dir / "summary_results.csv"

    with open(
        detailed_path, "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=detailed_results[0].keys()
        )

        writer.writeheader()
        writer.writerows(detailed_results)

    with open(
        summary_path, "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=summary_results[0].keys()
        )

        writer.writeheader()
        writer.writerows(summary_results)

    print("\n========== DATASET EVALUATION ==========")

    for result in summary_results:

        print(f"\nModel: {result['model']}")
        print(f"Input: {result['input_variant']}")
        print(f"Samples: {result['sample_count']}")

        print(
            "Macro-average CER:",
            result["macro_average_CER"]
        )

        print(
            "Macro-average WER:",
            result["macro_average_WER"]
        )

        print("Corpus CER:", result["corpus_CER"])
        print("Corpus WER:", result["corpus_WER"])

        print(
            "Exact match accuracy:",
            f"{result['exact_match_accuracy_percent']}%"
        )

    print("\nDetailed report:", detailed_path)
    print("Summary report:", summary_path)
    print("=======================================")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="MediScan AI OCR Dataset Evaluator"
    )

    parser.add_argument(
        "--annotations",
        default="data/MediScan_Dataset/annotations/ground_truth.csv"
    )

    parser.add_argument(
        "--predictions",
        default="data/MediScan_Dataset/annotations/predictions.csv"
    )

    parser.add_argument(
        "--output",
        default="data/MediScan_Dataset/results"
    )

    args = parser.parse_args()

    evaluate_dataset(
        args.annotations,
        args.predictions,
        args.output
    )
