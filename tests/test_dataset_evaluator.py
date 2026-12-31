
import csv
import tempfile
import unittest
from pathlib import Path

from src.recognition.evaluate_dataset import (
    load_annotations,
    load_predictions,
    evaluate_dataset
)


class TestDatasetEvaluator(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base = Path(self.temp_dir.name)

        self.annotation_path = self.base / "ground_truth.csv"
        self.prediction_path = self.base / "predictions.csv"
        self.output_dir = self.base / "results"

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_csv(self, path, headers, rows):
        with open(path, "w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(headers)
            writer.writerows(rows)

    def create_annotations(self, rows):
        self.write_csv(
            self.annotation_path,
            ["sample_id", "ground_truth", "verified"],
            rows
        )

    def create_predictions(self, rows):
        self.write_csv(
            self.prediction_path,
            ["sample_id", "model", "input_variant", "prediction"],
            rows
        )

    def test_verified_annotation_is_accepted(self):
        self.create_annotations([
            ["sample_001", "T. oxetol 300", "True"]
        ])

        result = load_annotations(self.annotation_path)

        self.assertEqual(
            result,
            {"sample_001": "T. oxetol 300"}
        )

    def test_unverified_annotation_is_rejected(self):
        self.create_annotations([
            ["sample_001", "T. oxetol 300", "False"]
        ])

        with self.assertRaisesRegex(
            ValueError, "Unverified ground truth"
        ):
            load_annotations(self.annotation_path)

    def test_duplicate_sample_id_is_rejected(self):
        self.create_annotations([
            ["sample_001", "Medicine A", "True"],
            ["sample_001", "Medicine B", "True"]
        ])

        with self.assertRaisesRegex(
            ValueError, "Duplicate sample_id"
        ):
            load_annotations(self.annotation_path)

    def test_missing_required_columns_are_rejected(self):
        self.write_csv(
            self.annotation_path,
            ["sample_id", "ground_truth"],
            [["sample_001", "Medicine A"]]
        )

        with self.assertRaisesRegex(
            ValueError, "Invalid annotation CSV columns"
        ):
            load_annotations(self.annotation_path)

    def test_duplicate_prediction_is_rejected(self):
        self.create_annotations([
            ["sample_001", "Medicine A", "True"]
        ])

        self.create_predictions([
            ["sample_001", "TrOCR", "original", "Medicine A"],
            ["sample_001", "TrOCR", "original", "Medicine B"]
        ])

        annotations = load_annotations(self.annotation_path)

        with self.assertRaisesRegex(
            ValueError, "Duplicate prediction"
        ):
            load_predictions(self.prediction_path, annotations)

    def test_unknown_sample_id_is_rejected(self):
        self.create_annotations([
            ["sample_001", "Medicine A", "True"]
        ])

        self.create_predictions([
            ["sample_999", "TrOCR", "original", "Medicine A"]
        ])

        annotations = load_annotations(self.annotation_path)

        with self.assertRaisesRegex(
            ValueError, "No ground truth found"
        ):
            load_predictions(self.prediction_path, annotations)

    def test_empty_prediction_dataset_is_rejected(self):
        self.create_annotations([
            ["sample_001", "Medicine A", "True"]
        ])

        self.create_predictions([])

        annotations = load_annotations(self.annotation_path)

        with self.assertRaisesRegex(
            ValueError, "No OCR predictions"
        ):
            load_predictions(self.prediction_path, annotations)

    def test_aggregate_metrics_are_generated(self):
        self.create_annotations([
            ["sample_001", "cat", "True"],
            ["sample_002", "cats", "True"]
        ])

        self.create_predictions([
            ["sample_001", "TrOCR", "original", "cat"],
            ["sample_002", "TrOCR", "original", "cat"]
        ])

        evaluate_dataset(
            self.annotation_path,
            self.prediction_path,
            self.output_dir
        )

        summary_path = self.output_dir / "summary_results.csv"

        with open(summary_path, encoding="utf-8") as file:
            results = list(csv.DictReader(file))

        self.assertEqual(len(results), 1)

        result = results[0]

        self.assertAlmostEqual(
            float(result["macro_average_CER"]), 0.125
        )

        self.assertAlmostEqual(
            float(result["macro_average_WER"]), 0.5
        )

        self.assertAlmostEqual(
            float(result["corpus_CER"]), 0.1429, places=4
        )

        self.assertAlmostEqual(
            float(result["corpus_WER"]), 0.5
        )


if __name__ == "__main__":
    unittest.main()
