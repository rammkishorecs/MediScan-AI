
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.recognition.dataset_loader import (
    load_manifest,
    load_image,
    get_class_mapping,
    load_dataset_records,
    resolve_image_path,
)


class TestDatasetLoader(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.manifest_path = self.root / "manifest.csv"

        self.records = [
            {
                "hash": "hash001",
                "generic": "Paracetamol",
                "new_split": "Training",
                "brand_conflict": "False",
                "source_files": "Training/001.png",
            },
            {
                "hash": "hash002",
                "generic": "Baclofen",
                "new_split": "Validation",
                "brand_conflict": "False",
                "source_files": "Validation/002.png",
            },
            {
                "hash": "hash003",
                "generic": "Paracetamol",
                "new_split": "Testing",
                "brand_conflict": "True",
                "source_files": "Testing/003.png",
            },
        ]

        self.write_manifest(self.records)

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_manifest(self, records):
        with self.manifest_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "hash",
                    "generic",
                    "new_split",
                    "brand_conflict",
                    "source_files",
                ],
            )
            writer.writeheader()
            writer.writerows(records)

    def test_manifest_loading(self):
        records = load_manifest(self.manifest_path)
        self.assertEqual(len(records), 3)

    def test_manifest_rejects_invalid_split(self):
        invalid = [dict(self.records[0])]
        invalid[0]["new_split"] = "Unknown"
        self.write_manifest(invalid)

        with self.assertRaises(ValueError):
            load_manifest(self.manifest_path)

    def test_manifest_rejects_empty_generic(self):
        invalid = [dict(self.records[0])]
        invalid[0]["generic"] = ""
        self.write_manifest(invalid)

        with self.assertRaises(ValueError):
            load_manifest(self.manifest_path)

    def test_manifest_rejects_duplicate_hashes(self):
        duplicate = [
            dict(self.records[0]),
            dict(self.records[0]),
        ]
        self.write_manifest(duplicate)

        with self.assertRaises(ValueError):
            load_manifest(self.manifest_path)

    def test_class_mapping(self):
        records = [
            {"label": "Paracetamol"},
            {"label": "Baclofen"},
            {"label": "Paracetamol"},
        ]

        mapping = get_class_mapping(records)

        self.assertEqual(len(mapping), 2)
        self.assertEqual(mapping["Baclofen"], 0)
        self.assertEqual(mapping["Paracetamol"], 1)

    def test_image_resize_and_padding(self):
        image_path = self.root / "sample.png"

        Image.new("RGB", (238, 92), (100, 100, 100)).save(
            image_path
        )

        image = load_image(image_path)

        self.assertEqual(image.size, (224, 224))
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))

    def test_invalid_image_size(self):
        image_path = self.root / "sample.png"
        Image.new("RGB", (100, 50)).save(image_path)

        with self.assertRaises(ValueError):
            load_image(image_path, (0, 224))

    def test_invalid_split(self):
        with self.assertRaises(ValueError):
            load_dataset_records("Unknown")

    def test_resolve_image_path_rejects_invalid_source(self):
        with self.assertRaises(ValueError):
            resolve_image_path("../outside.png")


if __name__ == "__main__":
    unittest.main()
