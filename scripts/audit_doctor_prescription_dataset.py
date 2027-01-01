
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import cv2


ROOT = (
    Path(__file__).resolve().parent.parent
    / "data/public_sources/doctor_prescription_bd"
    / "Doctor’s Handwritten Prescription BD dataset"
)

SPLITS = {
    "Training": ("training_labels.csv", "training_words"),
    "Validation": ("validation_labels.csv", "validation_words"),
    "Testing": ("testing_labels.csv", "testing_words"),
}


def main():
    hashes = defaultdict(list)
    mappings = defaultdict(set)
    missing = []
    dimensions = Counter()
    total = 0

    for split, (csv_name, image_dir) in SPLITS.items():
        folder = ROOT / split

        with (folder / csv_name).open(
            encoding="utf-8-sig", newline=""
        ) as file:
            records = list(csv.DictReader(file))

        for row in records:
            filename = row["IMAGE"].strip()
            mappings[row["MEDICINE_NAME"].strip()].add(
                row["GENERIC_NAME"].strip()
            )

            path = folder / image_dir / filename
            total += 1

            if not path.is_file():
                missing.append(str(path))
                continue

            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes[digest].append((split, filename))

    duplicates = {
        key: value for key, value in hashes.items()
        if len(value) > 1
    }

    cross_split = {
        key: value for key, value in duplicates.items()
        if len({item[0] for item in value}) > 1
    }

    inconsistent = {
        brand: sorted(generics)
        for brand, generics in mappings.items()
        if len(generics) > 1
    }

    # Decode only 10 representative images.
    samples = list(hashes.values())[:10]
    for locations in samples:
        split, filename = locations[0]
        folder = ROOT / split
        image_folder = SPLITS[split][1]
        image = cv2.imread(str(folder / image_folder / filename))

        if image is not None:
            dimensions[image.shape[:2]] += 1

    print("=" * 48)
    print("FAST DATASET AUDIT")
    print("=" * 48)
    print("Total records:", total)
    print("Unique image hashes:", len(hashes))
    print("Missing images:", len(missing))
    print("Exact duplicate groups:", len(duplicates))
    print("Cross-split duplicate groups:", len(cross_split))
    print("Inconsistent brand mappings:", inconsistent)
    print("Sample dimensions:", dimensions)

    if missing:
        print("Missing examples:", missing[:5])

    print("Audit completed.")


if __name__ == "__main__":
    main()
