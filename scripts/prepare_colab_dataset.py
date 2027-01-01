
import csv
import json
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "colab_dataset"
ZIP_PATH = PROJECT_ROOT / "outputs" / "colab_dataset.zip"

SPLITS = ("Training", "Validation", "Testing")

sys.path.insert(0, str(PROJECT_ROOT))

from src.recognition.dataset_loader import (
    load_dataset_records,
    get_class_mapping,
)


# --------------------------------------------------
# MAIN DATASET PREPARATION
# --------------------------------------------------

def main():

    print("=" * 60)
    print("MEDISCAN AI - COLAB DATASET PREPARATION")
    print("=" * 60)

    # Load leakage-free dataset records.
    all_records = {}

    for split in SPLITS:
        records = load_dataset_records(
            split,
            include_brand_conflicts=False,
        )

        all_records[split] = records

        print(f"{split}: {len(records)} records")

    # Build a common class mapping.
    combined_records = []

    for split in SPLITS:
        combined_records.extend(all_records[split])

    class_mapping = get_class_mapping(combined_records)

    print(f"Classes: {len(class_mapping)}")

    # Remove previous generated dataset.
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # WRITE LABELS AND COPY IMAGES
    # --------------------------------------------------

    labels_path = OUTPUT_DIR / "labels.csv"

    with labels_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "image_path",
            "split",
            "label",
            "label_id",
            "sha256",
        ])

        for split in SPLITS:

            for record in all_records[split]:

                # SHA-256 filenames prevent filename collisions.
                filename = f"{record['hash']}.png"

                relative_path = (
                    Path("images")
                    / split.lower()
                    / filename
                )

                destination = OUTPUT_DIR / relative_path

                destination.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                source_path = Path(record["path"])

                if not source_path.is_file():
                    raise FileNotFoundError(
                        f"Dataset image not found: {source_path}"
                    )

                shutil.copy2(
                    source_path,
                    destination,
                )

                writer.writerow([
                    relative_path.as_posix(),
                    split,
                    record["label"],
                    class_mapping[record["label"]],
                    record["hash"],
                ])

    # --------------------------------------------------
    # SAVE CLASS MAPPING
    # --------------------------------------------------

    mapping_path = OUTPUT_DIR / "class_mapping.json"

    with mapping_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            class_mapping,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------
    # SAVE DATASET SUMMARY
    # --------------------------------------------------

    split_counts = {
        split: len(all_records[split])
        for split in SPLITS
    }

    summary = {
        "dataset_name": "Doctor's Handwritten Prescription BD",
        "task": "Handwritten medicine-name classification",
        "total_images": sum(split_counts.values()),
        "number_of_classes": len(class_mapping),
        "split_counts": split_counts,
        "excluded_brand_conflicts": 3,
        "class_mapping": class_mapping,
        "filename_strategy": "SHA-256",
        "leakage_prevention": (
            "Identical image contents were grouped before splitting."
        ),
    }

    summary_path = OUTPUT_DIR / "dataset_summary.json"

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------
    # CREATE ZIP ARCHIVE
    # --------------------------------------------------

    print("\nCreating ZIP archive...")

    with zipfile.ZipFile(
        ZIP_PATH,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:

        for file_path in OUTPUT_DIR.rglob("*"):

            if file_path.is_file():

                archive_name = file_path.relative_to(
                    OUTPUT_DIR
                )

                archive.write(
                    file_path,
                    archive_name.as_posix(),
                )

    # --------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 60)

    print(f"Training images:   {split_counts['Training']}")
    print(f"Validation images: {split_counts['Validation']}")
    print(f"Testing images:    {split_counts['Testing']}")
    print(f"Total images:      {summary['total_images']}")
    print(f"Classes:           {len(class_mapping)}")

    print(f"\nDataset folder: {OUTPUT_DIR}")
    print(f"ZIP archive:    {ZIP_PATH}")

    print(
        f"ZIP size:       "
        f"{ZIP_PATH.stat().st_size / (1024 * 1024):.2f} MB"
    )

    print("\nPreparation finished successfully.")


if __name__ == "__main__":
    main()
