
import csv
import json
import re
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "public_sources"
    / "mendeley_v2"
    / "Prescription_Dataset(1000)"
)

CSV_PATH = DATASET_ROOT / "Prescriptions_Dataset.csv"
IMAGE_DIR = DATASET_ROOT / "Prescription_ images.jpg"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "dataset_audit"
OUTPUT_JSON = OUTPUT_DIR / "mendeley_v2_audit.json"


def normalize_filename(filename):
    return filename.strip().replace(",", ".")


def normalize_description(text):
    """Ignore punctuation and spacing differences for comparison."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def main():
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with CSV_PATH.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)
        records = list(reader)

    images = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in {".jpg", ".jpeg"}
    )

    image_lookup = {
        path.stem: path.name for path in images
    }

    grouped = defaultdict(list)
    unmatched = []
    exact_matches = 0
    filename_corrections = 0

    for row_number, record in enumerate(records, start=2):
        original_name = (record.get("image_filename") or "").strip()

        if not original_name:
            continue

        normalized_name = normalize_filename(original_name)
        stem = Path(normalized_name).stem
        actual_image = image_lookup.get(stem)

        if actual_image is None:
            unmatched.append({
                "csv_row": row_number,
                "original_filename": original_name
            })
            continue

        if original_name == actual_image:
            exact_matches += 1
        else:
            filename_corrections += 1

        grouped[stem].append({
            "csv_row": row_number,
            "original_filename": original_name,
            "mapped_image": actual_image,
            "description_english": (
                record.get("description_english") or ""
            ).strip(),
            "description_bangla": (
                record.get("description_bangla") or ""
            ).strip()
        })

    duplicate_groups = []

    for stem, annotations in sorted(grouped.items()):
        if len(annotations) <= 1:
            continue

        english_values = {
            normalize_description(item["description_english"])
            for item in annotations
        }

        bangla_values = {
            normalize_description(item["description_bangla"])
            for item in annotations
        }

        if len(english_values) == 1 and len(bangla_values) == 1:
            classification = "exact_duplicate"
        elif len(english_values) == 1 or len(bangla_values) == 1:
            classification = "partial_duplicate"
        else:
            classification = "conflicting_annotations"

        duplicate_groups.append({
            "image_stem": stem,
            "image_filename": annotations[0]["mapped_image"],
            "annotation_count": len(annotations),
            "classification": classification,
            "source_records": annotations
        })

    annotated_stems = set(grouped)
    image_stems = set(image_lookup)

    unannotated_images = sorted(
        image_lookup[stem]
        for stem in image_stems - annotated_stems
    )

    report = {
        "dataset": "Mendeley Medical Prescription Dataset V2",
        "source_csv": str(CSV_PATH.relative_to(PROJECT_ROOT)),
        "statistics": {
            "csv_data_records": len(records),
            "non_empty_annotation_records": (
                sum(len(items) for items in grouped.values())
                + len(unmatched)
            ),
            "extracted_images": len(images),
            "unique_annotated_image_stems": len(annotated_stems),
            "exact_filename_matches": exact_matches,
            "filename_corrections": filename_corrections,
            "unmatched_records": len(unmatched),
            "repeated_image_groups": len(duplicate_groups),
            "unannotated_images": len(unannotated_images)
        },
        "duplicate_groups": duplicate_groups,
        "unmatched_records": unmatched,
        "unannotated_images": unannotated_images,
        "notes": [
            "Original dataset files were not modified.",
            "All original annotation records are preserved.",
            "Duplicate classification ignores punctuation and spacing.",
            "Filename mapping uses image filename stems.",
            "Conflicting annotations require manual verification.",
            "This audit does not establish transcription accuracy."
        ]
    }

    OUTPUT_JSON.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("=" * 55)
    print("MENDELEY V2 DATASET AUDIT")
    print("=" * 55)

    for key, value in report["statistics"].items():
        print(f"{key}: {value}")

    print("\nRepeated annotation groups:")

    for group in duplicate_groups:
        print(
            f"{group['image_filename']}: "
            f"{group['classification']} "
            f"({group['annotation_count']} records)"
        )

    print("\nUnannotated images:", unannotated_images)
    print("\nAudit report saved:", OUTPUT_JSON)


if __name__ == "__main__":
    main()
