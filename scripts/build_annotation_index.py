
import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "public_sources"
    / "mendeley_v2"
    / "Prescription_Dataset(1000)"
)

SOURCE_CSV = DATASET_ROOT / "Prescriptions_Dataset.csv"

AUDIT_JSON = (
    PROJECT_ROOT
    / "outputs"
    / "dataset_audit"
    / "mendeley_v2_audit.json"
)

OUTPUT_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "dataset_audit"
    / "mendeley_v2_annotation_index.csv"
)


def main():
    if not SOURCE_CSV.is_file():
        raise FileNotFoundError(f"Source CSV not found: {SOURCE_CSV}")

    if not AUDIT_JSON.is_file():
        raise FileNotFoundError(f"Audit JSON not found: {AUDIT_JSON}")

    audit = json.loads(
        AUDIT_JSON.read_text(encoding="utf-8")
    )

    duplicate_lookup = {}

    for group in audit["duplicate_groups"]:
        duplicate_lookup[group["image_stem"]] = (
            group["classification"]
        )

    image_lookup = {}

    image_dir = DATASET_ROOT / "Prescription_ images.jpg"

    for image in image_dir.iterdir():
        if image.is_file() and image.suffix.lower() in {".jpg", ".jpeg"}:
            image_lookup[image.stem] = image.name

    with SOURCE_CSV.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)
        records = list(reader)

    rows = []

    for row_number, record in enumerate(records, start=2):
        original_filename = (
            record.get("image_filename") or ""
        ).strip()

        if not original_filename:
            continue

        normalized_filename = original_filename.replace(",", ".")
        stem = Path(normalized_filename).stem

        mapped_filename = image_lookup.get(stem, "")

        if not mapped_filename:
            mapping_status = "unmatched"
            review_status = "exclude_unmatched"
        elif stem in duplicate_lookup:
            mapping_status = (
                "mapped_with_filename_correction"
                if original_filename != mapped_filename
                else "mapped"
            )
            review_status = "manual_annotation_review"
        else:
            mapping_status = (
                "mapped_with_filename_correction"
                if original_filename != mapped_filename
                else "mapped"
            )
            review_status = "pending_ground_truth_verification"

        rows.append({
            "csv_row": row_number,
            "original_filename": original_filename,
            "mapped_image_filename": mapped_filename,
            "mapping_status": mapping_status,
            "duplicate_classification": duplicate_lookup.get(
                stem, "not_repeated"
            ),
            "description_english": (
                record.get("description_english") or ""
            ).strip(),
            "description_bangla": (
                record.get("description_bangla") or ""
            ).strip(),
            "review_status": review_status
        })

    fieldnames = [
        "csv_row",
        "original_filename",
        "mapped_image_filename",
        "mapping_status",
        "duplicate_classification",
        "description_english",
        "description_bangla",
        "review_status"
    ]

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_CSV.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 55)
    print("MENDELEY ANNOTATION INDEX")
    print("=" * 55)
    print("Total indexed records:", len(rows))
    print(
        "Mapped records:",
        sum(bool(row["mapped_image_filename"]) for row in rows)
    )
    print(
        "Unmatched records:",
        sum(row["mapping_status"] == "unmatched" for row in rows)
    )
    print(
        "Manual review records:",
        sum(
            row["review_status"] == "manual_annotation_review"
            for row in rows
        )
    )
    print(
        "Pending verification:",
        sum(
            row["review_status"] == "pending_ground_truth_verification"
            for row in rows
        )
    )

    print("\nCSV saved:", OUTPUT_CSV)


if __name__ == "__main__":
    main()
