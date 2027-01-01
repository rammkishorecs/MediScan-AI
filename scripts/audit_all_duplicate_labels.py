import csv
import hashlib
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / "data/public_sources/doctor_prescription_bd"
ROOT = next(BASE.iterdir())

SPLITS = {
    "Training": ("training_labels.csv", "training_words"),
    "Validation": ("validation_labels.csv", "validation_words"),
    "Testing": ("testing_labels.csv", "testing_words"),
}

groups = defaultdict(list)

for split, (csv_name, image_dir) in SPLITS.items():
    csv_path = ROOT / split / csv_name

    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            filename = row["IMAGE"].strip()
            path = ROOT / split / image_dir / filename

            digest = hashlib.sha256(path.read_bytes()).hexdigest()

            groups[digest].append({
                "split": split,
                "filename": filename,
                "brand": row["MEDICINE_NAME"].strip(),
                "generic": row["GENERIC_NAME"].strip(),
            })

output = Path("outputs/dataset_audit")
output.mkdir(parents=True, exist_ok=True)

report = output / "all_duplicate_groups.csv"

duplicate_count = 0
cross_split_count = 0
brand_conflicts = 0
generic_conflicts = 0

with report.open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "hash", "split", "filename", "brand", "generic",
        "cross_split", "brand_conflict", "generic_conflict"
    ])

    for digest, records in groups.items():
        if len(records) < 2:
            continue

        duplicate_count += 1

        cross_split = len({r["split"] for r in records}) > 1
        brands = {r["brand"] for r in records}
        generics = {r["generic"] for r in records}

        brand_conflict = len(brands) > 1
        generic_conflict = len(generics) > 1

        cross_split_count += int(cross_split)
        brand_conflicts += int(brand_conflict)
        generic_conflicts += int(generic_conflict)

        for r in records:
            writer.writerow([
                digest, r["split"], r["filename"],
                r["brand"], r["generic"],
                cross_split, brand_conflict, generic_conflict
            ])

print("Total records:", sum(len(v) for v in groups.values()))
print("Unique image contents:", len(groups))
print("All duplicate groups:", duplicate_count)
print("Cross-split duplicate groups:", cross_split_count)
print("Brand conflict groups:", brand_conflicts)
print("Generic conflict groups:", generic_conflicts)
print("Report:", report)