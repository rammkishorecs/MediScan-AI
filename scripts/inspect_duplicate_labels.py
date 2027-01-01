import csv
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / "data/public_sources/doctor_prescription_bd"
ROOT = next(BASE.iterdir())

SPLITS = {
    "Training": "training_labels.csv",
    "Validation": "validation_labels.csv",
    "Testing": "testing_labels.csv",
}

labels = {}

for split, csv_name in SPLITS.items():
    with (ROOT / split / csv_name).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        for row in csv.DictReader(f):
            labels[(split, row["IMAGE"].strip())] = (
                row["MEDICINE_NAME"].strip(),
                row["GENERIC_NAME"].strip(),
            )

groups = defaultdict(list)

with open(
    "outputs/dataset_audit/cross_split_duplicates.csv",
    encoding="utf-8"
) as f:
    for row in csv.DictReader(f):
        key = (row["split"], row["filename"])
        groups[row["hash"]].append((key, labels[key]))

brand_conflicts = 0
generic_conflicts = 0

for i, records in enumerate(groups.values(), 1):
    brands = {label[0] for _, label in records}
    generics = {label[1] for _, label in records}

    if len(brands) > 1 or len(generics) > 1:
        print(f"\nConflict group {i}:")

        for (split, filename), label in records:
            print(f"  {split}/{filename} -> {label}")

        if len(brands) > 1:
            brand_conflicts += 1
            print("  BRAND CONFLICT")

        if len(generics) > 1:
            generic_conflicts += 1
            print("  GENERIC CONFLICT")

print("\n" + "=" * 45)
print("TOTAL CROSS-SPLIT GROUPS:", len(groups))
print("BRAND CONFLICT GROUPS:", brand_conflicts)
print("GENERIC CONFLICT GROUPS:", generic_conflicts)