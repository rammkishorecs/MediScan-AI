import csv
import hashlib
from collections import defaultdict, Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / "data/public_sources/doctor_prescription_bd"
ROOT = next(BASE.iterdir())

SPLITS = {
    "Training": ("training_labels.csv", "training_words"),
    "Validation": ("validation_labels.csv", "validation_words"),
    "Testing": ("testing_labels.csv", "testing_words"),
}

groups = defaultdict(list)
original_counts = Counter()

for split, (csv_name, image_dir) in SPLITS.items():
    csv_path = ROOT / split / csv_name

    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            filename = row["IMAGE"].strip()
            brand = row["MEDICINE_NAME"].strip()
            generic = row["GENERIC_NAME"].strip()

            path = ROOT / split / image_dir / filename
            digest = hashlib.sha256(path.read_bytes()).hexdigest()

            groups[digest].append({
                "split": split,
                "filename": filename,
                "brand": brand,
                "generic": generic,
            })

            original_counts[generic] += 1

unique_counts = Counter()
generic_conflicts = Counter()
brand_conflicts = Counter()

for records in groups.values():
    generics = {r["generic"] for r in records}
    brands = {r["brand"] for r in records}

    if len(generics) == 1:
        unique_counts[next(iter(generics))] += 1
    else:
        for generic in generics:
            generic_conflicts[generic] += 1

    if len(brands) > 1:
        for generic in generics:
            brand_conflicts[generic] += 1

print("COMPLETE DEDUPLICATED GENERIC CLASS SUMMARY")
print("=" * 78)
print(f"{'Generic class':38} {'Original':>8} {'Unique':>8} {'Brand conflicts':>15}")

for generic in sorted(original_counts):
    print(
        f"{generic:38} "
        f"{original_counts[generic]:8} "
        f"{unique_counts[generic]:8} "
        f"{brand_conflicts[generic]:15}"
    )

print("=" * 78)
print("Total original records:", sum(original_counts.values()))
print("Total unique image contents:", len(groups))
print("Generic conflict groups:", sum(generic_conflicts.values()))
print("Brand conflict groups:", sum(brand_conflicts.values()))
print("Generic classes:", len(original_counts))