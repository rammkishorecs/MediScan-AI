import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / "data/public_sources/doctor_prescription_bd"
ROOT = next(BASE.iterdir())

MANIFEST = Path(
    "outputs/dataset_audit/leakage_free_splits/split_manifest.csv"
)

groups = defaultdict(list)
split_counts = Counter()
class_counts = defaultdict(Counter)
source_count = 0
errors = []

with MANIFEST.open(encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        digest = row["hash"]
        split = row["new_split"]
        generic = row["generic"]

        groups[digest].append(split)
        split_counts[split] += 1
        class_counts[generic][split] += 1

        for source in row["source_files"].split(";"):
            original_split, filename = source.split("/", 1)

            if original_split == "Training":
                folder = "training_words"
                csv_name = "training_labels.csv"
            elif original_split == "Validation":
                folder = "validation_words"
                csv_name = "validation_labels.csv"
            else:
                folder = "testing_words"
                csv_name = "testing_labels.csv"

            path = ROOT / original_split / folder / filename

            if not path.is_file():
                errors.append(f"Missing: {source}")
                continue

            actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()

            if actual_hash != digest:
                errors.append(f"Hash mismatch: {source}")

            source_count += 1

print("INDEPENDENT SPLIT VERIFICATION")
print("=" * 50)
print("Manifest groups:", len(groups))
print("Source records checked:", source_count)
print("Split counts:", dict(split_counts))
print("Duplicate hash assignments:", sum(
    len(set(splits)) > 1 for splits in groups.values()
))
print("Missing/hash errors:", len(errors))

if errors:
    for error in errors[:10]:
        print(error)

print("\nGENERIC CLASS COUNTS")
for generic in sorted(class_counts):
    print(generic, dict(class_counts[generic]))

if (
    len(groups) == 4406
    and source_count == 4680
    and not errors
    and all(len(set(splits)) == 1 for splits in groups.values())
):
    print("\nVERIFICATION: PASS")
else:
    print("\nVERIFICATION: FAIL")