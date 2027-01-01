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

hashes = defaultdict(list)

for split, (csv_name, image_dir) in SPLITS.items():
    csv_path = ROOT / split / csv_name

    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            filename = row["IMAGE"].strip()
            path = ROOT / split / image_dir / filename

            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes[digest].append((split, filename))

output = Path("outputs/dataset_audit")
output.mkdir(parents=True, exist_ok=True)

report = output / "cross_split_duplicates.csv"

count = 0

with report.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["hash", "split", "filename"])

    for digest, files in hashes.items():
        splits = {item[0] for item in files}

        if len(splits) > 1:
            count += 1
            for split, filename in files:
                writer.writerow([digest, split, filename])

print("Cross-split duplicate groups:", count)
print("Report saved:", report)
print("Audit complete.")