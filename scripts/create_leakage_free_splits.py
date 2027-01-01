import csv
import hashlib
import random
from collections import defaultdict
from pathlib import Path

BASE = (
    Path(__file__).resolve().parent.parent
    / "data/public_sources/doctor_prescription_bd"
)

ROOT = next(BASE.iterdir())

SPLITS = {
    "Training": ("training_labels.csv", "training_words"),
    "Validation": ("validation_labels.csv", "validation_words"),
    "Testing": ("testing_labels.csv", "testing_words"),
}

SEED = 42

# Collect all identical images into hash groups.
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

# Group unique image contents by generic class.
classes = defaultdict(list)

for digest, records in groups.items():
    generics = {r["generic"] for r in records}

    if len(generics) != 1:
        raise ValueError(f"Generic-label conflict: {digest}")

    generic = next(iter(generics))

    classes[generic].append({
        "hash": digest,
        "generic": generic,
        "brand_conflict": len({r["brand"] for r in records}) > 1,
        "source_files": [
            f"{r['split']}/{r['filename']}" for r in records
        ],
    })

# Deterministic stratified allocation using largest remainders.
rng = random.Random(SEED)
assignments = []

for generic in sorted(classes):
    samples = classes[generic]
    rng.shuffle(samples)

    n = len(samples)
    proportions = [0.70, 0.15, 0.15]
    raw = [n * p for p in proportions]
    counts = [int(x) for x in raw]

    remaining = n - sum(counts)
    order = sorted(
        range(3),
        key=lambda i: raw[i] - counts[i],
        reverse=True,
    )

    for i in order[:remaining]:
        counts[i] += 1

    train_end = counts[0]
    val_end = train_end + counts[1]

    for index, sample in enumerate(samples):
        if index < train_end:
            destination = "Training"
        elif index < val_end:
            destination = "Validation"
        else:
            destination = "Testing"

        assignments.append({
            **sample,
            "new_split": destination,
        })

# Save manifests.
output = Path("outputs/dataset_audit/leakage_free_splits")
output.mkdir(parents=True, exist_ok=True)

manifest = output / "split_manifest.csv"

with manifest.open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "hash",
        "generic",
        "new_split",
        "brand_conflict",
        "source_files",
    ])

    for item in assignments:
        writer.writerow([
            item["hash"],
            item["generic"],
            item["new_split"],
            item["brand_conflict"],
            ";".join(item["source_files"]),
        ])

print("LEAKAGE-FREE SPLIT GENERATION")
print("=" * 55)
print("Random seed:", SEED)
print("Unique images:", len(assignments))

for split in ("Training", "Validation", "Testing"):
    count = sum(x["new_split"] == split for x in assignments)
    print(f"{split}: {count}")

print("Brand-conflict groups:", sum(
    x["brand_conflict"] for x in assignments
))

print("Manifest:", manifest)
print("Split generation complete.")