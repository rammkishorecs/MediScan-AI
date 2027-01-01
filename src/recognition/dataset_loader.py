
import csv
import hashlib
from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_BASE = (
    PROJECT_ROOT
    / "data"
    / "public_sources"
    / "doctor_prescription_bd"
)

MANIFEST_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "dataset_audit"
    / "leakage_free_splits"
    / "split_manifest.csv"
)

SPLIT_NAMES = {"Training", "Validation", "Testing"}

SOURCE_FOLDERS = {
    "Training": "training_words",
    "Validation": "validation_words",
    "Testing": "testing_words",
}


def load_manifest(manifest_path=MANIFEST_PATH):
    records = []

    with Path(manifest_path).open(
        encoding="utf-8",
        newline=""
    ) as file:
        reader = csv.DictReader(file)

        required = {
            "hash",
            "generic",
            "new_split",
            "brand_conflict",
            "source_files",
        }

        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Invalid split manifest columns")

        for row in reader:
            if row["new_split"] not in SPLIT_NAMES:
                raise ValueError(
                    f"Invalid split: {row['new_split']}"
                )

            if not row["generic"].strip():
                raise ValueError("Empty generic label")

            sources = row["source_files"].split(";")

            if not sources:
                raise ValueError("Missing source files")

            records.append({
                "hash": row["hash"],
                "generic": row["generic"].strip(),
                "split": row["new_split"],
                "brand_conflict": (
                    row["brand_conflict"].lower() == "true"
                ),
                "source_files": sources,
            })

    if not records:
        raise ValueError("Manifest is empty")

    if len({r["hash"] for r in records}) != len(records):
        raise ValueError("Duplicate hashes in manifest")

    return records


def resolve_image_path(source):
    try:
        split, filename = source.split("/", 1)
    except ValueError as exc:
        raise ValueError(
            f"Invalid source path: {source}"
        ) from exc

    if split not in SPLIT_NAMES:
        raise ValueError(f"Invalid source split: {split}")

    if Path(filename).name != filename:
        raise ValueError(f"Invalid filename: {filename}")

    return (
        DATASET_BASE
        / next(DATASET_BASE.iterdir())
        / split
        / SOURCE_FOLDERS[split]
        / filename
    )


def load_dataset_records(
    split,
    verify_hashes=False,
    include_brand_conflicts=True,
):
    if split not in SPLIT_NAMES:
        raise ValueError(f"Unknown split: {split}")

    records = load_manifest()
    selected = []

    for record in records:
        if record["split"] != split:
            continue

        if (
            record["brand_conflict"]
            and not include_brand_conflicts
        ):
            continue

        # One representative file per unique image hash.
        path = resolve_image_path(record["source_files"][0])

        if not path.is_file():
            raise FileNotFoundError(path)

        if verify_hashes:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()

            if digest != record["hash"]:
                raise ValueError(
                    f"Image hash mismatch: {path}"
                )

        selected.append({
            "path": path,
            "label": record["generic"],
            "hash": record["hash"],
            "brand_conflict": record["brand_conflict"],
        })

    return selected


def load_image(path, image_size=(224, 224)):
    if (
        not isinstance(image_size, tuple)
        or len(image_size) != 2
        or any(
            not isinstance(value, int) or value <= 0
            for value in image_size
        )
    ):
        raise ValueError("Invalid image size")

    target_width, target_height = image_size

    with Image.open(path) as image:
        image = image.convert("RGB")

        original_width, original_height = image.size

        scale = min(
            target_width / original_width,
            target_height / original_height,
        )

        new_width = max(1, round(original_width * scale))
        new_height = max(1, round(original_height * scale))

        image = image.resize(
            (new_width, new_height),
            Image.Resampling.BILINEAR,
        )

        canvas = Image.new(
            "RGB",
            (target_width, target_height),
            (255, 255, 255),
        )

        x_offset = (target_width - new_width) // 2
        y_offset = (target_height - new_height) // 2

        canvas.paste(image, (x_offset, y_offset))

        return canvas


def get_class_mapping(records):
    classes = sorted({record["label"] for record in records})

    return {
        label: index
        for index, label in enumerate(classes)
    }
