
from pathlib import Path
from collections import defaultdict, Counter
from PIL import Image
import hashlib
import random
import csv
import shutil

# ==========================================================
# CONFIGURATION
# ==========================================================

SOURCE_TRAIN = Path(
    r"C:\Users\adity\projects\Final year Project\Dataset\OCT2017\train"
)

OUTPUT_ROOT = Path("data/balanced_dataset")

CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]

VALID_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}

IMAGES_PER_CLASS = 4000

TRAIN_COUNT = 3000
VAL_COUNT = 800
TEST_COUNT = 200

TARGET_WIDTH = 512
TARGET_HEIGHT = 496

RANDOM_SEED = 42

REPORT_PATH = OUTPUT_ROOT / "dataset_report.csv"


# ==========================================================
# VALIDATE CONFIGURATION
# ==========================================================

assert TRAIN_COUNT + VAL_COUNT + TEST_COUNT == IMAGES_PER_CLASS

if not SOURCE_TRAIN.is_dir():
    raise FileNotFoundError(
        f"Source directory not found: {SOURCE_TRAIN}"
    )

# Never silently overwrite an existing dataset.
if OUTPUT_ROOT.exists():
    raise FileExistsError(
        f"\nOutput folder already exists:\n{OUTPUT_ROOT.resolve()}\n"
        "Rename or move the existing folder before running again. "
        "The script will not delete existing data."
    )


# ==========================================================
# HELPERS
# ==========================================================

def calculate_hash(file_path):
    """Calculate SHA-256 hash of an original image."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def prepare_image(image_path):
    """
    Convert an image to grayscale and exact 512 x 496 size.

    For 512 x 512 images:
        Crop 8 pixels from top and bottom.

    For other dimensions:
        Resize directly to 512 x 496 using Lanczos.
    """

    with Image.open(image_path) as source:

        img = source.convert("L")

    original_width, original_height = img.size

    if original_width == 512 and original_height == 512:

        img = img.crop((0, 8, 512, 504))

    if img.size != (TARGET_WIDTH, TARGET_HEIGHT):

        img = img.resize(
            (TARGET_WIDTH, TARGET_HEIGHT),
            Image.Resampling.LANCZOS
        )

    return img, original_width, original_height


def output_hash(image):
    """Hash the final grayscale pixel data."""

    return hashlib.sha256(
        image.tobytes()
    ).hexdigest()


# ==========================================================
# SCAN SOURCE AND GROUP BY ORIGINAL SHA-256
# ==========================================================

print("=" * 70)
print("BALANCED OCT DATASET PREPARATION")
print("=" * 70)

print("\nScanning source images...")

hash_records = defaultdict(list)
unreadable = []

for class_name in CLASSES:

    class_folder = SOURCE_TRAIN / class_name

    if not class_folder.is_dir():
        raise FileNotFoundError(
            f"Missing class folder: {class_folder}"
        )

    for image_path in sorted(class_folder.rglob("*")):

        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in VALID_EXTENSIONS:
            continue

        if image_path.name.startswith("._"):
            continue

        try:
            with Image.open(image_path) as img:
                img.verify()

            image_hash = calculate_hash(image_path)

            hash_records[image_hash].append({
                "path": image_path,
                "class": class_name
            })

        except Exception as error:

            unreadable.append({
                "path": str(image_path),
                "error": str(error)
            })


if unreadable:
    raise RuntimeError(
        f"Found {len(unreadable)} unreadable images. "
        "Resolve these before preparation."
    )


# ==========================================================
# REMOVE EXACT DUPLICATES AND CROSS-CLASS DUPLICATES
# ==========================================================

safe_records = {c: [] for c in CLASSES}

duplicate_groups = 0
cross_class_groups = 0

for image_hash, records in hash_records.items():

    if len(records) > 1:
        duplicate_groups += 1

    labels = {record["class"] for record in records}

    if len(labels) > 1:
        cross_class_groups += 1
        continue

    # One representative file per unique hash.
    safe_records[next(iter(labels))].append({
        "hash": image_hash,
        "path": records[0]["path"]
    })


print("\nSOURCE AUDIT SUMMARY")
print("-" * 50)

print(f"Unique SHA-256 hashes: {len(hash_records):,}")
print(f"Duplicate groups: {duplicate_groups:,}")
print(f"Cross-class groups excluded: {cross_class_groups:,}")


# ==========================================================
# CHECK AVAILABLE UNIQUE IMAGES
# ==========================================================

for class_name in CLASSES:

    available = len(safe_records[class_name])

    print(f"{class_name:10s}: {available:,} safe unique images")

    if available < IMAGES_PER_CLASS:

        raise RuntimeError(
            f"{class_name} has only {available} safe unique images. "
            f"Required: {IMAGES_PER_CLASS}"
        )


# ==========================================================
# CREATE REPRODUCIBLE CLASS-WISE SPLITS
# ==========================================================

rng = random.Random(RANDOM_SEED)

split_counts = {
    "train": TRAIN_COUNT,
    "validation": VAL_COUNT,
    "test": TEST_COUNT
}

selected_records = []

for class_name in CLASSES:

    candidates = safe_records[class_name].copy()

    rng.shuffle(candidates)

    selected = candidates[:IMAGES_PER_CLASS]

    train_end = TRAIN_COUNT
    val_end = TRAIN_COUNT + VAL_COUNT

    class_splits = {
        "train": selected[:train_end],
        "validation": selected[train_end:val_end],
        "test": selected[val_end:]
    }

    for split_name, records in class_splits.items():

        for record in records:

            selected_records.append({
                "class": class_name,
                "split": split_name,
                "source_path": record["path"],
                "source_hash": record["hash"]
            })


# ==========================================================
# CREATE OUTPUT DIRECTORIES
# ==========================================================

for split_name in split_counts:

    for class_name in CLASSES:

        folder = OUTPUT_ROOT / split_name / class_name
        folder.mkdir(parents=True, exist_ok=True)


# ==========================================================
# PREPARE AND SAVE IMAGES
# ==========================================================

print("\nPreparing and saving images...")
print("This may take several minutes.")

report_rows = []

final_pixel_hashes = {}
final_counts = Counter()
dimension_errors = []

for index, record in enumerate(selected_records, start=1):

    class_name = record["class"]
    split_name = record["split"]

    source_path = record["source_path"]

    image, original_width, original_height = prepare_image(
        source_path
    )

    if image.size != (TARGET_WIDTH, TARGET_HEIGHT):

        dimension_errors.append(str(source_path))
        continue

    # Verify that transformed images are not duplicated
    # across splits.
    pixel_hash = output_hash(image)

    if pixel_hash in final_pixel_hashes:

        previous = final_pixel_hashes[pixel_hash]

        if previous["split"] != split_name:

            raise RuntimeError(
                "A duplicate prepared image was found across splits:\n"
                f"Previous: {previous}\n"
                f"Current: {source_path}"
            )

    else:

        final_pixel_hashes[pixel_hash] = {
            "class": class_name,
            "split": split_name,
            "source": str(source_path)
        }

    output_folder = OUTPUT_ROOT / split_name / class_name

    # Hash-based names prevent filename collisions.
    output_path = output_folder / (
        record["source_hash"] + ".png"
    )

    image.save(output_path, format="PNG")

    final_counts[(split_name, class_name)] += 1

    report_rows.append({
        "class": class_name,
        "split": split_name,
        "source_path": str(source_path),
        "output_path": str(output_path.resolve()),
        "source_sha256": record["source_hash"],
        "prepared_pixel_sha256": pixel_hash,
        "original_width": original_width,
        "original_height": original_height,
        "final_width": TARGET_WIDTH,
        "final_height": TARGET_HEIGHT
    })

    if index % 500 == 0:

        print(
            f"Processed {index:,}/{len(selected_records):,} images"
        )


if dimension_errors:

    raise RuntimeError(
        f"{len(dimension_errors)} images have incorrect dimensions."
    )


# ==========================================================
# VERIFY EXACT COUNTS
# ==========================================================

print("\nVERIFYING FINAL DATASET...")

verification_errors = []

for split_name, expected_count in split_counts.items():

    for class_name in CLASSES:

        actual_count = final_counts[(split_name, class_name)]

        if actual_count != expected_count:

            verification_errors.append(
                f"{split_name}/{class_name}: "
                f"expected {expected_count}, got {actual_count}"
            )

        print(
            f"{split_name:10s} | {class_name:8s} | "
            f"{actual_count:,} images"
        )


# ==========================================================
# VERIFY ORIGINAL HASH SEPARATION
# ==========================================================

source_hash_splits = defaultdict(set)

for record in selected_records:

    source_hash_splits[
        record["source_hash"]
    ].add(record["split"])

source_leakage = [
    image_hash
    for image_hash, splits in source_hash_splits.items()
    if len(splits) > 1
]

if source_leakage:

    verification_errors.append(
        f"{len(source_leakage)} original hashes occur across splits."
    )


# ==========================================================
# VERIFY PREPARED IMAGE HASH SEPARATION
# ==========================================================

prepared_hash_splits = defaultdict(set)

for record in report_rows:

    prepared_hash_splits[
        record["prepared_pixel_sha256"]
    ].add(record["split"])

prepared_leakage = [
    image_hash
    for image_hash, splits in prepared_hash_splits.items()
    if len(splits) > 1
]

if prepared_leakage:

    verification_errors.append(
        f"{len(prepared_leakage)} prepared images occur across splits."
    )


# ==========================================================
# SAVE CSV REPORT
# ==========================================================

with open(
    REPORT_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    fieldnames = [
        "class",
        "split",
        "source_path",
        "output_path",
        "source_sha256",
        "prepared_pixel_sha256",
        "original_width",
        "original_height",
        "final_width",
        "final_height"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(report_rows)


# ==========================================================
# FINAL SUMMARY
# ==========================================================

print("\n" + "=" * 70)
print("FINAL DATASET SUMMARY")
print("=" * 70)

print(f"Total prepared images: {len(report_rows):,}")
print(f"Target dimensions: {TARGET_WIDTH} x {TARGET_HEIGHT}")
print(f"Output directory: {OUTPUT_ROOT.resolve()}")
print(f"Dataset report: {REPORT_PATH.resolve()}")

print(f"Original hash leakage: {len(source_leakage)}")
print(f"Prepared image leakage: {len(prepared_leakage)}")

if verification_errors:

    print("\nDATASET PREPARATION FAILED")

    for error in verification_errors:
        print("ERROR:", error)

    raise RuntimeError(
        "Dataset verification failed. Do not train models."
    )


print("\nDATASET PREPARATION SUCCESSFUL")
print("All class counts and split counts are correct.")
print("All images have the required dimensions.")
print("No exact duplicate images occur across splits.")
print("=" * 70)
