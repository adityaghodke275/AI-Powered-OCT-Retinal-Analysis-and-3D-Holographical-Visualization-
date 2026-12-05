
from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image
import hashlib
import csv

# ==================================================
# CONFIGURATION
# ==================================================

# Use ONLY the top-level training dataset.
DATASET_ROOT = Path(
    r"C:\Users\adity\projects\Final year Project\Dataset\OCT2017"
)

SOURCE_TRAIN = DATASET_ROOT / "train"

CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]

VALID_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}

OUTPUT_DIR = Path("outputs/reports")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REQUIRED_PER_CLASS = 4000


# ==================================================
# HELPERS
# ==================================================

def calculate_hash(file_path):
    """Calculate SHA-256 hash of an image file."""
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# ==================================================
# VALIDATE SOURCE
# ==================================================

if not SOURCE_TRAIN.is_dir():
    raise FileNotFoundError(
        f"Training directory not found: {SOURCE_TRAIN}"
    )

print("=" * 65)
print("OCT DATASET AUDIT - SINGLE SOURCE")
print("=" * 65)

print("\nSOURCE DIRECTORY:")
print(SOURCE_TRAIN.resolve())

print("\nNested OCT2017 and __MACOSX folders will NOT be scanned.")


# ==================================================
# DATA STRUCTURES
# ==================================================

hash_records = defaultdict(list)

raw_counts = Counter()
dimension_counts = {c: Counter() for c in CLASSES}

unreadable = []
ignored = 0


# ==================================================
# SCAN SELECTED TRAINING DIRECTORY
# ==================================================

for class_name in CLASSES:

    class_folder = SOURCE_TRAIN / class_name

    if not class_folder.is_dir():
        print(f"\nWARNING: Missing class folder: {class_folder}")
        continue

    print(f"\nScanning {class_name}...")

    image_paths = sorted(class_folder.rglob("*"))

    for image_path in image_paths:

        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in VALID_EXTENSIONS:
            continue

        # Ignore macOS metadata files.
        if image_path.name.startswith("._"):
            ignored += 1
            continue

        try:
            # Verify image integrity.
            with Image.open(image_path) as img:
                img.verify()

            # Read dimensions and calculate hash.
            with Image.open(image_path) as img:
                width, height = img.size

            image_hash = calculate_hash(image_path)

            raw_counts[class_name] += 1
            dimension_counts[class_name][(width, height)] += 1

            hash_records[image_hash].append({
                "path": str(image_path.resolve()),
                "class": class_name,
                "width": width,
                "height": height
            })

        except Exception as error:
            unreadable.append({
                "path": str(image_path.resolve()),
                "error": str(error)
            })


# ==================================================
# DUPLICATE ANALYSIS
# ==================================================

# A duplicate group means one SHA-256 hash appears
# in more than one file.

duplicate_groups = {
    image_hash: records
    for image_hash, records in hash_records.items()
    if len(records) > 1
}

# Same image hash appearing under different class labels.
cross_class_duplicates = {
    image_hash: records
    for image_hash, records in duplicate_groups.items()
    if len({r["class"] for r in records}) > 1
}

# Count occurrences and unique hashes.
total_valid_files = sum(raw_counts.values())
total_unique_hashes = len(hash_records)

duplicate_file_copies = (
    total_valid_files - total_unique_hashes
)


# ==================================================
# SAFE UNIQUE IMAGES
# ==================================================

# Only hashes belonging to exactly one class are safe.
# Multiple copies of the same image within that class
# count as ONE usable image.

safe_unique = {c: set() for c in CLASSES}

for image_hash, records in hash_records.items():

    labels = {record["class"] for record in records}

    if len(labels) == 1:
        class_name = next(iter(labels))
        safe_unique[class_name].add(image_hash)


# ==================================================
# REPORT
# ==================================================

print("\n" + "=" * 65)
print("RAW IMAGE COUNTS")
print("=" * 65)

for class_name in CLASSES:
    print(f"{class_name:10s}: {raw_counts[class_name]:,}")


print("\n" + "=" * 65)
print("IMAGE DIMENSIONS")
print("=" * 65)

for class_name in CLASSES:

    print(f"\n{class_name}:")

    for (width, height), count in dimension_counts[
        class_name
    ].most_common():

        print(f"  {width} x {height}: {count:,}")


print("\n" + "=" * 65)
print("DUPLICATE ANALYSIS")
print("=" * 65)

print(f"Total valid image files       : {total_valid_files:,}")
print(f"Total unique SHA-256 hashes   : {total_unique_hashes:,}")
print(f"Duplicate groups              : {len(duplicate_groups):,}")
print(f"Extra duplicate file copies   : {duplicate_file_copies:,}")
print(f"Cross-class duplicate groups  : {len(cross_class_duplicates):,}")


print("\n" + "=" * 65)
print("SAFE UNIQUE IMAGE COUNTS")
print("=" * 65)

all_sufficient = True

for class_name in CLASSES:

    count = len(safe_unique[class_name])

    status = (
        "SUFFICIENT"
        if count >= REQUIRED_PER_CLASS
        else "NOT SUFFICIENT"
    )

    if count < REQUIRED_PER_CLASS:
        all_sufficient = False

    print(
        f"{class_name:10s}: {count:>8,} "
        f"[{status}]"
    )


print("\n" + "=" * 65)
print("IMAGE VALIDATION")
print("=" * 65)

print(f"Unreadable images       : {len(unreadable):,}")
print(f"Ignored metadata files  : {ignored:,}")


# ==================================================
# SAVE IMAGE DIMENSION REPORT
# ==================================================

with open(
    OUTPUT_DIR / "image_dimensions.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Class", "Width", "Height", "Count"
    ])

    for class_name in CLASSES:

        for (width, height), count in (
            dimension_counts[class_name].items()
        ):

            writer.writerow([
                class_name, width, height, count
            ])


# ==================================================
# SAVE DUPLICATE REPORT
# ==================================================

with open(
    OUTPUT_DIR / "duplicate_groups.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "SHA256",
        "Class",
        "Image_Path",
        "Group_Size",
        "Cross_Class"
    ])

    for image_hash, records in duplicate_groups.items():

        labels = {r["class"] for r in records}
        is_cross_class = len(labels) > 1

        for record in records:

            writer.writerow([
                image_hash,
                record["class"],
                record["path"],
                len(records),
                is_cross_class
            ])


# ==================================================
# SAVE UNREADABLE IMAGE REPORT
# ==================================================

with open(
    OUTPUT_DIR / "unreadable_images.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow(["Image_Path", "Error"])

    for record in unreadable:

        writer.writerow([
            record["path"],
            record["error"]
        ])


# ==================================================
# SAVE SAFE UNIQUE IMAGE COUNTS
# ==================================================

with open(
    OUTPUT_DIR / "safe_unique_counts.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Class",
        "Raw_Images",
        "Safe_Unique_Images",
        "Required_Images",
        "Sufficient"
    ])

    for class_name in CLASSES:

        count = len(safe_unique[class_name])

        writer.writerow([
            class_name,
            raw_counts[class_name],
            count,
            REQUIRED_PER_CLASS,
            count >= REQUIRED_PER_CLASS
        ])


# ==================================================
# FINAL STATUS
# ==================================================

print("\n" + "=" * 65)

if all_sufficient and len(unreadable) == 0:

    print("AUDIT PASSED")
    print(
        "All classes have enough safe unique images "
        "for balanced dataset preparation."
    )

elif all_sufficient:

    print("AUDIT COMPLETED WITH WARNINGS")
    print(
        "All classes have sufficient unique images, "
        "but unreadable files were found."
    )

else:

    print("AUDIT FAILED")
    print(
        "At least one class does not have enough "
        "safe unique images."
    )

print("=" * 65)

print("\nReports saved in:")
print(OUTPUT_DIR.resolve())
