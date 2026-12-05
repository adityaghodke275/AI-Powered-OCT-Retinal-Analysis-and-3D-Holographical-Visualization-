
from pathlib import Path
from collections import defaultdict
import hashlib
import csv

DATASET_ROOT = Path(
    r"C:\Users\adity\projects\Final year Project\Dataset\OCT2017"
)

SPLITS = ["train", "val", "test"]
CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]

OUTPUT_DIR = Path("outputs/reports")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

hash_records = defaultdict(list)
filename_records = defaultdict(list)

total_images = 0


def calculate_sha256(file_path):
    """Calculate SHA-256 hash without loading the entire file."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


print("=" * 60)
print("OCT DATASET DUPLICATE AUDIT")
print("=" * 60)

for split in SPLITS:

    print(f"\nScanning {split.upper()}...")

    for class_name in CLASSES:

        folder = DATASET_ROOT / split / class_name

        image_files = sorted(folder.glob("*.jpeg"))

        print(f"{class_name}: {len(image_files)} images")

        for image_path in image_files:

            total_images += 1

            filename_records[image_path.name].append(
                {
                    "split": split,
                    "class": class_name,
                    "path": str(image_path)
                }
            )

            file_hash = calculate_sha256(image_path)

            hash_records[file_hash].append(
                {
                    "split": split,
                    "class": class_name,
                    "filename": image_path.name,
                    "path": str(image_path)
                }
            )

# Identify exact duplicate groups.
duplicate_groups = []

for file_hash, records in hash_records.items():

    if len(records) > 1:

        splits_found = sorted(
            set(record["split"] for record in records)
        )

        duplicate_groups.append(
            {
                "hash": file_hash,
                "records": records,
                "splits": splits_found
            }
        )

cross_split_duplicates = [
    group for group in duplicate_groups
    if len(group["splits"]) > 1
]

within_split_duplicates = [
    group for group in duplicate_groups
    if len(group["splits"]) == 1
]

# Save duplicate report.
report_path = OUTPUT_DIR / "exact_duplicate_report.csv"

with open(report_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "SHA256",
        "Duplicate_Type",
        "Split",
        "Class",
        "Filename",
        "File_Path"
    ])

    for group in duplicate_groups:

        duplicate_type = (
            "CROSS_SPLIT"
            if len(group["splits"]) > 1
            else "WITHIN_SPLIT"
        )

        for record in group["records"]:

            writer.writerow([
                group["hash"],
                duplicate_type,
                record["split"],
                record["class"],
                record["filename"],
                record["path"]
            ])

# Check repeated filenames.
repeated_filenames = {
    name: records
    for name, records in filename_records.items()
    if len(records) > 1
}

print("\n" + "=" * 60)
print("DUPLICATE AUDIT RESULTS")
print("=" * 60)

print("Total images scanned:", total_images)

print("Unique image hashes:", len(hash_records))

print("Duplicate hash groups:", len(duplicate_groups))

print(
    "Cross-split duplicate groups:",
    len(cross_split_duplicates)
)

print(
    "Within-split duplicate groups:",
    len(within_split_duplicates)
)

print(
    "Repeated filenames:",
    len(repeated_filenames)
)

print("\nCross-split duplicate examples:")

for group in cross_split_duplicates[:10]:

    print("\nSHA256:", group["hash"])

    for record in group["records"]:

        print(
            record["split"],
            record["class"],
            record["filename"]
        )

print("\nReport saved to:", report_path)

print("\nDUPLICATE AUDIT COMPLETED")
