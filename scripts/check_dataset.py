
from pathlib import Path
from collections import Counter
from PIL import Image

DATASET_ROOT = Path(
    r"C:\Users\adity\projects\Final year Project\Dataset\OCT2017"
)

CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Find train/test/val folders containing all four class folders
split_folders = []

for folder in DATASET_ROOT.rglob("*"):
    if folder.is_dir() and folder.name.lower() in {
        "train", "test", "val", "validation"
    }:
        if all((folder / cls).is_dir() for cls in CLASSES):
            split_folders.append(folder)

if not split_folders:
    raise RuntimeError(
        "Could not find a dataset split containing all four classes."
    )

for split in sorted(split_folders):
    print("\n" + "=" * 75)
    print(f"DATASET SPLIT: {split}")
    print("=" * 75)

    total_images = 0

    for cls in CLASSES:
        class_folder = split / cls

        files = [
            p for p in class_folder.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        dimensions = Counter()
        formats = Counter()
        unreadable = []
        total_size = 0

        for file in files:
            total_size += file.stat().st_size
            formats[file.suffix.lower()] += 1

            try:
                with Image.open(file) as img:
                    dimensions[img.size] += 1
            except Exception:
                unreadable.append(file.name)

        total_images += len(files)

        print(f"\nCLASS: {cls}")
        print(f"Image count: {len(files)}")
        print(f"Image dimensions: {dict(dimensions)}")
        print(f"Image formats: {dict(formats)}")
        print(f"Total size: {total_size / (1024 ** 2):.2f} MB")
        print(f"Unreadable images: {len(unreadable)}")

        if unreadable:
            print("Unreadable filenames:", unreadable[:10])

    print(f"\nTOTAL IMAGES IN SPLIT: {total_images}")

print("\nDataset audit completed.")
