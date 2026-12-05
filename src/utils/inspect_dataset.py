
from pathlib import Path
from collections import Counter
import cv2

DATASET_ROOT = Path(
    r"C:\Users\adity\projects\Final year Project\Dataset\OCT2017\OCT2017"
)

CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]
SPLITS = ["train", "val", "test"]

for split in SPLITS:
    print(f"\n{'=' * 55}")
    print(f"FULL DATASET CHECK: {split.upper()}")
    print("=" * 55)

    for class_name in CLASSES:
        folder = DATASET_ROOT / split / class_name

        dimensions = Counter()
        channels = Counter()
        unreadable = []
        total = 0

        for image_path in folder.glob("*.jpeg"):
            total += 1

            image = cv2.imread(
                str(image_path),
                cv2.IMREAD_UNCHANGED
            )

            if image is None:
                unreadable.append(image_path.name)
                continue

            height, width = image.shape[:2]
            channel_count = 1 if image.ndim == 2 else image.shape[2]

            dimensions[(width, height)] += 1
            channels[channel_count] += 1

        print(f"\nClass: {class_name}")
        print(f"Total images: {total}")
        print(f"Dimension distribution: {dict(dimensions)}")
        print(f"Channel distribution: {dict(channels)}")
        print(f"Unreadable images: {len(unreadable)}")

        if unreadable:
            print("First 5 unreadable files:", unreadable[:5])

print("\nFULL DATASET INSPECTION COMPLETED")
