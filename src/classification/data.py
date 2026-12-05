
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


# Keep this order identical across training, evaluation and prediction.
CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]

CLASS_TO_IDX = {
    name: index for index, name in enumerate(CLASSES)
}

SUPPORTED_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"
}

SPLITS = ["train", "validation", "test"]


def load_split_records(dataset_root):
    """
    Load the already-prepared train, validation and test folders.

    Expected structure:
        balanced_dataset/
            train/
                CNV/
                DME/
                DRUSEN/
                NORMAL/
            validation/
                CNV/
                DME/
                DRUSEN/
                NORMAL/
            test/
                CNV/
                DME/
                DRUSEN/
                NORMAL/

    Returns:
        Dictionary containing records for all three splits.
        Each record is a tuple: (image_path, class_index).
    """

    root = Path(dataset_root)

    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {root}"
        )

    split_records = {}

    for split in SPLITS:
        split_folder = root / split

        if not split_folder.is_dir():
            raise FileNotFoundError(
                f"Missing split directory: {split_folder}"
            )

        records = []

        for class_name in CLASSES:
            class_folder = split_folder / class_name

            if not class_folder.is_dir():
                raise FileNotFoundError(
                    f"Missing class directory: {class_folder}"
                )

            image_paths = sorted(
                path for path in class_folder.iterdir()
                if path.is_file()
                and path.suffix.lower() in SUPPORTED_EXTENSIONS
            )

            if not image_paths:
                raise RuntimeError(
                    f"No supported images found in {class_folder}"
                )

            label = CLASS_TO_IDX[class_name]

            for image_path in image_paths:
                records.append((image_path, label))

        split_records[split] = records

    # Check that the same image path is not present in multiple splits.
    split_path_sets = {
        split: {str(path.resolve()) for path, _ in records}
        for split, records in split_records.items()
    }

    for i, first_split in enumerate(SPLITS):
        for second_split in SPLITS[i + 1:]:
            overlap = (
                split_path_sets[first_split]
                & split_path_sets[second_split]
            )

            if overlap:
                raise RuntimeError(
                    f"File-path leakage between {first_split} "
                    f"and {second_split}: {len(overlap)} files"
                )

    return split_records


class OCTDataset(Dataset):

    def __init__(
        self,
        records,
        image_size=224,
        training=False
    ):
        if image_size < 32:
            raise ValueError("image_size must be at least 32.")

        self.records = records
        self.image_size = image_size
        self.training = training

    def __len__(self):
        return len(self.records)

    def _resize_preserving_aspect_ratio(self, image):
        """
        Resize while preserving aspect ratio.
        Pad the remaining area to obtain a square image.
        """

        height, width = image.shape

        scale = self.image_size / max(height, width)

        new_width = max(1, round(width * scale))
        new_height = max(1, round(height * scale))

        resized = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

        canvas = np.zeros(
            (self.image_size, self.image_size),
            dtype=np.uint8
        )

        top = (self.image_size - new_height) // 2
        left = (self.image_size - new_width) // 2

        canvas[
            top:top + new_height,
            left:left + new_width
        ] = resized

        return canvas

    def __getitem__(self, index):

        path, label = self.records[index]

        image = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise RuntimeError(
                f"Unable to read image: {path}"
            )

        # Preserve aspect ratio and produce a square model input.
        image = self._resize_preserving_aspect_ratio(image)

        # Training augmentation only.
        if self.training:

            # Horizontal flip.
            if random.random() < 0.5:
                image = cv2.flip(image, 1)

            # Small rotation.
            if random.random() < 0.2:
                angle = random.uniform(-5, 5)

                center = (
                    self.image_size / 2,
                    self.image_size / 2
                )

                matrix = cv2.getRotationMatrix2D(
                    center,
                    angle,
                    1.0
                )

                image = cv2.warpAffine(
                    image,
                    matrix,
                    (self.image_size, self.image_size),
                    borderMode=cv2.BORDER_REFLECT_101
                )

        # Convert to float and normalize to [-1, 1].
        image = image.astype(np.float32) / 255.0
        image = (image - 0.5) / 0.5

        # Add channel dimension: [1, H, W].
        image = torch.from_numpy(image).unsqueeze(0)

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return image, label
