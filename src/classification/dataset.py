
from pathlib import Path

import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

from src.preprocessing.dataset_loader import get_image_paths, load_oct_image
from src.preprocessing.image_preprocessor import OCTPreprocessor


CLASS_TO_INDEX = {
    "CNV": 0,
    "DME": 1,
    "DRUSEN": 2,
    "NORMAL": 3
}

INDEX_TO_CLASS = {
    index: name for name, index in CLASS_TO_INDEX.items()
}

VALIDATION_SIZE = 0.15
RANDOM_STATE = 42


def get_classification_paths(split):
    """
    Get paths and labels for train, validation, or test.

    Training data is divided into stratified train and
    validation subsets. The official test set is untouched.
    """

    if split not in ["train", "val", "test"]:
        raise ValueError("Split must be train, val, or test.")

    if split == "test":
        return get_image_paths("test")

    # Use only the original training directory for this split.
    all_paths, all_labels = get_image_paths("train")

    train_paths, val_paths, train_labels, val_labels = (
        train_test_split(
            all_paths,
            all_labels,
            test_size=VALIDATION_SIZE,
            random_state=RANDOM_STATE,
            stratify=all_labels
        )
    )

    if split == "train":
        return train_paths, train_labels

    return val_paths, val_labels


class OCTClassificationDataset(Dataset):

    def __init__(self, split):

        self.image_paths, self.labels = get_classification_paths(
            split
        )

        self.preprocessor = OCTPreprocessor(
            target_height=496,
            target_width=512,
            normalize=True,
            apply_clahe=False
        )

        self.numeric_labels = [
            CLASS_TO_INDEX[label]
            for label in self.labels
        ]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):

        image_path = self.image_paths[index]
        label = self.numeric_labels[index]

        # Load original OCT image.
        image = load_oct_image(image_path)

        # Apply preprocessing.
        image = self.preprocessor.preprocess(image)

        # Convert to PyTorch tensor: [1, height, width].
        image_tensor = torch.from_numpy(image).unsqueeze(0)

        # Convert label to integer tensor.
        label_tensor = torch.tensor(
            label,
            dtype=torch.long
        )

        return image_tensor, label_tensor
