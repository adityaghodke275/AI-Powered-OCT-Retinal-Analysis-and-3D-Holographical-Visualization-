
from pathlib import Path

import cv2
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = PROJECT_ROOT / "configs" / "dataset.yaml"


def load_dataset_config():
    """Load dataset configuration from YAML."""

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Dataset configuration not found: {CONFIG_PATH}"
        )

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config["dataset"]


def get_image_paths(split):
    """Return image paths and labels for a dataset split."""

    config = load_dataset_config()

    if split not in ["train", "val", "test"]:
        raise ValueError(
            "Split must be train, val, or test."
        )

    dataset_root = Path(config["root"])
    split_folder = dataset_root / config[f"{split}_dir"]

    if not split_folder.exists():
        raise FileNotFoundError(
            f"Dataset split not found: {split_folder}"
        )

    image_paths = []
    labels = []

    for class_name in config["classes"]:
        class_folder = split_folder / class_name

        if not class_folder.exists():
            raise FileNotFoundError(
                f"Class folder not found: {class_folder}"
            )

        for image_path in sorted(class_folder.glob("*.jpeg")):
            image_paths.append(image_path)
            labels.append(class_name)

    return image_paths, labels


def load_oct_image(image_path):
    """Load one OCT image in grayscale."""

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise ValueError(
            f"Unable to read image: {image_path}"
        )

    return image


def get_dataset_summary(split):
    """Print dataset counts for a split."""

    image_paths, labels = get_image_paths(split)

    print(f"\nDataset split: {split.upper()}")
    print("-" * 40)

    for class_name in load_dataset_config()["classes"]:
        count = labels.count(class_name)
        print(f"{class_name}: {count}")

    print("-" * 40)
    print(f"Total images: {len(image_paths)}")

    return image_paths, labels
