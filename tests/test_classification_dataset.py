
from collections import Counter

import torch
from torch.utils.data import DataLoader

from src.classification.dataset import (
    OCTClassificationDataset,
    INDEX_TO_CLASS
)


def main():

    for split in ["train", "val", "test"]:

        print(f"\n{'=' * 45}")
        print(f"CHECKING {split.upper()} DATASET")
        print("=" * 45)

        dataset = OCTClassificationDataset(split)

        print("Total images:", len(dataset))
        print("Class distribution:", dict(Counter(dataset.labels)))

        # Load one sample.
        image, label = dataset[0]

        print("\nSample image shape:", tuple(image.shape))
        print("Sample image dtype:", image.dtype)
        print("Sample label:", label.item())
        print("Disease class:", INDEX_TO_CLASS[label.item()])
        print("Pixel minimum:", image.min().item())
        print("Pixel maximum:", image.max().item())

        assert image.shape == (1, 496, 512)
        assert image.dtype == torch.float32
        assert label.dtype == torch.long

    print("\nTesting PyTorch DataLoader...")

    train_dataset = OCTClassificationDataset("train")

    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0
    )

    images, labels = next(iter(train_loader))

    print("Batch image shape:", tuple(images.shape))
    print("Batch label shape:", tuple(labels.shape))
    print("Batch labels:", labels.tolist())

    assert images.shape == (4, 1, 496, 512)
    assert labels.shape == (4,)

    print("\nCLASSIFICATION DATASET TEST PASSED")


if __name__ == "__main__":
    main()
