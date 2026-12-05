
from src.preprocessing.dataset_loader import (
    get_dataset_summary,
    load_oct_image
)


def main():

    image_paths, labels = get_dataset_summary("train")

    print("\nTesting first OCT image...")

    image = load_oct_image(image_paths[0])

    print("Image filename:", image_paths[0].name)
    print("Image shape:", image.shape)
    print("Image data type:", image.dtype)
    print("Image minimum:", image.min())
    print("Image maximum:", image.max())
    print("Assigned label:", labels[0])

    print("\nDATASET LOADER TEST PASSED")


if __name__ == "__main__":
    main()
