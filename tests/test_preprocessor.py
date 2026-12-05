
import numpy as np

from src.preprocessing.dataset_loader import (
    get_image_paths,
    load_oct_image
)

from src.preprocessing.image_preprocessor import (
    OCTPreprocessor
)


def main():

    image_paths, labels = get_image_paths("train")

    original_image = load_oct_image(image_paths[0])

    preprocessor = OCTPreprocessor(
        target_height=496,
        target_width=512,
        normalize=True,
        apply_clahe=False
    )

    processed_image = preprocessor.preprocess(
        original_image.copy()
    )

    print("Original shape:", original_image.shape)
    print("Processed shape:", processed_image.shape)

    print("Original dtype:", original_image.dtype)
    print("Processed dtype:", processed_image.dtype)

    print("Processed minimum:", processed_image.min())
    print("Processed maximum:", processed_image.max())

    print("Image label:", labels[0])

    assert processed_image.shape == (496, 512)
    assert processed_image.dtype == np.float32
    assert processed_image.min() >= 0.0
    assert processed_image.max() <= 1.0

    print("\nPREPROCESSING TEST PASSED")


if __name__ == "__main__":
    main()
