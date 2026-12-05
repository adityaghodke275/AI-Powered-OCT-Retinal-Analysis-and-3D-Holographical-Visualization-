
import cv2
import numpy as np


class OCTPreprocessor:

    def __init__(
        self,
        target_height=496,
        target_width=512,
        normalize=True,
        apply_clahe=False
    ):
        self.target_height = target_height
        self.target_width = target_width
        self.normalize = normalize
        self.apply_clahe = apply_clahe

    def preprocess(self, image):

        if image is None:
            raise ValueError("Input image is empty.")

        if image.ndim != 2:
            raise ValueError(
                "Expected a single-channel grayscale OCT image."
            )

        if image.dtype != np.uint8:
            raise TypeError(
                "Expected an image with uint8 data type."
            )

        # Resize image while preserving the full image field.
        if image.shape != (
            self.target_height,
            self.target_width
        ):
            image = cv2.resize(
                image,
                (self.target_width, self.target_height),
                interpolation=cv2.INTER_AREA
            )

        # Optional contrast enhancement.
        if self.apply_clahe:
            clahe = cv2.createCLAHE(
                clipLimit=2.0,
                tileGridSize=(8, 8)
            )
            image = clahe.apply(image)

        # Normalize pixel values to [0, 1].
        if self.normalize:
            image = image.astype(np.float32) / 255.0

        return image
