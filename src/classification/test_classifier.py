
"""
RESNET50 OCT CLASSIFIER - TEST SCRIPT
=====================================

Tests four OCT images using the trained grayscale ResNet50 checkpoint.

Classes:
    CNV
    DME
    DRUSEN
    NORMAL

Run from project root:
    python src/classification/test_classifier.py
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "models"
    / "resnet50"
    / "best_model.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ImageFolder normally sorts class folder names alphabetically.
# Verify this order against the original training script.
CLASS_NAMES = [
    "CNV",
    "DME",
    "DRUSEN",
    "NORMAL"
]

IMAGE_SIZE = 224

# IMPORTANT:
# These values are provisional. They must match the
# preprocessing used during model training.
NORMALIZE_MEAN = (0.5,)
NORMALIZE_STD = (0.5,)


# ============================================================
# 2. TEST IMAGES
# ============================================================

TEST_IMAGES = [
    {
        "path": Path(
            r"C:\Users\adity\projects\Final year Project\H_OCT.jpg"
        ),
        "expected": "NORMAL"
    },
    {
        "path": Path(
            r"C:\Users\adity\projects\Final year Project\Dataset\OCT2017\test\CNV\CNV-2177326-1.jpeg"
        ),
        "expected": "CNV"
    },
    {
        "path": Path(
            r"C:\Users\adity\projects\Final year Project\Dataset\OCT2017\train\DME\DME-269181-21.jpeg"
        ),
        "expected": "DME"
    },
    {
        "path": Path(
            r"C:\Users\adity\projects\Final year Project\Dataset\OCT2017\test\DRUSEN\DRUSEN-4293095-1.jpeg"
        ),
        "expected": "DRUSEN"
    }
]


# ============================================================
# 3. IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=NORMALIZE_MEAN,
        std=NORMALIZE_STD
    )
])


# ============================================================
# 4. BUILD GRAYSCALE RESNET50
# ============================================================

def build_model():

    model = models.resnet50(weights=None)

    # Replace RGB input with grayscale input.
    model.conv1 = nn.Conv2d(
        in_channels=1,
        out_channels=64,
        kernel_size=7,
        stride=2,
        padding=3,
        bias=False
    )

    # Four OCT classes.
    model.fc = nn.Linear(
        model.fc.in_features,
        len(CLASS_NAMES)
    )

    return model


# ============================================================
# 5. LOAD CHECKPOINT
# ============================================================

def extract_state_dict(checkpoint):

    if not isinstance(checkpoint, dict):
        raise TypeError(
            "Checkpoint must contain a state dictionary."
        )

    possible_keys = [
        "model_state_dict",
        "state_dict",
        "model"
    ]

    for key in possible_keys:

        if key in checkpoint and isinstance(
            checkpoint[key], dict
        ):
            return checkpoint[key]

    # Checkpoint may itself be a state dictionary.
    if any(
        isinstance(value, torch.Tensor)
        for value in checkpoint.values()
    ):
        return checkpoint

    raise KeyError(
        "Could not find model weights in checkpoint. "
        "Expected model_state_dict, state_dict, or model."
    )


def load_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{CHECKPOINT_PATH}"
        )

    print("\nLoading trained ResNet50...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    state_dict = extract_state_dict(checkpoint)

    # Remove DataParallel prefixes if present.
    cleaned_state_dict = {}

    for key, value in state_dict.items():

        if key.startswith("module."):
            key = key.replace("module.", "", 1)

        cleaned_state_dict[key] = value

    model = build_model()

    try:
        model.load_state_dict(
            cleaned_state_dict,
            strict=True
        )

    except RuntimeError as error:

        print("\nCheckpoint architecture mismatch.")
        print("Details:")
        print(error)

        raise RuntimeError(
            "\nThe checkpoint does not match the current "
            "ResNet50 architecture. Check the original "
            "training model definition."
        ) from error

    model = model.to(DEVICE)
    model.eval()

    print("Model loaded successfully.")
    print("Input channels: 1 (grayscale)")
    print("Output classes:", CLASS_NAMES)

    return model


# ============================================================
# 6. PREDICT SINGLE IMAGE
# ============================================================

def predict_image(model, image_path):

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found:\n{image_path}"
        )

    # Load image as grayscale.
    image = Image.open(image_path).convert("L")

    # Apply preprocessing.
    input_tensor = transform(image)

    # Add batch dimension.
    input_tensor = input_tensor.unsqueeze(0)

    input_tensor = input_tensor.to(DEVICE)

    with torch.inference_mode():

        outputs = model(input_tensor)

        probabilities = F.softmax(
            outputs,
            dim=1
        )[0]

        predicted_index = torch.argmax(
            probabilities
        ).item()

    predicted_class = CLASS_NAMES[predicted_index]

    probability_dict = {
        CLASS_NAMES[i]: probabilities[i].item() * 100
        for i in range(len(CLASS_NAMES))
    }

    confidence = probability_dict[predicted_class]

    return predicted_class, confidence, probability_dict


# ============================================================
# 7. TEST ALL IMAGES
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("          RESNET50 OCT CLASSIFIER TEST")
    print("=" * 65)

    print("Device:", DEVICE)
    print("Checkpoint:", CHECKPOINT_PATH)

    if DEVICE.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    model = load_model()

    correct = 0
    total = 0

    results = []

    print("\n" + "=" * 65)
    print("                 PREDICTION RESULTS")
    print("=" * 65)

    for index, sample in enumerate(TEST_IMAGES, start=1):

        image_path = sample["path"]
        expected_class = sample["expected"]

        print(f"\nIMAGE {index}")
        print("-" * 65)

        print("File:", image_path.name)
        print("Expected class:", expected_class)

        try:

            predicted_class, confidence, probabilities = (
                predict_image(model, image_path)
            )

            is_correct = (
                predicted_class == expected_class
            )

            total += 1

            if is_correct:
                correct += 1

            status = "CORRECT" if is_correct else "INCORRECT"

            print("\nPredicted class:", predicted_class)
            print(
                "Confidence:      ",
                f"{confidence:.2f}%"
            )

            print("\nCLASS PROBABILITIES")

            for class_name in CLASS_NAMES:

                probability = probabilities[class_name]

                print(
                    f"{class_name:<10}: {probability:7.2f}%"
                )

            print("\nResult:", status)

            results.append({
                "image": image_path.name,
                "expected": expected_class,
                "predicted": predicted_class,
                "confidence": confidence,
                "correct": is_correct
            })

        except Exception as error:

            print("\nERROR:", error)

            results.append({
                "image": image_path.name,
                "expected": expected_class,
                "predicted": "ERROR",
                "confidence": 0.0,
                "correct": False
            })

            total += 1

    # ========================================================
    # 8. FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print("                  FINAL TEST SUMMARY")
    print("=" * 65)

    for result in results:

        print(
            f"{result['image']}\n"
            f"  Expected:  {result['expected']}\n"
            f"  Predicted: {result['predicted']}\n"
            f"  Confidence: {result['confidence']:.2f}%\n"
            f"  Status:    "
            f"{'CORRECT' if result['correct'] else 'INCORRECT'}\n"
        )

    if total > 0:

        accuracy = (correct / total) * 100

        print("-" * 65)
        print("Total images tested:", total)
        print("Correct predictions:", correct)
        print("Incorrect predictions:", total - correct)
        print(f"Sample accuracy: {accuracy:.2f}%")

    print("\n" + "=" * 65)
    print("              CLASSIFIER TEST COMPLETED")
    print("=" * 65)


# ============================================================
# 9. EXECUTION
# ============================================================

if __name__ == "__main__":
    main()
